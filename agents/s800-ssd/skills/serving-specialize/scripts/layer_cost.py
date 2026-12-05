#!/usr/bin/env python3
"""layer_cost: what each layer type of a model costs per decode step and per prefill token, from its config.json. No GPU.

    python3 layer_cost.py $MODEL_PATH/config.json                          one request, 32k context, no draft
    python3 layer_cost.py config.json --batch 16 --draft 3 --context 60000 --hbm-gbs 4000
    python3 layer_cost.py config.json --weights $MODEL_PATH                 exact bytes by component (safetensors headers)
    python3 layer_cost.py config.json --batch 16 --hbm-gbs 4000 --json > cost.json     input to layer_share.py --cost

A decode step at B requests with D draft tokens each runs T = B x (1 + D) rows. Per part it prints the parameters, the
bytes the step must move (weights once per step; the routed experts the T rows touch, under uniform routing; KV read at
the given context; recurrent state read and written) and the FLOPs, so the floor of each part is bytes over sustained
bandwidth (`roofline` measures it; pass --hbm-gbs). The part whose measured time (layer_share.py) sits furthest above
its floor is where a specialization can pay; a part at its floor only moves if it moves fewer bytes.

It reads structure, not names: attention layers (GQA, an MLA latent, sliding windows), recurrent layers (gated-delta
`linear_*` keys, Mamba2 `mamba_*`/`ssm_state_size`), dense and MoE feed-forward (`first_k_dense_replace`,
`mlp_only_layers`, `decoder_sparse_step`, `hybrid_override_pattern` E/-), shared experts, an MTP head, a vision tower,
looped (weight-shared) depth (`loop_num`, `num_loops`, `loop_window_size`) and attention residuals
(`attn_res_block_size`: the per-forward bank and the rows each aggregation point reads).
Layer kinds and state bytes come from serving-cache's kv_bytes.py, so both scripts agree; check either against the boot
log (`KV Cache is allocated`, `Mamba Cache is allocated`). Compressed or sparse attention layouts (`compress_ratios`,
index heads) are not modelled: architectures.md section 3 has their arithmetic. Under correlated routing the expert
union is smaller than printed: expert_skew.py measures it. --weights reads every *.safetensors header (a few KB each)
and sums the real bytes by component, quantised parts at their real size, the vision tower and MTP layers apart.
"""
import argparse
import importlib.util
import json
import re
import struct
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def kv_bytes_module():
    path = HERE.parents[1] / "serving-cache" / "scripts" / "kv_bytes.py"
    if not path.is_file():
        sys.exit(f"layer_cost: needs {path} (serving-cache's kv_bytes.py) for layer kinds and state bytes")
    spec = importlib.util.spec_from_file_location("kv_bytes", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def ffn_kinds(c, n_layers):
    """'moe' or 'dense' per decoder layer."""
    pattern = c.get("hybrid_override_pattern")
    if isinstance(pattern, str):
        return ["moe" if ch == "E" else "dense" for ch in pattern if ch in "E-"]
    experts = int(c.get("num_experts") or c.get("n_routed_experts") or c.get("num_local_experts") or 0)
    if not experts:
        return ["dense"] * n_layers
    dense = set(int(i) for i in (c.get("mlp_only_layers") or []))
    first_dense = int(c.get("first_k_dense_replace") or 0)
    step = int(c.get("decoder_sparse_step") or c.get("moe_layer_freq") or 1)
    return ["dense" if (i in dense or i < first_dense or (i + 1) % step) else "moe" for i in range(n_layers)]


def union(e, k, t):
    """Distinct experts t rows touch under uniform routing: E x (1 - (1 - k/E)^t)."""
    return e * (1 - (1 - k / e) ** t) if e else 0.0


def safetensors_components(weights_dir, n_layers):
    """Real bytes by component, read from the safetensors headers (8-byte length, then JSON)."""
    rules = [("vision tower", r"visual|vision|vit\.|image_|mm_projector|multi_modal_projector|merger|audio"),
             ("mtp / nextn", r"\bmtp|nextn"), ("embedding", r"embed_tokens|word_embeddings|\bwte\b"),
             ("lm_head", r"lm_head|^output\.weight"), ("routed experts", r"experts\.\d+\.|\.experts\.(w\d|gate_up|down)"),
             ("shared expert", r"shared_expert"), ("router", r"\.gate\.weight|router|e_score_correction"),
             ("recurrent mixer", r"linear_attn|mamba|mixer|ssm|conv1d|\.A_log|dt_bias"),
             ("attention", r"self_attn|attention|\.attn\."), ("mlp", r"\.mlp\."), ("norm", r"norm")]
    out, dtypes = {}, {}
    for f in sorted(Path(weights_dir).glob("*.safetensors")):
        with open(f, "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            header = json.loads(fh.read(n))
        for name, meta in header.items():
            if name == "__metadata__":
                continue
            size = meta["data_offsets"][1] - meta["data_offsets"][0]
            layer = re.search(r"layers\.(\d+)\.", name)
            comp = "mtp / nextn" if layer and int(layer.group(1)) >= n_layers else \
                next((c for c, rx in rules if re.search(rx, name)), "other")
            out[comp] = out.get(comp, 0) + size
            dtypes.setdefault(comp, {}).setdefault(meta["dtype"], 0)
            dtypes[comp][meta["dtype"]] += size
    return out, dtypes


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("--batch", type=int, default=1, help="running requests in the decode step")
    ap.add_argument("--draft", type=int, default=0, help="draft tokens verified per request (rows = batch x (1+draft))")
    ap.add_argument("--context", type=int, default=32768, help="tokens of context per request")
    ap.add_argument("--kv-bytes", type=float, help="bytes per KV element (default: the model dtype; the reference launch's)")
    ap.add_argument("--weight-bytes", type=float, help="bytes per dense weight (default: from dtype / quantization_config)")
    ap.add_argument("--expert-bytes", type=float, help="bytes per routed-expert weight (default: as --weight-bytes)")
    ap.add_argument("--hbm-gbs", type=float, help="sustained HBM read rate in GB/s (roofline), for floors in ms")
    ap.add_argument("--chunk", type=int, default=8192, help="prefill chunk tokens (the launch's --chunked-prefill-size), "
                                                            "for per-forward activation banks")
    ap.add_argument("--weights", help="checkpoint directory: sum the safetensors headers by component")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    kb = kv_bytes_module()
    raw = json.load(open(a.config))
    c = kb.text_config(raw)
    h, n_layers = int(c["hidden_size"]), int(c.get("num_hidden_layers") or 0)
    dtype = str(c.get("torch_dtype") or c.get("dtype") or "bfloat16")
    mb = kb.DTYPE_BYTES.get(dtype, 2)
    q = c.get("quantization_config") or raw.get("quantization_config") or {}
    qm = str(q.get("quant_method") or "").lower()
    q_algo = str(q.get("quant_algo") or q.get("format") or "").lower()
    q_bits = q.get("bits") or q.get("num_bits")
    if q_bits is None and isinstance(q.get("config_groups"), dict):
        for grp in q["config_groups"].values():
            if isinstance(grp, dict) and isinstance(grp.get("weights"), dict) and grp["weights"].get("num_bits"):
                q_bits = grp["weights"]["num_bits"]
                break
    is_4bit = (
        q_bits == 4
        or any(tag in qm for tag in ("awq", "gptq", "int4", "fp4"))
        or any(tag in q_algo for tag in ("nvfp4", "mxfp4", "fp4", "int4", "pack-quantized"))
    )
    is_8bit = (
        q_bits == 8
        or qm in ("fp8", "w8a8_fp8", "int8")
        or any(tag in q_algo for tag in ("fp8", "float-quantized", "int8"))
        or (qm == "compressed-tensors" and not is_4bit)
    )
    inferred_wb = (0.5 + 1 / 32 if "mxfp4" in (qm + q_algo) else 0.5 + 1 / 16) if is_4bit else (1.0 if is_8bit else mb)
    wb = a.weight_bytes or inferred_wb
    eb = a.expert_bytes or (
        0.5 + 1 / 32 if "mxfp4" in (qm + q_algo)
        else (0.5 + 1 / 16 if "fp4" in str(q.get("expert_dtype", "")).lower() or is_4bit else wb)
    )
    kvb = a.kv_bytes or mb
    ssmb = kb.DTYPE_BYTES.get(str(c.get("mamba_ssm_dtype") or "float32"), 4)
    full, window, rec = kb.layer_kinds(c)
    ffn = ffn_kinds(c, n_layers)
    n_moe, n_dense = ffn.count("moe"), ffn.count("dense")
    nq = int(c.get("num_attention_heads") or 0)
    nkv = int(c.get("num_key_value_heads") or nq)
    hd = int(c.get("head_dim") or (h // max(nq, 1)))
    B, D, C = a.batch, a.draft, a.context
    T = B * (1 + D)
    win = int(c.get("sliding_window") or C)
    parts = {}

    def part(name, layers, params, weight, cache=0.0, flops_tok=0.0, prefill_tok=None, note=""):
        if layers:
            parts[name] = {"layers": layers, "params": params, "weight_bytes": weight, "cache_bytes": cache,
                           "flops_step": flops_tok * T, "prefill_flops_token": prefill_tok if prefill_tok is not None else flops_tok,
                           "note": note}

    if c.get("kv_lora_rank"):                                         # MLA: one latent per token per layer
        kvl, rope = int(c["kv_lora_rank"]), int(c.get("qk_rope_head_dim") or 0)
        nope, vd, ql = int(c.get("qk_nope_head_dim") or hd), int(c.get("v_head_dim") or hd), int(c.get("q_lora_rank") or 0)
        p = (h * ql + ql * nq * (nope + rope) if ql else h * nq * (nope + rope)) + h * (kvl + rope) + kvl * nq * (nope + vd) + nq * vd * h
        attn_decode = 2 * nq * (kvl + rope) * C + 2 * nq * kvl * C       # absorbed form, per token
        attn_prefill = 2 * nq * (nope + rope) * C + 2 * nq * vd * C       # decompressed (MHA) form
        layers = full + window
        part("attention (MLA)", layers, p * layers, p * layers * wb, B * C * (kvl + rope) * kvb * layers,
             (2 * p + attn_decode) * layers, (2 * p + attn_prefill) * layers, f"latent {(kvl + rope) * kvb:g} B/token/layer")
    else:
        gate = 2 if c.get("attn_output_gate") else 1
        p = h * nq * hd * gate + 2 * h * nkv * hd + nq * hd * h
        cell = 2 * nkv * hd * kvb
        part("attention (full)", full, p * full, p * full * wb, B * C * cell * full, (2 * p + 4 * nq * hd * C) * full,
             note=f"KV {cell * full / 1024:.1f} KiB/token over {full} layers")
        cw = min(C, win)
        part("attention (window)", window, p * window, p * window * wb, B * cw * cell * window,
             (2 * p + 4 * nq * hd * cw) * window, note=f"window {win}: held per request, not per context token")
    state_layer = kb.state_bytes_per_layer(c, ssmb, mb)
    if rec and c.get("linear_num_value_heads"):
        hk, hv = int(c["linear_num_key_heads"]), int(c["linear_num_value_heads"])
        dk, dv = int(c["linear_key_head_dim"]), int(c["linear_value_head_dim"])
        p = h * (2 * hk * dk + 2 * hv * dv) + h * 2 * hv + hv * dv * h
        part("linear attention (gated delta)", rec, p * rec, p * rec * wb, 2 * B * state_layer * rec,
             (2 * p + 8 * hv * dk * dv) * rec, note=f"state {state_layer * rec / 2**20:.1f} MiB/request, read and written each step")
    elif rec:
        heads, hp = int(c.get("mamba_num_heads") or 0), int(c.get("mamba_head_dim") or 0)
        inner = heads * hp or int(c.get("expand", 2)) * h
        g, n = int(c.get("n_groups", 1)), int(c.get("ssm_state_size") or 0)
        p = h * (2 * inner + 2 * g * n + heads) + inner * h
        part("SSM (Mamba2)", rec, p * rec, p * rec * wb, 2 * B * state_layer * rec, (2 * p + 6 * inner * n) * rec,
             note=f"state {state_layer * rec / 2**20:.1f} MiB/request")
    inter = int(c.get("intermediate_size") or 0)
    part("dense MLP", n_dense, 3 * h * inter * n_dense, 3 * h * inter * n_dense * wb, 0, 6 * h * inter * n_dense)
    e = int(c.get("num_experts") or c.get("n_routed_experts") or c.get("num_local_experts") or 0)
    k = int(c.get("num_experts_per_tok") or 0)
    if n_moe and e:
        im = int(c.get("moe_intermediate_size") or inter)
        per = 3 * h * im
        u = union(e, k, T)
        part("MoE routed experts", n_moe, per * e * n_moe, per * u * n_moe * eb, 0, 2 * per * k * n_moe,
             note=f"E={e} top-{k}: {T} rows touch {u:.0f} experts/layer (uniform); 1 row touches {k}")
        sh = int(c.get("shared_expert_intermediate_size") or c.get("moe_shared_expert_intermediate_size") or 0) or \
            int(c.get("n_shared_experts") or 0) * im
        part("MoE shared expert", n_moe if sh else 0, 3 * h * sh * n_moe, 3 * h * sh * n_moe * wb, 0, 6 * h * sh * n_moe,
             note="fusable as routed expert E+1 when its size equals the routed one" if sh == im else "")
        part("MoE router", n_moe, h * e * n_moe, h * e * n_moe * mb, 0, 2 * h * e * n_moe)
    vocab = int(c.get("vocab_size") or 0)
    part("lm_head", 1, vocab * h, vocab * h * mb, 0, 2 * vocab * h, 0,
         "read whole every decode step; prefill computes it for the last row only")
    part("embedding", 1, vocab * h, T * h * mb, 0, 0, 0, "a gather: only the rows looked up are read" +
         ("; tied to lm_head" if c.get("tie_word_embeddings") else ""))
    mtp = int(c.get("num_nextn_predict_layers") or c.get("mtp_num_hidden_layers") or 0)

    # Attention residuals (`attn_res_block_size`, the pinned engine's models/kimi_k3.py): every layer has two
    # aggregation points (before attention, before the feed-forward), each a softmax over the bank rows written so far
    # plus the running prefix (a 1-wide score projection and an RMSNorm per row), and every block_size-th layer writes a
    # bank row. The bank is per forward pass, [rows, banked blocks, hidden]: activation memory, not a cache.
    arb = int(c.get("attn_res_block_size") or 0)
    bank_token = 0.0
    if arb and n_layers:
        nb = -(-n_layers // arb)
        bank_token = nb * h * mb
        rows_read = sum(2 * (-(-i // arb) + 1) for i in range(n_layers))        # bank rows + prefix, both points
        part("attention residual (depth mix)", n_layers, 2 * h * n_layers, 2 * h * n_layers * mb, T * rows_read * h * mb,
             4 * h * rows_read, note=f"bank {nb} rows x {h} = {bank_token / 1024:.1f} KiB/token per forward; "
                                     f"{rows_read / (2 * n_layers):.1f} rows read per aggregation point on average")
    # Looped (weight-shared) depth: `loop_num` (IQuestLoopCoder) or `num_loops` (Nanbeige), as the pinned engine reads
    # them (configs/model_config.py). Each loop runs the same stack again: weights resident once, read once per loop;
    # FLOPs per loop; one KV (and state) per loop. LoopCoder's loops after the first attend to the first loop's KV
    # (read, not written) plus a local window of their own (`loop_window_size`).
    loops = int(c.get("loop_num") or c.get("num_loops") or 1)
    loop_window = int(c.get("loop_window_size") or 0) if loops > 1 else 0
    if loops > 1:
        for name, p in parts.items():
            if name in ("lm_head", "embedding"):
                continue
            p["weight_bytes"] *= loops
            p["flops_step"] *= loops
            p["prefill_flops_token"] *= loops
            if name.startswith("attention (") and loop_window:
                span = min(C, win) if name == "attention (window)" else C
                p["cache_bytes"] *= 1 + (loops - 1) * min(span, loop_window) / span
            elif name.startswith(("attention (", "linear", "SSM")):
                p["cache_bytes"] *= loops
            p["note"] = (p["note"] + "; " if p["note"] else "") + f"x{loops} loops: weights shared, read once per loop"

    total_bytes = sum(p["weight_bytes"] + p["cache_bytes"] for p in parts.values())
    active = sum(p["params"] for n, p in parts.items() if n not in ("MoE routed experts", "embedding"))
    if "MoE routed experts" in parts:
        active += parts["MoE routed experts"]["params"] * k / e
    flops = sum(p["flops_step"] for p in parts.values())
    groups = {"attention": sum(p["cache_bytes"] for n, p in parts.items() if n.startswith("attention")),
              "recurrent": sum(p["cache_bytes"] for n, p in parts.items() if n.startswith(("linear", "SSM"))),
              "moe_experts": parts.get("MoE routed experts", {}).get("weight_bytes", 0.0),
              "gemm": sum(p["weight_bytes"] for n, p in parts.items() if n not in ("MoE routed experts", "embedding"))}
    out = {"batch": B, "draft": D, "rows": T, "context": C, "hbm_gbs": a.hbm_gbs, "parts": parts, "floor_bytes": groups,
           "state_bytes_per_request": state_layer * rec, "mtp_layers": mtp, "loops": loops,
           "loop_window": loop_window or None, "attn_res_bank_bytes_per_token": bank_token or None}
    if a.weights:
        comp, dt = safetensors_components(a.weights, n_layers)
        out["checkpoint_bytes"], out["checkpoint_dtypes"] = comp, dt
    if a.json:
        print(json.dumps(out, indent=1))
        return 0
    print(f"decode step: {B} requests x (1 + {D} draft) = {T} rows, context {C}; weights {wb:g} B, experts {eb:g} B, "
          f"KV {kvb:g} B, state {ssmb:g} B" + (f"; quantization_config: {qm}" if qm else ""))
    print(f"{'part':32} {'layers':>6} {'params M':>9} {'weights MB':>10} {'KV/state MB':>11} {'share':>6} "
          f"{'floor ms':>8} {'GFLOP/step':>10} {'MFLOP/prefill tok':>17}")
    for name, p in parts.items():
        moved = p["weight_bytes"] + p["cache_bytes"]
        floor = f"{moved / a.hbm_gbs / 1e6:8.3f}" if a.hbm_gbs else f"{'-':>8}"
        print(f"{name:32} {p['layers']:>6} {p['params'] / 1e6:>9.1f} {p['weight_bytes'] / 1e6:>10.1f} "
              f"{p['cache_bytes'] / 1e6:>11.1f} {moved / total_bytes:>6.1%} {floor} {p['flops_step'] / 1e9:>10.2f} "
              f"{p['prefill_flops_token'] / 1e6:>17.1f}" + (f"   {p['note']}" if p["note"] else ""))
    print(f"step moves {total_bytes / 1e9:.2f} GB, {flops / 1e9:.1f} GFLOP: {flops / total_bytes:.1f} FLOP/byte "
          "(below the GPU's ridge, dense rate / bandwidth from `roofline`, the step is bandwidth-bound)")
    if a.hbm_gbs:
        print(f"step floor {total_bytes / a.hbm_gbs / 1e6:.2f} ms -> at most {T / (total_bytes / a.hbm_gbs / 1e9):,.0f} rows/s "
              "(tokens/s = that x accepted tokens per verify / (1 + draft))")
    print(f"active params per token {active / 1e9:.2f} B; prefill per token at depth {C}: "
          f"{sum(p['prefill_flops_token'] for p in parts.values()) / 1e9:.2f} GFLOP")
    if rec:
        st = state_layer * rec
        v_tok = D + 1
        print(f"state per request {st / 2**20:.1f} MiB; a verify that snapshots SSM state per verify token writes "
              f"~{B * v_tok * st / 1e9:.2f} GB/step and allocates (max_mamba_cache_size + 1) x {v_tok} SSM-state slots "
              f"in intermediate_ssm_state_cache (ReplaySSM removes intermediate_ssm_state_cache; conv window stays)")
    if mtp:
        print(f"MTP head: {mtp} layer(s); each draft step costs about one decoder layer plus the lm_head "
              f"({vocab * h * mb / 1e6:.0f} MB)")
    if loops > 1:
        kv_full = sum(p["cache_bytes"] for n, p in parts.items() if n.startswith("attention (")) / max(B, 1)
        print(f"looped: {loops} passes over {n_layers} shared layers: weights resident once, read {loops}x per decode step; "
              f"KV per request at this context {kv_full / 1e9:.3f} GB" +
              (f" (loop 1 full; loops 2..{loops} a {loop_window}-token window each)" if loop_window else
               f" ({loops} full KVs)") +
              f". The stock pool sizes {loops} x {full + window} attention layers as full-length slots: "
              "compare the boot log's `KV Cache is allocated` with this")
    if bank_token:
        print(f"attention residuals: the bank holds {bank_token / 1024:.1f} KiB per token for one forward pass; a prefill "
              f"chunk of {a.chunk} tokens holds {a.chunk * bank_token / 1e9:.2f} GB beside its other activations (size "
              "chunked prefill and prefill graphs against it); a pipeline rank sends the rows banked so far to the next")
    if isinstance(raw.get("vision_config"), dict):
        print("vision tower present: text-only traffic never runs it; --weights gives its bytes (freed by a language-only load)")
    if a.weights:
        tot = sum(out["checkpoint_bytes"].values())
        print(f"\ncheckpoint {tot / 1e9:.2f} GB by component (safetensors headers):")
        for comp, size in sorted(out["checkpoint_bytes"].items(), key=lambda kv: -kv[1]):
            mix = ", ".join(f"{d} {s / size:.0%}" for d, s in sorted(out["checkpoint_dtypes"][comp].items(), key=lambda kv: -kv[1]))
            print(f"  {comp:16} {size / 1e9:8.2f} GB  {size / tot:6.1%}  {mix}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
