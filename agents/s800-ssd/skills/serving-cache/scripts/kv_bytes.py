#!/usr/bin/env python3
"""Bytes per token of KV and bytes per request of recurrent state, from a model's config.json (no GPU, no engine).

    python3 kv_bytes.py /path/to/config.json                     # KV at the config's dtype, state at its ssm dtype
    python3 kv_bytes.py config.json --kv-bytes 1                 # the KV dtype the reference launch uses (1 = fp8)
    python3 kv_bytes.py config.json --pool-gb 40 --slots 300     # what a split of the memory holds

It reads the structure, not a name: attention layers (all, or the `full_attention` / `attention` entries of
`layer_types`, `layers_block_type` or `hybrid_override_pattern`), sliding-window layers (counted apart: they hold a
window, not the context), an MLA latent (`kv_lora_rank` + `qk_rope_head_dim`, one tensor, no factor of two), and
recurrent layers in the two config shapes SGLang reads into `Mamba2StateShape.create` (configs/mamba_utils.py):
`linear_*` keys for a gated-delta layer, `mamba_*` / `ssm_state_size` / `n_groups` for a Mamba2 layer.
Check the result against the boot log (`pool_headroom.py`): `KV Cache is allocated ... #tokens, K size, V size` and
`Mamba Cache is allocated ... conv_state size, ssm_state size`. A disagreement means a layer kind this reader missed.
"""
import argparse
import json
import sys

DTYPE_BYTES = {"float32": 4, "fp32": 4, "bfloat16": 2, "bf16": 2, "float16": 2, "fp16": 2, "half": 2}


def text_config(c):
    for key in ("text_config", "llm_config", "language_config"):
        if isinstance(c.get(key), dict):
            return {**c, **c[key]}
    return c


def layer_kinds(c):
    n = int(c.get("num_hidden_layers") or c.get("n_layer") or 0)
    kinds = c.get("layer_types") or c.get("layers_block_type")
    pattern = c.get("hybrid_override_pattern")
    if isinstance(pattern, str) and not kinds:        # e.g. "M-M*-": M recurrent, * attention, - or E an MLP/MoE
        kinds = ["attention" if ch == "*" else "mamba" if ch == "M" else "mlp" for ch in pattern]
    if not kinds and c.get("full_attention_interval"):
        k = int(c["full_attention_interval"])
        kinds = ["full_attention" if (i + 1) % k == 0 else "linear_attention" for i in range(n)]
    if not kinds:
        kinds = ["full_attention"] * n
    full = sum(1 for k in kinds if k in ("full_attention", "attention", "global"))
    window = sum(1 for k in kinds if k in ("sliding_attention", "sliding_window", "local", "swa"))
    rec = sum(1 for k in kinds if k in ("linear_attention", "mamba", "mamba2", "gdn", "kda"))
    return full, window, rec


def state_bytes_per_layer(c, ssm_bytes, conv_bytes):
    if c.get("linear_num_value_heads"):               # gated delta rule: conv over [q, k, v], state (Hv, Dv, Dk)
        hk, hv = int(c["linear_num_key_heads"]), int(c["linear_num_value_heads"])
        dk, dv = int(c["linear_key_head_dim"]), int(c["linear_value_head_dim"])
        conv_dim, ssm = hv * dv + 2 * hk * dk, hv * dv * dk
        kernel = int(c.get("linear_conv_kernel_dim", 4))
    elif c.get("ssm_state_size") or c.get("mamba_num_heads"):   # Mamba2: conv over [x, B, C], state (H, P, N)
        heads = int(c.get("mamba_num_heads") or 0)
        p = int(c.get("mamba_head_dim") or 0)
        inter = heads * p or int(c.get("expand", 2)) * int(c["hidden_size"])
        g, n = int(c.get("n_groups", 1)), int(c["ssm_state_size"])
        conv_dim, ssm = inter + 2 * g * n, (heads or inter // max(p, 1)) * (p or 1) * n
        kernel = int(c.get("conv_kernel") or c.get("mamba_d_conv") or 4)
    else:
        return 0
    return conv_dim * (kernel - 1) * conv_bytes + ssm * ssm_bytes


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("--kv-bytes", type=float, help="bytes per KV element (default: the config's dtype)")
    ap.add_argument("--ssm-bytes", type=float, help="bytes per state element (default: mamba_ssm_dtype, else 4)")
    ap.add_argument("--pool-gb", type=float, help="memory for KV plus state, GB")
    ap.add_argument("--slots", type=int, help="state slots taken out of --pool-gb")
    a = ap.parse_args()
    c = text_config(json.load(open(a.config)))
    dtype = str(c.get("torch_dtype") or c.get("dtype") or "bfloat16")
    kvb = a.kv_bytes or DTYPE_BYTES.get(dtype, 2)
    ssm_dtype = str(c.get("mamba_ssm_dtype") or c.get("mamba_ssm_cache_dtype") or "float32")
    ssmb = a.ssm_bytes or DTYPE_BYTES.get(ssm_dtype, 4)
    full, window, rec = layer_kinds(c)
    heads = int(c.get("num_key_value_heads") or c.get("num_attention_heads") or 0)
    hd = int(c.get("head_dim") or (int(c["hidden_size"]) // int(c["num_attention_heads"])))
    vhd = int(c.get("v_head_dim") or hd)
    if c.get("kv_lora_rank"):
        per_layer = (int(c["kv_lora_rank"]) + int(c.get("qk_rope_head_dim", 0))) * kvb
        kind = "MLA latent"
    else:
        per_layer = heads * (hd + vhd) * kvb
        kind = f"{heads} kv heads x (K {hd} + V {vhd})"
    cell = per_layer * full
    print(f"layers: {full} full attention, {window} sliding window, {rec} recurrent")
    print(f"KV per token: {cell:,.0f} B ({kind}, {kvb:g} B/elem, x {full} layers) = {cell / 1024:.1f} KiB")
    if window:
        print(f"  + {per_layer * window:,.0f} B per token inside the window (sliding_window={c.get('sliding_window')}), "
              "held per request, not per context token")
    st = state_bytes_per_layer(c, ssmb, DTYPE_BYTES.get(dtype, 2)) * rec
    if st:
        print(f"state per slot: {st / 2**20:,.1f} MiB (ssm at {ssmb:g} B = {ssm_dtype}; conv at the model dtype; {rec} layers)")
        if cell:
            print(f"break-even: one slot = {st / cell:,.0f} tokens of KV; a request below that context pays more for state than KV")
    if a.pool_gb:
        rest = a.pool_gb * 1e9 - (a.slots or 0) * st
        print(f"pool {a.pool_gb:g} GB with {a.slots or 0} slots -> {max(rest, 0) / max(cell, 1):,.0f} KV tokens")
    return 0


if __name__ == "__main__":
    sys.exit(main())
