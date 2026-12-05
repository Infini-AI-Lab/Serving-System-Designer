#!/usr/bin/env python3
"""kernel_roofline: the bytes and FLOPs one kernel call must move at the served shape, its floor on this GPU, and how
far a measured time sits from it. No GPU needed: it is arithmetic over shapes and the machine's measured ceilings.

    kernel_roofline.py gemm --m 8 --n 6144 --k 4096 --dtype bf16 [--us 31.5]
    kernel_roofline.py gemm --m 8 --n 6144 --k 4096 --dtype fp8 --block 128 [--us ...]        block-scaled FP8 weights
    kernel_roofline.py attn-decode --batch 32 --ctx 24000 --q-heads 32 --kv-heads 8 --head-dim 128 [--q-len 4] [--us]
    kernel_roofline.py attn-prefill --tokens 2048 --prefix 60000 --q-heads 32 --kv-heads 8 --head-dim 128 [--us]
    kernel_roofline.py moe --tokens 8 --experts 128 --topk 8 --hidden 2048 --inter 768 --dtype bf16 [--us]
    kernel_roofline.py recurrent --batch 32 --heads 32 --dk 128 --dv 128 --state-dtype fp32 [--q-len 1] [--us]
    kernel_roofline.py shapes --config /path/to/config.json      the dimensions above, read from the served config

Ceilings: --hbm-gbs and --tflops, else the machine file `roofline machine` wrote ($TASK_WORKDIR/explore/roofline/
machine.json: sustained HBM read, measured BF16 GEMM rate). FP8 tensor rate defaults to twice the BF16 one; pass
--tflops to override. The floor is max(bytes / HBM, FLOPs / tensor rate): a kernel far above it at this shape has room
the profile can price; a kernel at it can only go faster by moving fewer bytes (fusion, reuse) or doing less work.
Bytes are a lower bound (each operand read once); a real kernel that re-reads KV per query tile moves more.
"""
import argparse
import json
import math
import os
import sys
from pathlib import Path

BYTES = {"fp32": 4, "float32": 4, "bf16": 2, "bfloat16": 2, "fp16": 2, "float16": 2, "fp8": 1, "fp8_e4m3": 1,
         "fp8_e5m2": 1, "auto": 2}


def machine():
    path = Path(os.environ.get("TASK_WORKDIR", "/workspace")) / "explore" / "roofline" / "machine.json"
    try:
        m = json.loads(path.read_text())
        return (float(m["hbm"]["read_gbs"]), float(m["compute"]["bf16_4096"]["tflops"]),
                float(m.get("launch", {}).get("graph_node_us") or 0.0))
    except (OSError, ValueError, KeyError, TypeError):
        return None, None, 0.0


def gemm(a):
    wb = BYTES[a.dtype]
    scale = 0.0
    if a.dtype.startswith("fp8") and a.block:                        # one fp32 scale per weight block, per token group
        scale = math.ceil(a.n / a.block) * math.ceil(a.k / a.block) * 4 + a.m * math.ceil(a.k / a.block) * 4
    act = 1 if a.dtype.startswith("fp8") else wb                      # FP8 GEMMs take quantised activations
    nbytes = a.m * a.k * act + a.n * a.k * wb + a.m * a.n * BYTES[a.out_dtype] + scale
    return nbytes, 2.0 * a.m * a.n * a.k, a.dtype


def attn_decode(a):
    kv = BYTES[a.kv_dtype]
    kv_bytes = a.batch * a.ctx * a.kv_heads * a.head_dim * 2 * kv     # K and V, each read once per KV head
    qo = a.batch * a.q_len * a.q_heads * a.head_dim * 2 * 2           # Q in, O out, bf16
    flops = 4.0 * a.batch * a.q_len * a.ctx * a.q_heads * a.head_dim
    return kv_bytes + qo, flops, "bf16"


def attn_prefill(a):
    kv = BYTES[a.kv_dtype]
    keys = a.prefix + a.tokens
    nbytes = keys * a.kv_heads * a.head_dim * 2 * kv + a.tokens * a.q_heads * a.head_dim * 2 * 2
    attended = a.tokens * a.prefix + a.tokens * (a.tokens + 1) / 2   # causal inside the new tokens
    return nbytes, 4.0 * attended * a.q_heads * a.head_dim, "bf16"


def moe(a):
    wb = BYTES[a.dtype]
    routed = a.tokens * a.topk
    touched = a.experts * (1 - (1 - a.topk / a.experts) ** a.tokens)  # distinct experts, uniform routing (an estimate)
    weights = touched * 3 * a.hidden * a.inter * wb                   # gate, up, down
    acts = routed * (a.hidden * 2 + a.inter * 2) * 2
    print(f"  experts touched: {touched:.1f} of {a.experts} (uniform-routing estimate; skewed routing touches fewer)")
    return weights + acts, 2.0 * routed * 3 * a.hidden * a.inter, a.dtype


def recurrent(a):
    sb = BYTES[a.state_dtype]
    state = a.batch * a.heads * a.dk * a.dv * sb * 2                  # read and write the state once a step
    if a.q_len > 1:                                                   # verify: an intermediate state kept per draft token
        state += a.batch * a.heads * a.dk * a.dv * sb * (a.q_len - 1)
    io = a.batch * a.q_len * a.heads * (2 * a.dk + 2 * a.dv) * 2
    return state + io, 6.0 * a.batch * a.q_len * a.heads * a.dk * a.dv, "fp32"


def shapes(a):
    cfg = json.loads(Path(a.config if not os.path.isdir(a.config) else Path(a.config) / "config.json").read_text())
    cfg = {**cfg, **(cfg.get("text_config") or {})}
    keys = ("hidden_size", "num_hidden_layers", "num_attention_heads", "num_key_value_heads", "head_dim",
            "intermediate_size", "moe_intermediate_size", "shared_expert_intermediate_size", "num_experts",
            "n_routed_experts", "num_experts_per_tok", "vocab_size", "torch_dtype", "full_attention_interval",
            "linear_num_key_heads", "linear_num_value_heads", "linear_key_head_dim", "linear_value_head_dim",
            "linear_conv_kernel_dim", "mamba_ssm_dtype", "num_nextn_predict_layers", "mtp_num_hidden_layers")
    for k in keys:
        if k in cfg:
            print(f"  {k:<34}{cfg[k]}")
    if "head_dim" not in cfg and cfg.get("num_attention_heads"):
        print(f"  {'head_dim (hidden/heads)':<34}{cfg['hidden_size'] // cfg['num_attention_heads']}")
    types = cfg.get("layer_types")
    if isinstance(types, list):
        counts = {t: types.count(t) for t in dict.fromkeys(types)}
        print(f"  {'layer_types':<34}{counts}")
    q = cfg.get("quantization_config") or {}
    if q:
        print(f"  {'quantization_config':<34}{ {k: q[k] for k in q if k in ('quant_method', 'fmt', 'weight_block_size', 'activation_scheme')} }")


def report(nbytes, flops, dtype, a):
    hbm, tflops, node_us = machine()
    hbm = a.hbm_gbs or hbm
    if a.tflops:
        tflops = a.tflops
    elif tflops and str(dtype).startswith("fp8"):
        tflops *= 2                                                   # the FP8 tensor rate is twice BF16 on SM90

    if not (hbm and tflops):
        sys.exit("no ceilings: pass --hbm-gbs and --tflops, or run `roofline machine` once (server stopped)")
    t_mem, t_cmp = nbytes / (hbm * 1e9) * 1e6, flops / (tflops * 1e12) * 1e6
    floor = max(t_mem, t_cmp)
    bound = "memory" if t_mem >= t_cmp else "compute"
    print(f"  bytes {nbytes / 1e6:.2f} MB, FLOPs {flops / 1e9:.2f} G, intensity {flops / max(nbytes, 1):.1f} FLOP/B "
          f"(machine balance {tflops * 1e12 / (hbm * 1e9):.0f})")
    print(f"  floor {floor:.2f} us ({bound}-bound: memory {t_mem:.2f} us at {hbm:.0f} GB/s, compute {t_cmp:.2f} us at "
          f"{tflops:.0f} TFLOP/s)" + (f"; a graph node costs about {node_us:.1f} us on its own" if node_us else ""))
    if a.us:
        print(f"  measured {a.us:.2f} us: {nbytes / (a.us * 1e3):.0f} GB/s ({nbytes / (a.us * 1e3) / hbm:.0%} of HBM), "
              f"{flops / (a.us * 1e6):.1f} TFLOP/s ({flops / (a.us * 1e6) / tflops:.0%} of tensor); "
              f"{a.us / floor:.2f}x its floor" + (f", at most {a.us - floor:.2f} us a call to win in this kernel"
                                                  if a.us >= floor else ""))
        if a.us < floor:
            print("  BELOW THE FLOOR: the shapes do not match what ran (check batch, context, dtype), or the operands sat "
                  "in L2 between calls (kbench flushes L2; a trace of a tiny batch may not), or the kernel skipped work")
        elif a.calls:
            print(f"  x {a.calls} calls a step = at most {(a.us - floor) * a.calls / 1e3:.3f} ms/step")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="op", required=True)

    def common(p):
        p.add_argument("--us", type=float, help="measured time of one call (kbench median, or the trace's us/call)")
        p.add_argument("--calls", type=int, help="calls a step (layers x per layer), to turn the room into ms/step")
        p.add_argument("--hbm-gbs", type=float)
        p.add_argument("--tflops", type=float)
        return p

    p = common(sub.add_parser("gemm"))
    for k in ("m", "n", "k"):
        p.add_argument(f"--{k}", type=int, required=True)
    p.add_argument("--dtype", default="bf16", choices=sorted(BYTES))
    p.add_argument("--out-dtype", default="bf16", choices=sorted(BYTES))
    p.add_argument("--block", type=int, default=128, help="FP8 weight block size (0 = per-tensor scale)")
    p.set_defaults(fn=gemm)
    for name, fn in (("attn-decode", attn_decode), ("attn-prefill", attn_prefill)):
        p = common(sub.add_parser(name))
        for k in ("q-heads", "kv-heads", "head-dim"):
            p.add_argument(f"--{k}", type=int, required=True)
        p.add_argument("--kv-dtype", default="bf16", choices=sorted(BYTES))
        if name == "attn-decode":
            p.add_argument("--batch", type=int, required=True)
            p.add_argument("--ctx", type=int, required=True, help="mean context length of the batch")
            p.add_argument("--q-len", type=int, default=1, help="query rows a request (draft tokens + 1 in verify)")
        else:
            p.add_argument("--tokens", type=int, required=True, help="new tokens in the chunk")
            p.add_argument("--prefix", type=int, default=0, help="cached tokens before them")
        p.set_defaults(fn=fn)
    p = common(sub.add_parser("moe"))
    for k in ("tokens", "experts", "topk", "hidden", "inter"):
        p.add_argument(f"--{k}", type=int, required=True)
    p.add_argument("--dtype", default="bf16", choices=sorted(BYTES))
    p.set_defaults(fn=moe)
    p = common(sub.add_parser("recurrent"))
    for k in ("batch", "heads", "dk", "dv"):
        p.add_argument(f"--{k}", type=int, required=True)
    p.add_argument("--q-len", type=int, default=1)
    p.add_argument("--state-dtype", default="fp32", choices=sorted(BYTES))
    p.set_defaults(fn=recurrent)
    p = sub.add_parser("shapes")
    p.add_argument("--config", required=True)
    p.set_defaults(fn=None)
    a = ap.parse_args()
    if a.op == "shapes":
        return shapes(a)
    print(f"{a.op}:")
    report(*a.fn(a), a)


if __name__ == "__main__":
    main()
