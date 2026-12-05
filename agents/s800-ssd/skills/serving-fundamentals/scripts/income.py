#!/usr/bin/env python3
"""income: the income identity of one filed run, the closed-loop law behind it, and the Amdahl ceiling of each share.

    python3 income.py RESULT_DIR                     # result.json + details.json, as the traffic writes them
    python3 income.py result.json --details /workspace/explore/traces/M7.json.gz    # a run explore filed
    python3 income.py RESULT_DIR --machine /workspace/explore/roofline/machine.json --model "$MODEL_PATH"
    python3 income.py RESULT_DIR --active-params 3.5 --kv-bytes-per-token 49152    # override what the config implies

Reads files only, no GPU. Four blocks:
  1. income = billed tokens x prices / GPU-hours, recomputed from the counted requests and checked against result.json;
     the share of income each token class earns; dollars per completed request.
  2. the closed loop: N lanes, completions X, mean response time R, Little's law L = X R against the measured mean in
     flight, the implied think time Z = N / X - R, lane busy share b; the price of one second of first-token time and
     of one millisecond of every inter-token gap, at the same N (the lane-cycle channel: no saturation assumed).
  3. shares of request time (explore map's buckets: its own money_map when the `explore` tool is installed beside this
     skill, else the same rule without the thrash bucket) and three ceilings each: halved (as `explore map` prints),
     removed, and halved on the busy part of a lane's cycle only.
  4. with machine.json (`roofline machine`) and a checkpoint: the ridge point, and the floors of the run's work
     (prefill FLOPs over the tensor rate, decode weight and KV bytes over the HBM rate) as shares of the window.
Prices come from the task's reference.json (`--reference`, default /traffic/*/reference.json).
"""
import argparse
import glob
import gzip
import importlib.machinery
import importlib.util
import json
import os
import shutil
import sys
from pathlib import Path


def read_json(path):
    p = Path(path)
    opener = gzip.open if p.suffix == ".gz" else open
    with opener(p, "rt") as f:
        return json.load(f)


def explore_money_map():
    """explore's own money_map, so the shares here are the ones `explore map` prints; None when it is not installed."""
    here = Path(__file__).resolve()
    for p in (here.parents[2] / "serving-plan" / "explore", Path(shutil.which("explore") or "/nonexistent")):
        if p.is_file():
            try:
                spec = importlib.util.spec_from_loader("explore_tool", importlib.machinery.SourceFileLoader("explore_tool", str(p)))
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                return mod.money_map
            except Exception:                                 # an older or broken install: fall back
                return None
    return None


def own_money_map(records, window):
    """The map's rule without sessions: decode = t_last - t_first; first-token time to primer, cold (half the prompt
    uncached) or warm. Thrash (re-prefill of a cached turn) needs the recorded sessions: it is inside cold/warm here."""
    sec = {"decode": 0.0, "cold_prefill": 0.0, "warm_wait": 0.0, "primer": 0.0}
    for r in records:
        sec["decode"] += max(0.0, r["t_last"] - r["t_first"])
        missed = r["input_tokens"] - min(r.get("cached_tokens") or 0, r["input_tokens"])
        gap = "primer" if r.get("primer") else "cold_prefill" if missed >= 0.5 * r["input_tokens"] else "warm_wait"
        sec[gap] += max(0.0, r["t_first"] - r["t_send"])
    total = sum(sec.values()) or 1.0
    return {"share": {k: v / total for k, v in sec.items()}}


def lane_busy(records, start, window):
    """Share of lane-seconds with at least one of the lane's requests at the server (send to last token)."""
    lanes = {}
    for r in records:
        lanes.setdefault(r.get("lane"), []).append((r["t_send"], r["t_last"]))
    busy, end = 0.0, start + window
    for spans in lanes.values():
        reach = start
        for a, b in sorted(spans):
            a, b = max(a, reach), min(b, end)
            if b > a:
                busy, reach = busy + b - a, b
    return busy / (max(1, len(lanes)) * window)


def mean_in_flight(records):
    ev = sorted([(r["t_send"], 1) for r in records] + [(r["t_done"], -1) for r in records])
    now = area = 0.0
    last = ev[0][0]
    for t, d in ev:
        area, last, now = area + now * (t - last), t, now + d
    return area / max(1e-9, ev[-1][0] - ev[0][0])


def _bytes_per_param(cfg):
    q = cfg.get("quantization_config") or {}
    if not q:
        dtype = str(cfg.get("torch_dtype") or cfg.get("dtype") or "bfloat16").lower()
        return 1.0 if "fp8" in dtype or "int8" in dtype else (4.0 if "32" in dtype else 2.0)
    qm = str(q.get("quant_method") or "").lower()
    qa = str(q.get("quant_algo") or q.get("format") or "").lower()
    bits = q.get("bits") or q.get("num_bits")
    if bits is None and isinstance(q.get("config_groups"), dict):
        for grp in q["config_groups"].values():
            if isinstance(grp, dict) and isinstance(grp.get("weights"), dict) and grp["weights"].get("num_bits"):
                bits = grp["weights"]["num_bits"]
                break
    if bits == 4 or any(t in (qm + " " + qa) for t in ("awq", "gptq", "int4", "fp4", "nvfp4", "mxfp4", "pack-quantized")):
        return 0.5625
    return 1.0


def _backbone_bytes(files):
    """Sum safetensors tensor bytes excluding inactive vision-tower and MTP weights."""
    import struct
    total = 0
    for fpath in files:
        try:
            with open(fpath, "rb") as f:
                n = struct.unpack("<Q", f.read(8))[0]
                hdr = json.loads(f.read(n))
            for k, v in hdr.items():
                if k == "__metadata__" or not isinstance(v, dict) or "data_offsets" not in v:
                    continue
                kl = k.lower()
                if kl.startswith(("visual.", "vision_tower.", "vision_model.", "mtp.")) or ".mtp." in kl:
                    continue
                a, b = v["data_offsets"]
                total += max(0, b - a)
        except Exception:
            total += os.path.getsize(fpath)
    return total


def model_facts(model_dir):
    """Weight bytes on disk (plus active backbone bytes) and the config fields the floors need."""
    files = glob.glob(os.path.join(model_dir, "*.safetensors"))
    weight = sum(os.path.getsize(f) for f in files)
    cfg = {}
    with_cfg = Path(model_dir) / "config.json"
    if with_cfg.exists():
        raw = json.loads(with_cfg.read_text())
        cfg = {**raw, **(raw.get("text_config") or {})}
        if raw.get("quantization_config") and not cfg.get("quantization_config"):
            cfg["quantization_config"] = raw["quantization_config"]
    backbone = _backbone_bytes(files) if files else 0
    return weight, backbone, cfg


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("result", help="RESULT_DIR or its result.json")
    ap.add_argument("--details", help="details.json(.gz); default beside result.json")
    ap.add_argument("--reference", help="the traffic's reference.json (prices)")
    ap.add_argument("--machine", default=str(Path(os.environ.get("TASK_WORKDIR", "/workspace")) / "explore/roofline/machine.json"))
    ap.add_argument("--model", default=os.environ.get("MODEL_PATH", ""), help="checkpoint dir: weight bytes and config")
    ap.add_argument("--active-params", type=float, help="billions of parameters a token multiplies (a routed-expert model: active, not total)")
    ap.add_argument("--kv-bytes-per-token", type=float, help="KV bytes per context token (serving-cache scripts/kv_bytes.py)")
    a = ap.parse_args()

    res_path = Path(a.result) / "result.json" if Path(a.result).is_dir() else Path(a.result)
    det_path = Path(a.details) if a.details else res_path.with_name("details.json")
    m = read_json(res_path)["metrics"]
    recs = read_json(det_path)["records"]
    ref = next(iter(glob.glob(a.reference or "/traffic/*/reference.json")), None)
    price = read_json(ref)["pricing_usd_per_million_tokens"] if ref else None

    timed = [r for r in recs if r.get("ok") and r.get("t_first") and r.get("t_last") and r.get("t_done")]
    ok = [r for r in timed if not r.get("primer")]
    if not ok:
        sys.exit("no completed counted requests in the details")
    window, gpus = m.get("window_seconds") or m["duration_s"], m.get("gpus", 1)
    gpu_h = gpus * window / 3600
    inp = sum(r["input_tokens"] for r in ok)
    cached = sum(min(max(0, r.get("cached_tokens") or 0), r["input_tokens"]) for r in ok)
    out = sum(r.get("output_tokens") or r.get("reported_output_tokens") or 0 for r in ok)
    print(f"== income identity ({res_path}) ==")
    print(f"requests  {len(ok)} completed and counted, {m.get('requests_failed', 0)} failed, "
          f"{m.get('requests_aborted', 0)} aborted ({m.get('requests_aborted_excused', 0)} excused), "
          f"{sum(1 for r in recs if r.get('primer'))} primers (unbilled, but their prefill ran)")
    print(f"tokens    input {inp:,} (cached {cached:,} = {cached / max(1, inp):.1%}), output {out:,}; "
          f"{inp / max(1, out):.0f} prompt tokens per output token")
    print(f"GPU-hours {gpus} GPU x {window:.0f} s window / 3600 = {gpu_h:.4f} (the drain adds work, never hours)")
    if price:
        parts = {"uncached input": (inp - cached) * price["input"], "cached input": cached * price["cached_input"],
                 "output": out * price["output"]}
        usd = sum(parts.values()) / 1e6
        print("income    " + " + ".join(f"{k} ${v / 1e6:.4f}" for k, v in parts.items())
              + f" = ${usd:.4f} -> {usd / gpu_h:.4f} per GPU-hour (result.json: {m['income_per_gpu_hour']})")
        print("share     " + ", ".join(f"{k} {v / 1e6 / usd:.0%}" for k, v in parts.items() if usd))
    else:
        usd = m["income_usd"]
        print(f"income    ${usd:.4f} -> {m['income_per_gpu_hour']} per GPU-hour (no reference.json: blended "
              f"${usd * 1e6 / max(1, inp + out):.4f} per million billed tokens)")
    v = usd / len(ok)
    X = len(ok) / window
    print(f"per req   ${v:.6f} billed on average; income/GPU-h = 3600 / G x X x v = 3600 / {gpus} x {X:.4f}/s x {v:.6f}")

    print("\n== closed loop ==")
    N = m.get("concurrency")
    R = sum(r["t_done"] - r["t_send"] for r in ok) / len(ok)
    ttft = sum(r["t_first"] - r["t_send"] for r in ok) / len(ok)
    gaps = sum(max(0, (r.get("output_tokens") or 1) - 1) for r in ok) / len(ok)
    L = mean_in_flight(timed)
    b = lane_busy(timed, min(r["t_send"] for r in timed), window)
    print(f"X = {X:.4f} completions/s; R = {R:.2f} s mean (first token {ttft:.2f} s, {gaps:.0f} inter-token gaps a request)")
    print(f"Little: X x R = {X * R:.1f} in flight, measured mean {L:.1f} (primers included); lanes busy {b:.0%} of the window")
    if N:
        # A lane can have several requests in flight (parallel subagents), so N / X - R can come out negative. On the
        # lane's own clock the law is exact: X = N / (R_lane + Z), R_lane = N b / X busy, Z = N (1 - b) / X idle.
        R_lane, Z = N * b / X, N * (1 - b) / X
        print(f"N = {N} lanes: X = N / (R_lane + Z) with R_lane = N b / X = {R_lane:.2f} s busy and Z = N (1-b) / X = "
              f"{Z:.2f} s idle per completion ({L / max(1e-9, N * b):.2f} requests in flight per busy lane)")

        def gain(d):           # cut every request's time by d seconds; the busy lane time shrinks by the same fraction
            cut = b * min(1.0, d / R)
            return 1 / (1 - cut) - 1
        print(f"same N, nothing saturated: 1 s off every first token = {gain(1.0):+.1%} income; "
              f"1 ms off every inter-token gap = {gain(gaps * 1e-3):+.2%}; 10% off every request = {gain(0.1 * R):+.1%}")

    print("\n== shares of request time and their ceilings ==")
    mm = explore_money_map()
    mapped = None
    if mm:
        try:
            mapped = mm(read_json(det_path), m)
        except Exception:
            mapped = None
    src = "explore's money_map" if mapped else "this script's rule (no thrash bucket: `explore map M<k>` has it)"
    mapped = mapped or own_money_map(timed, window)
    print(f"from {src}; ceilings at the same load: halved 1/(1-s/2), removed 1/(1-s), halved on busy lane time 1/(1-b s/2)")
    for k, s in sorted(mapped["share"].items(), key=lambda kv: -kv[1]):
        if s >= 0.005:
            print(f"  {k:<14} {s:5.1%}   halved {1 / (1 - s / 2) - 1:+6.1%}   removed {1 / max(1e-9, 1 - s) - 1:+7.1%}   "
                  f"lane-busy {1 / (1 - b * s / 2) - 1:+6.1%}")

    mach = Path(a.machine)
    if not mach.is_file():
        print(f"\n(no {mach}: `roofline machine` with the server stopped gives the floors block)")
        return
    mc = read_json(mach)
    bw = mc["hbm"]["read_gbs"] * 1e9
    flops = mc["compute"]["bf16_4096"]["tflops"] * 1e12
    print(f"\n== the machine's floors ({mc.get('device', '?')}) ==")
    print(f"ridge {flops / bw:.0f} FLOP/byte (BF16 GEMM {flops / 1e12:.0f} TFLOP/s over HBM read {bw / 1e9:.0f} GB/s): a 2-byte "
          f"weight is compute-bound above about {flops / bw:.0f} tokens a pass; scale by bytes per weight and the dtype's rate")
    weight, backbone, cfg = model_facts(a.model) if a.model and Path(a.model).is_dir() else (0, 0, {})
    routed = any(k in cfg for k in ("num_experts", "n_routed_experts", "num_local_experts"))
    bpp = _bytes_per_param(cfg)
    P = a.active_params * 1e9 if a.active_params else (None if routed or not backbone else backbone / bpp)
    prompt_new = sum(r["input_tokens"] - min(r.get("cached_tokens") or 0, r["input_tokens"]) for r in timed)
    if P:
        t = 2 * P * prompt_new / flops
        how = "given" if a.active_params else "estimated from bytes on disk; pass --active-params to fix it"
        print(f"prefill   2 x {P / 1e9:.1f}e9 params ({how}) x {prompt_new:,} uncached tokens, primers included / tensor "
              f"rate = {t:.0f} GPU-s ({t / window:.0%} of the window; attention over the cached depth comes on top)")
    else:
        print("prefill   floor needs --active-params (a routed-expert model, or no checkpoint given)")
    stream_s = sum(r["t_last"] - r["t_first"] for r in timed)
    B = stream_s / window
    if weight:
        steps = out / max(B, 1e-9)
        t = steps * weight / bw
        print(f"decode    {out:,} tokens at a mean {B:.1f} streams = {steps:,.0f} steps x {weight / 2**30:.1f} GiB weights / HBM "
              f"= {t:.0f} GPU-s ({t / window:.0%}); E > 1 under speculation divides the steps")
    if a.kv_bytes_per_token:
        kv = sum((r.get("output_tokens") or 0) * (r["input_tokens"] + (r.get("output_tokens") or 0) / 2) for r in ok)
        t = kv * a.kv_bytes_per_token / bw
        print(f"KV reads  {kv:.3g} token-reads x {a.kv_bytes_per_token:,.0f} B / HBM = {t:.0f} GPU-s ({t / window:.0%})")


if __name__ == "__main__":
    main()
