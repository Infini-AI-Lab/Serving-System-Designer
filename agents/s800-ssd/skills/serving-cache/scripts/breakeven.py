#!/usr/bin/env python3
"""breakeven: bring a cached prefix back from host memory, or prefill it again? Per prefix length, from measured rates.

    breakeven.py --log server.log --prefill-tps 9000            # cell and state bytes from the boot log, link from roofline
    breakeven.py --log server.log --samples prefill.jsonl --chunk 8k --suffix 2k --layers 48
    breakeven.py --cell-bytes 40960 --state-bytes 0 --link-gbs 24 --fit 6,0.04,2e-7 --lengths 1k,16k,128k --json

No GPU, no server. Inputs, each measured, never assumed:
  cell bytes per token   --cell-bytes, or the boot log's `KV Cache is allocated ... #tokens: N, K size, V size` lines:
                         the pools with the first pool's token count (a target and a draft sized with it) all move
  state bytes per hit    --state-bytes, or the log's `Mamba Cache is allocated` line: (conv + ssm) / slots. A hybrid
                         host hit moves one state with its KV; 0 for a model with no recurrent layers
  host-to-device GB/s    --link-gbs, or `roofline`'s machine.json (pcie.h2d_gbs: a large pinned copy, an upper bound;
                         the achieved rate of real load-backs is in hicache_metrics.py's output)
  prefill cost           --samples (prefill_curve.py probe output, fitted here with its own fit and chunked as --chunk),
                         --fit t0_ms,a_ms_per_token,b_ms_per_pair (prefill_curve.py fit's line), or --prefill-tps
  fixed cost of a load   --fixed-ms: from small load-backs' sglang:load_back_duration_seconds; default 0
  --marginal             price recompute without the fit's per-step t0 (a batch that runs anyway pays it once)
With --layers (or --config config.json) it also prints the load time left exposed when the copy runs layer by layer
under a suffix prefill of --suffix tokens (HiCache's LayerDoneCounter path): with per-layer load l and per-layer
compute c, exposed = l when l <= c, else load - compute + c.
Recompute of n tokens is the cold prefill of n tokens in chunks (attention cost grows with depth); load is
fixed + (n x cell + state) / link. The break-even length is where the two meet; below it recompute is cheaper.
"""
import argparse
import importlib.util
import json
import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True                  # the sibling skills' scripts are imported, never compiled into their folders
NUM = r"([0-9.]+)"


def size(text):
    text = str(text).strip().lower()
    return int(float(text[:-1]) * 1024) if text.endswith("k") else int(float(text))


def from_log(path):
    raw_lines = open(path, errors="replace").read().splitlines()
    rank0_lines = [ln for ln in raw_lines if not re.search(r"\b(?:DP|TP)([1-9]\d*)\b", ln.split("]", 1)[0] if "]" in ln else "")]
    text = "\n".join(rank0_lines or raw_lines)
    kv = list(dict.fromkeys((int(n), (float(k) + float(v)) * 2**30) for n, k, v in
              re.findall(r"KV Cache is allocated\. dtype: \S+, #tokens: (\d+), K size: " + NUM + " GB, V size: " + NUM, text)))
    kv += list(dict.fromkeys((int(n), float(s) * 2**30) for n, s in
               re.findall(r"KV Cache is allocated\. dtype: \S+, #tokens: (\d+), KV size: " + NUM, text)))
    cell = sum(b / n for n, b in kv if n == kv[0][0]) if kv else None
    m = re.search(r"Mamba Cache is allocated\. max_mamba_cache_size: (\d+), conv_state size: " + NUM + r"GB, ssm_state size: " + NUM, text)
    state = (float(m.group(2)) + float(m.group(3))) * 2**30 / max(int(m.group(1)), 1) if m else 0.0
    return cell, state


def prefill_model(a):
    """A function n_tokens -> ms of cold prefill, and a label."""
    if a.samples:
        spec = importlib.util.spec_from_file_location("prefill_curve", HERE.parent.parent / "serving-prefill" / "scripts" / "prefill_curve.py")
        pc = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(pc)
        coef = pc.fit(pc.load(a.samples))
        drop = coef[0] if a.marginal else 0.0

        def cold_fit(n):
            ms, steps = pc.cold_ms(coef, n, size(a.chunk))
            return ms - drop * steps
        return cold_fit, f"fit of {a.samples}: t0 {coef[0]:.2f} ms, a {coef[1] * 1e3:.3f} us/tok, b {coef[2] * 1e6:.4f} ns/pair"
    if a.fit:
        t0, k, b = (float(x) for x in a.fit.split(","))
        t0 = 0.0 if a.marginal else t0
        chunk = size(a.chunk)

        def cold(n):
            ms, done = 0.0, 0
            while done < n:
                c = min(chunk, n - done)
                ms, done = ms + t0 + k * c + b * c * (done + c / 2), done + c
            return ms
        return cold, f"T(n,L) = {t0} ms + {k} ms x n + {b} ms x n x (L + n/2), chunk {chunk}"
    if a.prefill_tps:
        return (lambda n: 1e3 * n / a.prefill_tps), f"{a.prefill_tps:,.0f} tokens/s flat (no depth term: understates long prefixes)"
    sys.exit("breakeven: give the prefill cost: --samples, --fit or --prefill-tps")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--log")
    ap.add_argument("--machine", default=str(Path(os.environ.get("TASK_WORKDIR", "/workspace")) / "explore" / "roofline" / "machine.json"))
    ap.add_argument("--cell-bytes", type=float)
    ap.add_argument("--state-bytes", type=float)
    ap.add_argument("--link-gbs", type=float)
    ap.add_argument("--samples")
    ap.add_argument("--fit")
    ap.add_argument("--prefill-tps", type=float)
    ap.add_argument("--chunk", default="8k", help="prefill chunk for --samples/--fit (the launch's --chunked-prefill-size)")
    ap.add_argument("--fixed-ms", type=float, default=0.0)
    ap.add_argument("--marginal", action="store_true", help="drop the fit's t0 per step: the cost a prefill adds to a batch "
                    "that runs anyway, rather than the cost of running it alone")
    ap.add_argument("--suffix", default="1k", help="new tokens prefilled after a host hit (a turn's added content)")
    ap.add_argument("--layers", type=int)
    ap.add_argument("--config", help="config.json, for num_hidden_layers")
    ap.add_argument("--lengths", default="512,2k,8k,32k,64k,128k,256k")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()

    cell, state = from_log(a.log) if a.log else (None, 0.0)
    cell = a.cell_bytes or cell
    state = a.state_bytes if a.state_bytes is not None else state
    link = a.link_gbs
    if link is None and Path(a.machine).is_file():
        link = (json.loads(Path(a.machine).read_text()).get("pcie") or {}).get("h2d_gbs")
    if not cell or not link:
        sys.exit("breakeven: need cell bytes (--log or --cell-bytes) and the link rate (--link-gbs or roofline's machine.json)")
    layers = a.layers or (json.loads(Path(a.config).read_text()).get("num_hidden_layers") if a.config else None)
    recompute, label = prefill_model(a)
    bps = link * 1e9

    def load_ms(n):
        return a.fixed_ms + 1e3 * (n * cell + state) / bps

    s = size(a.suffix)
    rows = []
    for n in (size(x) for x in a.lengths.split(",")):
        lo, re_ms = load_ms(n), recompute(n)
        row = {"prefix": n, "load_ms": round(lo, 2), "recompute_ms": round(re_ms, 1), "ratio": round(re_ms / lo, 1) if lo else None}
        if layers:
            comp = recompute(n + s) - recompute(n)           # the suffix's own prefill, at depth n
            l, c = lo / layers, comp / layers
            row["exposed_ms"] = round(l if l <= c else lo - comp + c, 2)
        rows.append(row)
    lo_n, hi_n = 1, 1 << 21                                  # break-even: smallest n where loading is cheaper
    if load_ms(hi_n) >= recompute(hi_n):
        even = None
    else:
        while lo_n < hi_n:
            mid = (lo_n + hi_n) // 2
            lo_n, hi_n = (mid + 1, hi_n) if load_ms(mid) >= recompute(mid) else (lo_n, mid)
        even = lo_n
    out = {"cell_bytes": round(cell), "state_bytes": round(state), "link_gbs": link, "prefill": label, "fixed_ms": a.fixed_ms,
           "breakeven_tokens": even, "tokens_per_host_gb": int(1e9 / cell),
           "prefill_s_per_host_gb": round(recompute(int(1e9 / cell)) / 1e3, 1), "rows": rows}
    if a.json:
        print(json.dumps(out, indent=1))
        return 0
    print(f"cell {cell:,.0f} B/token, state {state:,.0f} B per hit, link {link} GB/s, fixed {a.fixed_ms} ms; prefill: {label}")
    print(f"{'prefix':>8}{'load ms':>10}{'recompute ms':>14}{'ratio':>8}" + (f"{'exposed ms':>12}" if layers else ""))
    for r in rows:
        print(f"{r['prefix']:>8}{r['load_ms']:>10}{r['recompute_ms']:>14}{r['ratio']:>8}" + (f"{r['exposed_ms']:>12}" if layers else ""))
    print(f"break-even: {'loading is cheaper from ' + format(even, ',') + ' tokens' if even else 'recompute is cheaper at every length'}"
          f" (HiCache skips loads under load_back_threshold = 10 tokens)")
    print(f"one host GB holds {out['tokens_per_host_gb']:,} tokens = {out['prefill_s_per_host_gb']} s of cold prefill, if reused")
    if layers:
        print(f"exposed = load time not hidden under a {s:,}-token suffix prefill, {layers} layers, one layer at a time")
    return 0


if __name__ == "__main__":
    sys.exit(main())
