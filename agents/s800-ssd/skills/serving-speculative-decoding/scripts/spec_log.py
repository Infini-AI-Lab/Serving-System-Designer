#!/usr/bin/env python3
"""spec_log: what speculation did at each batch size, read from an SGLang 0.5.22 server log. No GPU, no server.

    spec_log.py server.log                         settings the engine resolved, then acceptance and rates by batch bucket
    spec_log.py server.log --after 600 --steps 3 --csv >> steps.csv      rows for spec_breakeven.py --table
    spec_log.py plain.log --steps 0 --csv >> steps.csv                   the same server without speculation (steps 0)
    spec_log.py server.log --json

It reads the lines the engine writes (managers/scheduler_components/metrics_reporter.py, arg_groups/speculative_hook.py,
speculative/adaptive_spec_params.py):
  "Decode batch, #running-req: B, ..., accept len: L, accept rate: R, ..., cuda graph: True, gen throughput (token/s): G, #queue-req: Q"
  "Adaptive spec params updated: steps 3 -> 1 (ema_accept_len=0.80)"
  "Max running requests is reset to 48 for speculative decoding ..."  and the other resolution warnings below.
Per bucket of #running-req it prints the line count, mean accept len (accepted tokens per verify, with the bonus token)
and accept rate, the share of lines inside a CUDA graph, gen throughput, the per-request stream rate G / B, and the cycle
time B * L / G (ms per verify step). That cycle is wall time per step over the log interval, so prefill steps that ran
in between are inside it: it is an upper bound on the decode step. For exact steps, one window with
`--decode-log-interval 1` and SGLANG_LOG_MS=1 (diagnostic only; logging every step costs host time).
`accept rate` divides by speculative_num_draft_tokens - 1 as launched: under --speculative-adaptive or a tree it is not
the per-draft acceptance; use accept len, or the per-request histogram (spec_breakeven.py --hist).
"""
import argparse
import json
import re
import sys
from datetime import datetime

TS = re.compile(r"^\[(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})(\.\d+)?")
ADAPT = re.compile(r"Adaptive spec params updated: steps (\d+) -> (\d+) \(ema_accept_len=([-0-9.]+)\)")
SETTINGS = [
    ("max_running_requests reset to 48 (an unset --max-running-requests under speculation)", "Max running requests is reset to 48"),
    ("adaptive speculation turned off", "speculative_adaptive disabled"),
    ("draft tokens forced to steps + 1 (topk 1)", "speculative_num_draft_tokens is adjusted"),
    ("mixed chunked prefill turned off", "ixed chunked prefill"),
    ("synchronous (non-overlap) spec worker", "Non-overlap (synchronous) spec v2"),
    ("ngram draft tokens defaulted", "speculative_num_draft_tokens is set to 12 by default"),
    ("rejection sampling on", "Rejection sampling is enabled"),
]


def num(msg, key):
    m = re.search(re.escape(key) + r":\s*([-0-9.]+)", msg)
    return float(m.group(1)) if m else None


def bucket(b, edges):
    out = edges[0]
    for e in edges:
        if b >= e:
            out = e
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("log")
    ap.add_argument("--after", type=float, default=0.0, help="skip the first S seconds after the first decode line")
    ap.add_argument("--buckets", default="1,2,4,8,16,24,32,48,64,96,128,192,256")
    ap.add_argument("--steps", type=int, help="the draft depth this log ran at (0 for a plain server): labels --csv rows")
    ap.add_argument("--csv", action="store_true", help="print batch,steps,step_ms rows (bucket means) for spec_breakeven.py")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    edges = [int(x) for x in a.buckets.split(",")]

    settings, adapt, lines, t0 = {}, [], [], None
    for raw in open(a.log, errors="replace"):
        for label, needle in SETTINGS:
            if needle in raw:
                settings[label] = raw.strip()[-200:]
        m = ADAPT.search(raw)
        ts = TS.match(raw)
        t = datetime.strptime(ts.group(1), "%Y-%m-%d %H:%M:%S").timestamp() + float(ts.group(2) or 0) if ts else None
        if m:
            adapt.append({"t": t, "from": int(m.group(1)), "to": int(m.group(2)), "ema": float(m.group(3))})
        if "Decode batch" not in raw:
            continue
        if t0 is None and t is not None:
            t0 = t
        if t is not None and t0 is not None and t - t0 < a.after:
            continue
        B, G = num(raw, "#running-req"), num(raw, "gen throughput (token/s)")
        if not B or not G:
            continue
        lines.append({"B": B, "L": num(raw, "accept len"), "R": num(raw, "accept rate"),
                      "graph": "graph: True" in raw, "G": G, "Q": num(raw, "#queue-req") or 0})

    if not lines:
        sys.exit("no decode lines with a throughput: is this the server's log, and did it decode?")
    groups = {}
    for x in lines:
        groups.setdefault(bucket(x["B"], edges), []).append(x)
    rows = []
    for k in sorted(groups):
        g = groups[k]
        mean = lambda f: sum(f(x) for x in g) / len(g)
        L = mean(lambda x: x["L"] if x["L"] else 1.0)
        rows.append({"bucket": k, "lines": len(g), "batch": mean(lambda x: x["B"]), "accept_len": L,
                     "accept_rate": mean(lambda x: x["R"] or 0.0), "graph_share": mean(lambda x: 1.0 if x["graph"] else 0.0),
                     "gen_tok_s": mean(lambda x: x["G"]), "stream_tok_s": mean(lambda x: x["G"] / x["B"]),
                     "cycle_ms": mean(lambda x: 1000.0 * x["B"] * (x["L"] or 1.0) / x["G"]), "queue": mean(lambda x: x["Q"])})

    if a.csv:
        if a.steps is None:
            sys.exit("--csv needs --steps (the depth this log ran at; 0 for plain decode)")
        print("batch,steps,step_ms")
        for r in rows:
            print(f"{r['batch']:.1f},{a.steps},{r['cycle_ms']:.3f}")
        return
    if a.json:
        print(json.dumps({"settings": settings, "adaptive_switches": adapt, "buckets": rows}, indent=1))
        return
    print("resolved at launch:" if settings else "no speculative resolution warnings found (plain server, or the log starts late)")
    for k, v in settings.items():
        print(f"  {k}: ...{v[-120:]}")
    if adapt:
        to = {}
        for s in adapt:
            to[s["to"]] = to.get(s["to"], 0) + 1
        print(f"adaptive switches: {len(adapt)}; arrivals by depth: {dict(sorted(to.items()))}; last: {adapt[-1]['from']} -> {adapt[-1]['to']}")
    print(f"{'bucket':>6} {'lines':>5} {'B':>6} {'acc len':>7} {'acc rate':>8} {'graph':>5} {'gen t/s':>9} {'stream t/s':>10} {'cycle ms':>8} {'queue':>6}")
    for r in rows:
        print(f"{r['bucket']:>6} {r['lines']:>5} {r['batch']:>6.1f} {r['accept_len']:>7.2f} {r['accept_rate']:>8.2f} {r['graph_share']:>5.2f} "
              f"{r['gen_tok_s']:>9.0f} {r['stream_tok_s']:>10.1f} {r['cycle_ms']:>8.2f} {r['queue']:>6.1f}")
    print("cycle ms = B x accept len / gen throughput: decode step plus whatever prefill ran in the interval.")


if __name__ == "__main__":
    main()
