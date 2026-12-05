#!/usr/bin/env python3
"""order_sim: the most a waiting-queue order can take off first-token time, replayed offline from one run. No GPU.

    python3 order_sim.py RESULT_DIR                     prefill rate estimated from the run itself
    python3 order_sim.py RESULT_DIR --rate 40000 --chunk 8192 --aging 2.0

The prefill lane is modelled as SGLang runs it: one step at a time, each step a token budget (--chunk) filled first by
the request already being chunked (it holds the lane until done), then by waiting requests in policy order; a step of
T tokens takes T / rate seconds. Arrivals are the run's own send times; work is each request's uncached prompt tokens.
Policies: fcfs; suf (shortest uncached first, as `shortest-prefill-first`, no aging); suf+age (rank = uncached tokens
minus aging x tokens processed since arrival, so a long request rises as the server works); hrrn (SGLang's token-based
response ratio). It prints mean, p90 and max of the modelled prefill wait (completion minus arrival) per policy.

Limits, which make this a bound and not a forecast: arrivals are open-loop (in the real closed loop a faster turn sends
the lane's next request sooner, which adds load); decode steps, mixed batches and memory admission are not modelled;
the rate is one number. Use it to rank orders and to bound the queue-wait part of first-token time; then build the order
and measure it. Estimated rate: the p90 over requests with >= 4096 uncached tokens of uncached / first-token time,
which approximates an unqueued prefill.
"""
import argparse
import heapq
import json
import sys
from pathlib import Path


def pct(v, p):
    v = sorted(v)
    if not v:
        return None
    k = (len(v) - 1) * p / 100
    lo = int(k)
    hi = min(lo + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (k - lo)


def jobs(d):
    recs = json.loads((Path(d) / "details.json").read_text()).get("records", [])
    out = []
    for r in recs:
        if r.get("t_send") is None or not r.get("ok"):
            continue
        u = max(1, (r.get("input_tokens") or 0) - min(r.get("cached_tokens") or 0, r.get("input_tokens") or 0))
        out.append({"t": r["t_send"], "work": u, "ttft": (r["t_first"] - r["t_send"]) if r.get("t_first") else None,
                    "primer": bool(r.get("primer"))})
    out.sort(key=lambda j: j["t"])
    return out


def simulate(js, policy, rate, chunk, aging):
    t, i, n, done_tok = js[0]["t"], 0, len(js), 0.0
    waiting, cur, waits = [], None, {}
    left = {k: j["work"] for k, j in enumerate(js)}
    arrived_tok = {}
    while len(waits) < n:
        while i < n and js[i]["t"] <= t:
            waiting.append(i)
            arrived_tok[i] = done_tok
            i += 1
        if cur is None and not waiting:
            t = js[i]["t"]
            continue
        if policy == "suf":
            waiting.sort(key=lambda k: (left[k], js[k]["t"]))
        elif policy == "suf+age":
            waiting.sort(key=lambda k: (left[k] - aging * (done_tok - arrived_tok[k]), js[k]["t"]))
        elif policy == "hrrn":
            waiting.sort(key=lambda k: (-(done_tok - arrived_tok[k]) / left[k], k))
        budget, used, finished = chunk, 0, []
        order = ([cur] if cur is not None else []) + list(waiting)
        for k in order:
            if budget <= 0:
                break
            take = min(budget, left[k])
            left[k] -= take
            budget -= take
            used += take
            if k in waiting:
                waiting.remove(k)
            if left[k] == 0:
                finished.append(k)
                if k == cur:
                    cur = None
            else:
                cur = k
        t += used / rate
        done_tok += used
        for k in finished:
            waits[k] = t - js[k]["t"]
    return [waits[k] for k in range(n) if not js[k]["primer"]]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("result_dir")
    ap.add_argument("--rate", type=float, help="prefill tokens per second at full lane (default: estimated)")
    ap.add_argument("--chunk", type=int, default=8192, help="token budget per prefill step (the chunk size)")
    ap.add_argument("--aging", type=float, default=1.0, help="suf+age: tokens of rank credit per token processed")
    args = ap.parse_args()
    js = jobs(args.result_dir)
    if not js:
        print("no requests with send times in details.json")
        return 1
    rate = args.rate or pct([j["work"] / j["ttft"] for j in js if j["ttft"] and j["work"] >= 4096], 90)
    if not rate:
        print("cannot estimate a prefill rate (no request with >= 4096 uncached tokens): pass --rate")
        return 1
    meas = [j["ttft"] for j in js if j["ttft"] is not None and not j["primer"]]
    print(f"{len(js)} requests, prefill rate {rate:,.0f} tok/s, chunk {args.chunk}; measured first-token "
          f"mean {sum(meas)/max(1, len(meas)):.2f} s, p90 {pct(meas, 90):.2f} s")
    print(f"{'policy':>8} {'mean s':>8} {'p90 s':>8} {'max s':>8}   modelled prefill wait (queue + own prefill)")
    for p in ("fcfs", "suf", "suf+age", "hrrn"):
        w = simulate(js, p, rate, args.chunk, args.aging)
        print(f"{p:>8} {sum(w)/len(w):8.2f} {pct(w, 90):8.2f} {max(w):8.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
