#!/usr/bin/env python3
"""stalls: which requests the scheduler made wait, read from the client's own records. No GPU, no server needed.

    python3 stalls.py RESULT_DIR            a traffic run's directory (details.json, as the replay writes it)
    python3 stalls.py RESULT_DIR --json

Two questions, each from timestamps the SLO is measured on (t_send, t_first, t_last per request):

1. Is the slow streaming tail caused by prefill interference? For each request, the uncached prompt tokens of OTHER
   requests whose prefill ran ([t_send, t_first]) while it was streaming ([t_first, t_last]), weighted by the overlap.
   Requests are split into quartiles of that number; if the stream-speed p10 falls quartile by quartile, decodes are
   waiting behind prefill (stall-free chunking, mixed batches, a decode-rate admission budget). If it is flat, the tail
   is the step time itself (kernels, batch size), not the scheduler.
2. Is first-token time queueing or work? Requests are bucketed by their own uncached prompt tokens. If short-uncached
   requests have a long first-token time, they waited behind someone else's work (head-of-line blocking): ordering by
   uncached work (shortest first with aging) pays. If first-token time grows with uncached tokens and short ones are
   fast, it is prefill work, and ordering cannot remove it.
Primers (max_tokens 1, not scored) are left out of every statistic, as the scorer leaves them out.
"""
import argparse
import bisect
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


def load(d):
    recs = json.loads((Path(d) / "details.json").read_text()).get("records", [])
    out = []
    for r in recs:
        if r.get("primer") or not r.get("ok") or r.get("t_first") is None:
            continue
        n = r.get("output_tokens") or r.get("reported_output_tokens") or 0
        r["uncached"] = max(0, (r.get("input_tokens") or 0) - min(r.get("cached_tokens") or 0, r.get("input_tokens") or 0))
        r["ttft"] = r["t_first"] - r["t_send"]
        r["tps"] = (n - 1) / (r["t_last"] - r["t_first"]) if n >= 2 and r.get("t_last") and r["t_last"] > r["t_first"] else None
        out.append(r)
    return out


def interference(recs):
    """Uncached prefill tokens of other requests overlapping each request's decode window, overlap-weighted."""
    pre = sorted(((r["t_send"], r["t_first"], r["uncached"], i) for i, r in enumerate(recs)), key=lambda x: x[0])
    starts = [p[0] for p in pre]
    for i, r in enumerate(recs):
        a, b = r["t_first"], r.get("t_last") or r["t_first"]
        tot = 0.0
        for s, e, u, j in pre[:bisect.bisect_right(starts, b)]:
            if j == i or e <= a or e <= s:
                continue
            ov = min(b, e) - max(a, s)
            if ov > 0:
                tot += u * ov / (e - s)
        r["co_prefill"] = tot


def table(rows, key, val, edges, label):
    print(f"\n{label}")
    lo = None
    for hi in edges + [None]:
        grp = [r[val] for r in rows if r[val] is not None and (lo is None or r[key] > lo) and (hi is None or r[key] <= hi)]
        name = f"{'' if lo is None else f'>{lo:,.0f}'}{'' if hi is None else f' <={hi:,.0f}'}".strip() or "all"
        if grp:
            print(f"  {name:>24}  n {len(grp):5d}  p10 {pct(grp, 10):9.2f}  p50 {pct(grp, 50):9.2f}  p90 {pct(grp, 90):9.2f}")
        lo = hi


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("result_dir")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    recs = load(args.result_dir)
    if not recs:
        print("no completed, scored requests in details.json")
        return 1
    interference(recs)
    streamed = [r for r in recs if r["tps"] is not None]
    q = [pct([r["co_prefill"] for r in streamed], p) for p in (25, 50, 75)]
    table(streamed, "co_prefill", "tps", q, "stream speed (tok/s) by others' uncached prefill tokens during this request's decode")
    p10 = pct([r["tps"] for r in streamed], 10)
    slow = [r for r in streamed if r["tps"] <= p10]
    if slow:
        print(f"  the slowest decile streams beside {pct([r['co_prefill'] for r in slow], 50):,.0f} prefill tokens (median); "
              f"the rest beside {pct([r['co_prefill'] for r in streamed if r['tps'] > p10], 50):,.0f}")
    table(recs, "uncached", "ttft", [512, 2048, 8192, 32768], "first-token time (s) by this request's own uncached prompt tokens")
    short = [r["ttft"] for r in recs if r["uncached"] <= 512]
    if short:
        print(f"  requests with <=512 uncached tokens wait {pct(short, 90):.2f} s at p90: that is queueing, not their work")
    if args.json:
        print(json.dumps({"stream_p10": p10, "co_prefill_quartiles": q,
                          "short_ttft_p90": pct(short, 90) if short else None}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
