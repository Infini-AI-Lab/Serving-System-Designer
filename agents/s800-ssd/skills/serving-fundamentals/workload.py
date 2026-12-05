#!/usr/bin/env python3
"""What the traffic actually asked of the server, from a run you already did.

    python3 workload.py /tmp/traffic                 # a RESULT_DIR holding result.json + details.json
    python3 workload.py /tmp/run_a /tmp/run_b        # compare two

It reads the per-request records the workload plugins already write, and answers the questions that decide which
loop you are in: how big are the prompts and the answers, how much of the input is cache, how much prefill and
decode throughput this load demands, how much of the latency was queueing rather than serving, and how many requests
were actually in flight. It computes nothing the server told it -- every number here comes from the client's own
timestamps, which is what the SLO is measured on.

Nothing here is specific to one workload: it uses the fields both shipped plugins record.
"""
import argparse
import json
import math
import sys
from pathlib import Path


def pct(values, p):
    v = sorted(x for x in values if x is not None)
    if not v:
        return None
    k = (len(v) - 1) * p / 100
    lo, hi = math.floor(k), math.ceil(k)
    return v[lo] if lo == hi else v[lo] + (v[hi] - v[lo]) * (k - lo)


def fmt(x, unit="", nd=3):
    return "n/a" if x is None else f"{x:.{nd}f}{unit}"


def spread(name, values, unit="", nd=1):
    v = [x for x in values if x is not None]
    if not v:
        return f"{name:22} (none)"
    return (f"{name:22} p10 {fmt(pct(v,10),unit,nd):>10}  p50 {fmt(pct(v,50),unit,nd):>10}  "
            f"p90 {fmt(pct(v,90),unit,nd):>10}  max {fmt(max(v),unit,nd):>10}  mean {fmt(sum(v)/len(v),unit,nd):>10}")


def load(result_dir):
    d = Path(result_dir)
    details = json.loads((d / "details.json").read_text())
    result = {}
    if (d / "result.json").exists():
        result = json.loads((d / "result.json").read_text())
    return details.get("records", []), result, details.get("run", {}), details.get("slo", {})


def concurrency(records):
    """How many requests were in flight over time, from send and finish timestamps. The server's own running-batch
    counter says what it chose to run; this says what it was offered."""
    events = []
    for r in records:
        send, done = r.get("t_send"), r.get("t_done") or r.get("t_last")
        if send is None or done is None:
            continue
        events += [(send, 1), (done, -1)]
    if not events:
        return None, None
    events.sort()
    now = peak = 0
    area = 0.0
    last = events[0][0]
    for t, delta in events:
        area += now * (t - last)
        last = t
        now += delta
        peak = max(peak, now)
    span = events[-1][0] - events[0][0]
    return peak, (area / span if span > 0 else None)


def analyse(result_dir):
    records, result, run, slo = load(result_dir)
    # A workload may send requests it does not score -- agentx primes each session with a max_tokens=1 request to
    # warm the prefix cache, and excludes those from every metric. Counting them would put a cold 30 s prefill into
    # the first-token distribution and tell you that you are failing an SLO the grader says you pass.
    primed = sum(1 for r in records if r.get("primer"))
    ok = [r for r in records if r.get("ok") and not r.get("primer")]
    print(f"\n=== {result_dir} ===")
    if result.get("summary"):
        print(f"gate {result.get('gate')}: {result['summary'][:150]}")
    if primed:
        print(f"({primed} priming requests excluded, as the workload excludes them)")
    print(f"{len(records)} requests recorded, {len(ok)} completed, "
          f"{sum(1 for r in records if r.get('error'))} failed, {sum(1 for r in records if r.get('aborted'))} unfinished")

    # --- shape of the work -------------------------------------------------------------------------------------
    print("\n-- what was asked --")
    print(spread("input tokens", [r.get("input_tokens") for r in ok], "", 0))
    print(spread("output tokens", [r.get("output_tokens") for r in ok], "", 0))
    print(spread("max_tokens asked", [r.get("max_tokens") for r in ok], "", 0))
    cached = sum(r.get("cached_tokens") or 0 for r in ok)
    inp = sum(r.get("input_tokens") or 0 for r in ok)
    if inp:
        print(f"{'cached input':22} {cached}/{inp} = {100*cached/inp:.1f}%   "
              f"{'-> prefix reuse is most of your prefill work' if cached/inp > 0.5 else '-> little to reuse: a prefix cache is mostly overhead'}")

    # --- where the time went -----------------------------------------------------------------------------------
    print("\n-- where the time went (client-side, which is what the SLO measures) --")
    queue, ttft, decode, total, tps = [], [], [], [], []
    for r in ok:
        send, first, last, done = r.get("t_send"), r.get("t_first"), r.get("t_last"), r.get("t_done")
        arrival = r.get("t_arrival")
        if arrival is not None and send is not None:
            queue.append(send - arrival)
        if send is not None and first is not None:
            ttft.append(first - send)
        n_out = r.get("output_tokens") or 0
        if first is not None and last is not None and n_out > 1:
            decode.append((last - first) / (n_out - 1))
            tps.append((n_out - 1) / max(1e-9, last - first))
        if send is not None and done is not None:
            total.append(done - send)
    if queue:
        print(spread("client queue delay", queue, "s", 3))
    print(spread("time to first token", ttft, "s", 3))
    print(spread("per output token", decode, "s", 4))
    print(spread("decode speed", tps, " tok/s", 1))
    print(spread("end to end", total, "s", 2))

    # --- what the load demanded --------------------------------------------------------------------------------
    print("\n-- what this load demanded of the GPU --")
    span = None
    sends = [r["t_send"] for r in ok if r.get("t_send") is not None]
    dones = [r.get("t_done") or r.get("t_last") for r in ok]
    dones = [d for d in dones if d is not None]
    if sends and dones:
        span = max(dones) - min(sends)
    if span and span > 0:
        out_total = sum(r.get("output_tokens") or 0 for r in ok)
        print(f"{'served window':22} {span:.0f}s, {len(ok)/span:.2f} completions/s")
        print(f"{'prefill demand':22} {(inp - cached)/span:,.0f} tok/s uncached  ({inp/span:,.0f} tok/s including cache hits)")
        print(f"{'decode demand':22} {out_total/span:,.0f} tok/s sustained")
    peak, mean = concurrency(ok)
    if peak is not None:
        print(f"{'in flight':22} peak {peak}, mean {mean:.1f}" if mean else f"{'in flight':22} peak {peak}")
        print(f"{'':22} if the server's running batch sits below this, the rest were queueing (serving-scheduler)")

    # --- the reading -------------------------------------------------------------------------------------------
    print("\n-- the reading --")
    q90, t90 = pct(queue, 90) if queue else None, pct(ttft, 90)
    if q90 is not None and t90 is not None and q90 > 0.25 * t90:
        print(f"* queueing is {100*q90/t90:.0f}% of p90 first-token latency: the system is offered more than it "
              f"accepts. Raising the concurrency cap (serving-scheduler) moves this; a faster kernel does not.")
    if decode:
        d50, d90 = pct(decode, 50), pct(decode, 90)
        if d90 and d50 and d90 > 1.6 * d50:
            print(f"* per-token latency is long-tailed (p90 {d90:.4f}s vs p50 {d50:.4f}s): some requests are "
                  f"decoding in a crowded batch or being preempted by prefill (serving-scheduler).")
    if inp and cached / inp > 0.5:
        print(f"* {100*cached/inp:.0f}% of input is served from cache: prefix reuse is doing the work. Disabling the "
              f"radix cache here would be expensive, and long-context tests depend on it (serving-cache).")
    elif inp:
        print(f"* only {100*cached/inp:.0f}% of input is cached: prompts are largely independent, so a prefix cache "
              f"is mostly bookkeeping on this traffic (serving-cache) -- but check what the behaviour tests need first.")
    if slo:
        metrics = result.get("metrics") or {}
        for metric, rule in slo.items():
            # Prefer the number the workload itself reported: that is what the gate was decided on. Fall back to the
            # client-side view only when the result file is absent.
            reported = {"ttft_s": metrics.get("ttft_p90_s", metrics.get("ttft_p90")),
                        "tpot_s": metrics.get("tpot_p90"),
                        "stream_tokens_per_s": metrics.get("stream_tps_p10")}.get(metric)
            measured = reported if reported is not None else {
                "ttft_s": pct(ttft, rule.get("percentile", 90)),
                "tpot_s": pct(decode, rule.get("percentile", 90)),
                "stream_tokens_per_s": pct(tps, rule.get("percentile", 10))}.get(metric)
            if measured is None:
                continue
            limit = rule.get("max", rule.get("min"))
            side = "max" if "max" in rule else "min"
            margin = (1 - measured / limit) if side == "max" else (measured / limit - 1)
            verdict = "passes" if margin >= 0 else "MISSES"
            print(f"* {metric} p{rule.get('percentile')} = {measured:.4f} against {side} {limit}: {verdict} "
                  f"with {100*margin:+.0f}% margin" + ("  <- the binding gate" if 0 <= margin < 0.20 else ""))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("result_dirs", nargs="+", help="directories holding result.json and details.json")
    args = ap.parse_args()
    for d in args.result_dirs:
        try:
            analyse(d)
        except (OSError, ValueError, KeyError) as e:
            print(f"\n=== {d} ===\ncould not read it: {type(e).__name__}: {e}", file=sys.stderr)
    print()


if __name__ == "__main__":
    main()
