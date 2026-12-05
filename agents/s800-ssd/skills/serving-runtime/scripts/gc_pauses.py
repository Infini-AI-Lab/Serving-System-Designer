#!/usr/bin/env python3
"""gc_pauses: how long the interpreter's cycle collector stopped each serving process, from the server log.

    gc_pauses.py server.log [--min 0.001]

Two sources, and each reaches one process only:
  - the scheduler: launch with SGLANG_LOG_GC=1 and every collection is logged as
    `GC end: Time T | Generation G | Duration: Ds | Collected: ...` (configure_gc_logger in utils/common.py). It logs
    every young collection too, which is itself host work on the loop: use it on a diagnostic run, not a judged one.
  - the frontend (the tokenizer manager): --gc-warning-threshold-secs X logs
    `LONG GARBAGE COLLECTION DETECTED | Generation G | Duration: Ds | # Objects: gen0=..` for each pause above X.
A scheduler pause stops the loop, so every running stream misses that time; a frontend pause delays the chunks of
every stream and the parsing of new requests.

Prints per source and generation: count, total, p50, p99 and max pause, and pause seconds per minute of the logged
span; and the largest object counts the warnings reported (a heap that grows after the freeze shows here).
"""
import argparse
import re
from collections import defaultdict

SCHED = re.compile(r"GC end: Time ([\d.]+) \| Generation (\S+) \| Duration: ([\d.]+)s")
FRONT = re.compile(r"LONG GARBAGE COLLECTION DETECTED \| Generation (\S+) \| Duration: ([\d.]+)s"
                   r"(?: \| # Objects: gen0=(\d+), gen1=(\d+), gen2=(\d+))?")
TAG = re.compile(r"^\[[\d\- :.,]+\s*([^\]]*)\]")


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * (len(xs) - 1) + 0.5))]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("log")
    ap.add_argument("--min", type=float, default=0.0, help="ignore pauses shorter than this many seconds")
    a = ap.parse_args()
    pauses, stamps, objs = defaultdict(list), defaultdict(list), []
    for line in open(a.log, errors="replace"):
        tag = TAG.match(line)
        who = (tag.group(1).strip() if tag and tag.group(1).strip() else "scheduler")
        m = SCHED.search(line)
        if m:
            if float(m.group(3)) >= a.min:
                pauses[(f"{who} (SGLANG_LOG_GC)", m.group(2))].append(float(m.group(3)))
            stamps[who].append(float(m.group(1)))
            continue
        m = FRONT.search(line)
        if m:
            pauses[("frontend (gc warning)", m.group(1))].append(float(m.group(2)))
            if m.group(3):
                objs.append(tuple(int(m.group(i)) for i in (3, 4, 5)))
    if not pauses:
        raise SystemExit("no collection lines: launch with SGLANG_LOG_GC=1 and/or --gc-warning-threshold-secs")
    print(f"{'source':34s} {'gen':>3s} {'count':>7s} {'total s':>8s} {'p50 ms':>8s} {'p99 ms':>8s} {'max ms':>8s} {'s/min':>7s}")
    for (src, gen), xs in sorted(pauses.items()):
        who = src.split(" (")[0]
        span = (max(stamps[who]) - min(stamps[who])) if len(stamps.get(who, [])) > 1 else 0.0
        rate = f"{60 * sum(xs) / span:7.3f}" if span else "      -"
        print(f"{src:34s} {gen:>3s} {len(xs):7d} {sum(xs):8.3f} {1e3 * pct(xs, .5):8.2f} {1e3 * pct(xs, .99):8.2f} "
              f"{1e3 * max(xs):8.2f} {rate}")
    if objs:
        print("largest tracked objects in a warning: gen0=%d gen1=%d gen2=%d" % max(objs, key=lambda o: o[2]))


if __name__ == "__main__":
    main()
