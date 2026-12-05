#!/usr/bin/env python3
"""gil_summary: read a py-spy raw (collapsed) profile of a serving process: which thread runs, and in what.

    P=$(pgrep -f '[s]glang::scheduler' | head -1)
    py-spy record --pid $P --duration 30 --rate 100 --threads --gil --format raw -o gil.txt   # lock holders only
    py-spy record --pid $P --duration 30 --rate 100 --threads --format raw -o all.txt          # every thread, on CPU
    gil_summary.py gil.txt --rate 100 --duration 30 --match process_batch_result --match calc_priority

A raw profile is one line a distinct stack, frames root first and separated by `;`, then a sample count. With
--threads the first frame is the thread (`thread (0x...)`, with its name when py-spy knows it); with --subprocesses a
process frame comes before it. With --gil a sample is kept only for the thread that holds the interpreter lock, so the
per-thread shares are shares of lock time; with --rate and --duration given they are also shown as a share of wall
time, and the remainder is time no thread held the lock (the loop waiting in native code, a sync, or a poll).

Prints: samples per thread; the leaf functions (self time) overall and on the busiest thread; the inclusive share of
each --match pattern (a regex over `function (file)`), overall and by thread.
"""
import argparse
import re
from collections import Counter, defaultdict

FRAME = re.compile(r"^(.*) \(([^()]*?)(?::\d+)?\)$")


def short(frame):
    """`function (file:line)` -> `function (basename)`; anything else as it is."""
    m = FRAME.match(frame)
    if not m:
        return frame
    return f"{m.group(1)} ({m.group(2).rsplit('/', 1)[-1]})"


def read(path):
    """[(thread, [frames root first], count)]"""
    rows = []
    for line in open(path, errors="replace"):
        line = line.rstrip("\n")
        stack, _, n = line.rpartition(" ")
        if not stack or not n.isdigit():
            continue
        frames = stack.split(";")
        thread = "(no thread frame: record with --threads)"
        body = []
        for f in frames:
            if f.startswith("process "):
                continue
            if f.startswith("thread ("):
                thread = f
                continue
            body.append(short(f))
        rows.append((thread, body, int(n)))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("profile")
    ap.add_argument("--match", action="append", default=[], help="regex over `function (file)`; repeatable")
    ap.add_argument("--top", type=int, default=12)
    ap.add_argument("--rate", type=float, help="samples per second given to py-spy (its default is 100)")
    ap.add_argument("--duration", type=float, help="seconds recorded")
    a = ap.parse_args()
    rows = read(a.profile)
    total = sum(n for _, _, n in rows)
    if not total:
        raise SystemExit("no samples: is this a --format raw profile?")
    wall = a.rate * a.duration if a.rate and a.duration else None

    by_thread = Counter()
    for t, _, n in rows:
        by_thread[t] += n
    print(f"{total} samples" + (f" over {wall:.0f} possible ({total / wall:.1%} of wall)" if wall else ""))
    print("by thread:")
    for t, n in by_thread.most_common():
        print(f"  {n / total:6.1%}" + (f"  {n / wall:6.1%} of wall" if wall else "") + f"  {t}")

    busiest = by_thread.most_common(1)[0][0]
    leaf, leaf_busy = Counter(), Counter()
    for t, body, n in rows:
        if body:
            leaf[body[-1]] += n
            if t == busiest:
                leaf_busy[body[-1]] += n
    print(f"self time, all threads (top {a.top}):")
    for f, n in leaf.most_common(a.top):
        print(f"  {n / total:6.1%}  {f}")
    print(f"self time, {busiest} (top {a.top}):")
    bt = by_thread[busiest]
    for f, n in leaf_busy.most_common(a.top):
        print(f"  {n / bt:6.1%}  {f}")

    for pat in a.match:
        rx = re.compile(pat)
        hit, per = 0, defaultdict(int)
        for t, body, n in rows:
            if any(rx.search(f) for f in body):
                hit += n
                per[t] += n
        print(f"inclusive /{pat}/: {hit / total:.1%} of samples" + (f", {hit / wall:.1%} of wall" if wall else ""))
        for t, n in sorted(per.items(), key=lambda kv: -kv[1])[:4]:
            print(f"    {n / total:6.1%}  {t}")


if __name__ == "__main__":
    main()
