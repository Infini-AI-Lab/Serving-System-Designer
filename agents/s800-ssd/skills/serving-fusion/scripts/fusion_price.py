#!/usr/bin/env python3
"""fusion_price: the part of a decode (or verify) cycle that fusion and graph work can act on, from a profiler trace.

    fusion_price.py TRACE.json[.gz] [--bs N] [--kind DECODE,VERIFY|EXTEND] [--small-us 20] [--top 10] [--steps N]

TRACE is a torch-profiler trace of a repeat run (`profile-traffic`; the same file `roofline step` reads). A cycle runs
from the start of one target decode or verify span (`step[KIND bs=N ...]`, SGLang 0.5.22) to the start of the next, so
it holds the draft and draft-extend forwards and the host seam of a speculative round (`--kind EXTEND`: each extend
span alone, for the eager breaks of a prefill graph). Per cycle, by batch:

  T   the cycle time;            busy  the union of kernel time (all streams);
  S   time in kernels shorter than --small-us (launch- and tail-bound: the fusion candidates);
  G   idle time between two kernels of the same graph replay (what PDL and in-graph fusion act on);
  H   idle time at a replay seam: between replays, or around an eager launch (host work; what moving work into a graph,
      staging and sync removal act on);
  eager  kernels launched outside any graph replay (holes in graph coverage).

Then the chains: maximal runs of consecutive small kernels, grouped by the kernel families in them (roofline's
registry when it is installed beside this skill, the kernel name's first token otherwise). For each chain shape it
prints how often it occurs a cycle and its bound if fused into one kernel: the chain's span (kernels and the gaps
between them) minus its longest kernel. Last, the time in kernels launched with fewer CTAs than SMs (`blocks per SM`
< 1 in the trace), where most SMs idle: split-V / split-K or co-scheduling in a persistent kernel act there.

The ceiling of everything in serving-fusion's catalog at this batch is about G + H + the chain bounds + GEMM time above
its byte floor (not in a trace: `roofline run`). The profiler inflates host time; use the shares, not the absolute ms.
Without step spans (an older engine), the whole trace is one window divided by --steps.
"""
import argparse
import bisect
import collections
import gzip
import importlib.machinery
import importlib.util
import json
import re
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SPAN = re.compile(r"^step\[(\w+) bs=(\d+)(?: toks=(\d+))?")


def family_fn():
    path = HERE.parents[1] / "serving-measurement" / "roofline"
    if path.is_file():
        try:
            spec = importlib.util.spec_from_loader("roofline_tool", importlib.machinery.SourceFileLoader("roofline_tool", str(path)))
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            registry = mod.family
        except Exception:
            registry = None
    else:
        registry = None

    def short(name):
        return re.split(r"[<(:\s]", name.replace("void ", ""), maxsplit=1)[0][:28] or name[:28]

    def fam(name):
        f = registry(name) if registry else "unknown"
        return short(name) if f == "unknown" else f
    return fam


def load(path):
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt") as f:
        return json.load(f)["traceEvents"]


def cycles(events, want_bs, kinds):
    """[(start, end, bs)] windows. For decode and verify kinds, from the start of one span to the start of the next (the
    draft and the host seam belong to the cycle); for EXTEND or MIXED, the span itself. GPU copies first, CPU spans
    otherwise."""
    whole = any(k in ("EXTEND", "MIXED") for k in kinds)
    for side in ("gpu_user_annotation", "user_annotation"):
        spans = {}
        for e in events:
            if e.get("cat") != side or e.get("ph") != "X":
                continue
            m = SPAN.match(str(e.get("name", "")))
            if not m or m[1] not in kinds:
                continue
            key = (e["name"], (e.get("args") or {}).get("External id"))
            s0, s1 = e["ts"], e["ts"] + e.get("dur", 0)
            if key in spans:
                s0, s1 = min(s0, spans[key][0]), max(s1, spans[key][1])
            spans[key] = (s0, s1, int(m[2]))
        if spans:
            s = sorted(spans.values())
            out = [(a[0], a[1], a[2]) for a in s] if whole else [(a[0], b[0], a[2]) for a, b in zip(s, s[1:])]
            return [c for c in out if want_bs is None or c[2] == want_bs]
    return []


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("trace")
    ap.add_argument("--bs", type=int, help="only cycles at this batch")
    ap.add_argument("--small-us", type=float, default=20.0)
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--steps", type=int, default=1, help="steps in the trace, when it has no step spans")
    ap.add_argument("--kind", default="DECODE,VERIFY", help="step kinds that open a window: DECODE,VERIFY (default) or EXTEND")
    a = ap.parse_args()
    fam = family_fn()
    events = load(a.trace)
    graph = {(e.get("args") or {}).get("correlation") for e in events
             if e.get("cat") == "cuda_runtime" and str(e.get("name", "")).startswith("cudaGraphLaunch")}
    graph.discard(None)
    ks = sorted((e["ts"], e["ts"] + e.get("dur", 0), e.get("name", "?"), (e.get("args") or {}).get("correlation"),
                 (e.get("args") or {}).get("blocks per SM")) for e in events if e.get("cat") == "kernel" and e.get("ph") == "X")
    if not ks:
        sys.exit("fusion_price: no kernel events in this trace (taken without CUDA activity).")
    kinds = set(a.kind.upper().split(","))
    wins = cycles(events, a.bs, kinds)
    if not wins and a.bs is not None and (seen := sorted({c[2] for c in cycles(events, None, kinds)})):
        sys.exit(f"fusion_price: no {a.kind} cycle at bs={a.bs}; the trace has bs {seen}.")
    if not wins:
        print(f"No {a.kind} step spans: the whole trace is one window of {a.steps} steps.")
        wins = [(ks[0][0], ks[-1][1], None)]
    starts = [k[0] for k in ks]
    small = a.small_us
    per_bs = collections.defaultdict(list)
    chains = collections.defaultdict(lambda: [0, 0.0])
    narrow = narrow_n = busy_all = 0.0
    for w0, w1, bs in wins:
        inside = ks[bisect.bisect_left(starts, w0):bisect.bisect_left(starts, w1)]
        if not inside:
            continue
        T = w1 - w0
        busy = G = H = S = eager = 0.0
        end_prev, corr_prev = w0, None
        run = []
        for t0, t1, name, corr, bps in inside:
            dur = t1 - t0
            if t0 > end_prev:
                gap = t0 - end_prev
                if corr is not None and corr == corr_prev and corr in graph:
                    G += gap
                else:
                    H += gap
            busy += max(0.0, t1 - max(t0, end_prev))
            if t1 > end_prev:
                end_prev, corr_prev = t1, corr
            S += dur if dur < small else 0.0
            eager += dur if corr not in graph else 0.0
            if isinstance(bps, (int, float)) and bps < 1:
                narrow += dur
                narrow_n += 1
            if dur < small:
                run.append((t0, t1, fam(name)))
            else:
                if len(run) > 1:
                    c = chains[tuple(dict.fromkeys(r[2] for r in run))]
                    c[0] += 1
                    c[1] += (run[-1][1] - run[0][0]) - max(r[1] - r[0] for r in run)
                run = []
        if len(run) > 1:
            c = chains[tuple(dict.fromkeys(r[2] for r in run))]
            c[0] += 1
            c[1] += (run[-1][1] - run[0][0]) - max(r[1] - r[0] for r in run)
        H += max(0.0, w1 - end_prev)
        busy_all += busy
        per_bs[bs].append((T, busy, S, G, H, eager, len(inside)))

    n = sum(len(v) for v in per_bs.values()) * (a.steps if wins[0][2] is None else 1)
    print(f"{'bs':>5}{'cycles':>7}{'T ms':>8}{'busy':>7}{'S':>7}{'G':>7}{'H':>7}{'eager':>7}{'launches':>9}   (S, G, H, eager as % of T)")
    for bs in sorted(per_bs, key=lambda b: (b is None, b)):
        rows = per_bs[bs]
        med = [statistics.median(r[i] for r in rows) for i in range(7)]
        T = med[0] or 1.0
        print(f"{str(bs if bs is not None else '-'):>5}{len(rows):>7}{T / 1e3 / (a.steps if bs is None else 1):>8.2f}"
              f"{med[1] / T:>7.1%}{med[2] / T:>7.1%}{med[3] / T:>7.1%}{med[4] / T:>7.1%}{med[5] / T:>7.1%}"
              f"{med[6] / (a.steps if bs is None else 1):>9.0f}")
    print(f"\nChains of kernels under {small:g} us, by the families in them (bound = span - longest kernel, if fused into one):")
    print(f"{'per cycle':>9}{'bound ms/cycle':>16}  families")
    for shape, (count, bound) in sorted(chains.items(), key=lambda kv: -kv[1][1])[:a.top]:
        print(f"{count / max(n, 1):>9.1f}{bound / 1e3 / max(n, 1):>16.3f}  {' > '.join(shape)[:110]}")
    if narrow_n:
        print(f"\nKernels with fewer CTAs than SMs: {narrow / max(busy_all, 1):.1%} of busy time, "
              f"{narrow_n / max(n, 1):.0f} launches a cycle.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
