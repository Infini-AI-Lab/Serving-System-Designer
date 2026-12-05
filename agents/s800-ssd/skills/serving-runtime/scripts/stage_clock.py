#!/usr/bin/env python3
"""stage_clock: where the scheduler loop's wall time goes, from the engine's own counters.

    stage_clock.py --url http://localhost:PORT --window 60     read /metrics twice, WINDOW seconds apart
    stage_clock.py before.prom after.prom [--wall SECONDS]     two saved scrapes (curl -s URL/metrics > FILE)

The server must run with --enable-metrics. Launch it with SGLANG_ENABLE_METRICS_DEVICE_TIMER=1 as well: without the
device timer the recorder has no way to ask whether a forward is running, so every span is labelled
forward_overlap="none", and sglang:forward_execution_seconds_total (GPU time inside forwards, from CUDA events) stays
empty. Read it on a repeat run of a configuration, never on a run you judge.

Prints, for the window: each loop stage's seconds split by forward_overlap and in ms per decode pass; the loop's idle
seconds; CPU cores used by the scheduler process, the frontend and the detokenizer; GPU forward seconds by category;
decode passes and generated tokens. The overlap label is sampled at a span's two ends, so `none` seconds outside the
idle stage are candidates for exposed host time, not a measurement of it: confirm with a trace's gaps.
"""
import argparse
import re
import sys
import time
import urllib.request
from collections import defaultdict

LINE = re.compile(r"^([a-zA-Z_:][\w:]*)(?:\{(.*)\})?\s+(\S+)")
LABEL = re.compile(r'(\w+)="((?:[^"\\]|\\.)*)"')
KEEP = ("sglang:scheduler_stage_seconds_total", "sglang:scheduler_idle_seconds_total",
        "sglang:scheduler_process_cpu_seconds_total", "sglang:process_cpu_seconds_total",
        "sglang:forward_execution_seconds_total", "sglang:cuda_graph_passes_total",
        "sglang:generation_tokens_total", "sglang:num_running_reqs")


def parse(text):
    """{(metric, frozenset(labels minus model/engine identity)): value}, summed over ranks and models, plus DP count."""
    out = defaultdict(float)
    dp_ranks = set()
    for line in text.splitlines():
        m = LINE.match(line)
        if not m or m.group(1) not in KEEP:
            continue
        raw_labels = dict(LABEL.findall(m.group(2) or ""))
        if m.group(1) == "sglang:scheduler_stage_seconds_total" and "dp_rank" in raw_labels:
            dp_ranks.add(raw_labels["dp_rank"])
        labels = {k: v for k, v in raw_labels.items()
                  if k in ("category", "forward_overlap", "component", "mode")}
        try:
            out[(m.group(1), frozenset(labels.items()))] += float(m.group(3))
        except ValueError:
            pass
    out[("__meta__", frozenset([("dp_ranks", "count")]))] = max(1, len(dp_ranks))
    return out


def scrape(url):
    with urllib.request.urlopen(url.rstrip("/") + "/metrics", timeout=10) as r:
        return r.read().decode()


def pick(d, metric, **want):
    return sum(v for (name, labels), v in d.items()
               if name == metric and all((k, w) in labels for k, w in want.items()))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="*", help="two saved /metrics scrapes, before and after")
    ap.add_argument("--url", help="server base URL, e.g. http://localhost:30000")
    ap.add_argument("--window", type=float, default=60.0, help="seconds between the two live scrapes")
    ap.add_argument("--wall", type=float, help="wall seconds between two saved scrapes (default: sum of stage seconds)")
    a = ap.parse_args()
    if a.url:
        t0, before = time.monotonic(), parse(scrape(a.url))
        time.sleep(a.window)
        after, wall = parse(scrape(a.url)), time.monotonic() - t0
    elif len(a.files) == 2:
        before, after = (parse(open(f).read()) for f in a.files)
        wall = a.wall
    else:
        ap.error("give --url, or two saved scrapes")
    dp_key = ("__meta__", frozenset([("dp_ranks", "count")]))
    n_dp = int(max(before.get(dp_key, 1), after.get(dp_key, 1), 1))
    d = {k: after.get(k, 0.0) - before.get(k, 0.0) for k in (set(after) | set(before)) - {dp_key}}

    stage = defaultdict(lambda: defaultdict(float))
    for (name, labels), v in d.items():
        if name == "sglang:scheduler_stage_seconds_total":
            lab = dict(labels)
            stage[lab.get("category", "?")][lab.get("forward_overlap", "none")] += v
    loop = sum(sum(x.values()) for x in stage.values())
    wall = wall or (loop / n_dp if n_dp > 1 else loop)
    if not wall:
        sys.exit("no scheduler stage seconds moved: is the server launched with --enable-metrics and serving?")
    sched_wall = wall * n_dp
    passes = pick(d, "sglang:cuda_graph_passes_total", mode="decode_cuda_graph") + \
        pick(d, "sglang:cuda_graph_passes_total", mode="decode_none")
    graphed = pick(d, "sglang:cuda_graph_passes_total", mode="decode_cuda_graph")
    idle = pick(d, "sglang:scheduler_idle_seconds_total")
    fwd = pick(d, "sglang:forward_execution_seconds_total")
    labelled = sum(v.get("full", 0) + v.get("partial", 0) for v in stage.values())

    dp_note = f" ({n_dp} DP schedulers, {sched_wall:.1f} s scheduler-wall)" if n_dp > 1 else ""
    print(f"window {wall:.1f} s wall{dp_note}, loop accounted {loop:.1f} s, idle {idle:.1f} s, "
          f"decode passes {passes:.0f} ({graphed:.0f} in a graph), tokens {pick(d, 'sglang:generation_tokens_total'):.0f}")
    print(f"{'stage':24s} {'full':>8s} {'partial':>8s} {'none':>8s} {'total s':>8s} {'share':>6s} {'ms/pass':>8s}")
    for name, v in sorted(stage.items(), key=lambda kv: -sum(kv[1].values())):
        tot = sum(v.values())
        per = 1e3 * tot / passes if passes else float("nan")
        print(f"{name:24s} {v.get('full', 0):8.2f} {v.get('partial', 0):8.2f} {v.get('none', 0):8.2f} "
              f"{tot:8.2f} {tot / sched_wall:6.1%} {per:8.3f}")
    exposed = sum(v.get("none", 0) for k, v in stage.items() if k != "idle")
    print(f"busy-loop seconds labelled none (exposed-host candidates): {exposed:.2f} s = "
          f"{1e3 * exposed / passes if passes else float('nan'):.3f} ms per decode pass")
    if not labelled and loop:
        print("note: no span is labelled full or partial: relaunch with SGLANG_ENABLE_METRICS_DEVICE_TIMER=1")
    if fwd:
        print(f"GPU inside forwards {fwd:.1f} s = {fwd / max(sched_wall - idle, 1e-9):.1%} of the non-idle wall")
        for (name, labels), v in sorted(d.items(), key=lambda kv: -kv[1]):
            if name == "sglang:forward_execution_seconds_total" and v > 0:
                print(f"    {dict(labels).get('category', '?'):22s} {v:8.2f} s")
    cpu = pick(d, "sglang:scheduler_process_cpu_seconds_total")
    print(f"scheduler process CPU {cpu / wall:.2f} cores (all its threads)", end="")
    for comp in ("tokenizer", "detokenizer"):
        c = pick(d, "sglang:process_cpu_seconds_total", component=comp)
        if c:
            print(f", {comp} {c / wall:.2f} cores", end="")
    print()


if __name__ == "__main__":
    main()
