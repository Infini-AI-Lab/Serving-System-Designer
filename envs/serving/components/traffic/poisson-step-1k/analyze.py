#!/usr/bin/env python3
"""Read saved step-traffic results and write tables and optional matplotlib figures to a NEW directory.

  python analyze.py --run step=/path/to/step --run control=/path/to/control --out /tmp/step-analysis
  python analyze.py --run step=/path/to/step --out /tmp/step-tables --tables-only

Inputs are never modified. Tables use only the standard library; plots additionally require matplotlib.
Latency windows group requests by scheduled arrival, including their later completions. They are retrospective
cohort statistics, not the latency of requests completing in that window. Recovery pass/fail is not inferred.
"""
import argparse
from bisect import bisect_left, bisect_right
import csv
import json
import math
from pathlib import Path
import statistics


def percentile(values, p):
    if not values:
        return None
    values = sorted(values)
    k = (len(values) - 1) * p / 100
    lo, hi = int(k), min(int(k) + 1, len(values) - 1)
    return values[lo] + (values[hi] - values[lo]) * (k - lo)


def finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def load_run(label, directory):
    result = json.loads((directory / "result.json").read_text())
    details = json.loads((directory / "details.json").read_text())
    metrics, records = result["metrics"], details["records"]
    duration = metrics["duration_s"]
    if not finite(duration) or duration <= 0 or not records:
        raise ValueError(f"{label}: positive duration and nonempty request records required")
    origins = []
    for r in records:
        if not all(finite(r.get(k)) for k in ("arrival_s", "t_arrival", "t_done")):
            raise ValueError(f"{label}: invalid request timing")
        if r["t_done"] < r["t_arrival"]:
            raise ValueError(f"{label}: request ended before its arrival")
        origins.append(r["t_arrival"] - r["arrival_s"])
    # The plugin stores absolute monotonic times but rounds arrival_s to milliseconds. Recover t0 with <=0.5 ms
    # uncertainty; never compare absolute monotonic timestamps across separate runs or hosts.
    t0 = statistics.median(origins)
    if max(origins) - min(origins) > 0.0011:
        raise ValueError(f"{label}: inconsistent time origins")
    schedule = list(metrics["phases"].values())
    schedule.sort(key=lambda p: p["start_s"])
    if not schedule or abs(schedule[0]["start_s"]) > 1e-6:
        raise ValueError(f"{label}: phase schedule must begin at zero")
    previous = 0
    for p in schedule:
        if not all(finite(p.get(k)) for k in ("start_s", "end_s", "request_rate")):
            raise ValueError(f"{label}: invalid phase schedule")
        if abs(p["start_s"] - previous) > 1e-6 or p["end_s"] <= p["start_s"] or p["request_rate"] <= 0:
            raise ValueError(f"{label}: phases must be contiguous with positive rates")
        previous = p["end_s"]
    if abs(previous - duration) > 1e-6:
        raise ValueError(f"{label}: phase schedule does not cover the arrival window")
    return {"label": label, "directory": str(directory.resolve()), "result": result, "details": details,
            "records": records, "t0": t0, "duration": duration, "schedule": schedule,
            "arrivals": sorted(r["t_arrival"] - t0 for r in records),
            "ends": sorted(r["t_done"] - t0 for r in records)}


def cohort_metrics(records):
    ok = [r for r in records if r.get("ok")]
    ttft = [r["t_first"] - r["t_arrival"] for r in ok if finite(r.get("t_first"))]
    e2e = [r["t_done"] - r["t_arrival"] for r in ok]
    return {"arrived": len(records), "completed": len(ok),
            "failed": sum(not r.get("ok") and not r.get("aborted") for r in records),
            "aborted": sum(bool(r.get("aborted")) for r in records),
            "completion_rate": len(ok) / len(records) if records else None,
            "ttft_samples": len(ttft), "ttft_p90_s": percentile(ttft, 90),
            "e2e_p90_s": percentile(e2e, 90)}


def cohort(run, start, end):
    return [r for r in run["records"] if start <= r["arrival_s"] < end]


def outstanding(run, boundary):
    return bisect_left(run["arrivals"], boundary) - bisect_right(run["ends"], boundary)


def tables(run, window, tail, min_samples):
    label, duration = run["label"], run["duration"]
    metrics = run["result"]["metrics"]
    tail_start = max(0, duration - tail)
    late = cohort_metrics(cohort(run, tail_start, duration))
    summary = {"run": label, "seed": metrics.get("seed"), "gate": run["result"]["gate"],
               "duration_s": duration, "income_per_gpu_hour": metrics.get("income_per_gpu_hour"),
               **cohort_metrics(run["records"]), "tail_start_s": tail_start,
               "tail_end_s": duration, "tail_arrived": late["arrived"],
               "tail_ttft_samples": late["ttft_samples"], "tail_ttft_p90_s": late["ttft_p90_s"],
               "tail_e2e_p90_s": late["e2e_p90_s"],
               "tail_low_sample": late["ttft_samples"] < min_samples}
    phases = []
    for p in run["schedule"]:
        phases.append({"run": label, "phase": p["name"], "start_s": p["start_s"], "end_s": p["end_s"],
                       "configured_rate": p["request_rate"],
                       **cohort_metrics(cohort(run, p["start_s"], p["end_s"])),
                       "outstanding_at_end": outstanding(run, p["end_s"])})
    horizon = max(duration, max(run["ends"]))
    windows = []
    successful_ends = sorted(r["t_done"] - run["t0"] for r in run["records"] if r.get("ok"))
    for i in range(math.ceil(horizon / window)):
        start, end = i * window, min((i + 1) * window, horizon)
        c = cohort_metrics(cohort(run, start, end))
        target = sum(max(0, min(end, p["end_s"]) - max(start, p["start_s"])) * p["request_rate"]
                     for p in run["schedule"]) / (end - start)
        completed = bisect_left(successful_ends, end) - bisect_left(successful_ends, start)
        # Include the final event at the observation horizon in the last completion bin.
        if i == math.ceil(horizon / window) - 1:
            completed += bisect_right(successful_ends, end) - bisect_left(successful_ends, end)
        windows.append({"run": label, "start_s": start, "end_s": end,
                        "configured_rate": target, "arrival_rate": c["arrived"] / (end - start),
                        "completion_event_rate": completed / (end - start), **c,
                        "low_sample": c["ttft_samples"] < min_samples,
                        "outstanding_at_end": max(0, outstanding(run, end))})
    return summary, phases, windows


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_run(run, windows, out, min_samples):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 1, figsize=(9, 8), sharex=True, constrained_layout=True)
    midpoint = [(w["start_s"] + w["end_s"]) / 2 for w in windows]
    for key, title in (("arrival_rate", "Observed arrivals"), ("completion_event_rate", "Completions")):
        axes[0].plot(midpoint, [w[key] for w in windows], marker=".", label=title)
    for p in run["schedule"]:
        axes[0].plot([p["start_s"], p["end_s"]], [p["request_rate"]] * 2, color="black",
                     linestyle="--", label="Configured arrivals" if p is run["schedule"][0] else None)
    axes[0].set_ylabel("Requests / s")
    for key, title in (("ttft_p90_s", "TTFT p90"), ("e2e_p90_s", "E2E p90")):
        # Sparse estimates are retained in CSV but omitted from plots to avoid misleading lines.
        values = [w[key] if not w["low_sample"] else None for w in windows]
        axes[1].plot(midpoint, values, marker=".", label=title)
    axes[1].set_ylabel("Arrival-cohort latency (s)")
    axes[1].set_title(f"Latency shown only for windows with >= {min_samples} first-token samples", fontsize=9)
    # Exact request-end events provide a backlog curve, not merely three boundary snapshots.
    events = {}
    for t in run["arrivals"]:
        events[t] = events.get(t, 0) + 1
    for t in run["ends"]:
        events[t] = events.get(t, 0) - 1
    times, counts, count = [0], [0], 0
    for t, delta in sorted(events.items()):
        count += delta
        times.append(t)
        counts.append(count)
    axes[2].step(times, counts, where="post", label="Outstanding (includes client waiting)")
    axes[2].set_ylabel("Requests")
    axes[2].set_xlabel("Seconds since arrival window began; drain included")
    for ax in axes:
        for p in run["schedule"][1:]:
            ax.axvline(p["start_s"], color="0.7", linewidth=0.8)
        ax.axvline(run["duration"], color="0.4", linestyle=":", linewidth=1)
        ax.grid(alpha=0.2)
        ax.legend(loc="best", fontsize=8)
    fig.suptitle(run["label"])
    fig.savefig(out / f"{run['label']}-timeline.png", dpi=180)
    fig.savefig(out / f"{run['label']}-timeline.pdf")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", action="append", required=True, metavar="LABEL=DIRECTORY")
    ap.add_argument("--out", type=Path, required=True, help="new output directory; existing paths are refused")
    ap.add_argument("--window-s", type=float, default=60)
    ap.add_argument("--tail-s", type=float, default=120)
    ap.add_argument("--min-samples", type=int, default=10, help="flag sparse windows; not a statistical guarantee")
    ap.add_argument("--tables-only", action="store_true", help="no matplotlib required")
    args = ap.parse_args()
    if not all(math.isfinite(v) and v > 0 for v in (args.window_s, args.tail_s)) or args.min_samples < 1:
        ap.error("window/tail sizes and minimum sample count must be positive")
    if args.out.exists():
        ap.error("output directory already exists; choose a new path")
    runs, labels = [], set()
    for value in args.run:
        label, sep, directory = value.partition("=")
        if not sep or not label or not all(c.isascii() and (c.isalnum() or c in "-_") for c in label):
            ap.error("each run needs LABEL=DIRECTORY; labels allow ASCII letters, digits, hyphens and underscores")
        if label in labels:
            ap.error(f"duplicate label: {label}")
        labels.add(label)
        runs.append(load_run(label, Path(directory)))
    if not args.tables_only:
        try:
            import matplotlib  # noqa: F401
        except ImportError:
            ap.error("install matplotlib in your analysis environment or use --tables-only")
    computed = [tables(r, args.window_s, args.tail_s, args.min_samples) for r in runs]
    args.out.mkdir(parents=True, exist_ok=False)
    write_csv(args.out / "summary.csv", [t[0] for t in computed])
    write_csv(args.out / "phases.csv", [row for t in computed for row in t[1]])
    write_csv(args.out / "windows.csv", [row for t in computed for row in t[2]])
    report = {"window_s": args.window_s, "tail_s": args.tail_s, "min_samples": args.min_samples,
              "time_origin": "median(t_arrival - rounded arrival_s), approximately 0.5 ms uncertainty",
              "latency": "successful request cohorts grouped by scheduled arrival; later completions included",
              "recovery_gate": "none; no pass/fail thresholds added by this analysis",
              "runs": [{"source": r["directory"], "summary": t[0], "checks": r["details"].get("checks", {}),
                        "run_config": r["details"]["run"], "slo": r["details"].get("slo", {})}
                       for r, t in zip(runs, computed)]}
    (args.out / "analysis.json").write_text(json.dumps(report, indent=2) + "\n")
    lines = ["# Step traffic analysis", "", "| Run | Gate | Completed / arrived | Tail TTFT p90 (s) | Tail E2E p90 (s) |",
             "|---|---|---|---|---|"]
    def number(v):
        return f"{v:.3f}" if v is not None else "n/a"
    for summary, _, _ in computed:
        s = summary
        lines.append(f"| {s['run']} | {s['gate']} | {s['completed']} / {s['arrived']} | "
                     f"{number(s['tail_ttft_p90_s'])} | {number(s['tail_e2e_p90_s'])} |")
    lines.extend(["", f"Tail = last {args.tail_s:g} seconds of arrivals (clipped to each run's duration).",
                  "Latency uses successful requests only; inspect failure counts alongside it.",
                  "Sparse windows are flagged in CSV; plots omit their latency estimates.",
                  "Outstanding counts include client waiting; retained KV cache is not measured.",
                  "Compare runs only after reviewing GPU, launch, cache, request mix and seed conditions.",
                  "This analysis does not calculate a recovery deadline or change the original gate.", ""])
    (args.out / "summary.md").write_text("\n".join(lines))
    if not args.tables_only:
        for run, (_, _, windows) in zip(runs, computed):
            plot_run(run, windows, args.out, args.min_samples)
    print(f"Wrote analysis for {len(runs)} run(s) to {args.out}")


if __name__ == "__main__":
    main()
