#!/usr/bin/env python3
"""Is every task in the dataset calibrated to the same standard?

Not "do all tasks have the same numbers" -- they must not, the numbers belong to different machines. This
asks whether each task has had the same WORK done to it: a grader-seed baseline measured rather than copied,
enough repeats behind every band, and a faithfulness gate whose thresholds were checked against that task's
own reference rather than inherited.

    python3 tools/symmetry.py [--from-dataset]
"""
import argparse, json, sys, tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parent
ENV = HERE.parent
sys.path.insert(0, str(ENV))

import schema  # noqa: E402  (after sys.path)

MIN_RUNS = 3          # a band from fewer runs is a band from luck


def row(entry, task):
    tk = tomllib.load(open(entry / "task.toml", "rb"))
    traffic, tests = tk["traffic"], tk.get("tests", [])
    dev = json.loads((entry / "traffic" / traffic / "reference.json").read_text())
    gp = entry / "grader" / "traffic" / traffic / "reference.json"
    g = json.loads(gp.read_text()) if gp.is_file() else {}

    def rungs(d):
        rm = d.get("reference_measurements") or {}
        return rm.get("by_concurrency") or rm.get("by_request_rate") or {}

    gr, dr = rungs(g), rungs(dev)
    shared = sorted(set(gr) & set(dr))
    measured = bool(gr) and not (shared and all(
        gr[k].get("income_per_gpu_hour") == dr[k].get("income_per_gpu_hour") for k in shared))
    faith = (dev.get("gates") or {}).get("faithfulness")
    # Evidence for the gate: the reference's own pass fraction on the grader probes, from the grader rung.
    ev = next((v.get("probe_pass_fraction") for v in gr.values() if v.get("probe_pass_fraction") is not None), None)
    runs = {}
    for t in tests:
        c = json.loads((entry / "tests" / t / "reference.json").read_text()).get("calibration", {})
        runs[t] = len(c.get("runs", []))
    # Seed calibration: how many seeds this entry declares, and how many it actually measured. A task that
    # declares four dev seeds and measured one has had a different amount of work done to it than a task
    # that measured four -- which is the whole question this tool asks.
    dev_seeds = schema.seeds(dev, "dev")
    grader_seeds = schema.seeds(g, "grader") if g else []
    by_seed = ((dev.get("reference_measurements") or {}).get("by_seed") or {})
    return {"task": task, "grader_baseline": measured, "grader_loads": sorted(gr),
            "dev_seeds": dev_seeds, "grader_seeds": grader_seeds,
            "seeds_measured": sorted(int(k) for k in by_seed),
            "faithfulness": bool(faith), "ref_pass_fraction": ev,
            "test_runs": runs, "probes_dev": len((dev.get("faithfulness") or {}).get("probes") or []),
            "probes_grader": len((g.get("faithfulness") or {}).get("probes") or [])}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--from-dataset", action="store_true")
    args = ap.parse_args()
    tasks = sorted(p.name for p in (ENV / "tasks").iterdir() if (p / "task.toml").exists())
    rows, bad = [], []
    for t in tasks:
        if args.from_dataset:
            import task_store
            entry = task_store.fetch(t)
        else:
            entry = ENV / "build" / "tasks" / t
            if not entry.is_dir():
                sys.exit(f"{entry} missing -- build it first")
        rows.append(row(entry, t))
    print(f"{'task':32s} {'grader base':12s} {'seeds d/g':10s} {'measured':9s} {'probes d/g':11s} "
          f"{'faith':6s} {'ref pass':9s} test runs")
    for r in rows:
        runs = " ".join(f"{k}={v}" for k, v in r["test_runs"].items())
        seeds = f"{len(r['dev_seeds'])}/{len(r['grader_seeds'])}"
        meas = f"{len(r['seeds_measured'])}" if r["seeds_measured"] else "-"
        print(f"{r['task']:32s} {('yes @' + ','.join(r['grader_loads'])) if r['grader_baseline'] else 'NO':12s} "
              f"{seeds:10s} {meas:9s} "
              f"{r['probes_dev']}/{r['probes_grader']:<8} {'on' if r['faithfulness'] else 'off':6s} "
              f"{str(r['ref_pass_fraction']):9s} {runs}")
        if not r["grader_baseline"]:
            bad.append(f"{r['task']}: no grader-seed baseline measured")
        unmeasured = [x for x in r["dev_seeds"] if x not in r["seeds_measured"]]
        if len(r["dev_seeds"]) > 1 and unmeasured:
            bad.append(f"{r['task']}: declares dev seeds {r['dev_seeds']} but never measured {unmeasured}")
        for k, v in r["test_runs"].items():
            if v < MIN_RUNS:
                bad.append(f"{r['task']}: {k} calibrated from {v} run(s), want {MIN_RUNS}")
        if r["faithfulness"] and r["ref_pass_fraction"] is None:
            bad.append(f"{r['task']}: faithfulness gates on, but the reference's own pass fraction was never measured")
        if r["faithfulness"] and r["ref_pass_fraction"] is not None and r["ref_pass_fraction"] < 0.75:
            bad.append(f"{r['task']}: faithfulness on, but the reference itself only passes "
                       f"{r['ref_pass_fraction']} of its own probes")
    print()
    if bad:
        print(f"ASYMMETRIC — {len(bad)}:")
        for b in bad:
            print("  " + b)
        sys.exit(1)
    print(f"all {len(rows)} tasks calibrated to the same standard")


if __name__ == "__main__":
    main()
