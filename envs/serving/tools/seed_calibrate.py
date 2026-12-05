#!/usr/bin/env python3
"""Turn a seed sweep into SLO thresholds, and write the per-seed measurements into the entry.

  # measure (one sandbox per seed, in parallel), then calibrate from what came back
  python tools/reference_run.py --task T traffic --sweep seed=1,2,3,4 --set concurrency=1 --out logs/sweepA
  python tools/seed_calibrate.py --task T --sweep logs/sweepA --load 1            # report only
  python tools/seed_calibrate.py --task T --sweep logs/sweepA --load 1 --write    # + update the entry

The rule, and why it is this rule:

  ttft_max = max over dev seeds (stock p90) x MARGIN
  tps_min  = min over dev seeds (stock p10) / MARGIN

The worst case is taken over SEEDS, at ONE load -- the load the reference is expected to serve. Not over
loads: stock p90 on the 9B is 1.246 s at c=1 and 352.5 s at c=8, so a max-over-loads threshold lands near
423 s and nothing could ever fail it. The threshold is a property of the operating point.

The point of the margin is that the stock server clears the SLO on every seed the gate is applied to. An
agent that changes nothing then cannot fail, on any draw -- which is what makes a gate a floor rather than
a lottery. It does not make the gate loose: the agent is held to the same number at whatever load it picks,
and on this traffic c=2 costs stock an 87x worse p90.
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ENV = HERE.parent
sys.path.insert(0, str(ENV))

import schema        # noqa: E402
import task_store    # noqa: E402

MARGIN = 1.2         # headroom over the worst seed, both directions


def read_sweep(sweep_dir):
    """{seed: metrics} from a reference_run --sweep output directory."""
    out = {}
    for d in sorted(Path(sweep_dir).glob("seed-*")):
        f = d / "result.json"
        if not f.is_file():
            print(f"  ! {d.name}: no result.json (the run did not finish)", file=sys.stderr)
            continue
        m = (json.loads(f.read_text()).get("metrics") or {})
        seed = m.get("seed")
        if seed is None:                       # fallback when metrics omit the seed field
            seed = int(d.name.split("-")[-1])
        out[int(seed)] = m
    return out


def thresholds(by_seed, slo):
    """The calibrated bound for each SLO metric, from the worst seed."""
    out = {}
    for name, rule in slo.items():
        p = rule["percentile"]
        vals = {s: m.get(f"{name.replace('_s', '_p' + str(p) + '_s')}")
                or m.get(f"{name}_p{p}") or m.get(f"{name.rsplit('_', 1)[0]}_p{p}_s")
                for s, m in by_seed.items()}
        # the plugins report ttft_p90_s / stream_tps_p10 / tpot_p90_s
        key = {"ttft_s": f"ttft_p{p}_s", "stream_tokens_per_s": f"stream_tps_p{p}",
               "tpot_s": f"tpot_p{p}_s"}.get(name)
        if key:
            vals = {s: m.get(key) for s, m in by_seed.items()}
        vals = {s: v for s, v in vals.items() if v is not None}
        if not vals:
            out[name] = {"error": f"no seed reported {name} p{p}"}
            continue
        if "max" in rule:
            worst = max(vals.values())
            out[name] = {"worst_seed": max(vals, key=vals.get), "worst": worst,
                         "calibrated": round(worst * MARGIN, 3), "current": rule.get("max"), "bound": "max"}
        else:
            worst = min(vals.values())
            out[name] = {"worst_seed": min(vals, key=vals.get), "worst": worst,
                         "calibrated": round(worst / MARGIN, 3), "current": rule.get("min"), "bound": "min"}
        out[name]["per_seed"] = vals
    return out


def as_rung(m):
    """One sweep result in the entry's RUNG shape, raw measurements only."""
    r = {k: m[k] for k in ("income_per_gpu_hour", "requests_completed", "input_tokens", "output_tokens",
                           "served_seconds") if k in m}
    for k in ("requests_failed", "completion_rate", "cached_tokens_reported", "probes_checked",
              "probe_pass_fraction", "probe_mean_leading_match"):
        if k in m:
            r[k] = m[k]
    # Percentile keys use the "p90" format matching `by_concurrency`, `task_check`, and `summarize_acceptance`.
    r["ttft_s"] = {p: m[f"ttft_{p}_s"] for p in ("p50", "p90", "p99") if f"ttft_{p}_s" in m}
    if "stream_tps_p10" in m:
        r["stream_tokens_per_s"] = {p: m[f"stream_tps_{p}"] for p in ("p10", "p50", "p90")
                                    if f"stream_tps_{p}" in m}
    if "tpot_p90_s" in m:
        r["tpot_s"] = {p: m[f"tpot_{p}_s"] for p in ("p50", "p90", "p99") if f"tpot_{p}_s" in m}
    return {k: v for k, v in r.items() if v not in ({}, None)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--sweep", required=True, help="a reference_run --sweep output directory")
    ap.add_argument("--load", required=True, help="the load every seed was measured at")
    ap.add_argument("--write", action="store_true",
                    help="write by_seed + calibration.dev_seeds into the entry under build/tasks/")
    args = ap.parse_args()

    import tomllib
    entry = task_store.dataset_dir(args.task)
    tk = tomllib.load(open(entry / "task.toml", "rb"))
    traffic, slo = tk["traffic"], tk.get("slo") or {}
    by_seed = read_sweep(args.sweep)
    if not by_seed:
        sys.exit(f"no results under {args.sweep}")

    print(f"{args.task}: stock config at load {args.load}, {len(by_seed)} seed(s)\n")
    print(f"  {'seed':>10}  {'income/GPU-h':>12}  {'ttft p90':>9}  {'tps p10':>8}  {'done':>5}  {'failed':>6}")
    for s in sorted(by_seed):
        m = by_seed[s]
        print(f"  {s:>10}  {m.get('income_per_gpu_hour'):>12}  {m.get('ttft_p90_s'):>9}  "
              f"{m.get('stream_tps_p10'):>8}  {m.get('requests_completed'):>5}  {m.get('requests_failed'):>6}")
    inc = [m.get("income_per_gpu_hour") for m in by_seed.values() if m.get("income_per_gpu_hour")]
    if len(inc) > 1:
        print(f"\n  income spread across seeds: {min(inc)} .. {max(inc)}  "
              f"({(max(inc) - min(inc)) / min(inc):+.1%} of the lowest)")

    print(f"\n  thresholds, worst seed x {MARGIN} (max) or / {MARGIN} (min):\n")
    th = thresholds(by_seed, slo)
    for name, t in th.items():
        if "error" in t:
            print(f"    {name:22s} {t['error']}")
            continue
        verdict = "unchanged" if t["current"] == t["calibrated"] else \
                  ("LOOSER" if (t["bound"] == "max") == (t["calibrated"] > t["current"]) else "TIGHTER")
        print(f"    {name:22s} worst {t['worst']} (seed {t['worst_seed']})  ->  "
              f"{t['bound']} {t['calibrated']}   current {t['current']}   {verdict}")

    if args.write:
        local = ENV / "build" / "tasks" / args.task
        f = local / "traffic" / traffic / "reference.json"
        d = json.loads(f.read_text())
        rm = d.setdefault("reference_measurements", {})
        rm["by_seed"] = {str(s): as_rung(by_seed[s]) for s in sorted(by_seed)}
        rm["by_seed_load"] = args.load
        d.setdefault("calibration", {})["dev_seeds"] = sorted(by_seed)
        f.write_text(json.dumps(d, indent=2) + "\n")
        print(f"\n  wrote by_seed ({len(by_seed)} seeds) and calibration.dev_seeds into {f}")
        print(f"  thresholds are NOT written: put them in task.toml [slo] yourself, after reading the table.")


if __name__ == "__main__":
    main()
