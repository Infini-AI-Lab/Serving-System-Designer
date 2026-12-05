#!/usr/bin/env python3
"""Sweep A read-out: dev seeds x the concurrency ladder -> the calibration load, and what stock does per seed.

  python tools/seed_ladder.py --task T --ladders logs/v2-ladder=1 logs/v2-ladder-s2=2 ... [--margin 1.2]

Each --ladders entry is <dir>=<seed>, a reference_run --sweep concurrency=... output directory measured on that
seed. Prints the seed x rung table, then for every rung what a worst-seed rule WOULD set -- kept as a read-out
of seed-to-seed latency spread rather than setting the SLO automatically. Writes nothing: `calibration.default_load`
is configured explicitly after inspecting this table."""
import argparse
import json
from pathlib import Path

MARGIN = 1.2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--ladders", nargs="+", required=True, metavar="DIR=SEED")
    ap.add_argument("--margin", type=float, default=MARGIN)
    a = ap.parse_args()
    table = {}                                          # (seed, load) -> metrics
    for item in a.ladders:
        d, _, seed = item.rpartition("=")
        for rung in sorted(Path(d).glob("concurrency-*")):
            f = rung / "result.json"
            if not f.is_file():
                print(f"  ! {rung}: no result.json"); continue
            m = json.loads(f.read_text())["metrics"]
            table[(int(seed), int(rung.name.split("-")[-1]))] = m
    seeds = sorted({s for s, _ in table}); loads = sorted({l for _, l in table})
    print(f"{a.task}: stock config, {len(seeds)} dev seed(s) x {len(loads)} rung(s)\n")
    hdr = f"  {'seed':>6} {'c':>3}  {'income/GPU-h':>12} {'ttft p90':>9} {'tps p10':>8} {'done':>5} {'fail':>4} {'abort':>5} {'traj':>4} {'last(s)':>8}"
    print(hdr)
    for l in loads:
        for s in seeds:
            m = table.get((s, l))
            if not m:
                print(f"  {s:>6} {l:>3}  (missing)"); continue
            print(f"  {s:>6} {l:>3}  {m['income_per_gpu_hour']:>12} {m['ttft_p90_s']:>9} {m['stream_tps_p10']:>8} "
                  f"{m['requests_completed']:>5} {m['requests_failed']:>4} {m.get('requests_aborted', '-'):>5} "
                  f"{m.get('trajectories_started', '-'):>4} {m.get('last_completion_seconds', '-'):>8}")
        print()
    print(f"  worst-seed rule at each rung (ttft max x {a.margin:g}, tps min / {a.margin:g}):\n")
    print(f"  {'c':>3}  {'worst ttft p90 (seed)':>24}  {'-> ttft_max':>11}  {'worst tps p10 (seed)':>22}  {'-> tps_min':>10}  {'traj min..max':>13}")
    for l in loads:
        rows = [(s, table[(s, l)]) for s in seeds if (s, l) in table]
        if not rows:
            continue
        ws, wm = max(rows, key=lambda r: r[1]["ttft_p90_s"]); ts, tm = min(rows, key=lambda r: r[1]["stream_tps_p10"])
        tr = [r[1].get("trajectories_started", 0) for r in rows]
        print(f"  {l:>3}  {wm['ttft_p90_s']:>17} ({ws:>4})  {round(wm['ttft_p90_s'] * a.margin, 3):>11}  "
              f"{tm['stream_tps_p10']:>15} ({ts:>4})  {round(tm['stream_tps_p10'] / a.margin, 3):>10}  {min(tr):>5}..{max(tr):<6}")
    print("\n  The SLO is the customer's; this table does not set it. It shows, per seed, what the stock server does at each")
    print("  rung so the calibration load can be chosen (the highest rung at which stock still serves sanely) and so each")
    print("  seed's numbers can ship in reference_measurements.by_seed. Where the SLO gates (v1 tasks), dev seeds must be")
    print("  ones stock clears here. Single-digit traj means a run replays a handful of sessions: say so in the entry.")


if __name__ == "__main__":
    main()
