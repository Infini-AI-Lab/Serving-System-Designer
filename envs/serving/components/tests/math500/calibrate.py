#!/usr/bin/env python3
"""Derive math500's gates from reference runs: the reference code of this test.

    python calibrate.py RUN_DIR [RUN_DIR ...]      # each holds a REFERENCE_RUN=1 result.json + details.json

Prints {"gates", "update", "runs", "method", "reference_passes"} as JSON. The rules are this plugin's own
(reference.json "gate_rules"), so the same test calibrates itself on any model and any hardware:

  accuracy            >= mean - sigmas x stdev (stdev floored), <= 1.0
  mean_output_tokens  within +-band of the mean
  hard_set_ids        the problems the reference got wrong in EVERY run; hard_set_accuracy <= a cap well above the
                      reference's 0 and well below a lookup (a looser cap when the set is small)
  completion_rate     1.0
"""
import json
import math
import statistics as st
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
R = json.loads((HERE / "reference.json").read_text())["gate_rules"]


def main(dirs):
    runs, wrong = [], []
    for d in map(Path, dirs):
        res = json.loads((d / "result.json").read_text())
        items = json.loads((d / "details.json").read_text())["items"]
        runs.append(res["metrics"])
        wrong.append({it["id"] for it in items if not it["correct"]})
    acc = [m["accuracy"] for m in runs]
    mot = [m["mean_output_tokens"] for m in runs]
    sd = max(st.stdev(acc) if len(acc) > 1 else 0.0, R["sigma_floor"])
    amin = math.floor((st.mean(acc) - R["sigmas"] * sd) * 1000) / 1000
    lo, hi = round(st.mean(mot) * (1 - R["output_tokens_band"])), round(st.mean(mot) * (1 + R["output_tokens_band"]))
    hard = sorted(set.intersection(*wrong)) if wrong else []
    cap = R["hard_set_accuracy_max"] if len(hard) >= R["hard_set_small_below"] else R["hard_set_accuracy_max_small"]
    gates = {"accuracy": {"min": amin, "max": 1.0}, "mean_output_tokens": {"min": lo, "max": hi},
             "hard_set_accuracy": {"max": cap}, "completion_rate": {"min": 1.0}}
    passes = all(amin <= a <= 1.0 and lo <= t <= hi and m["completion_rate"] >= 1.0
                 for a, t, m in zip(acc, mot, runs))
    print(json.dumps({
        "gates": gates, "update": {"hard_set_ids": hard},
        "runs": [{k: m.get(k) for k in ("accuracy", "mean_output_tokens", "completion_rate", "hit_max_tokens")}
                 for m in runs],
        "method": (f"{len(runs)} reference run(s). accuracy.min = mean({acc}) - {R['sigmas']} x stdev (stdev "
                   f"{sd:.4f} after the {R['sigma_floor']} floor) = {amin}; mean_output_tokens = mean({mot}) "
                   f"+-{R['output_tokens_band']:.0%} -> [{lo}, {hi}]; hard set = the {len(hard)} problems wrong in "
                   f"every run, hard_set_accuracy.max {cap}; completion_rate 1.0."),
        "reference_passes": passes}, indent=2))


if __name__ == "__main__":
    main(sys.argv[1:])
