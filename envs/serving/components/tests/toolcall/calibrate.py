#!/usr/bin/env python3
"""Derive toolcall's gates from reference runs: the reference code of this test.

    python calibrate.py RUN_DIR [RUN_DIR ...]      # each holds a REFERENCE_RUN=1 result.json

Prints {"gates", "update", "runs", "method", "reference_passes"} as JSON, by this plugin's own rules
(reference.json "gate_rules"): accuracy and parse_rate >= mean - sigmas x stdev (stdev floored); completion 1.0.
"""
import json
import math
import statistics as st
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
R = json.loads((HERE / "reference.json").read_text())["gate_rules"]


def band(xs):
    sd = max(st.stdev(xs) if len(xs) > 1 else 0.0, R["sigma_floor"])
    return math.floor((st.mean(xs) - R["sigmas"] * sd) * 1000) / 1000, sd


def main(dirs):
    runs = [json.loads((Path(d) / "result.json").read_text())["metrics"] for d in dirs]
    acc, pr = [m["accuracy"] for m in runs], [m["parse_rate"] for m in runs]
    amin, sa = band(acc)
    pmin, sp = band(pr)
    if amin <= 0 or pmin <= 0:
        raise ValueError("reference accuracy or parsing rate is too low for a meaningful gate")
    gates = {"accuracy": {"min": amin}, "parse_rate": {"min": pmin}, "completion_rate": {"min": 1.0}}
    print(json.dumps({
        "gates": gates, "update": {},
        "runs": [{k: m.get(k) for k in ("accuracy", "accuracy_by_category", "parse_rate", "completion_rate")}
                 for m in runs],
        "method": (f"{len(runs)} reference run(s) of all {runs[0].get('questions')} questions. accuracy.min = mean({acc}) "
                   f"- {R['sigmas']} x stdev ({sa:.4f} after the {R['sigma_floor']} floor) = {amin}; parse_rate.min = "
                   f"mean({pr}) - {R['sigmas']} x stdev ({sp:.4f}) = {pmin}; completion_rate 1.0."),
        "reference_passes": all(a >= amin and p >= pmin and m["completion_rate"] >= 1.0 for a, p, m in zip(acc, pr, runs))},
        indent=2))


if __name__ == "__main__":
    main(sys.argv[1:])
