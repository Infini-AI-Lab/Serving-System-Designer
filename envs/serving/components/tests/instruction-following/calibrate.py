#!/usr/bin/env python3
"""Derive instruction-following's gates from reference runs.

    python calibrate.py RUN_DIR RUN_DIR RUN_DIR
"""
import json
import math
import statistics as st
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
R = json.loads((HERE / "reference.json").read_text())["gate_rules"]


def main(dirs):
    paths = [Path(d).resolve() for d in dirs]
    if len(paths) != R["reference_runs"] or len(set(paths)) != len(paths):
        raise ValueError(f"expected {R['reference_runs']} distinct reference run directories")
    results = [json.loads((path / "result.json").read_text()) for path in paths]
    if any(result["gate"] != 1 or result["metrics"]["completion_rate"] != 1.0 for result in results):
        raise ValueError("reference run did not complete")
    runs = [result["metrics"] for result in results]
    accuracy = [run["prompt_accuracy"] for run in runs]
    sd = max(st.stdev(accuracy), R["sigma_floor"])
    minimum = math.floor((st.mean(accuracy) - R["sigmas"] * sd) * 1000) / 1000
    if minimum <= 0:
        raise ValueError("reference prompt accuracy is too low or unstable for a meaningful gate")
    print(json.dumps({
        "gates": {"prompt_accuracy": {"min": minimum}, "completion_rate": {"min": 1.0}},
        "update": {},
        "runs": runs,
        "method": (f"{len(runs)} reference runs. prompt_accuracy.min = mean({accuracy}) - "
                   f"{R['sigmas']} x stdev ({sd:.4f}, floored) = {minimum}; completion_rate 1.0."),
        "reference_passes": all(value >= minimum for value in accuracy),
    }, indent=2))


if __name__ == "__main__":
    main(sys.argv[1:])
