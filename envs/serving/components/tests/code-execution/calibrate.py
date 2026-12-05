#!/usr/bin/env python3
"""Derive reference gates; python calibrate.py RUN_DIR RUN_DIR RUN_DIR.

Same lower accuracy band and reference-failure hard set as math500. No code-length
band: functionally equivalent programs can have very different lengths.
"""
import json
import math
from pathlib import Path
import statistics as st
import sys

HERE = Path(__file__).resolve().parent
R = json.loads((HERE / "reference.json").read_text())["gate_rules"]


def calibrate(dirs):
    if len(dirs) != R["reference_runs"]:
        raise ValueError(f"expected {R['reference_runs']} independent reference runs")
    if len({Path(d).resolve() for d in dirs}) != len(dirs):
        raise ValueError("reference run directories must be distinct")
    runs, wrong, ids = [], [], []
    for directory in map(Path, dirs):
        result = json.loads((directory / "result.json").read_text())
        items = json.loads((directory / "details.json").read_text())["items"]
        metrics = result["metrics"]
        if result["gate"] != 1 or metrics["completion_rate"] != 1 or not items:
            raise ValueError("reference execution or requests failed")
        if len(items) != metrics["questions"] or len({r["id"] for r in items}) != len(items):
            raise ValueError("incomplete reference items")
        accuracy = sum(r["correct"] for r in items) / len(items)
        if not math.isclose(accuracy, metrics["accuracy"], abs_tol=1e-9):
            raise ValueError("reference metrics do not match items")
        runs.append(metrics)
        wrong.append({r["id"] for r in items if not r["correct"]})
        ids.append({r["id"] for r in items})
    if any(i != ids[0] for i in ids) or len({m["signature"] for m in runs}) != 1:
        raise ValueError("reference data or settings differ")
    acc = [m["accuracy"] for m in runs]
    sd = max(st.stdev(acc), R["sigma_floor"])
    minimum = math.floor((st.mean(acc) - R["sigmas"] * sd) * 1000) / 1000
    if minimum <= 0:
        raise ValueError("reference accuracy is too low/unstable for a meaningful gate")
    hard = sorted(set.intersection(*wrong))
    cap = R["hard_set_accuracy_max"] if len(hard) >= R["hard_set_small_below"] else R["hard_set_accuracy_max_small"]
    gates = {"accuracy": {"min": minimum, "max": 1.0}, "completion_rate": {"min": 1.0},
             "hard_set_accuracy": {"max": cap}}
    return {"gates": gates, "update": {"hard_set_ids": hard, "gate_rules": {**R, "signature": runs[0]["signature"]}},
            "runs": runs,
            "method": (f"{len(runs)} reference runs. accuracy.min = mean({acc}) - {R['sigmas']} x "
                       f"stdev ({sd:.4f}, floored) = {minimum}; completion 1.0; {len(hard)} problems "
                       f"wrong in every run, hard_set_accuracy.max {cap}. "
                       "Public data; a hard set is a lookup diagnostic, not proof against cheating."),
            "reference_passes": all(a >= minimum for a in acc)}


if __name__ == "__main__":
    print(json.dumps(calibrate(sys.argv[1:]), indent=2))
