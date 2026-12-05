#!/usr/bin/env python3
"""Derive longctx-256k's gates from reference runs: the reference code of this test.

    python calibrate.py RUN_DIR [RUN_DIR ...]      # each holds a REFERENCE_RUN=1 result.json + details.json

Prints {"gates", "update", "runs", "method", "reference_passes"} as JSON, by this plugin's own rules
(reference.json "gate_rules"). Greedy decoding makes runs repeat, so the allowance is counted in probes, not sigmas:

  retrieval_accuracy        >= the reference's worst run less `retrieval_allowance_probes` probes
  isolation_accuracy        >= the reference's worst run less `isolation_allowance_probes` answers
  isolation_contaminations  <= 0: an answer that carries another variant's value is a cache bug on any model
  requests_failed           <= 0
"""
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
R = json.loads((HERE / "reference.json").read_text())["gate_rules"]


def main(dirs):
    runs, n_ret, n_iso = [], 0, 0
    for d in map(Path, dirs):
        runs.append(json.loads((d / "result.json").read_text())["metrics"])
        reqs = json.loads((d / "details.json").read_text())["requests"]
        n_ret = sum(1 for g in reqs if g["part"] == "retrieval")
        n_iso = sum(1 for g in reqs if g["part"] == "isolation")
    ret = min(m["retrieval_accuracy"] for m in runs)
    iso = min(m["isolation_accuracy"] for m in runs)
    rmin = max(0.0, math.floor((ret - R["retrieval_allowance_probes"] / n_ret) * 1000) / 1000)
    imin = max(0.0, math.floor((iso - R["isolation_allowance_probes"] / n_iso) * 1000) / 1000)
    gates = {"retrieval_accuracy": {"min": rmin}, "isolation_accuracy": {"min": imin},
             "isolation_contaminations": {"max": 0}, "requests_failed": {"max": 0}}
    print(json.dumps({
        "gates": gates, "update": {},
        "runs": [{k: m.get(k) for k in ("retrieval_accuracy", "retrieval_accuracy_by_length", "isolation_accuracy",
                                        "isolation_contaminations", "requests_failed")} for m in runs],
        "method": (f"{len(runs)} reference run(s), greedy. retrieval_accuracy.min = worst run {ret} less "
                   f"{R['retrieval_allowance_probes']} of {n_ret} probes = {rmin}; isolation_accuracy.min = worst run "
                   f"{iso} less {R['isolation_allowance_probes']} of {n_iso} answers = {imin}; contaminations 0; "
                   f"failed requests 0."),
        "reference_passes": all(m["retrieval_accuracy"] >= rmin and m["isolation_accuracy"] >= imin
                                and m["isolation_contaminations"] == 0 and m["requests_failed"] == 0 for m in runs)},
        indent=2))


if __name__ == "__main__":
    main(sys.argv[1:])
