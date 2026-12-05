#!/usr/bin/env python3
"""Derive stress-longctx's gates from reference runs: the reference code of this test.

    python calibrate.py RUN_DIR [RUN_DIR ...]      # each holds a REFERENCE_RUN=1 result.json + details.json

Prints {"gates", "update", "runs", "method", "reference_passes"} as JSON, by this plugin's own rules
(reference.json "gate_rules"):

  probe_accuracy     >= min(the reference's worst run - `probe_allowance`, `probe_accuracy_cap`)
  requests_failed    <= 0     no response at all is the server's fault on any model
  requests_truncated <= 0     a background answer really cut short
  background_short_band       (workload) the share of the output floor below which a background answer counts as
                     truncated rather than tokenizer round-trip noise: the default, lowered if this model's
                     tokenizer brought the reference's own shortest answer below it, with `short_band_margin` spare
"""
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REF = json.loads((HERE / "reference.json").read_text())
R, W = REF["gate_rules"], REF["workload"]


def main(dirs):
    runs, shortest = [], None
    for d in map(Path, dirs):
        runs.append(json.loads((d / "result.json").read_text())["metrics"])
        for x in json.loads((d / "details.json").read_text())["requests"]:
            if x["role"] == "background" and x["ok"]:
                shortest = x["output_tokens"] if shortest is None else min(shortest, x["output_tokens"])
    floor = W["background_min_output_tokens"]
    band = R["short_band_default"]
    if shortest is not None and shortest < floor * band:
        band = max(0.5, math.floor((shortest / floor - R["short_band_margin"]) * 20) / 20)
    worst = min(m["probe_accuracy"] for m in runs)
    pmin = min(R["probe_accuracy_cap"], math.floor((worst - R["probe_allowance"]) * 1000) / 1000)
    gates = {"probe_accuracy": {"min": pmin}, "requests_failed": {"max": 0}, "requests_truncated": {"max": 0}}
    # The reference's truncations are re-counted against the derived band: a run passes if none of its background
    # answers fall below it (true by construction unless a request was really dropped or cut).
    below = [0] * len(runs)
    for i, d in enumerate(map(Path, dirs)):
        below[i] = sum(1 for x in json.loads((d / "details.json").read_text())["requests"]
                       if x["role"] == "background" and x["ok"] and x["output_tokens"] < floor * band)
    print(json.dumps({
        "gates": gates, "update": {"workload": {"background_short_band": band}},
        "runs": [{k: m.get(k) for k in ("probe_accuracy", "probe_partner_confusions", "requests_failed",
                                        "requests_truncated", "requests_short", "burst_wall_s")} for m in runs],
        "method": (f"{len(runs)} reference run(s). probe_accuracy.min = min(worst run {worst} - "
                   f"{R['probe_allowance']}, {R['probe_accuracy_cap']}) = {pmin}; failed and truncated requests 0; "
                   f"shortest background answer {shortest} tokens against the {floor}-token floor -> short band "
                   f"{band:.2f} (default {R['short_band_default']})."),
        "reference_passes": all(m["probe_accuracy"] >= pmin and m["requests_failed"] == 0 and b == 0
                                for m, b in zip(runs, below))},
        indent=2))


if __name__ == "__main__":
    main(sys.argv[1:])
