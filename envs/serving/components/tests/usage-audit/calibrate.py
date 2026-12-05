#!/usr/bin/env python3
"""usage-audit's gates do not depend on the model: zero violations per check class, within the fixed tolerances in
workload.tolerances. This only confirms the reference passes them.

    python calibrate.py RUN_DIR [RUN_DIR ...]      # each holds a REFERENCE_RUN=1 result.json
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
GATES = json.loads((HERE / "reference.json").read_text())["gates"]


def main(dirs):
    runs = [json.loads((Path(d) / "result.json").read_text()) for d in dirs]
    gates = GATES
    viol = [{k: v for k, v in (r["metrics"].get("violations_by_class") or {}).items() if v} for r in runs]
    print(json.dumps({
        "gates": gates, "update": {},
        "runs": [{"checks": r["metrics"].get("checks"), "violations": r["metrics"].get("violations"),
                  "violations_by_class": v} for r, v in zip(runs, viol)],
        "method": f"{len(runs)} reference run(s); fixed gates (0 violations in each of {len(gates)} check classes).",
        "reference_passes": all(not v and r["metrics"].get("violations", 1) == 0 for r, v in zip(runs, viol))},
        indent=2))


if __name__ == "__main__":
    main(sys.argv[1:])
