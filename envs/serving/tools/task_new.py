#!/usr/bin/env python3
"""Start a new task from a template, and print exactly what still has to be measured.

Scaffolding from a template leaves explicit placeholders where task-specific measurements are required, and
`tools/task_check.py` rejects the entry until every calibration artifact is populated.

    python3 tools/task_new.py --task qwen4-70b-h200-agentx \\
        --model qwen4-70b --hardware modal-h200 --traffic agentx-cc-256k-v2 --tests math500 stress-longctx

Writes tasks/<id>/task.toml and prints the measurement plan. Nothing is pushed until it is measured, built
and checked.
"""
import argparse
import sys
import tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parent
ENV_DIR = HERE.parent
COMPONENTS = ENV_DIR / "components"
TASKS = ENV_DIR / "tasks"

TEMPLATE = """\
# {task}: serve {model_name} on {gpu_desc} for the `{traffic}` workload.
#
# The four lines below are the whole recipe. Everything else about this task -- the reference ladder, the
# faithfulness probes, the test bands -- is measured on this hardware and lives in the dataset entry, not
# here. Build and push it with tools/task_build.py once the measurements exist.
model = "{model}"
hardware = "{hardware}"
traffic = "{traffic}"
tests = [{tests}]
hours = {hours}

# Set both limits from the measured reference: a limit the reference itself misses makes the engagement
# unwinnable, and one it clears by a mile is not a constraint. Leave the reference ~25% of margin, which is
# well clear of run-to-run noise, and check that the next load up misses unmistakably.
[slo]
# ttft_s = {{ percentile = 90, max = 0.0 }}              # TODO measure, then set
# stream_tokens_per_s = {{ percentile = 10, min = 0.0 }} # TODO measure, then set

[eval]
ready_timeout_s = {ready}
traffic_timeout_s = {traffic_timeout}
test_timeout_s = {{ {test_timeouts} }}
estimate_min = {{ traffic = 16, tests = 40, "traffic+tests" = 56 }}

[traffic_params]
duration_s = 600                        # the window in which sessions start
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--hardware", required=True)
    ap.add_argument("--traffic", required=True)
    ap.add_argument("--tests", nargs="+", required=True)
    ap.add_argument("--hours", type=int, default=12)
    args = ap.parse_args()

    # Every component must exist before anything is written: a task.toml naming a component that is not
    # there fails later, further from the mistake.
    missing = []
    if not (COMPONENTS / "models" / f"{args.model}.toml").is_file():
        missing.append(f"model `{args.model}` (have: "
                       f"{', '.join(p.stem for p in sorted((COMPONENTS / 'models').glob('*.toml')))})")
    if not (COMPONENTS / "hardware" / f"{args.hardware}.toml").is_file():
        missing.append(f"hardware `{args.hardware}` (have: "
                       f"{', '.join(p.stem for p in sorted((COMPONENTS / 'hardware').glob('*.toml')))})")
    if not (COMPONENTS / "traffic" / args.traffic / "run.sh").is_file():
        missing.append(f"traffic `{args.traffic}`")
    for t in args.tests:
        if not (COMPONENTS / "tests" / t / "run.sh").is_file():
            missing.append(f"test `{t}`")
    if missing:
        sys.exit("no such component:\n  " + "\n  ".join(missing))

    dest = TASKS / args.task
    if (dest / "task.toml").exists():
        sys.exit(f"{dest / 'task.toml'} already exists")
    dest.mkdir(parents=True, exist_ok=True)

    model = tomllib.load(open(COMPONENTS / "models" / f"{args.model}.toml", "rb"))
    hw = tomllib.load(open(COMPONENTS / "hardware" / f"{args.hardware}.toml", "rb"))
    big = model.get("draft_hf_repo") or hw.get("gpus", 1) > 1
    (dest / "task.toml").write_text(TEMPLATE.format(
        task=args.task, model=args.model, hardware=args.hardware, traffic=args.traffic,
        model_name=model.get("name", args.model), gpu_desc=hw.get("gpu_desc", args.hardware),
        tests=", ".join(f'"{t}"' for t in args.tests), hours=args.hours,
        ready=2400 if big else 1200, traffic_timeout=2400 if big else 1800,
        test_timeouts=", ".join(f"{t} = 5400" if "-" not in t else f'"{t}" = 3600' for t in args.tests)))

    print(f"wrote {dest / 'task.toml'}\n")
    print("Still to measure, in this order. Each step writes into tasks/%s/calibration/." % args.task)
    print(f"""
  1. the reference ladder -- the rows of /ref/baseline.jsonl
     python3 tools/reference_run.py --task {args.task} traffic \\
         --sweep {'request_rate' if 'poisson' in args.traffic else 'concurrency'}=1,2,4,8 --no-slo --out logs/{args.task}-ladder

  2. the SLO, from that ladder: fill in [slo] in task.toml

  3. the faithfulness probes, against this model
     python3 tools/reference_run.py --task {args.task} exec \\
         --put tools/make_traffic_probes.py --cmd '$PLUGIN_PY /tmp/make_traffic_probes.py ...'

  4. each test's gates, derived on the reference by the test's own gate_rules + calibrate.py; copy each
     <out>/run/reference.json to tasks/{args.task}/calibration/tests/<name>/reference.json
""" + "".join(f"     python3 tools/reference_run.py --task {args.task} test --name {t} --calibrate --out logs/{args.task}-{t}\n"
              for t in args.tests) + f"""
  5. build, check and push the entry
     python3 tools/task_build.py --task {args.task} --push

tools/task_check.py refuses the entry until every piece is there and describes this GPU.""")


if __name__ == "__main__":
    main()
