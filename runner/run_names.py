"""How runs are named and found.

    <task>_<model>_<YYYYmmdd-HHMMSS>      e.g. qwen3.8-27b-fp8-h200nvl0522-agentx-v2_deepseek-v4.1-flash-1017_20261105-170412

The model is the agent model's id without its provider path (deepseek/deepseek-v4.1-flash-1017 -> deepseek-v4.1-flash-1017).
Everything else a run is (the arm, the harness, a smoke budget, a continual-learning cycle) is in its run.json, not its
name: record_runs.py reads `tag` there to decide what goes into the results CSVs.

Finished runs move to runs/archive/<id>/ (keeping their id); `run_dir` finds a run in either place, so the tools that
read records (record_runs, review_run, agent_cost, process_metrics, ...) keep working on archived runs. Live runs, resume
and reopen only ever use runs/<id>.
"""
import re
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RUNS = REPO / "runs"
ARCHIVE = RUNS / "archive"
# A --minutes override shorter than this is a smoke test; this long or longer it is a standard run whose budget is a
# setting under comparison (e.g., 8 h or 10 h), recorded in the results with its budget_hours.
STANDARD_MIN_MINUTES = 240
SEP = "_"


def short_model(model):
    """The model's own name: the last path part, in characters a container or image tag may carry."""
    name = str(model or "agent").rstrip("/").rsplit("/", 1)[-1]
    return re.sub(r"[^A-Za-z0-9.-]+", "-", name).strip("-.") or "agent"


def run_name(task, model, when=None, taken=(), runs=RUNS):
    """A new run id; `-2`, `-3`, ... only when two runs of one task and model start in the same second."""
    stamp = time.strftime("%Y%m%d-%H%M%S", time.localtime(when) if when else time.localtime())
    base = SEP.join((task, short_model(model), stamp))
    name, k = base, 1
    while name in taken or (runs / name).exists() or (ARCHIVE / name).exists():
        k += 1
        name = f"{base}-{k}"
    return name


def run_dir(run_id, runs=RUNS):
    """Where a run's records are: runs/<id>, or runs/archive/<id> once it is archived."""
    live = runs / run_id
    if live.exists():
        return live
    archived = runs / "archive" / run_id
    return archived if archived.exists() else live


def all_run_dirs(runs=RUNS):
    """Every run directory, live first, then archived: a directory with a run.json, not one of the _-named stores."""
    out = []
    for root in (runs, runs / "archive"):
        if root.is_dir():
            out += sorted(p for p in root.iterdir()
                          if p.is_dir() and not p.name.startswith("_") and p.name != "archive" and (p / "run.json").exists())
    return out
