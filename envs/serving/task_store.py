#!/usr/bin/env python3
"""A task is one directory in the dataset, pulled whole. Nothing is shared between tasks.

    <task-id>/task.toml                     the recipe
    <task-id>/engine.json                   the engine, pinned by image digest
    <task-id>/traffic/<name>/...            code, data, and the calibration measured for THIS task
    <task-id>/tests/<name>/...              the same, per test
    <task-id>/README.md

Adding a task is adding a self-contained directory here; `tools/task_check.py` validates completeness, schema
compliance, and hardware/model isolation so prompts and sandbox files are always built from the same entry.

There is no fallback to a shared component. A task runs on its own files or it does not run.
"""
import json
import os
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CACHE = HERE / ".tasks"
REPO = os.environ.get("SERVING_ENV_TASK_REPO",
                      os.environ.get("SERVING_ENV_CALIBRATION_REPO", "ZMC2019/RSI_Infra_Env_Calibrations"))


def token():
    tok = os.environ.get("HF_TOKEN", "")
    if not tok:
        p = Path("~/.huggingface_token").expanduser()
        tok = p.read_text().strip() if p.exists() else ""
    return tok or None


_FETCHED = {}   # task -> (entry path, source) for this process: one Hub round trip per task, not one per read


def source(task) -> dict:
    """Where this process got the task from: {"kind": "dataset"|"local-build"|"offline-cache", "repo", "revision",
    "path"}. The runner records it in run.json, so every result names the exact entry it was graded against."""
    fetch(task)
    return dict(_FETCHED[task][1])


def fetch(task, refresh=False):
    """The task's whole entry, as the DATASET holds it now. Returns its directory.

    Every run asks the Hub. Entries are not immutable -- a push replaces one wholesale -- so a local copy can be
    stale without looking stale, and a run graded against last week's probes or prices is exactly the kind of
    silent mismatch the per-task layout exists to prevent. snapshot_download only transfers what changed, so a
    fresh check costs one metadata call. The copy is installed atomically (rename into place), so two runners
    fetching the same task at once cannot delete the tree under each other.

    Two explicit exceptions, both announced and both recorded by the caller:
      SERVING_ENV_LOCAL_TASKS=1   the maintainer bootstrap: a task being calibrated is not on the dataset yet,
                                  because what it lacks is the measurements; read build/tasks/<task>
      SERVING_ENV_OFFLINE=1       the Hub is unreachable and you accept the last copy this host pulled
    Anything else that cannot reach the dataset is fatal: there is no fallback to another source."""
    if task in _FETCHED and not refresh:
        return _FETCHED[task][0]
    # A customer engagement composed in the console (ui/): its entry is built from what the customer supplied --
    # their traffic and test repos, model, command, GPUs and prices -- and lives in its own directory, one per
    # engagement, never on the dataset and never beside another task. Only a task named eng-* is looked up there.
    eng_root = os.environ.get("SERVING_ENV_ENGAGEMENT_DIR")
    if eng_root and task.startswith("eng-"):
        local = Path(eng_root) / task
        if not (local / "task.toml").is_file():
            raise SystemExit(f"no engagement entry for '{task}' under {eng_root}")
        _FETCHED[task] = (local, {"kind": "engagement", "repo": None, "revision": None, "path": str(local)})
        return local
    if os.environ.get("SERVING_ENV_LOCAL_TASKS"):
        local = HERE / "build" / "tasks" / task
        if (local / "task.toml").is_file():
            print(f"[task] using the LOCAL build at {local} (SERVING_ENV_LOCAL_TASKS); "
                  f"this is for calibration only and is not what a graded run would see", file=sys.stderr)
            _FETCHED[task] = (local, {"kind": "local-build", "repo": None, "revision": None, "path": str(local)})
            return local

    dest = CACHE / task
    try:
        from huggingface_hub import snapshot_download
        got = Path(snapshot_download(REPO, repo_type="dataset", token=token(),
                                     allow_patterns=[f"{task}/*", f"{task}/**"]))
        revision = got.name                              # snapshots/<commit sha>
        src = got / task
        if not (src / "task.toml").is_file():
            raise FileNotFoundError(f"{REPO}/{task} has no task.toml -- it is not a task entry")
        stamp = dest / ".revision"
        if not (stamp.is_file() and stamp.read_text().strip() == revision and (dest / "task.toml").is_file()):
            _install(src, dest, revision)
        _FETCHED[task] = (dest, {"kind": "dataset", "repo": REPO, "revision": revision, "path": str(dest)})
        return dest
    except Exception as e:  # noqa: BLE001
        if os.environ.get("SERVING_ENV_OFFLINE") and (dest / "task.toml").is_file():
            rev = (dest / ".revision").read_text().strip() if (dest / ".revision").is_file() else None
            print(f"[task] {type(e).__name__}: {e}; SERVING_ENV_OFFLINE is set, so using the copy this host last "
                  f"pulled (revision {rev})", file=sys.stderr)
            _FETCHED[task] = (dest, {"kind": "offline-cache", "repo": REPO, "revision": rev, "path": str(dest)})
            return dest
        raise SystemExit(
            f"no task entry for '{task}' from the dataset.\n"
            f"  tried: {REPO} (dataset)\n"
            f"  cause: {type(e).__name__}: {str(e).splitlines()[0] if str(e) else ''}\n"
            f"  fix:   python3 tools/task_build.py --task {task} --push   (or SERVING_ENV_OFFLINE=1 to accept "
            f"this host's last copy)\n"
            f"A task runs on its own dataset entry or it does not run: there is no other source.")


def record_path(task):
    """tasks/<task>/grader/record.json, or None. The best income on record changes with every run, so it lives in
    this repo rather than in the task's pinned dataset entry, and goes to the grader beside the entry's own files."""
    path = HERE / "tasks" / task / "grader" / "record.json"
    return path if path.is_file() else None


def record(task):
    path = record_path(task)
    return json.loads(path.read_text()) if path else None


def _install(src: Path, dest: Path, revision: str):
    tmp = dest.parent / f".{dest.name}.incoming-{os.getpid()}"
    if tmp.exists():
        shutil.rmtree(tmp)
    shutil.copytree(src, tmp)
    (tmp / ".revision").write_text(revision + "\n")
    dest.parent.mkdir(parents=True, exist_ok=True)
    old = dest.parent / f".{dest.name}.old-{os.getpid()}"
    if dest.exists():
        os.replace(dest, old)                           # move the stale copy aside, then the new one in
    try:
        os.replace(tmp, dest)
    except OSError:
        if (dest / "task.toml").is_file():              # another process installed the same revision first
            shutil.rmtree(tmp, ignore_errors=True)
        else:
            raise
    shutil.rmtree(old, ignore_errors=True)


def plugin_files(task, refresh=False):
    """{sandbox path: text} for the traffic and tests -- what gets written into the sandbox.

    task.toml, engine.json and README.md stay on the host: they are how the task is built and inspected, not
    something the agent reads."""
    root = fetch(task, refresh)
    out = {}
    for kind in ("traffic", "tests"):
        base = root / kind
        if not base.is_dir():
            continue
        for p in sorted(base.rglob("*")):
            if p.is_file() and not p.name.startswith("."):
                try:
                    out[f"{kind}/{p.relative_to(base)}"] = p.read_text()
                except UnicodeDecodeError:
                    pass                      # binary payloads travel in the image, not as text
    return out


def reference(task, kind, name, cached=None):
    """The task's reference.json for a traffic or a test -- the single source for prompt and sandbox alike."""
    import json
    key = f"{kind}/{name}/reference.json"
    have = cached if cached is not None else plugin_files(task)
    if key not in have:
        raise SystemExit(f"task '{task}' has no {key}.\n"
                         f"  it has: {sorted(k for k in have if k.endswith('reference.json')) or '(nothing)'}\n"
                         f"  fix:    python3 tools/task_build.py --task {task} --push")
    return json.loads(have[key])


def push(task, entry_dir):
    """Upload a built entry, replacing whatever is there: the entry is the unit, not the file."""
    from huggingface_hub import HfApi
    api = HfApi(token=token())
    api.create_repo(REPO, repo_type="dataset", private=True, exist_ok=True)
    api.upload_folder(repo_id=REPO, repo_type="dataset", folder_path=str(entry_dir),
                      path_in_repo=task, commit_message=f"task: {task}",
                      delete_patterns="*")     # files removed locally disappear there too
    n = sum(1 for p in Path(entry_dir).rglob("*") if p.is_file())
    print(f"pushed {n} file(s) to {REPO}/{task}")


def dataset_dir(task, refresh=False):
    """Host path of the pulled entry, for the image build."""
    return fetch(task, refresh)
