#!/usr/bin/env python3
"""Assemble a task into one self-contained directory, ready to push to the dataset.

A task entry holds everything that defines the engagement and nothing that belongs to another one. It is
the unit a customer inspects and the unit a run pulls, so it duplicates rather than references: the traffic's
code and data, every test's code and data, the calibration measured for THIS model on THIS GPU, and the
engine pinned by digest. Two tasks that replay the same traffic each carry their own copy. At roughly 8 MB a
task that is a rounding error, and it buys the property that matters -- opening one entry tells you the whole
task, and editing it cannot reach another one.

    python3 tools/task_build.py --task qwen3.8-27b-fp8-h200nvl0522-agentx-v2           # build into build/tasks/<id>
    python3 tools/task_build.py --task <id> --push                             # build, check, then push

The engine is pinned rather than copied. `engine.json` records the image reference and its digest, which is
immutable and is what actually decides the SGLang the run gets; a source tree copied beside it could drift
from the image and would then be documentation of something nobody runs.
"""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ENV_DIR = HERE.parent
sys.path.insert(0, str(ENV_DIR))
sys.path.insert(0, str(HERE))

import render  # noqa: E402

COMPONENTS = ENV_DIR / "components"
TASKS = ENV_DIR / "tasks"
BUILD = ENV_DIR / "build" / "tasks"


def image_digest(ref):
    """The image's immutable digest. Absent is recorded as absent, never guessed.

    The registry API is tried before docker/skopeo because build hosts often have neither, and a null digest
    means the entry pins only a mutable tag -- which is a weaker claim than it looks."""
    repo, _, tag = ref.partition(":")
    tag = tag or "latest"
    if "/" not in repo:
        repo = "library/" + repo
    try:
        import urllib.request
        auth = f"https://auth.docker.io/token?service=registry.docker.io&scope=repository:{repo}:pull"
        with urllib.request.urlopen(auth, timeout=30) as r:
            token = json.loads(r.read())["token"]
        req = urllib.request.Request(
            f"https://registry-1.docker.io/v2/{repo}/manifests/{tag}",
            headers={"Authorization": f"Bearer {token}",
                     "Accept": ("application/vnd.oci.image.index.v1+json,"
                                "application/vnd.docker.distribution.manifest.list.v2+json,"
                                "application/vnd.oci.image.manifest.v1+json,"
                                "application/vnd.docker.distribution.manifest.v2+json")})
        with urllib.request.urlopen(req, timeout=30) as r:
            digest = r.headers.get("Docker-Content-Digest")
        if digest:
            return digest
    except Exception:  # noqa: BLE001  a registry we cannot reach is recorded as no digest, not as a wrong one
        pass
    for cmd in (["docker", "manifest", "inspect", ref], ["skopeo", "inspect", f"docker://{ref}"]):
        try:
            out = subprocess.run(cmd, capture_output=True, text=True, timeout=90)
        except (OSError, subprocess.SubprocessError):
            continue
        if out.returncode == 0:
            try:
                d = json.loads(out.stdout)
            except ValueError:
                continue
            for key in ("Digest", "digest"):
                if d.get(key):
                    return d[key]
    return None


def build(task):
    cfg = render.resolve_recipe(task, {"minutes": 60})    # the repo recipe: this is what makes the entry
    sc = cfg["scenario"]
    dest = BUILD / task
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)

    # 1. Copy the recipe (`task.toml`) and optional `notes.md` into the entry so run-time resolution (`render.resolve`)
    #    reads everything from the self-contained dataset directory.
    shutil.copy2(TASKS / task / "task.toml", dest / "task.toml")
    if (TASKS / task / "notes.md").is_file():
        shutil.copy2(TASKS / task / "notes.md", dest / "notes.md")

    # 2. the traffic and every test, complete -- code, data, requirements, docs
    plugins = [("traffic", sc["traffic"])] + [("tests", t) for t in sc["tests"]]
    for kind, name in plugins:
        shutil.copytree(COMPONENTS / kind / name, dest / kind / name,
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))

    # 3. this task's own calibration, written over the component's copy of reference.json. The component's
    #    copy was measured on whatever model it was authored against; leaving it would put another model's
    #    numbers inside an entry that is supposed to describe exactly one task.
    cal = TASKS / task / "calibration"
    replaced = []
    for src in sorted(cal.rglob("reference.json")) if cal.is_dir() else []:
        rel = src.relative_to(cal)
        (dest / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dest / rel)
        replaced.append(str(rel))

    # 4. the grader's own copies: the hidden evaluation seed and the probes recorded at it. Never shipped to
    #    the agent's image -- env.py uploads them only into /grader at acceptance time.
    grader_src = TASKS / task / "grader"
    grader = []
    if grader_src.is_dir():
        for f in sorted(grader_src.rglob("*")):
            if f.is_file():
                rel = f.relative_to(grader_src)
                (dest / "grader" / rel).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(f, dest / "grader" / rel)
                grader.append(str(rel))

    # 5. the engine, pinned
    ref = sc["base_image"]
    engine = {
        "image": ref,
        "image_digest": image_digest(ref),
        "engine": sc["engine"],
        "source_path_in_image": sc["engine_source"],
        "reference_launch_command": cfg.get("reference_command") or render.launch_command(sc),
        "model": {"name": sc["model_name"], "hf_repo": sc["hf_repo"], "revision": sc["revision"],
                  "path": sc["model_path"]},
        "hardware": {"gpu_type": sc["gpu_type"], "gpus": sc["gpus"], "gpu_desc": sc["gpu_desc"],
                     "cpus": sc["cpus"], "memory_mb": sc["memory_mb"],
                     # where this GPU is: "modal", or "local" for a machine that is not in any cloud
                     "backend": sc.get("backend", "modal")},
    }
    if sc.get("engine_setup"):          # part of the pin: without these commands the digest names another engine
        engine["engine_setup"] = sc["engine_setup"]
    # The draft model is part of the engine pin, not an accessory: with --speculative-algorithm DFLASH the
    # server will not start without it, and a different draft changes the acceptance length and so the
    # throughput the baseline was measured at. It lives on cfg["model"], not on the scenario.
    mdl = cfg["model"]
    for extra in ("draft_hf_repo", "draft_revision", "draft_path"):
        if mdl.get(extra):
            engine.setdefault("draft_model", {})[extra.replace("draft_", "")] = mdl[extra]
    (dest / "engine.json").write_text(json.dumps(engine, indent=2) + "\n")

    files = sorted(p.relative_to(dest) for p in dest.rglob("*") if p.is_file())
    (dest / "README.md").write_text(
        f"# {task}\n\n"
        f"Serve **{sc['model_name']}** on **{sc['gpu_desc']}** for the `{sc['traffic']}` workload, "
        f"gated on {', '.join(sc['tests'])}.\n\n"
        f"Everything defining this task is in this directory: the traffic's code and data, every test's code\n"
        f"and data, the calibration measured for this model on this GPU, and the engine pinned in\n"
        f"`engine.json`. Nothing here is shared with another task.\n\n"
        f"| | |\n|---|---|\n"
        f"| Model | `{sc['hf_repo']}` @ `{sc['revision']}` |\n"
        f"| GPU | {sc['gpu_desc']} |\n"
        f"| Engine | {sc['engine']} (`{ref}`) |\n"
        f"| Traffic | `{sc['traffic']}` |\n"
        f"| Tests | {', '.join(f'`{t}`' for t in sc['tests'])} |\n"
        f"| Files | {len(files)} |\n\n"
        f"Validate with `python3 tools/task_check.py --task {task}`.\n")
    return dest, files, replaced


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", required=True)
    ap.add_argument("--push", action="store_true", help="check the entry, then upload it to the dataset")
    args = ap.parse_args()

    dest, files, replaced = build(args.task)
    total = sum((dest / f).stat().st_size for f in files)
    print(f"built {dest} — {len(files)} files, {total/1e6:.1f} MB")
    for r in replaced:
        print(f"   task calibration over component copy: {r}")

    import task_check
    if not task_check.check_entry(dest, args.task):
        sys.exit("entry is not valid; not pushing")
    if args.push:
        import task_store
        task_store.push(args.task, dest)


if __name__ == "__main__":
    main()
