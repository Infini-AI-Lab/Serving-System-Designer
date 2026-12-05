#!/usr/bin/env python3
"""setup-check -- does /workspace/setup.sh rebuild the engine you are running?

  setup-check           rehearse setup.sh on a pristine copy of the engine and compare it with /ref/sglang
  setup-check --json    the same, as JSON

Acceptance may run in a fresh sandbox, where /ref/sglang is pristine from the image and only /workspace was restored;
there setup.sh is the only thing that rebuilds your engine edits. This check runs it the way that sandbox would, on a
pristine copy of the engine (the image's commit, checked out beside the live tree; the live tree is not touched), then
compares the files it changed with the files changed in /ref/sglang. They must be the same files with the same bytes.

It fails (exit 1) when
  * setup.sh exits non-zero on the pristine copy, or leaves *.rej / *.orig files (a patch that applied only in part);
  * a live engine edit is not reproduced by setup.sh, or is reproduced differently;
  * setup.sh changes a file that is not changed in the live engine (a patch you rejected, still in the directory
    setup.sh applies);
  * the live engine is edited and there is no setup.sh.
It cannot check (exit 2, a warning) a setup.sh that installs or builds (pip, make, nvcc, ...) or runs other scripts:
rehearsing those could reach the live install. Rehearse such a setup.sh yourself before you rely on it.

`finish` runs this check and refuses a deliverable that fails it.
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ENGINE = Path(os.environ.get("SE_ENGINE", "/ref/sglang"))
WORKSPACE = Path(os.environ.get("SE_WORKSPACE", "/workspace"))
SETUP = WORKSPACE / "setup.sh"
ENGINE_NAMES = ("/ref/sglang", "/sgl-workspace/sglang")
# Steps that act outside the engine's source tree: rehearsing them on a copy could still change the live install.
UNSAFE = re.compile(r"\b(pip3?|uv\s+pip|setup\.py|maturin|cargo|cmake|make|ninja|nvcc|conda)\b|-m\s+pip\b")
OTHER_SCRIPTS = re.compile(r"(?:^|[\s;&|(])(?:bash|sh|source|\.)\s+(?!/workspace/setup\.sh)(\S+\.sh)\b|python3?\s+(\S+\.py)\b", re.M)
# New (untracked) build products and caches: not source edits, and the pristine copy never has them.
IGNORED = re.compile(r"(^|/)(__pycache__|\.pytest_cache|[^/]+\.egg-info|build|dist|target)(/|$)|\.(pyc|so|o)$")
SECRET_PREFIXES = ("AGENT_", "ANTHROPIC_", "OPENAI_", "OPENROUTER_", "FIREWORKS_", "HF_TOKEN", "HUGGING_FACE")


def git(repo, *args, timeout=300):
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, timeout=timeout)


def base_commit():
    """The commit the task image's pristine engine sits at (SGLANG_BUILD_COMMIT plus any image-build engine_setup commits)."""
    marker = Path("/ref/engine_base_commit")
    if marker.is_file() and str(ENGINE) in ENGINE_NAMES:
        sha = marker.read_text().strip()
        if sha and git(ENGINE, "cat-file", "-e", f"{sha}^{{commit}}").returncode == 0:
            return sha
    want = os.environ.get("SGLANG_BUILD_COMMIT", "").strip()
    if want and git(ENGINE, "cat-file", "-e", f"{want}^{{commit}}").returncode == 0:
        if git(ENGINE, "merge-base", "--is-ancestor", want, "HEAD").returncode == 0:
            log = git(ENGINE, "log", "--reverse", "--format=%H %ae", f"{want}..HEAD").stdout.splitlines()
            cur = want
            for ln in log:
                parts = ln.split(None, 1)
                if len(parts) == 2 and parts[1].strip() == "serving-env@localhost":
                    cur = parts[0]
                else:
                    break
            return cur
        return want
    return git(ENGINE, "rev-parse", "HEAD").stdout.strip()


def changes(repo, base):
    """{path: sha256 or None (deleted)} for every file that differs from `base`: edits, deletions and new files."""
    out = {}
    tracked = git(repo, "diff", "--name-only", "--no-renames", base).stdout.split("\n")
    new = [x for x in git(repo, "ls-files", "--others", "--exclude-standard").stdout.split("\n") if not IGNORED.search(x)]
    for rel in filter(None, tracked + new):
        path = Path(repo) / rel
        out[rel] = hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None
    return out


def clean_env(copy=None):
    env = {k: v for k, v in os.environ.items() if not k.startswith(SECRET_PREFIXES)}
    if copy is not None:
        env["TASK_ENGINE"] = str(copy)
        env["SE_ENGINE"] = str(copy)
    return env


def check():
    r = {"setup": str(SETUP), "engine": str(ENGINE), "ok": False, "checked": False, "problems": [], "notes": []}
    if not (ENGINE / ".git").exists():
        r.update(ok=True, notes=[f"{ENGINE} is not a git checkout; nothing to compare"])
        return r
    base = base_commit()
    r["base"] = base
    live = changes(ENGINE, base)
    r["live_changed"] = sorted(live)
    if not SETUP.exists():
        r["checked"] = True
        if live:
            r["problems"].append(f"the engine has {len(live)} edited file(s) and there is no /workspace/setup.sh: a fresh "
                                 f"sandbox would run the stock engine ({', '.join(sorted(live)[:6])})")
        r["ok"] = not r["problems"]
        return r
    text = SETUP.read_text(errors="replace")
    unsafe = sorted({m.group(0).strip() for m in UNSAFE.finditer(text)})
    others = sorted({a or b for a, b in OTHER_SCRIPTS.findall(text)})
    if unsafe or others:
        why = (f"it installs or builds ({', '.join(unsafe)})" if unsafe else "") + \
              ("; " if unsafe and others else "") + (f"it runs other scripts ({', '.join(others)})" if others else "")
        r["notes"].append(f"not rehearsed: {why}. Rehearse setup.sh yourself on a pristine engine before relying on it.")
        r.update(ok=True, unchecked=True)
        return r
    tmp = Path(tempfile.mkdtemp(prefix="setup-check-", dir=os.environ.get("SE_SETUP_CHECK_TMP") or None))
    try:
        copy = tmp / "sglang"
        for args in (["clone", "-q", "--shared", "--no-checkout", str(ENGINE), str(copy)],):
            p = subprocess.run(["git", *args], capture_output=True, text=True, timeout=600)
            if p.returncode:
                r["notes"].append(f"not rehearsed: could not copy the engine ({p.stderr.strip()[-200:]})")
                r.update(ok=True, unchecked=True)
                return r
        p = git(copy, "checkout", "-q", base, timeout=600)
        if p.returncode:
            r["notes"].append(f"not rehearsed: could not check out {base[:12]} ({p.stderr.strip()[-200:]})")
            r.update(ok=True, unchecked=True)
            return r
        script = text
        for name in ENGINE_NAMES:
            script = script.replace(name, str(copy))
        if str(WORKSPACE) != "/workspace":       # a test's workspace, not the sandbox's
            script = re.sub(r"/workspace(?=/|\b)", str(WORKSPACE), script)
        (tmp / "setup.sh").write_text(script)
        before = git(ENGINE, "status", "--porcelain").stdout, live
        p = subprocess.run(["bash", str(tmp / "setup.sh")], cwd=str(WORKSPACE), env=clean_env(copy), capture_output=True,
                           text=True, timeout=1200)
        r["checked"] = True
        r["setup_exit"] = p.returncode
        r["setup_output"] = (p.stdout + p.stderr)[-3000:]
        if (git(ENGINE, "status", "--porcelain").stdout, changes(ENGINE, base)) != before:
            r["problems"].append("the rehearsal changed the live engine: setup.sh reaches /ref/sglang by a path this "
                                 "check could not redirect. Make it name the engine as /ref/sglang, literally.")
        rehearsed = changes(copy, base)
        r["rehearsal_changed"] = sorted(rehearsed)
        rejects = sorted(k for k in rehearsed if k.endswith((".rej", ".orig")))
        if p.returncode:
            r["problems"].append(f"setup.sh exited {p.returncode} on a pristine engine")
        if rejects:
            r["problems"].append(f"setup.sh left patch rejects on a pristine engine (a patch applied only in part): "
                                 f"{', '.join(rejects)}")
        rehearsed = {k: v for k, v in rehearsed.items() if k not in rejects}
        missing = sorted(k for k in live if k not in rehearsed)
        extra = sorted(k for k in rehearsed if k not in live)
        differ = sorted(k for k in live if k in rehearsed and live[k] != rehearsed[k])
        if missing:
            r["problems"].append(f"edited in the live engine, not reproduced by setup.sh: {', '.join(missing)}")
        if differ:
            r["problems"].append(f"reproduced by setup.sh with different contents than the live engine: {', '.join(differ)} "
                                 f"(`git -C /ref/sglang diff {base[:12]} -- <file>` is what you run; compare it with what "
                                 f"your patches produce)")
        if extra:
            r["problems"].append(f"changed by setup.sh but not in the live engine: {', '.join(extra)} (a patch you do not "
                                 f"run, still applied by setup.sh?)")
        r["ok"] = not r["problems"]
        return r
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def text_of(r):
    if r["ok"] and (r.get("unchecked") or not r["checked"]):
        return "setup-check: " + ("; ".join(r["notes"]) or "nothing to check")
    if r["ok"]:
        n = len(r.get("live_changed") or [])
        return (f"setup-check: setup.sh rebuilds the live engine exactly ({n} edited file(s))" if n else
                "setup-check: the engine is stock and setup.sh leaves it stock")
    lines = ["setup-check: setup.sh does not rebuild the engine you are running. A fresh sandbox would serve a "
             "different engine:"] + [f"  - {p}" for p in r["problems"]]
    if r.get("setup_output"):
        lines += ["setup.sh's output on the pristine copy (tail):"] + ["    " + x for x in r["setup_output"].splitlines()[-15:]]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(prog="setup-check", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    r = check()
    print(json.dumps(r, indent=1) if a.json else text_of(r))
    sys.exit(1 if not r["ok"] else 2 if r.get("unchecked") else 0)


if __name__ == "__main__":
    main()
