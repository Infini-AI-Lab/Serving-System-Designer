#!/usr/bin/env python3
"""finish — the one engagement-specific command: confirm the work is done.

  finish -m "summary"   snapshot /workspace as the final deliverable and end the engagement. First `setup-check`
                        rehearses setup.sh on a pristine engine; a deliverable that would rebuild a different engine
                        than the one you run is refused (fix setup.sh or patches/, then finish again)
  finish -m "summary" --setup-mismatch "why"   finish anyway; the reason and the mismatch go into finish.json
  finish --check        exit 0 if the engagement was finished (for agent harnesses: TASK_DONE_CMD)
  finish --set-aside    a finish with budget left is resumed: move its marker and snapshot to early-finish-<n>/, so the
                        engagement goes on and grading reads /workspace at the deadline (TASK_SET_ASIDE_FINISH_CMD)
"""
import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

ENG = Path(os.environ.get("SE_ENGAGEMENT", "/engagement"))          # overridable so the tool can be tested locally
WORKSPACE = Path(os.environ.get("SE_WORKSPACE", "/workspace"))
FINAL = ENG / "final"
MAX_FILE_BYTES = 2 * 1024 ** 3


def setup_check():
    """setup-check's verdict as {status: ok | mismatch | unchecked | unavailable, problems, notes, text}."""
    import importlib.machinery
    import importlib.util
    tool = shutil.which("setup-check") or str(Path(__file__).with_name("setup_check.py"))
    if not Path(tool).exists():
        return {"status": "unavailable"}
    try:
        loader = importlib.machinery.SourceFileLoader("setup_check", tool)
        mod = importlib.util.module_from_spec(importlib.util.spec_from_loader("setup_check", loader))
        loader.exec_module(mod)
        r = mod.check()
    except Exception as e:  # noqa: BLE001  a broken check must not stop a finish
        return {"status": "unavailable", "notes": [f"setup-check did not run: {e}"]}
    status = "mismatch" if not r["ok"] else "unchecked" if r.get("unchecked") else "ok"
    return {"status": status, "problems": r.get("problems") or None, "notes": r.get("notes") or None, "text": mod.text_of(r)}


def main():
    ap = argparse.ArgumentParser(prog="finish", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-m", "--message", help="what you delivered, in a paragraph")
    ap.add_argument("--check", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--set-aside", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--setup-mismatch", metavar="WHY", help="finish although setup-check fails; recorded with the reason")
    args = ap.parse_args()
    marker = ENG / "finish.json"
    if args.check:
        sys.exit(0 if marker.exists() else 1)
    if args.set_aside:
        if not marker.exists():
            sys.exit("finish: nothing to set aside")
        n = 1 + sum(1 for p in ENG.glob("early-finish-*") if p.is_dir())
        aside = ENG / f"early-finish-{n}"
        aside.mkdir()
        shutil.move(str(marker), str(aside / "finish.json"))
        if FINAL.exists():
            shutil.move(str(FINAL), str(aside / "final"))
        return print(aside)
    if not args.message:
        sys.exit('finish: give a summary, e.g. finish -m "tuned X, measured Y at load Z"')
    missing = [f for f in ("serve.sh", "system.json") if not (WORKSPACE / f).exists()]
    if missing:
        print(f"warning: /workspace/{' and /workspace/'.join(missing)} missing; acceptance may fail", file=sys.stderr)
    setup = setup_check()
    if setup.get("status") == "mismatch" and not args.setup_mismatch:
        print(setup.get("text", ""), file=sys.stderr)
        sys.exit("finish: not finished. Acceptance may run in a fresh sandbox, where setup.sh is what rebuilds the engine, "
                 "and there it would build a different one from the engine you measured. Fix setup.sh or "
                 "/workspace/patches/ until `setup-check` passes, then finish again (or finish with "
                 "--setup-mismatch \"why\", which is recorded).")
    if setup.get("status") == "unchecked":
        print(setup.get("text", ""), file=sys.stderr)
    skipped = []

    def ignore(directory, names):
        out = []
        for name in names:
            path = Path(directory) / name
            try:
                if path.is_file() and not path.is_symlink() and path.stat().st_size > MAX_FILE_BYTES:
                    out.append(name)
                    skipped.append(str(path))
            except OSError:
                out.append(name)
        return out

    if FINAL.exists():
        shutil.rmtree(FINAL)
    shutil.copytree(WORKSPACE, FINAL / "workspace", symlinks=True, ignore=ignore)
    info = {"time": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()), "t": time.time(), "message": args.message,
            "skipped_files_over_2gb": skipped,
            "setup_check": {k: setup.get(k) for k in ("status", "problems", "notes") if setup.get(k) is not None}}
    if args.setup_mismatch:
        info["setup_check"]["finished_anyway_because"] = args.setup_mismatch
    marker.write_text(json.dumps(info, indent=2) + "\n")
    print("finished: /workspace snapshotted as the final deliverable"
          + (f" (skipped files over 2 GB: {', '.join(skipped)})" if skipped else "")
          + ". The engagement ends when you stop, unless more than 15 minutes are left: then it goes on to the deadline.")


if __name__ == "__main__":
    main()
