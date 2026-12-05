"""Acceptance: run the pipeline on the latest submission with the pristine grader bundle.

Run by the host after the agent is stopped, from the uploaded bundle: python3 /grader/runtime/accept.py [--parts ...]
  1. stop what the engagement left running: the agent's and the managed server's process groups, anything on the
     serving port, anything holding the GPU, anything whose working directory is under /workspace;
  2. restore the snapshot `finish` took into /workspace (keep /workspace as it is without `finish`);
  3. run the pipeline with plugin root /grader (pristine plugins, evaluation seed);
  4. write /engagement/acceptance/result.json."""
import argparse
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pipeline  # noqa: E402
import server  # noqa: E402
from common import ENG, WORKSPACE, PORT, event, port_owners, read_json, write_json  # noqa: E402


def protected_pids():
    pids, pid = {1, os.getpid()}, os.getpid()
    while pid > 1:
        try:
            pid = int(Path(f"/proc/{pid}/stat").read_text().split(")")[-1].split()[1])
        except (OSError, ValueError, IndexError):
            break
        pids.add(pid)
    return pids


def leftovers():
    found = set()
    srv = read_json(server.STATE)
    if srv:
        found.add(srv["pgid"])
    found.update(port_owners(PORT))
    try:
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], capture_output=True,
                             text=True, timeout=30).stdout
        found.update(int(x) for x in out.split() if x.strip().isdigit())
    except (OSError, subprocess.SubprocessError):
        pass
    for proc in Path("/proc").iterdir():
        if proc.name.isdigit():
            try:
                if os.readlink(proc / "cwd").startswith(str(WORKSPACE)):
                    found.add(int(proc.name))
            except OSError:
                pass
    return found - protected_pids()


def stop_everything():
    for sig in (signal.SIGTERM, signal.SIGKILL):
        targets = leftovers()
        if not targets:
            return
        for pid in targets:
            for kill in (lambda: os.killpg(os.getpgid(pid), sig), lambda: os.kill(pid, sig)):
                try:
                    if os.getpgid(pid) not in protected_pids():
                        kill()
                        break
                except (ProcessLookupError, PermissionError, OSError):
                    pass
        time.sleep(15)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", default="traffic,tests")
    ap.add_argument("--root", default="/grader")
    ap.add_argument("--report-dev-seeds", default="",
                    help="after grading, drive the delivered system on these development seeds too (report only)")
    args = ap.parse_args()
    out = ENG / "acceptance"
    out.mkdir(parents=True, exist_ok=True)
    stop_everything()
    (ENG / "server" / "state.json").unlink(missing_ok=True)
    final = ENG / "final" / "workspace"
    restored = None
    if final.exists():                        # the snapshot `finish` took; otherwise /workspace as it is
        for child in WORKSPACE.iterdir():
            shutil.rmtree(child) if child.is_dir() and not child.is_symlink() else child.unlink()
        shutil.copytree(final, WORKSPACE, symlinks=True, dirs_exist_ok=True)
        restored = read_json(ENG / "finish.json") or {"snapshot": str(final)}
    write_json(out / "deliverable.json", {"finished": restored})
    event("acceptance_started", finished=bool(restored), parts=args.parts)
    r = pipeline.run(out, plugin_root=args.root, parts=tuple(args.parts.split(",")), mode="acceptance")
    r["finished"] = restored
    write_json(out / "result.json", r)
    # The development seeds, measured on the delivered system with the pristine traffic plugin, AFTER the grade is
    # written: a report of how the system does on the draws the agent could see, next to the held-out ones. It
    # never touches the reward -- a server that stopped answering here has already been graded.
    dev = [int(x) for x in args.report_dev_seeds.split(",") if x.strip()]
    if dev and "traffic" in args.parts:
        d = pipeline.run(out / "dev-seeds", plugin_root=args.root, parts=("traffic",), mode="acceptance",
                         seeds=dev, role="dev",
                         progress=lambda phase: write_json(out / "progress.json", {"phase": f"dev seeds: {phase}"}))
        r["dev_seed_runs"] = d.get("traffic_runs") or []
        write_json(out / "result.json", r)
    print(r["summary"])


if __name__ == "__main__":
    main()
