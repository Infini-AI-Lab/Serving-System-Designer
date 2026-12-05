#!/usr/bin/env python3
"""snapshot_archive on throwaway images: a paused run's snapshot kept on disk with only its own layers and no secret in
its config, then brought back by `docker load`, and rebuilt file by file on a task image built again (deletions,
replaced directories, owners and the environment as the snapshot had them). Needs Docker and python:3.12-slim-bookworm;
skips without them. Removes every image and file it makes.

    python3 runner/test_snapshot_archive.py
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
IMG = "python:3.12-slim-bookworm"
SNAP = "serving-env/snapshot:sa-selftest-run-1"
FAILED = []


def d(*a, check=True):
    r = subprocess.run(["docker", *a], capture_output=True, text=True, timeout=600)
    if check and r.returncode:
        raise RuntimeError(f"docker {a[0]}: {r.stderr.strip()[-300:]}")
    return r.stdout.strip()


def ok(name, cond, detail=""):
    print(("ok   " if cond else "FAIL ") + name + ("" if cond else f": {detail}"))
    if not cond:
        FAILED.append(name)


def tool(*a, env):
    return subprocess.run([sys.executable, str(HERE / "snapshot_archive.py"), *a], capture_output=True, text=True, env=env, timeout=900)


def state():
    return d("run", "--rm", "--network", "none", "--entrypoint", "sh", SNAP, "-c",
             "cat /opt/run/new.txt /opt/base/dir/y; ls /opt/base/b /opt/base/dir/x 2>/dev/null | wc -l; "
             "stat -c %u:%g /opt/run/new.txt; env | grep -c AGENT_API_KEY; env | grep PLAIN").split()


def main():
    if shutil.which("docker") is None or subprocess.run(["docker", "image", "inspect", IMG], capture_output=True).returncode:
        print(f"skipped: no docker or no {IMG}")
        return 0
    tmp = Path(tempfile.mkdtemp(prefix="sa-selftest-", dir=os.environ.get("TMPDIR") or None))
    env = {**os.environ, "SSD_SNAPSHOT_ARCHIVE": str(tmp / "archive"), "SSD_SNAPSHOT_ARCHIVE_HEADROOM_GB": "1"}
    try:
        d("run", "--name", "sa-selftest-b1", "--network", "none", IMG, "sh", "-c",
          "mkdir -p /opt/base/dir && echo a > /opt/base/a && echo b > /opt/base/b && echo x > /opt/base/dir/x")
        d("commit", "sa-selftest-b1", "sa-selftest/base:1")
        d("rm", "sa-selftest-b1")
        d("run", "--name", "sa-selftest-s1", "--network", "none", "-e", "AGENT_API_KEY=selftest-not-a-secret", "-e", "PLAIN=1",
          "sa-selftest/base:1", "sh", "-c", "mkdir -p /opt/run && echo new > /opt/run/new.txt && rm /opt/base/b && "
          "rm -r /opt/base/dir && mkdir /opt/base/dir && echo y > /opt/base/dir/y && chown 1234:5678 /opt/run/new.txt")
        d("commit", "-c", "LABEL serving-env.snapshot-of=sa-selftest-run", "sa-selftest-s1", SNAP)
        d("rm", "sa-selftest-s1")
        run = tmp / "run"
        run.mkdir()
        (run / "run.json").write_text(json.dumps({"run_id": "sa-selftest-run", "snapshot_image_id": SNAP}))
        r = tool("save", str(run), env=env)
        ok("save archives the snapshot", "archived" in r.stdout, r.stdout + r.stderr)
        ok("...a second save is a no-op", "archived already" in tool("save", str(run), env=env).stdout)
        arch = tmp / "archive" / "sa-selftest-run"
        tars = list(arch.glob("*/layer-*.tar.gz"))
        metas = list(arch.glob("*.json"))
        meta = json.loads(metas[0].read_text()) if metas else {}
        ok("...with only the run's own layer", len(meta.get("own_layers") or []) == 1 and len(tars) == 1
           and tars[0].stat().st_size < 1 << 20, (meta.get("own_layers"), tars))
        blob = b"".join(subprocess.run(["zcat", str(f)], capture_output=True).stdout if f.suffix == ".gz" else f.read_bytes()
                        for f in arch.rglob("*") if f.is_file())
        ok("...and no secret in it", b"selftest-not-a-secret" not in blob and b"PLAIN=1" in blob
           and "AGENT_API_KEY" in meta.get("env_dropped", []))
        want = ["new", "y", "0", "1234:5678", "0", "PLAIN=1"]
        d("rmi", SNAP)
        r = tool("restore", str(run), env=env)
        ok("restore rebuilds it on its task image, still here", r.returncode == 0 and state() == want, r.stdout + r.stderr)
        d("rmi", SNAP)
        d("rmi", "sa-selftest/base:1")
        r = tool("restore", str(run), env=env)
        ok("with the task image gone, restore asks for the image built now", r.returncode == 1 and "--base" in r.stdout, r.stdout)
        d("run", "--name", "sa-selftest-b2", "--network", "none", IMG, "sh", "-c",
          "mkdir -p /opt/base/dir && echo a > /opt/base/a && echo b > /opt/base/b && echo x > /opt/base/dir/x && echo 2 > /opt/base/two")
        d("commit", "sa-selftest-b2", "sa-selftest/base:2")
        d("rm", "sa-selftest-b2")
        r = tool("restore", str(run), "--base", "sa-selftest/base:2", env=env)
        ok("...and rebuilds it there file by file", r.returncode == 0 and state() == want, r.stdout + r.stderr + str(state()))
    finally:
        for c in ("sa-selftest-b1", "sa-selftest-s1", "sa-selftest-b2"):
            d("rm", "-f", c, check=False)
        for i in (SNAP, "sa-selftest/base:1", "sa-selftest/base:2"):
            d("rmi", i, check=False)
        shutil.rmtree(tmp, ignore_errors=True)
    print("FAILED: " + ", ".join(FAILED) if FAILED else "PASS")
    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main())
