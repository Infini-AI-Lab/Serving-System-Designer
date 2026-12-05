"""The server under evaluation: /workspace/serve.sh (or /ref/launch.sh) in its own process group, tracked by pid."""
import os
import re
import subprocess
import time
from pathlib import Path

from common import (ENG, PORT, WORKSPACE, clean_env, iso, now, port_in_use, port_owners, ready, read_json, serving_ready,
                    start_group, stop_group, group_alive, tail, write_json, event)

STATE = ENG / "server" / "state.json"


def status():
    st = read_json(STATE)
    if not st:
        return None
    st["alive"] = group_alive(st["pgid"])
    st["ready"] = st["alive"] and ready()
    return st


class ServerError(RuntimeError):
    pass


ENGINE = Path("/ref/sglang")
SETUP = WORKSPACE / "setup.sh"
IGNORED = re.compile(r"(^|/)(__pycache__|\.pytest_cache|[^/]+\.egg-info|build|dist|target)(/|$)|\.(pyc|so|o)$")


def _engine_modified(repo: Path):
    """True when `repo` differs from the image's base commit (tracked diffs, agent commits, or non-build new files)."""
    def g(*args):
        return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, timeout=120)

    base = None
    marker = Path("/ref/engine_base_commit")
    if marker.is_file():
        sha = marker.read_text().strip()
        if sha and g("cat-file", "-e", f"{sha}^{{commit}}").returncode == 0:
            base = sha
    if not base:
        want = os.environ.get("SGLANG_BUILD_COMMIT", "").strip()
        if want and g("cat-file", "-e", f"{want}^{{commit}}").returncode == 0:
            base = want
            if g("merge-base", "--is-ancestor", want, "HEAD").returncode == 0:
                for ln in g("log", "--reverse", "--format=%H %ae", f"{want}..HEAD").stdout.splitlines():
                    parts = ln.split(None, 1)
                    if len(parts) == 2 and parts[1].strip() == "serving-env@localhost":
                        base = parts[0]
                    else:
                        break
    if base:
        if g("diff", "--quiet", "--no-renames", base).returncode != 0:
            return True
    else:
        if g("diff", "--quiet").returncode != 0 or g("diff", "--cached", "--quiet").returncode != 0:
            return True
    untracked = [x for x in g("ls-files", "--others", "--exclude-standard").stdout.splitlines() if x and not IGNORED.search(x)]
    return bool(untracked)


def prepare(log_dir):
    """Run /workspace/setup.sh before the server, so an engine edit survives a sandbox that does not have it.

    Acceptance runs in one of two places and they differ in exactly one way that matters:

      the agent's own sandbox   /ref/sglang still carries the edits; the server is already the patched one
      a fresh sandbox           /ref/sglang is pristine from the image; only /workspace was restored

    In the second, a serve.sh whose numbers depend on an engine patch would silently launch STOCK sglang and
    report a measurement of nothing -- on the 9B that is 108.9 s p90 reported as if it were 1.24 s. setup.sh
    is where the patch is re-applied, so acceptance runs it, and runs it where it is needed: when the engine
    tree is pristine. Where the edits are already live, re-applying is at best a no-op and at worst undoes
    work the agent did outside the patch, so it is skipped and said so.

    A setup.sh that fails is fatal. A config that cannot rebuild its own engine is not a deliverable."""
    if not SETUP.exists():
        return None
    dirty = None
    if (ENGINE / ".git").exists():
        try:
            dirty = _engine_modified(ENGINE)
        except Exception:  # noqa: BLE001
            dirty = None                     # cannot tell: run setup.sh, its own guard decides
    if dirty:
        event("setup_skipped", reason="the engine tree already carries the edits", engine=str(ENGINE))
        return {"ran": False, "reason": "engine tree already modified"}
    log = Path(log_dir or ENG / "server") / f"setup-{time.strftime('%Y%m%d-%H%M%S')}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    event("setup_started", script=str(SETUP), log=str(log))
    with open(log, "wb") as fh:
        r = subprocess.run(["bash", str(SETUP)], cwd=str(WORKSPACE), env=clean_env(),
                           stdout=fh, stderr=subprocess.STDOUT, timeout=1800)
    if r.returncode != 0:
        raise ServerError(f"{SETUP} exited with code {r.returncode}; the server was not started. "
                          f"Log tail ({log}):\n" + tail(log, 30))
    event("setup_finished", script=str(SETUP), log=str(log))
    return {"ran": True, "log": str(log)}


def start(ref=False, timeout=1200, wait=True, log_dir=None, quiet=False):
    """Start the server; returns its state. Raises ServerError with a log tail if it dies or never gets ready."""
    st = status()
    if st and st["alive"]:
        raise ServerError(f"a managed server is already running (pid {st['pgid']}, {st['script']})")
    if port_in_use(PORT):
        owners = port_owners(PORT)
        raise ServerError(f"port {PORT} is already in use (pids {owners or '?'})")
    script = os.environ.get("SE_REF_LAUNCH", "/ref/launch.sh") if ref else str(WORKSPACE / "serve.sh")
    if not Path(script).exists():
        raise ServerError(f"{script} does not exist")
    log_dir = Path(log_dir or ENG / "server")
    setup = None if ref else prepare(log_dir)       # /ref/launch.sh is ours and needs no rebuild
    log = log_dir / f"server-{time.strftime('%Y%m%d-%H%M%S')}.log"
    proc = start_group(["bash", script], log, cwd=str(WORKSPACE), env=clean_env())
    st = {"pgid": proc.pid, "script": script, "log": str(log), "started": now(), "started_at": iso(),
          "setup": setup}
    write_json(STATE, st)
    event("server_started", script=script, pid=proc.pid, log=str(log))
    if not wait:
        return st
    t0 = now()
    last_report = t0
    while True:
        if proc.poll() is not None:
            raise ServerError(f"{script} exited with code {proc.returncode} before becoming ready. Log tail ({log}):\n"
                              + tail(log, 30))
        if serving_ready():
            st["ready_s"] = round(now() - t0, 1)
            write_json(STATE, st)
            event("server_ready", script=script, ready_s=st["ready_s"])
            return st
        if now() - t0 > timeout:
            stop(reason="not ready in time")
            raise ServerError(f"{script} was not ready (GET /health 200 and GET /v1/models 200) within {timeout} s. "
                              f"Log tail ({log}):\n" + tail(log, 30))
        if not quiet and now() - last_report > 60:
            print(f"  waiting for the server ({int(now() - t0)} s)...", flush=True)
            last_report = now()
        time.sleep(2)


def stop(reason="requested"):
    st = read_json(STATE)
    if not st:
        return False
    was_alive = group_alive(st["pgid"])
    stop_group(st["pgid"], grace=30)
    for _ in range(30):
        if not port_in_use(PORT):
            break
        time.sleep(1)
    write_json(STATE.with_name("last.json"), st)
    STATE.unlink(missing_ok=True)
    if was_alive:
        event("server_stopped", script=st["script"], pid=st["pgid"], reason=reason)
    return was_alive
