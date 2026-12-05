"""Shared helpers for the acceptance runtime (pipeline, server, accept). Stdlib only."""
import json
import os
import signal
import socket
import subprocess
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ENG = Path(os.environ.get("SE_ENGAGEMENT", "/engagement"))
WORKSPACE = Path(os.environ.get("SE_WORKSPACE", "/workspace"))
RUNTIME = Path(__file__).resolve().parent
PORT = int(os.environ.get("SE_PORT", "8000"))                  # 8000 in the sandbox; override only for local tests
SERVE_URL = f"http://127.0.0.1:{PORT}"
# The agent's own key reaches the sandbox as AGENT_API_KEY (every harness's secret name), so it is named here: the
# contract promises serve.sh, setup.sh and the plugins "a clean environment (no API keys)" at acceptance.
SECRET_PREFIXES = ("AGENT_API", "ANTHROPIC_", "OPENAI_", "OPENROUTER_", "FIREWORKS_", "CLAUDE_", "MODAL_", "DAYTONA_")


def now():
    return time.time()


def iso(t=None):
    return datetime.fromtimestamp(t if t is not None else now(), timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def hm(seconds):
    seconds = max(0, int(seconds))
    h, m = divmod(seconds // 60, 60)
    return f"{h}h{m:02d}m" if h else f"{m}m{seconds % 60:02d}s"


def read_json(path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return default


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(path)


def engagement():
    return read_json(ENG / "engagement.json", {})


def time_left():
    return engagement().get("deadline", now()) - now()


def event(kind, **data):
    ENG.mkdir(parents=True, exist_ok=True)
    with open(ENG / "events.jsonl", "a") as f:
        f.write(json.dumps({"t": round(now(), 3), "time": iso(), "kind": kind, **data}) + "\n")


def clean_env(extra=None):
    """Environment for servers and plugins: the sandbox's, minus agent secrets."""
    env = {k: v for k, v in os.environ.items() if not k.startswith(SECRET_PREFIXES)}
    env.update(extra or {})
    return env


def start_group(cmd, log_path, cwd, env):
    """Start cmd in its own session / process group; returns the pid (== pgid)."""
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log = open(log_path, "ab")
    proc = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                            start_new_session=True)
    return proc


def pid_alive(pid):
    if not pid:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    try:  # a zombie is not alive
        return Path(f"/proc/{pid}/stat").read_text().split(")")[-1].split()[0] != "Z"
    except OSError:
        return False


def group_alive(pgid):
    try:
        os.killpg(pgid, 0)
        return True
    except (ProcessLookupError, PermissionError):
        return False


def stop_group(pgid, grace=20):
    if not pgid or not group_alive(pgid):
        return
    try:
        os.killpg(pgid, signal.SIGTERM)
    except ProcessLookupError:
        return
    deadline = now() + grace
    while now() < deadline and group_alive(pgid):
        time.sleep(0.5)
    if group_alive(pgid):
        try:
            os.killpg(pgid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def port_in_use(port=PORT):
    with socket.socket() as s:
        s.settimeout(1)
        return s.connect_ex(("127.0.0.1", port)) == 0


def port_owners(port=PORT):
    """PIDs listening on the port (best effort, via /proc)."""
    inodes = set()
    for table in ("/proc/net/tcp", "/proc/net/tcp6"):
        try:
            for line in Path(table).read_text().splitlines()[1:]:
                parts = line.split()
                if parts[3] == "0A" and int(parts[1].rsplit(":", 1)[1], 16) == port:
                    inodes.add(parts[9])
        except (OSError, IndexError, ValueError):
            pass
    owners = []
    for proc in Path("/proc").iterdir():
        if not proc.name.isdigit():
            continue
        try:
            for fd in (proc / "fd").iterdir():
                link = os.readlink(fd)
                if link.startswith("socket:[") and link[8:-1] in inodes:
                    owners.append(int(proc.name))
                    break
        except OSError:
            continue
    return owners


def ready(url=SERVE_URL, timeout=5):
    """Liveness: the server still answers. Cheap, so it is what the pipeline asks between parts of a run."""
    try:
        with urllib.request.urlopen(url + "/v1/models", timeout=timeout) as r:
            return r.status == 200
    except Exception:
        return False


def healthy(url=SERVE_URL, timeout=30):
    """GET /health returns 200: the server says it serves at full speed. SGLang answers 503 until its startup
    warmup has run (ServerStatus.Starting -> Up); /v1/models answers 200 before that.

    Startup only. On SGLang /health is a real 1-token generation: on a busy server it waits up to 20 s for output
    and can return 503 (and set UnHealthy) while nothing is wrong. Liveness mid-run is ready() (/v1/models)."""
    try:
        with urllib.request.urlopen(url + "/health", timeout=timeout) as r:
            return r.status == 200
    except Exception:
        return False


def serving_ready(url=SERVE_URL):
    """Startup readiness, the contract's: GET /health 200 AND GET /v1/models 200.

    SGLang responds to `/v1/models` as soon as the HTTP server binds, before initial forward-pass warmup, kernel
    JIT compilation, and autotuning finish. Requiring `/health` 200 as well ensures traffic is not queued behind
    startup compilation during the timed window."""
    return healthy(url) and ready(url)


def tail(path, n=40):
    try:
        with open(path, "rb") as f:
            f.seek(0, 2)
            size = f.tell()
            f.seek(max(0, size - 200_000))
            return "\n".join(f.read().decode(errors="replace").splitlines()[-n:])
    except OSError:
        return ""
