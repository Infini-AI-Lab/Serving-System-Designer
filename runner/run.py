#!/usr/bin/env python3
"""Run an agent harness on an environment task in a sandbox (see ARCHITECTURE.md).

  python runner/run.py [run] --env serving --task qwen3.8-27b-fp8-h200nvl0522-agentx-v2 --agent claude-code \
      [--backend modal|local] [--minutes 5] [--accept none|full] [--set model=z-ai/glm-5.3 --set effort=max]
  python runner/run.py accept <run_id>      # acceptance of a finished run's artifacts, in a fresh sandbox
  python runner/run.py resume <run_id>      # continue an interrupted run (reattach, or rebuild from the checkpoint)
  python runner/run.py reopen <run_id> --reason "..."   # continue a run the agent finished early, to its deadline

The runner only uses three interfaces: the Environment (<env>/env.py), the harness contract (agents/<name>/),
and the execution backend (backends/: where the sandbox runs -- Modal's cloud, or a local container)."""
import argparse
import contextlib
import gzip
import shutil
import importlib.util
import io
import json
import os
import re
import hashlib
import shlex
import signal
import stat
import subprocess
import sys
import tarfile
import tempfile
import time
import tomllib
from datetime import datetime, timezone
from pathlib import Path

import replay as replay_mod
import snapshot_archive  # noqa: E402
import credit  # noqa: E402
import claude_login  # noqa: E402
import codex_login  # noqa: E402
import run_names

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
import backends as B  # noqa: E402  (the repo root, after sys.path)

RUNS = REPO / "runs"
AGENT_HOME = "/opt/agent"
AGENT_LOGS = "/agent-logs"
# Holds the sandbox's GPU while the engagement has nothing on it, so no foreign job claims it on a shared host
# (agents/_lib/gpu_holder.py). It yields immediately to processes inside the engagement, holds nothing in the last
# 75 min, and is stopped before grading.
GPU_HOLDER = "/opt/_lib/gpu_holder.py"
PIDFILE = "/tmp/harness.pid"
CHECKPOINT_DIR = B.CHECKPOINT_DIR   # storage the backend mounts: survives the sandbox, shared with its replacement
# Filesystem snapshots: everything the agent changed, including outside /workspace. 0 turns them off. A `docker commit`
# of a running container copies its whole writable layer, so on a local disk that several runs share, the newest two
# snapshots of each run cost twice what the run wrote; a host that cannot afford that gives up rebuilding from a
# snapshot, and `resume` falls back to the task image plus the run's own directories.
SNAPSHOT_EVERY_S = float(os.environ.get("SERVING_ENV_SNAPSHOT_EVERY_S", 120))
ENGINE_SAVE_EVERY_S = 600          # how often the periodic sync also carries the engine's diff (save_engine)
HARNESS_STARTUP_S = 180             # a harness that exits this early, with no activity, crashed rather than finished
# A probe the sandbox does not answer says nothing about the harness: the agent inside keeps working without the host.
# One that stays unanswered this long pauses the run, its clock stopped where the outage began (drive).
OUTAGE_PAUSE_S = 20 * 60
FOREIGN_CHECK_S = 60                # how often the runner looks for another job's process on the run's GPU
HOST_NOTE = f"{AGENT_LOGS}/host-note.md"   # what the runner measured on the host, for the agent (the harness delivers it)


def log(msg):
    print(f"[runner {datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def save(record, run_dir):
    """Write run.json now. A run is resumable only if its record is on disk before anything goes wrong."""
    (Path(run_dir) / "run.json").write_text(json.dumps(record, indent=2))


# The sandbox stopped answering: preempted, timed out, or terminated. Each backend decides what "gone" looks like
# on its platform and raises this one exception; everything below keys on it and on nothing backend-specific.
SandboxLost = B.SandboxGone


# ------------------------------------------------------------------ loading the two sides

def load_env(env_name, task, minutes, brief=None):
    """--env serving -> envs/serving/env.py (a path also works)."""
    env_dir = (REPO / env_name).resolve()
    if not (env_dir / "env.py").exists():
        env_dir = (REPO / "envs" / env_name).resolve()
    if not (env_dir / "env.py").exists():
        sys.exit(f"no environment {env_name!r}: expected envs/{env_name}/env.py. Available: "
                 + ", ".join(sorted(p.name for p in (REPO / "envs").iterdir() if (p / "env.py").exists())))
    sys.path.insert(0, str(env_dir))
    spec = importlib.util.spec_from_file_location("task_env", env_dir / "env.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.Environment(task, minutes=minutes, brief=brief)


def find_agent(agent_name):
    """A harness's directory: a path, `agents/<name>`, or `agents/archive/<name>` (an arm retired from use, kept so the
    runs recorded on it still resume)."""
    for agent_dir in ((REPO / agent_name).resolve(), (REPO / "agents" / agent_name).resolve(), (REPO / "agents" / "archive" / agent_name).resolve()):
        if (agent_dir / "harness.toml").exists():
            return agent_dir
    return (REPO / "agents" / agent_name).resolve()


def agent_dir_of(agent_name):
    """`agents/<name>` or a path; its harness.toml parsed."""
    agent_dir = find_agent(agent_name)
    if not (agent_dir / "harness.toml").exists():
        sys.exit(f"no agent harness {agent_name!r}: expected agents/{agent_name}/harness.toml")
    return agent_dir, tomllib.loads((agent_dir / "harness.toml").read_text())


def cli_defaults(agent_dir, spec, config):
    """The defaults of the CLI a method runs on (agents/_lib/cli/<harness>/driver.json `config`: its version pins and
    settings), for an agent whose directory, or whose base's, holds a method.json. The agent's own [config] and --set win
    over them, and the flat key names stay as they were, so `--set dsh_version=...` and a resumed run's recorded config
    (run.json `agent_config`, used as it is) work unchanged."""
    dirs = [agent_dir] + ([Path(spec["base_dir"])] if spec.get("base_dir") else [])
    method = next((d / "method.json" for d in dirs if (d / "method.json").is_file()), None)
    if method is None:
        return {}
    name = config.get("harness") or json.loads(method.read_text()).get("default_cli") or "claude-code"
    driver = REPO / "agents" / "_lib" / "cli" / str(name) / "driver.json"
    return json.loads(driver.read_text()).get("config", {}) if driver.is_file() and "/" not in str(name) else {}


def harness_config(agent_name, sets):
    """The harness and its config with --set overrides applied, as AGENT_CONFIG will hold it; no secrets are read."""
    agent_dir = find_agent(agent_name)
    if not (agent_dir / "harness.toml").exists():
        sys.exit(f"no agent harness {agent_name!r}: expected agents/{agent_name}/harness.toml. Available: "
                 + ", ".join(sorted(p.name for p in (REPO / "agents").iterdir()
                                    if (p / "harness.toml").exists() and not p.name.startswith("_"))))
    spec = tomllib.loads((agent_dir / "harness.toml").read_text())
    # A harness may stand on another (`base = "s800-old"`): it ships only what differs, the base's files go into the image
    # first and its own over them, and its [config] and [secrets] fill in from the base's. a harness built on
    # another must not drift from its base by being a copy of it.
    if spec.get("base"):
        base_dir, base_spec = agent_dir_of(spec["base"])
        spec = {**base_spec, **spec, "config": {**base_spec.get("config", {}), **spec.get("config", {})},
                "secrets": {**base_spec.get("secrets", {}), **spec.get("secrets", {})}, "base_dir": str(base_dir)}
    config = dict(spec.get("config", {}))
    for item in sets:
        key, _, value = item.partition("=")
        try:
            config[key] = json.loads(value)
        except ValueError:
            config[key] = value
    return agent_dir, spec, {**cli_defaults(agent_dir, spec, config), **config}


def load_harness(agent_name, sets):
    """--agent claude-code -> agents/claude-code (a path also works)."""
    agent_dir, spec, config = harness_config(agent_name, sets)
    return agent_dir, spec, config, resolve_secrets(spec, config)


HOST_LOGIN = {}          # the secrets resolve_secrets took from a login of this server: variable -> host-claude | host-codex


def resolve_secrets(spec, config):
    """Read the harness's secrets on the host, choosing by endpoint where the harness offers a choice.

    A variable may name several providers. The entry whose `match_base_url` appears in the configured
    `base_url` wins, so `--set base_url=https://openrouter.ai/api` picks up the OpenRouter key with no other
    change; entries with no `match_base_url` are the fallback. Resolution depends on `config`, which is why
    this is separate from load_harness: a resumed run restores its own config (possibly with --set overrides
    on it) and has to resolve its secrets against THAT, not against the harness defaults."""
    HOST_LOGIN.clear()
    secrets = {}
    base_url = str(config.get("base_url", ""))
    for var, entry in spec.get("secrets", {}).items():
        sources = entry if isinstance(entry, list) else [entry]
        value, tried = "", []
        for source in sources:
            match = source.get("match_base_url")
            if match and match not in base_url:
                continue
            env_name, file_name = source.get("env"), source.get("file")
            if env_name and os.environ.get(env_name):
                tried.append(f"env {env_name}")
                value = os.environ.get(env_name, "")
                break
            if source.get("claude_login"):
                # This server's own Claude Code login (runner/claude_login.py): the access token only, refreshed on the
                # host first if it is about to expire; the runner keeps the sandbox's copy current while the run goes.
                tried.append(f"the host's Claude Code login ({source['claude_login']})")
                try:
                    value = claude_login.token_for_start(log, Path(source["claude_login"]).expanduser())
                    HOST_LOGIN[var] = "host-claude"
                except RuntimeError as e:
                    log(str(e))
                if value:
                    break
                continue
            if source.get("codex_login"):
                # This server's own Codex login (runner/codex_login.py), for the Codex CLI on a ChatGPT account: the
                # access token only, renewed on the host first when it has lapsed.
                tried.append(f"the host's Codex login ({source['codex_login']})")
                try:
                    value = codex_login.token_for_start(log, Path(source["codex_login"]).expanduser(), str(config.get("model") or ""))
                    HOST_LOGIN[var] = "host-codex"
                except RuntimeError as e:
                    log(str(e))
                if value:
                    break
                continue
            tried.append(" or ".join(filter(None, [f"env {env_name}" if env_name else "",
                                                   f"file {file_name}" if file_name else ""])))
            if env_name:
                value = os.environ.get(env_name, "")
            if not value and file_name:
                path = Path(file_name).expanduser()
                value = path.read_text().strip() if path.exists() else ""
            if value:
                break
        if not value:
            if any(s.get("optional") for s in sources):
                continue                     # an optional secret: the harness works without it, only less well
            where = "; ".join(t for t in tried if t) or f"no source declared for base_url {base_url or '(unset)'}"
            sys.exit(f"harness secret {var} not found: tried {where}")
        secrets[var] = value
    return secrets


def check_task_source(env, allow_local=False):
    """A graded run uses the task's dataset entry and nothing else. The environment says where it got the task;
    anything but the dataset is refused unless the caller opted in, and the source is recorded either way."""
    src = getattr(env, "source", None) or {}
    kind = src.get("kind", "dataset")
    if kind == "dataset":
        log(f"task from {src.get('repo')} @ {str(src.get('revision'))[:12]}")
    elif kind == "local-build" and not allow_local:
        sys.exit(f"the task came from a local build ({src.get('path')}), not its dataset entry. Graded runs use the "
                 f"dataset only: push the entry (tools/task_build.py --push), or pass --allow-local-task for a task "
                 f"that is not meant to be on the dataset (one composed in the UI).")
    elif kind == "engagement":
        log(f"task from a customer engagement entry ({src.get('path')}) -- recorded in run.json")
    else:
        log(f"WARNING: task from {kind} ({src.get('path')}), not the dataset entry -- recorded in run.json")


# ------------------------------------------------------------------ sandbox file transfer

def put_files(sb, files):
    """files: {remote_path: str | bytes | Path(file or dir)} -> extracted at / in the sandbox."""
    buf = io.BytesIO()
    # gzip at level 1: default level 9 is prohibitively slow on large multi-GB workspace trees.
    with tarfile.open(fileobj=buf, mode="w:gz", compresslevel=1) as tar:
        for remote, src in files.items():
            name = remote.lstrip("/")
            if isinstance(src, Path):
                tar.add(src, arcname=name, filter=lambda ti: None if "__pycache__" in ti.name else ti)
            else:
                data = src.encode() if isinstance(src, str) else src
                info = tarfile.TarInfo(name)
                info.size, info.mtime = len(data), int(time.time())
                info.mode = 0o755 if name.endswith(".sh") else 0o644
                tar.addfile(info, io.BytesIO(data))
    # A snapshot already contains files from the checkpoint, including hardlinks in engine worktrees. Explicitly
    # overwrite those entries when merging the saved directories back into the existing filesystem.
    r = sb.exec("tar xzf - -C / --no-same-owner --overwrite", stdin=buf.getvalue(), timeout=1800)
    if r.returncode != 0:
        raise RuntimeError(f"upload failed: {r.stderr[-500:]}")


HOTPATCH_OK = (".py", ".md", ".json", ".toml", ".yaml", ".txt")    # never a bash script (a running one reads itself as it goes)


def hotpatch_plan(record, args):
    """The files `run.py resume --patch-file` puts in, checked before anything of the run changes: each path is the
    agent's Python, doc or data file; the run's snapshot holds exactly the --patch-base version of it (its sha, read from
    the image without starting it); --patch-rev has it. Exits, the run untouched, on any mismatch."""
    if not (args.patch_base and args.patch_rev):
        sys.exit("--patch-file needs --patch-base and --patch-rev")
    agent = str(record.get("agent_dir") or f"agents/{record['agent']}")
    image = record.get("snapshot_image_id")
    if not image or record.get("backend") != "local":
        sys.exit("--patch-file: only a paused local run with a snapshot image (the files are checked in it before the resume)")
    git = lambda *a: subprocess.run(["git", "-C", str(REPO), *a], capture_output=True, check=True).stdout  # noqa: E731
    plan = []
    for rel in args.patch_file:
        if not rel.endswith(HOTPATCH_OK):
            sys.exit(f"--patch-file {rel}: only Python tools, docs and data files are patched in place")
        base, new = git("show", f"{args.patch_base}:{agent}/{rel}"), git("show", f"{args.patch_rev}:{agent}/{rel}")
        r = subprocess.run(["docker", "run", "--rm", "--network", "none", "--entrypoint", "sha256sum", image, f"{AGENT_HOME}/{rel}"],
                           capture_output=True, text=True, timeout=600)
        have = (r.stdout.split() or [""])[0]
        if r.returncode != 0 or have != hashlib.sha256(base).hexdigest():
            sys.exit(f"--patch-file {rel}: the run's {AGENT_HOME}/{rel} is not {args.patch_base}'s ({have[:12] or r.stderr.strip()[:200]}); "
                     f"nothing patched, the run is as it was")
        plan.append({"path": rel, "base_sha": have, "new": new, "new_sha": hashlib.sha256(new).hexdigest()})
    return {"base": args.patch_base, "rev": args.patch_rev, "files": plan}


def hotpatch_apply(sb, record, run_dir, plan, why):
    """Put the planned files in, each by an atomic replace that keeps the old file's owner and mode, and leave a note."""
    stage = "/tmp/hotpatch-stage"
    put_files(sb, {f"{stage}/{f['path']}": f["new"] for f in plan["files"]})
    script = ("import os, sys\n"
              f"stage, home = {stage!r}, {AGENT_HOME!r}\n"
              "for rel in sys.argv[1:]:\n"
              "    dst, src = os.path.join(home, rel), os.path.join(stage, rel)\n"
              "    st = os.stat(dst)\n"
              "    os.chown(src, st.st_uid, st.st_gid); os.chmod(src, st.st_mode & 0o7777)\n"
              "    os.replace(src, dst)\n")
    code, out = sh(sb, "python3 -c " + shlex.quote(script) + " " + " ".join(shlex.quote(f["path"]) for f in plan["files"]), timeout=120)
    if code != 0:
        raise RuntimeError(f"hotpatch failed: {out[-400:]}")
    stamp = time.strftime("%Y%m%d-%H%M%S")
    note = (f"hotpatch {stamp} at the resume, before the harness started: {plan['base']} -> {plan['rev']}\n" + (f"why: {why}\n" if why else "")
            + "".join(f"  {f['path']}  {f['base_sha'][:12]} -> {f['new_sha'][:12]}\n" for f in plan["files"]))
    put_files(sb, {f"{AGENT_LOGS}/hotpatch-{stamp}.txt": note})
    record.setdefault("hotpatches", []).append({"at": time.time(), "base": plan["base"], "rev": plan["rev"], "why": why,
                                                "files": [{k: f[k] for k in ("path", "base_sha", "new_sha")} for f in plan["files"]]})
    save(record, run_dir)
    log(note.strip())


def sh(sb, cmd, timeout=600):
    """Run a command in the sandbox; (returncode, stdout text). Raises SandboxLost if the machine is gone."""
    r = sb.exec(cmd, timeout=timeout)
    return r.returncode, r.text


def sandbox_gone(sb):
    return not sb.alive()


def guard(sb, fn, *args, **kwargs):
    """Run a sandbox call, turning 'the machine disappeared' into SandboxLost wherever it happens."""
    try:
        return fn(*args, **kwargs)
    except SandboxLost:
        raise
    except Exception as e:
        if sandbox_gone(sb):
            raise SandboxLost(f"{type(e).__name__}: {e}") from e
        raise


SYNC_OVERLAP_S = 120          # an incremental sync also takes what changed this long before the last one began


def sync(sb, run_dir, paths, max_file_mb=50, since=None, timeout=600):
    """Copy sandbox paths into run_dir (files larger than max_file_mb skipped, except the transcript); with `since` (an
    epoch), only the files whose inode changed after it (ctime: a write, a rename, a mode change), less SYNC_OVERLAP_S.

    The cap keeps model weights and server logs off the host. The transcript is the run's trajectory and the
    byte offset a host-sync resume replays from; a 12-hour run passes 50 MB, and a capped transcript froze on
    the host while the sandbox's kept growing."""
    existing = " ".join(paths)
    # Never a login: Claude Code's .credentials.json is a link out of AGENT_LOGS (agents/_lib/harness.sh), which -type f
    # skips already; the name test keeps it out should the CLI ever write one in its place.
    newer = f" -newerct @{int(since) - SYNC_OVERLAP_S}" if since else ""
    cmd = (f"cd / && find {existing} -type f{newer} ! -name .credentials.json "
           f"\\( -size -{max_file_mb}M -o -path {AGENT_LOGS}/transcript.jsonl \\)"
           f" 2>/dev/null | sed 's|^/||' | "
           f"tar czf - --no-recursion -T - 2>/dev/null")
    data = sb.exec(cmd, timeout=timeout).stdout
    if not data:
        return
    extract_copy(data, run_dir / "files", spool_dir=run_dir)


def sync_run(sb, env, record, run_dir, timeout=600):
    """Sync the run's paths (agent logs and task artifacts) onto the host incrementally since record["synced_at"],
    avoiding full-workspace re-archiving across large builder worktrees."""
    began = time.time()
    guard(sb, sync, sb, run_dir, [AGENT_LOGS] + env.artifacts, since=record.get("synced_at"), timeout=timeout)
    record["synced_at"] = began
    try:
        alive = loops_alive(run_dir)
    except Exception as e:  # noqa: BLE001 - a summary is never the reason a sync fails
        alive = {"error": f"{type(e).__name__}: {e}"}
    if alive is not None:
        record["loops_alive"] = alive


def loops_alive(run_dir, now=None):
    """Whether the engagement's two loops are alive, from the host's copy of its logs, for run.json (used by the batch
    scheduler and UI): the agent's last activity, and the outer loop's heartbeat, re-arms by its watchdog, revivals,
    hold, and the outer-loop sessions the account refused and those retried (agents/s800-ssd/hermit: heartbeat.json,
    watch.json, stream.json, revivals.jsonl, builders.json). None for a run without the outer loop's records."""
    logs = Path(run_dir) / "files" / AGENT_LOGS.lstrip("/")
    now = float(now or time.time())

    def load(path, default):
        try:
            return json.loads(path.read_text())
        except (OSError, ValueError):
            return default

    out = {"t": round(now)}
    activity = logs / "activity.log"
    if activity.is_file():
        out["agent_activity_age_s"] = round(now - activity.stat().st_mtime)
    hermit = logs / "hermit"
    if not hermit.is_dir():
        return out if len(out) > 1 else None
    beat = load(hermit / "heartbeat.json", {}) or {}
    watch = load(hermit / "watch.json", {}) or {}
    state = load(hermit / "stream.json", {}) or {}
    rows = load(hermit / "builders.json", []) or []
    rows = [r for r in rows if isinstance(r, dict)]
    revivals = [ln for ln in (hermit / "revivals.jsonl").read_text().splitlines() if ln.strip()] if (hermit / "revivals.jsonl").is_file() else []
    restarts = watch.get("restarts") or []
    out.update({
        "stream_heartbeat_age_s": round(now - float(beat["t"])) if beat.get("t") else None,
        "stream_heartbeat": beat.get("what"),
        "stream_restarts": len(restarts),
        "stream_last_restart": (restarts[-1].get("causes") if restarts else None),
        "stream_watch_age_s": round(now - float(watch["t"])) if watch.get("t") else None,
        "stream_watch_ticks": int(watch.get("ticks") or 0),
        "stream_revivals": len(revivals),
        "stream_attempts": state.get("attempts"),
        "stream_degraded": (state.get("degraded") or {}).get("why"),
        "sessions_working": sum(1 for r in rows if r.get("status") == "building"),
        "sessions_refused": sum(1 for r in rows if r.get("limited")),
        "sessions_retried": sum(1 for r in rows if r.get("retried_by")),
    })
    return out


def own_inode(path):
    """Give `path` an inode of its own when it shares one: the bytes stay, the other names keep theirs."""
    try:
        if os.lstat(path).st_nlink < 2:
            return
        tmp = f"{path}.own-inode"
        shutil.copy2(path, tmp)
        os.replace(tmp, path)
    except OSError:
        pass


def extract_copy(data, dest, spool_dir=None):
    """Extract a gzipped tar of sandbox files into the host copy, every path in an inode of its own.

    tarfile writes a regular file in place (open "wb"), so once two host paths share an inode every later sync would write
    one path's bytes through to the others. Any path sharing an inode is therefore unlinked before extraction, and
    hard-link archive entries are materialized as independent copies."""
    dest = Path(dest)
    linked = []

    def fresh(member, path):
        member = tarfile.data_filter(member, path)
        if member is not None and not member.isdir():
            target = os.path.join(path, member.name)
            # Read-only files (such as 0444 git objects) cannot be opened "wb" in place after a restore: ensure the parent
            # directory is writable and unlink the target before extracting.
            with contextlib.suppress(OSError):
                parent = os.path.dirname(target)
                mode = os.stat(parent).st_mode
                if not mode & stat.S_IWUSR:
                    os.chmod(parent, mode | stat.S_IWUSR)
            with contextlib.suppress(OSError):
                st = os.lstat(target)
                if st.st_nlink > 1 or (stat.S_ISREG(st.st_mode) and not st.st_mode & stat.S_IWUSR):
                    os.unlink(target)
            if member.islnk():
                linked.append(target)
        return member

    try:
        with tarfile.open(fileobj=io.BytesIO(data), mode="r|gz") as tar:
            tar.extractall(dest, filter=fresh)
    except tarfile.StreamError:
        # Replacing an existing hard link can seek back to its data. Spool once on the run disk so that
        # extraction can seek without restarting gzip for every link.
        with tempfile.TemporaryFile(dir=spool_dir or dest) as spool, gzip.GzipFile(fileobj=io.BytesIO(data)) as decoded:
            shutil.copyfileobj(decoded, spool, length=1024 * 1024)
            spool.seek(0)
            with tarfile.open(fileobj=spool, mode="r:") as tar:
                tar.extractall(dest, filter=fresh)
    for target in linked:
        own_inode(target)


HARNESS_NOTICE = "harness:"         # a line the harness writes about ITSELF, not a thing the agent did


class Activity:
    """Follows $AGENT_LOGS/activity.log and prints new lines. Harnesses decide what to report there; the runner
    knows no agent's output format.

    Two counters, because they answer different questions. `offset` is bytes consumed, which is where to resume
    reading. `agent_lines` is how many of those lines were the agent doing something -- which is what the
    failed-to-start check needs, and is NOT the same number: the harness writes its own lifecycle notices to
    this same log, so a harness that died before starting the agent still moves `offset`."""

    def __init__(self, sb, path):
        self.sb, self.path, self.offset, self.buf = sb, path, 0, b""
        self.agent_lines = 0

    def poll(self):
        data = self.sb.exec(f"tail -c +{self.offset + 1} {self.path} 2>/dev/null | head -c 2000000",
                            timeout=120).stdout
        self.offset += len(data)
        self.buf += data
        *lines, self.buf = self.buf.split(b"\n")
        for line in lines:
            text = line.decode(errors="replace").strip()
            if text:
                if not text.startswith(HARNESS_NOTICE):
                    self.agent_lines += 1
                log(text[:400])


# ------------------------------------------------------------------ acceptance

def interpret(env, result):
    """Let the environment annotate its own result. Optional: a harness-agnostic runner cannot know what a
    reward means, but the environment can, and a number recorded without what it should be compared against
    gets misread later -- as $9.0878 was, against a baseline measured on a different seed."""
    fn = getattr(env, "summarize_acceptance", None)
    if not fn or not isinstance(result, dict):
        return result
    try:
        extra = fn(result)
        if isinstance(extra, dict):
            result = {**result, **extra}
    except Exception as e:  # noqa: BLE001  an annotation is never worth losing a graded result over
        log(f"acceptance annotation failed: {type(e).__name__}: {e}")
    return result


GRADE_CLEAN_WAIT_S = float(os.environ.get("SERVING_ENV_GRADE_CLEAN_WAIT_S", 1800))   # for another job to leave the GPU


def foreign_gpu_use(sb):
    try:
        return sb.foreign_gpu_use()
    except Exception:  # noqa: BLE001  a check that cannot be made is not evidence of contention
        return []


def note_foreign_gpu(sb, record, seen, shared, now=None):
    """Tell the agent when another job's process comes onto the run's GPU, and when it leaves; returns what is there now.

    Inside the sandbox nvidia-smi cannot name host processes outside its PID namespace, which could otherwise make
    foreign GPU allocations look like leaked memory from a crashed engine server. The runner inspects GPU processes from
    the host, notifies the agent when a foreign job arrives or leaves, and records each episode in run.json's gpu_shared."""
    now = time.time() if now is None else now
    stamp = time.strftime("%H:%M UTC", time.gmtime(now))
    events = record.setdefault("gpu_shared", [])
    new = [p for p in seen if p not in shared]
    if new:
        log(f"another job's process is on the run's GPU: {'; '.join(new)[:300]}")
        if shared and events:
            events[-1]["processes"] = sorted(set(events[-1]["processes"]) | set(new))
        else:
            events.append({"from": now, "processes": list(seen)})
        text = (f"At {stamp} another job's process came onto this engagement's GPU: {'; '.join(seen)[:400]}. It runs outside "
                f"your machine: an external job on this shared host. That is why nvidia-smi inside shows it without a name. "
                f"It is not a process of yours, and not memory left by a server you stopped, so a GPU reset or undoing your "
                f"changes will not remove it. While it is there the GPU's memory and compute are shared: a server started now "
                f"gets a smaller memory pool, and a measurement is not comparable with your others. Work on code, reading or "
                f"analysis, and measure once a note says the GPU is clean; the runner checks every minute.")
    elif shared and not seen:
        began = events[-1]["from"] if events else now
        if events:
            events[-1]["to"] = now
        log(f"the other job's process has left the run's GPU after {(now - began) / 60:.0f} min")
        text = (f"At {stamp} the other job's process left this engagement's GPU, which is yours alone again. It was there "
                f"from {time.strftime('%H:%M UTC', time.gmtime(began))}: a measurement taken in that window shared the GPU, "
                f"so run it again if it decides anything.")
    else:
        return list(seen)
    try:
        put_files(sb, {HOST_NOTE: text + "\n"})
    except Exception as e:  # noqa: BLE001  the log and run.json keep it
        log(f"could not leave the agent the host note: {type(e).__name__}: {e}")
    return list(seen)


def wait_for_clean_gpu(sb, limit_s=GRADE_CLEAN_WAIT_S):
    """Another job's process on the grading GPU, still there after waiting up to limit_s for it to leave; [] if clean.
    The grader's server sizes its memory pool from what is free when it starts: a job that took the GPU while the
    agent's server was down left a graded server with a KV pool a sixth of its usual size, which ran out and crashed."""
    seen = foreign_gpu_use(sb)
    if seen:
        log(f"acceptance: the GPU has another job's process ({'; '.join(seen)[:300]}); waiting up to "
            f"{limit_s / 60:.0f} min for it to leave before grading")
    end = time.time() + limit_s
    while seen and time.time() < end:
        time.sleep(30)
        seen = foreign_gpu_use(sb)
        if not seen:
            log("acceptance: the GPU is clean")
    return seen


def run_acceptance(sb, acceptance):
    """Upload the grader bundle, run the environment's acceptance command detached, poll it, return its result.

    A grading that shared its GPU with another job is not a measurement of the deliverable: it is recorded, with the
    processes seen and when, and its reward is withheld (reward_if_valid keeps the number), so it reads as invalid
    rather than as a score."""
    # The grader's server sizes its pool from free memory: the holder is gone first (it holds nothing this late anyway).
    with contextlib.suppress(Exception):
        sh(sb, f"[ -f {GPU_HOLDER} ] && AGENT_LOGS={AGENT_LOGS} python3 {GPU_HOLDER} --stop --wait 30 >/dev/null 2>&1; true", timeout=90)
    at_start = wait_for_clean_gpu(sb)
    during = {}
    log("acceptance: uploading the grader bundle")
    put_files(sb, {**acceptance["upload"], **acceptance.get("overrides", {})})
    cmd = " ".join(shlex.quote(c) for c in acceptance["command"])
    sh(sb, f"setsid nohup {cmd} > /tmp/acceptance.log 2>&1 < /dev/null & echo $! > /tmp/acceptance.pid")
    log("acceptance: running")
    t_end, last = time.time() + acceptance["timeout_s"], None
    while time.time() < t_end:
        time.sleep(30)
        if acceptance.get("progress"):
            _, out = sh(sb, f"cat {acceptance['progress']} 2>/dev/null", timeout=60)
            try:
                phase = json.loads(out).get("phase")
            except ValueError:
                phase = None
            if phase and phase != last:
                log(f"acceptance: {phase}")
                last = phase
        for proc in foreign_gpu_use(sb):
            if proc not in during:
                during[proc] = time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())
                log(f"acceptance: WARNING another job's process is on the grading GPU: {proc}")
        if sh(sb, "kill -0 $(cat /tmp/acceptance.pid) 2>/dev/null", timeout=60)[0] != 0:
            break
    else:
        log("acceptance: timed out")
    _, out = sh(sb, "tail -40 /tmp/acceptance.log", timeout=60)
    log("acceptance output:\n" + out.strip())
    _, out = sh(sb, f"cat {acceptance['result']} 2>/dev/null", timeout=60)
    try:
        result = json.loads(out)
    except ValueError:
        result = {"error": "no result", "output": out[-2000:]}
    if at_start or during:
        result["gpu_contention"] = {"at_start": at_start, "during": [{"process": p, "first_seen": t} for p, t in during.items()]}
        result["reward_if_valid"] = result.get("reward")
        result["reward"] = None
        result["invalid"] = "the grading GPU was shared with another job; re-grade with `run.py accept`"
        log(f"acceptance: INVALID, the GPU was shared ({len(at_start)} process(es) at the start, {len(during)} during); "
            f"reward {result['reward_if_valid']} withheld")
    return result


# GPU sandboxes are preemptible (a sandbox without a GPU is not). Modal interrupts the container's main process
# first, so that process is a trap that flushes the run's state to a shared filesystem before the machine goes away.
# Without it the newest work would be whatever the host last pulled, up to a sync interval old. A local container
# gets the same trap: `docker stop` and the backend's timeout both deliver SIGTERM to it.
PREEMPT_TRAP = r"""
# The sandbox's main process. Modal interrupts it before taking the machine away, so this is the last chance to save
# anything the periodic filesystem snapshot has not captured yet. Daytona's spot GPUs give no warning at all, and
# have no snapshots: there, SE_PERIODIC_CKPT_S makes it save on a timer instead, and the save includes a delta of
# everything else the agent changed (packages, a patched engine, built kernels, caches).
#
# save() copies the run's own directories -- the deliverable, the engagement, the agent's session -- and, when
# periodic, the delta: every regular file changed since the run first started (START survives resumes, so a restored
# file, which keeps its time, is still in the next delta). It writes beside the last good copy and swaps, so an
# eviction mid-save leaves the previous one whole.
D="$CKPT/$RUN_ID"
mkdir -p "$D"
[ -f "$D/START" ] || date +%%s > "$D/START"
save() {
  N="$D/full.new"; rm -rf "$N" "$D/delta.tar.new"; mkdir -p "$N"
  B=$(stat -c%%s %(agent_logs)s/transcript.jsonl 2>/dev/null || echo 0)
  for d in /workspace /engagement %(agent_logs)s; do
    [ -d "$d" ] && timeout 60 cp -a --parents "$d" "$N/" 2>/dev/null
  done
  if [ -n "$SE_PERIODIC_CKPT_S" ]; then
    touch -d "@$(cat "$D/START")" /tmp/.se-since
    timeout 300 find / -xdev \( -path /proc -o -path /sys -o -path /dev -o -path /run -o -path /tmp \
        -o -path "$CKPT" -o -path /models -o -path /workspace -o -path /engagement -o -path %(agent_logs)s \) -prune \
        -o -path /etc/hostname -o -path /etc/hosts -o -path /etc/resolv.conf \
        -o -type f -newer /tmp/.se-since -size -256M -print0 2>/dev/null \
      | timeout 300 tar --null -T - -cf "$D/delta.tar.new" 2>/dev/null
    [ -f "$D/delta.tar.new" ] && mv -f "$D/delta.tar.new" "$D/delta.tar"
  fi
  rm -rf "$D/full.old"; [ -d "$D/full" ] && mv "$D/full" "$D/full.old"; mv "$N" "$D/full"; rm -rf "$D/full.old"
  sync
  echo "$(date -u +%%FT%%TZ) transcript_bytes=$B" > "$D/$1"
}
flush() {
  save PREEMPTED
  echo flushed >> "$D/PREEMPTED"
  exit 0
}
trap flush INT TERM HUP
last=$(date +%%s)
while :; do
  sleep 5 & wait $!
  if [ -n "$SE_PERIODIC_CKPT_S" ] && [ $(( $(date +%%s) - last )) -ge "$SE_PERIODIC_CKPT_S" ]; then
    save PERIODIC; last=$(date +%%s)
  fi
done
"""


GPU_WAIT_S = float(os.environ.get("SERVING_ENV_GPU_WAIT_S", 6 * 3600))   # how long to wait for a free GPU
GPU_POLL_S = 10.0      # poll frequently so freed GPUs on a shared host are claimed promptly
DEADLINE_FILE = "task-deadline"            # in AGENT_LOGS: the deadline in force, which the harness, hooks and tools read over TASK_DEADLINE
PAUSES_FILE = "pauses.json"                # in AGENT_LOGS: this run's pauses ({from, to}), so what goes by the clock inside (the outer
                                           # loop's stall, a session's minutes) leaves them out (agents/s800-ssd/hermit/clock.py)


def pauses_text(record):
    """The run's pauses as the sandbox is given them: every one that ended, oldest first."""
    rows = [{"from": float(p["from"]), "to": float(p["to"]), "for": p.get("for")} for p in record.get("pauses") or []
            if isinstance(p, dict) and p.get("from") and p.get("to")]
    return json.dumps(sorted(rows, key=lambda r: r["from"])) + "\n"
PAUSE_FILE = "pause-requested"                                           # in the run's directory; see evaluation_results/evolve.py
CREDIT_FILE = "credit-exhausted"     # in AGENT_LOGS: the harness found the API key out of credit (agents/_lib/harness.sh)
CREDIT_PAUSE_FLOOR_S = 900           # under this much budget left, the harness parks to the deadline instead


BENCH_DIR = "/bench"         # in the agent's sandbox: the outer loop's quick-check queue (a link into the synced logs)


def bench_wanted(config):
    return str((config or {}).get("bench") or "").lower() in ("true", "1", "yes")


def start_bench(sb, record, deadline):
    """The outer loop's quick checks (agent config `bench`; agents/s800-ssd/hermit/bench_worker.py), in the agent's own
    sandbox: the outer loop requests checks, and the main agent runs each check on its single GPU (`explore check`).
    This process only keeps quick checks enabled until the finish phase. No secrets: it reads only the
    deadline. One per sandbox; a resumed run gets it again (start_harness)."""
    if not bench_wanted(record.get("agent_config")):
        return
    code, out = sh(sb, f"mkdir -p {AGENT_LOGS}/bench && ln -sfn {AGENT_LOGS}/bench {BENCH_DIR} && "
                       f"[ -f {AGENT_HOME}/hermit/bench_worker.py ] && ! pgrep -f '^python3 {AGENT_HOME}/hermit/bench_worker\\.py' >/dev/null && cd / && "
                       f"(TASK_DEADLINE={int(deadline)} AGENT_LOGS={AGENT_LOGS} S800_BENCH_DIR={BENCH_DIR} TASK_WORKDIR=/workspace "
                       f"setsid nohup nice -n 5 python3 {AGENT_HOME}/hermit/bench_worker.py >> {AGENT_LOGS}/bench/worker.log 2>&1 < /dev/null &); true",
                    timeout=120)[:2]
    log("the outer loop's quick checks are on: the main agent runs them on its GPU" if code == 0 else
        f"the outer loop's quick checks could not be started ({str(out).strip()[-200:]}): the run goes on without them")


def create_sandbox(env, image, timeout, secrets=None, run_id="adhoc", backend=None, on_wait=None, purpose="runs"):
    """A sandbox on the task's GPUs. When they are all taken right now (NoFreeGPU), wait for one: retry every GPU_POLL_S
    for up to SERVING_ENV_GPU_WAIT_S (default 6 h), calling on_wait(message) so the run record can say so. Nothing of
    the run has started while it waits -- the agent's clock starts when the sandbox exists."""
    backend = backend or B.get_backend(None, getattr(env, "backend", None))
    trap = PREEMPT_TRAP % {"agent_logs": AGENT_LOGS}
    deadline = time.time() + GPU_WAIT_S
    while True:
        sb = _claim_sandbox(backend, env, image, timeout, trap, secrets, run_id, purpose, deadline, on_wait)
        try:
            contested = _claim_contested(sb)
        except BaseException:
            log(f"terminating {sb.id}: interrupted while its GPUs were checked")
            with contextlib.suppress(Exception):
                sb.terminate()
            raise
        if not contested:
            return sb
        # Release any GPU where a foreign job started concurrently during the claim window.
        log(f"another job came onto this sandbox's GPU as it was claimed ({'; '.join(contested)[:200]}): giving the "
            f"sandbox up and waiting for a GPU no one else holds")
        try:
            sb.terminate()
        except Exception:  # noqa: BLE001
            pass
        time.sleep(GPU_POLL_S)


CLAIM_CHECK_S = 20.0     # how long a new sandbox's GPUs are watched for a job that took them in the same moment


def _claim_contested(sb, checks=3):
    """Another job's processes on a new sandbox's GPUs within CLAIM_CHECK_S of its start, or []."""
    for i in range(checks):
        found = foreign_gpu_use(sb)
        if found:
            return found
        if i < checks - 1:
            time.sleep(CLAIM_CHECK_S / (checks - 1))
    return []


def _claim_sandbox(backend, env, image, timeout, trap, secrets, run_id, purpose, deadline, on_wait):
    """A started sandbox on free GPUs, waiting for them as create_sandbox says."""
    said = 0.0
    while True:
        try:
            sb = backend.create(image, resources=B.Resources(**env.sandbox), timeout_s=timeout, entrypoint=trap,
                                secrets=secrets, run_id=run_id, purpose=purpose)
            break
        except B.NoFreeGPU as e:
            if time.time() > deadline:
                raise RuntimeError(f"no free GPU after waiting {GPU_WAIT_S / 3600:g} h: {e}") from e
            if time.time() - said >= 600:
                log(f"waiting for a GPU: {e}; trying every {GPU_POLL_S:g} s")
                said = time.time()
                if on_wait:
                    on_wait(str(e))
            time.sleep(GPU_POLL_S)
    log(f"sandbox {sb.id} ({backend.name}); waiting for it to start")
    # Until this function returns, the caller has no `sb` to put in a `finally`, so the sandbox is ours to
    # clean up. The GPU wait below is not a formality -- it has taken 13 minutes -- and it is exactly when a
    # human cancels, because a long wait is what prompts the cancelling. An interrupt here used to propagate
    # out before the `return`, leaving the caller's try/finally unreachable and the sandbox holding its GPU
    # until the backend's own timeout. BaseException, not Exception: KeyboardInterrupt is the case that matters.
    try:
        log(sh(sb, "nvidia-smi -L", timeout=7200)[1].strip())
    except BaseException:
        log(f"terminating {sb.id}: it never finished starting")
        try:
            sb.terminate()
        except Exception:  # noqa: BLE001
            pass
        raise
    return sb


def accept_main(argv):
    """runner/run.py accept <run_id>: run acceptance on a finished run's collected artifacts, in a fresh sandbox."""
    ap = argparse.ArgumentParser(prog="run.py accept")
    ap.add_argument("run_id")
    ap.add_argument("--task", help="grade the deliverable under a different task of the same environment -- a v2 "
                                   "of the traffic it was built for, say. The original run record is untouched; the "
                                   "acceptance entry names the task it was graded under.")
    ap.add_argument("--backend", choices=B.names(), help="where to run it (default: the run's own backend)")
    args = ap.parse_args(argv)
    run_dir = run_names.run_dir(args.run_id, RUNS)       # a finished run may be in runs/archive
    record = json.loads((run_dir / "run.json").read_text())
    task = args.task or record["task"]
    env = load_env(record["env"], task, record["budget_s"] / 60, record.get("brief"))
    check_task_source(env, allow_local=(record.get("task_source") or {}).get("kind") == "local-build")
    acceptance = env.acceptance()
    inputs = env.acceptance_inputs(run_dir / "files")
    out_dir = run_dir / f"acceptance-{time.strftime('%Y%m%d-%H%M%S')}"
    out_dir.mkdir()
    log(f"acceptance of {args.run_id} ({record['env']}/{task}"
        + (f", originally {record['task']}" if task != record["task"] else "") + f") in a fresh sandbox; restoring {list(inputs)}")
    backend = B.get_backend(args.backend or record.get("backend", "modal"))
    sb = create_sandbox(env, env.image(), acceptance["timeout_s"] + 1800, run_id=args.run_id, backend=backend,
                        purpose="acceptance")
    try:
        # Hold the GPU immediately during file upload so no foreign job claims it before the grader's server starts;
        # the holder yields once the server initializes.
        start_gpu_holder(sb, time.time() + acceptance["timeout_s"] + 1800)
        put_files(sb, env.task_files(args.run_id, time.time()))
        put_files(sb, inputs)
        result = interpret(env, run_acceptance(sb, acceptance))
        (out_dir / "result.json").write_text(json.dumps(result, indent=2))
        sync(sb, out_dir, [acceptance["outputs"]] if acceptance.get("outputs") else [])
        record.setdefault("acceptances", []).append({"dir": out_dir.name, "sandbox_id": sb.id,
                                                      "task_source": getattr(env, "source", None),
                                                      "backend": backend.name, "execution": sb.meta,
                                                      "fresh_sandbox": True, "task": task,
                                                      "reward": result.get("reward"), "gates": result.get("gates")})
        (run_dir / "run.json").write_text(json.dumps(record, indent=2))
        log(f"reward {result.get('reward')} gates {result.get('gates')}")
    finally:
        sb.terminate()
        log(f"done: {out_dir}")


# ------------------------------------------------------------------ main

def build_image(env, agent_dir, config, spec=None):
    """The environment's image description plus the harness, still as data: the backend builds it."""
    image = B.ImageSpec.from_data(env.image())
    # The optional shared helpers (agents/_lib) sit next to the harness in the image, so a harness that sources
    # ../_lib/harness.sh finds it at the same relative path it has in the repository.
    lib = agent_dir.parent / "_lib"
    if not lib.is_dir() and agent_dir.parent.name == "archive":          # an archived arm (agents/archive/<name>): agents/_lib
        lib = agent_dir.parent.parent / "_lib"
    if lib.is_dir():
        image.copy(lib, str(Path(AGENT_HOME).parent / "_lib"), ignore=["__pycache__"])
    base = Path(spec["base_dir"]) if spec and spec.get("base_dir") else None
    if base:                                  # the base first; the harness's own files land over it
        image.copy(base, AGENT_HOME, ignore=["__pycache__"])
    image.copy(agent_dir, AGENT_HOME, ignore=["__pycache__"]).env({"AGENT_CONFIG": json.dumps(config)})
    if (agent_dir / "install.sh").exists() or (base and (base / "install.sh").exists()):
        image.run(f"bash {AGENT_HOME}/install.sh")
    return image


def harness_revision(record):
    """The repository's commit, and whether the agent's directory had uncommitted changes, as this harness start saw them."""
    agent = str(record.get("agent_dir") or "agents")
    run = lambda *a: subprocess.run(["git", "-C", str(REPO), *a], capture_output=True, text=True, timeout=30).stdout.strip()  # noqa: E731
    try:
        return {"commit": run("rev-parse", "HEAD")[:12],
                "dirty": bool(run("status", "--porcelain", "--", agent, "agents/_lib", "envs/serving/runtime"))}
    except (OSError, subprocess.SubprocessError):
        return {}


RELAYS = {}               # sandbox id -> the login's Relay, for runs logged in with an account of this server
LOGINS = {"host-claude": claude_login, "host-codex": codex_login}


def relay_for(sb, record):
    """The relay that keeps this sandbox's lent login current, or None for a run on a key."""
    kind = LOGINS.get(record.get("login"))
    if kind is None:
        return None
    return RELAYS.setdefault(sb.id, kind.Relay(sb, log, model=str(record["agent_config"].get("model") or "")))


def start_harness(sb, env, record, run_dir, deadline, resumed=False):
    """Write the task files and start the harness detached, with the task interface in its environment."""
    # Task files compute the deadline as start + budget, so pass the effective start matching the active deadline
    # across pauses or reopens.
    put_files(sb, env.task_files(record["run_id"], deadline - record.get("budget_s", deadline - record["started_at"])))
    put_files(sb, {f"{AGENT_LOGS}/{DEADLINE_FILE}": f"{int(deadline)}\n",   # a stale one from a move would override TASK_DEADLINE
                   f"{AGENT_LOGS}/{PAUSES_FILE}": pauses_text(record)})
    seed = record.get("seed_workspace") or {}
    if seed and not resumed:
        # Seed /workspace with initial deliverables (--seed-workspace) before the first session; resumed runs already
        # carry their workspace in the snapshot.
        src = Path(seed["from"])
        put_files(sb, {f"/workspace/{rel}": src / rel for rel in seed["files"]})
    task_env = {**env.task_interface(), "TASK_DEADLINE": str(int(deadline)), "AGENT_LOGS": AGENT_LOGS,
                "AGENT_CONFIG": json.dumps(record["agent_config"])}
    if record.get("budget_s"):
        # Total engagement budget in seconds (invariant across pauses with the clock stopped, used to scale outer-loop windows).
        task_env["TASK_BUDGET_S"] = str(int(record["budget_s"]))
    relay = relay_for(sb, record)
    if relay:
        relay.tick()
        if record.get("login") == "host-claude":    # the harness reads the newest token from this file before each session
            task_env["AGENT_LOGIN_FILE"] = claude_login.LOGIN_FILE
        else:                                       # the Codex driver links its auth.json to this file
            task_env["AGENT_CODEX_AUTH"] = codex_login.SANDBOX_AUTH
    if resumed:
        task_env["TASK_RESUMED"] = "1"          # the harness resumes the agent's session instead of starting fresh
        if record.get("reopen_pending"):        # reopened after a finish, not preempted: the harness says which
            task_env["TASK_REOPENED"] = "1"
            task_env["TASK_REOPEN_REASON"] = record["reopen_pending"]
            if (record.get("reopened") or [{}])[-1].get("fault"):
                task_env["TASK_REOPEN_CLOCK"] = "stopped"   # the time since the stop was not spent
    (run_dir / "task_interface.json").write_text(json.dumps(task_env, indent=2))
    # Record the harness revision active for each session.
    record.setdefault("harness_revisions", []).append({"at": round(time.time()), "resumed": resumed, **harness_revision(record)})
    save(record, run_dir)
    exports = " ".join(f"{k}={shlex.quote(v)}" for k, v in task_env.items())
    sh(sb, f"mkdir -p {AGENT_LOGS} && cd / || exit; env {exports} setsid nohup bash {AGENT_HOME}/run.sh "
           f">> {AGENT_LOGS}/harness.log 2>&1 < /dev/null & echo $! > {PIDFILE}")
    start_gpu_holder(sb, deadline)
    start_bench(sb, record, deadline)


def start_gpu_holder(sb, deadline):
    """Start the sandbox's GPU holder as soon as the sandbox is created so the GPU is reserved while checkpoints restore.
    Reads only the deadline and its own lock files (no secrets). At most one instance runs per sandbox; older snapshots
    missing the script receive it automatically."""
    source = Path(__file__).resolve().parent.parent / "agents" / "_lib" / "gpu_holder.py"
    if sh(sb, f"[ -f {GPU_HOLDER} ]", timeout=60)[0] != 0 and source.is_file():
        put_files(sb, {GPU_HOLDER: source})
    sh(sb, f"[ -f {GPU_HOLDER} ] && ! pgrep -f '^python3 {GPU_HOLDER}$' >/dev/null && (mkdir -p {AGENT_LOGS} && cd / && "
           f"TASK_DEADLINE={int(deadline)} AGENT_LOGS={AGENT_LOGS} setsid nohup python3 {GPU_HOLDER} "
           f">> {AGENT_LOGS}/gpu-holder.log 2>&1 < /dev/null &); true", timeout=60)


def note_loss(sb, record, err):
    """Say why the sandbox went: a spot eviction is expected and resumes; anything else is worth reading."""
    ev = None
    try:
        ev = sb.eviction() if hasattr(sb, "eviction") else None
    except Exception:  # noqa: BLE001
        pass
    if ev:
        log(f"spot eviction: Daytona took the GPU back at {ev} (no warning is given); resuming from the last save")
        record.setdefault("evictions", []).append({"at": str(ev), "sandbox_id": getattr(sb, "id", None)})


def keep_lost_sandbox(sb, record):
    """A lost sandbox that is merely stopped (e.g., an externally stopped local container) still preserves the patched
    engine, built kernels, packages, and caches. Keep it so `resume` can restart it in place without rebuilding from
    the base image."""
    try:
        kept = sb.stop_keeping_filesystem()
    except Exception:  # noqa: BLE001 - a sandbox that cannot answer is terminated as before
        kept = False
    if kept:
        record["sandbox_kept_stopped"] = True
        log("the lost sandbox is stopped, not gone: it is kept, and a resume starts it again in place")
    return kept


def restore_checkpoint(sb, env, run_dir, run_id, host_sync=True):
    restore_checkpoint.replay_from = None
    restore_checkpoint.from_host_sync = False
    """Put the run's state back into a fresh sandbox. Two sources, newest first:
      1. /checkpoint/<run_id> on the shared filesystem — written by the preemption trap, so it holds the state as of
         the moment the machine was taken away, and restoring it is a copy inside the sandbox;
      2. runs/<run_id>/files on the host — the periodic sync, up to one interval old."""
    paths = [AGENT_LOGS] + env.artifacts
    # On a snapshot rebuild the machine is already as the agent left it; this only replays what changed afterwards.
    # `full` is rooted at /, so restoring it is one merging copy of the run's own directories.
    # The flush is used once: left in place, the next resume would put this older copy over newer work.
    code, out = sh(sb, f"D={CHECKPOINT_DIR}/{run_id}; test -f $D/PREEMPTED || exit 1; "
                       f"[ -d $D/full ] && cp -a $D/full/. / ; "
                       f"cat $D/PREEMPTED; mv -f $D/PREEMPTED $D/PREEMPTED.restored-$(date +%s)")
    if code == 0:
        first = out.strip().splitlines()[0] if out.strip() else "ok"
        m = re.search(r"transcript_bytes=(\d+)", first)
        restore_checkpoint.replay_from = int(m.group(1)) if m else None
        return f"the preemption flush ({first})", paths
    # No warning came (a Daytona spot eviction): the sandbox's own periodic save, if it is newer than the host's sync.
    code, out = sh(sb, f"D={CHECKPOINT_DIR}/{run_id}; test -f $D/PERIODIC || exit 1; "
                       f"[ -f $D/delta.tar ] && tar -xpf $D/delta.tar -C / 2>/dev/null; "
                       f"[ -d $D/full ] && cp -a $D/full/. / ; cat $D/PERIODIC", timeout=1800)
    if code == 0:
        last = out.strip().splitlines()[-1] if out.strip() else "?"
        m = re.search(r"transcript_bytes=(\d+)", last)
        restore_checkpoint.replay_from = int(m.group(1)) if m else None
        return (f"the sandbox's periodic save of {last.split()[0]} (the run's directories plus every file it "
                f"changed)"), paths + ["(changed files)"]
    files_dir = run_dir / "files"
    if not host_sync:
        # The snapshot is newer than the host's sync: nothing to copy, and nothing in the transcript to replay.
        transcript = files_dir / AGENT_LOGS.lstrip("/") / "transcript.jsonl"
        restore_checkpoint.replay_from = transcript.stat().st_size if transcript.exists() else None
        return "the snapshot (newer than the host's last sync)", []
    restore = {remote: files_dir / remote.lstrip("/") for remote in paths
               if (files_dir / remote.lstrip("/")).exists()}
    if restore:
        put_files(sb, restore)
    # The transcript was synced with the files, so every command in it already acted on them: replaying it from the
    # start would apply each edit twice and re-run every wait. What it did outside these paths -- the engine tree, a
    # package installed -- comes back from the engine save the sync carried (restore_engine), not by replay.
    transcript = files_dir / AGENT_LOGS.lstrip("/") / "transcript.jsonl"
    restore_checkpoint.replay_from = transcript.stat().st_size if transcript.exists() else None
    restore_checkpoint.from_host_sync = bool(restore)
    return "the host's periodic sync", sorted(restore)


def task_declared_done(sb, env):
    """Did the agent declare the task finished? The environment owns the answer (TASK_DONE_CMD); the runner only
    asks. False when the environment offers no such command."""
    cmd = env.task_interface().get("TASK_DONE_CMD")
    if not cmd:
        return False
    try:
        return sh(sb, cmd, timeout=60)[0] == 0
    except SandboxLost:
        raise
    except Exception:  # noqa: BLE001 - an unanswerable question is not a declaration
        return False


def drive(sb, env, record, run_dir, deadline, acceptance, activity_offset=0):
    """Follow the harness until it finishes or the deadline passes, syncing as it goes. Raises SandboxLost if the
    machine disappears, leaving run.json and the last checkpoint on disk for `run.py resume`. A run on this server's
    Claude Code login has its token handed over within a second of each renewal meanwhile (claude_login.Relay.watch)."""
    # setdefault: start_harness makes the relay, and a resume that reattaches to a live sandbox never calls it. Without
    # one the sandbox kept a token the host's next renewal revoked, and parked for a login that never came.
    relay = relay_for(sb, record)
    if relay:
        relay.watch()
    try:
        return _drive(sb, env, record, run_dir, deadline, acceptance, activity_offset)
    finally:
        if relay:
            relay.stop()


def _drive(sb, env, record, run_dir, deadline, acceptance, activity_offset=0):
    activity = Activity(sb, f"{AGENT_LOGS}/activity.log")
    activity.offset = activity_offset
    started_at = time.time()
    last_sync, last_snapshot, last_engine_save, reason = 0, time.time(), 0, None
    outage_from, last_foreign, shared = None, 0.0, []
    relay = RELAYS.get(sb.id) if record.get("login") in LOGINS else None
    usage_seen = set()
    while reason is None:
        time.sleep(20)
        guard(sb, activity.poll)
        if relay:
            try:
                guard(sb, relay.tick)
            except SandboxLost:
                raise
            except Exception as e:  # noqa: BLE001 - a failed hand-over is retried next tick; the harness parks meanwhile
                log(f"login: {type(e).__name__}: {str(e)[:200]}")
        if (run_dir / PAUSE_FILE).exists():
            record["activity_offset"] = activity.offset
            raise PauseRequested()
        if time.time() - last_foreign >= FOREIGN_CHECK_S:
            last_foreign = time.time()
            shared = note_foreign_gpu(sb, record, foreign_gpu_use(sb), shared)
        code, probe = sh(sb, f"kill -0 $(cat {PIDFILE}) 2>/dev/null && echo alive; "
                             f"cat {AGENT_LOGS}/{CREDIT_FILE} 2>/dev/null | head -c 300 | sed 's/^/credit: /'; "
                             + (USAGE_PROBE if relay else "") + "true", timeout=60)
        if code != 0:
            # The probe ends in `true`, so a non-zero exit code indicates a transient host/runtime exec failure
            # (such as host /tmp exhaustion) rather than the harness exiting. Do not treat unreachable probes as
            # completion or deadline expiry; if the outage persists, pause the run with its clock stopped at outage onset.
            if outage_from is None:
                outage_from = time.time()
                log(f"the sandbox did not answer the runner (exec exit {code}); the harness is not judged until it does")
            if time.time() - outage_from >= OUTAGE_PAUSE_S:
                record.update(activity_offset=activity.offset, paused_for="fault", fault_from=outage_from,
                              fault=f"the sandbox did not answer the runner for {(time.time() - outage_from) / 60:.0f} min "
                                    f"(exec exit {code})")
                log(f"{record['fault']}: pausing with the clock stopped where the outage began")
                raise PauseRequested()
            continue
        if outage_from is not None:
            log(f"the sandbox answers again after {(time.time() - outage_from) / 60:.1f} min")
            outage_from = None
        alive = "alive" in probe.split()
        if relay:
            # A session refused for the account's usage: the relay asks the account, moves the sandbox to a spare login
            # when it is out, and says when the first account comes back if every one is (claude_login.Relay.refused).
            sign = usage_sign(probe, usage_seen)
            if sign:
                try:
                    back = relay.refused(sign)
                except SandboxLost:
                    raise
                except Exception as e:  # noqa: BLE001 - asked again at the next sign; the harness retries meanwhile
                    back = None
                    log(f"login: {type(e).__name__}: {str(e)[:200]}")
                if back and deadline - time.time() >= CREDIT_PAUSE_FLOOR_S:
                    # Every login is out: snapshot and stop with the clock stopped, as for credit. The batch resumes
                    # it with the time it had once an account's window has reset (evaluation_results/grid.py).
                    record.update(activity_offset=activity.offset, paused_for="usage", usage_error=sign[:300],
                                  usage_resume_at=back)
                    log(f"the run's account is out of usage ({record.get('login')}; every login, where there are spare ones) until "
                        f"{time.strftime('%m-%d %H:%M', time.localtime(back))}: snapshotting and stopping with the clock stopped")
                    raise PauseRequested()
        why = credit_pause_due(probe, deadline)
        if why is not None:
            # Out of credit: snapshot and stop with the clock stopped, rather than park and spend the budget waiting.
            # run_comparison.py resumes it with the time it had once the key has credit again (evolve.py resume by hand).
            sh(sb, f"rm -f {AGENT_LOGS}/{CREDIT_FILE}", timeout=60)          # not in the snapshot: resume would stop again
            record.update(activity_offset=activity.offset, paused_for="credit", credit_error=why)
            log(f"the API key is out of credit ({why[:160]}): snapshotting and stopping with the clock stopped")
            raise PauseRequested()
        died = harness_died(sb, env, record, deadline) if not alive else False
        if died is None:
            continue            # its stop marker could not be read: the same outage, judged once the sandbox answers
        if died:
            # It stopped without saying why: killed, or crashed. While time is left it is started again in place, as
            # serverbench's driver resumes an agent that stopped with budget left; the harness resumes its session.
            restarts = record.setdefault("harness_restarts", [])
            log(f"the harness exited without saying why, with {(deadline - time.time()) / 60:.0f} min left: starting it "
                f"again in place ({len(restarts) + 1}/{HARNESS_RESTARTS_MAX})")
            restarts.append({"at": time.time(), "remaining_s": round(deadline - time.time())})
            try:
                put_files(sb, {"/engagement/resume-note.md": replay_mod.resume_note([], [], 0, in_place=True)})
                start_harness(sb, env, record, run_dir, deadline, resumed=True)
            except (RuntimeError, OSError) as error:
                if "no space left on device" not in str(error).lower():
                    raise
                record.update(activity_offset=activity.offset, paused_for="disk")
                log("Docker ran out of space during the harness restart; pausing with the budget stopped")
                raise PauseRequested() from error
            save(record, run_dir)
            continue
        if not alive:
            reason = "harness exited"
            # A harness that dies within a couple of minutes without the agent doing anything did not finish the
            # task: it failed to start. Saying so, with its own log, keeps a broken harness from quietly costing a
            # run — and there is nothing to grade. Unless the task was actually declared finished: a harness that
            # delivered is not a failure however fast it was, and agents/oracle delivers in 20 seconds because it
            # is a script rather than a model. Asking the environment is what tells the two apart.
            #
            # agent_lines, not offset: the harness announces its own startup failure INTO activity.log, so the
            # byte offset moves and "the agent did nothing" read as false. A 429 at preflight therefore scored
            # as a legitimate 0.0 -- an infrastructure failure recorded as a result, which is worse than a
            # crash because it averages into the experiment instead of announcing itself.
            if (time.time() - started_at < HARNESS_STARTUP_S and activity.agent_lines == 0
                    and not task_declared_done(sb, env)):
                reason = "harness failed to start"
                _, out = sh(sb, f"tail -20 {AGENT_LOGS}/harness.log 2>/dev/null", timeout=60)
                log(f"the harness exited after {time.time() - started_at:.0f}s without the agent doing anything. "
                    f"Last lines of {AGENT_LOGS}/harness.log:\n{out.strip() or '(empty)'}")
        elif time.time() >= deadline:
            reason = "deadline"
        if time.time() - last_sync > 120:
            if time.time() - last_engine_save > ENGINE_SAVE_EVERY_S:
                # The engine tree is outside the synced paths; without this a rebuild from the sync loses every edit
                # the agent had not yet captured as a patch.
                try:
                    guard(sb, save_engine, sb, env, run_dir)
                except SandboxLost:
                    raise
                except Exception as e:  # noqa: BLE001 - a missed save is retried at the next interval
                    log(f"engine save failed (continuing): {type(e).__name__}: {e}")
                last_engine_save = time.time()
            try:                                                            # artifacts for the human, on the host
                sync_run(sb, env, record, run_dir)
            except SandboxLost:
                raise
            except Exception as e:  # noqa: BLE001 - the next sync takes what this one missed (synced_at did not move)
                log(f"sync failed (continuing; the next one copies what it missed): {type(e).__name__}: {e}")
            try:
                made = guard(sb, save_checkpoints, sb, env, run_dir, record)
                if made:
                    log(f"checkpoint saved: {made} traffic result(s) with the implementation that served ({run_dir / 'checkpoints'})")
            except SandboxLost:
                raise
            except Exception as e:  # noqa: BLE001 - one look's results are missed; the next look takes the later ones
                log(f"checkpoint not saved (continuing): {type(e).__name__}: {e}")
            record.update(checkpoint_at=time.time(), activity_offset=activity.offset, phase="agent")
            save(record, run_dir)
            last_sync = time.time()
        if SNAPSHOT_EVERY_S and time.time() - last_snapshot > SNAPSHOT_EVERY_S and getattr(sb, "can_snapshot", True):
            # The resume image: a filesystem snapshot keeps what a file copy cannot — packages the agent installed,
            # its edits to the engine source, anything outside the paths we collect. Taken while it keeps working.
            try:
                # The transcript position is read first: it must not be ahead of the image, or resume would replay
                # commands the snapshot already contains. Both are saved together, as one consistent pair.
                code, out = sh(sb, f"stat -c%s {AGENT_LOGS}/transcript.jsonl 2>/dev/null || echo 0", timeout=60)
                offset = int((out.strip().splitlines() or ["0"])[-1] or 0)
                image = guard(sb, sb.snapshot)
                record.update(snapshot_image_id=image, snapshot_at=time.time(),
                              snapshot_transcript_bytes=offset)
                save(record, run_dir)
                log(f"snapshot {image} (trajectory from byte {offset})")
            except SandboxLost:
                raise
            except Exception as e:  # noqa: BLE001
                log(f"snapshot failed (continuing): {type(e).__name__}: {e}")
            last_snapshot = time.time()
    log(f"stopping the harness ({reason})")
    stop_harness(sb)
    guard(sb, activity.poll)
    record.update(agent_stopped_at=time.time(), stop_reason=reason, phase="agent_done",
                  activity_offset=activity.offset)
    save(record, run_dir)
    if acceptance and reason == "harness failed to start":
        log("skipping acceptance: the agent never ran, so there is no deliverable to grade")
        acceptance = None
    if acceptance and getattr(sb, "preemptible", False):
        # The agent ran on a spot GPU; acceptance is a measurement, and an eviction would void it. Grade the
        # deliverable the way `run.py accept` does -- in a fresh on-demand sandbox, from the collected artifacts --
        # after giving the spot GPU back (never two GPUs at once).
        record["phase"] = "acceptance"
        save(record, run_dir)
        sync_run(sb, env, record, run_dir, timeout=1800)
        sb.terminate()
        log("acceptance: the agent ran on a spot GPU; grading in a fresh on-demand sandbox")
        backend = B.get_backend(record.get("backend", "modal"))
        asb = create_sandbox(env, env.image(), acceptance["timeout_s"] + 1800, run_id=record["run_id"],
                             backend=backend, purpose="acceptance")
        try:
            put_files(asb, env.task_files(record["run_id"], time.time()))
            put_files(asb, env.acceptance_inputs(run_dir / "files"))
            record["acceptance"] = interpret(env, run_acceptance(asb, acceptance))
            record["acceptance_sandbox"] = {"id": asb.id, "execution": asb.meta, "fresh_sandbox": True}
        finally:
            asb.terminate()
    elif acceptance:
        record["phase"] = "acceptance"
        save(record, run_dir)
        record["acceptance"] = interpret(env, run_acceptance(sb, acceptance))
    record["phase"] = "done"


HARNESS_RESTARTS_MAX = 5          # a harness that keeps dying is broken, not unlucky
HARNESS_RESTART_FLOOR_S = 900     # under this, a restart costs more than it leaves the agent


def harness_died(sb, env, record, deadline):
    """A supervised harness (agents/_lib/harness.sh, harness_supervised) writes why it stops to harness-stopped on
    every deliberate stop -- a finish, the deadline, an unrecoverable error. Exited without it, it was killed or
    crashed. Harnesses that do not supervise themselves keep the old meaning: their exit ends the engagement."""
    if deadline - time.time() < HARNESS_RESTART_FLOOR_S:
        return False
    if len(record.get("harness_restarts") or []) >= HARNESS_RESTARTS_MAX:
        return False
    code, out = sh(sb, f"test -e {AGENT_LOGS}/harness-supervised && echo supervised; "
                       f"test -e {AGENT_LOGS}/harness-stopped && echo stopped; true", timeout=60)
    if code != 0:
        return None             # unread, not unmarked: the caller waits for the sandbox to answer
    marks = set(out.split())
    return "supervised" in marks and "stopped" not in marks and not task_declared_done(sb, env)


CKPT_DIR = "/run/agent-ckpt"        # in the sandbox, outside the workspace (the deliverable) and the synced logs
CKPT_PARTS = ("serve.sh", "setup.sh", "system.json", "patches")   # of the workspace: what a serving system is delivered as
CKPT_SCAN = ("/tmp",)               # where else, beside the workspace, an agent's traffic run may put its result


def save_checkpoints(sb, env, run_dir, record):
    """Record a checkpoint on the host for each new evaluation result produced by the agent's traffic runs: the measured
    result and the corresponding workspace deliverables + engine diff against baseline, stored under
    <run>/checkpoints/ckpt-NNN without touching /workspace. What any harness records itself (S800's design manager) is
    kept beside it. A look comes with the periodic sync, so the implementation is the one up to two minutes after the
    result."""
    work = env.task_interface().get("TASK_WORKDIR") or "/workspace"
    engine = env.task_interface().get("TASK_ENGINE") or ""
    code, out = sh(sb, f"mkdir -p {CKPT_DIR} && cd {CKPT_DIR} && touch now && "
                       f"find {shlex.quote(work)} {' '.join(CKPT_SCAN)} -maxdepth 7 -name result.json -size -4M "
                       f"$([ -e mark ] && echo -newer mark) ! -newer now 2>/dev/null | head -n 40; mv -f now mark", timeout=120)
    found = [x for x in out.split() if x.endswith("result.json")] if code == 0 else []
    if not found:
        return 0
    results = []
    for path in found:
        code, text = sh(sb, f"stat -c %Y {shlex.quote(path)}; head -c 200000 {shlex.quote(path)}", timeout=60)
        stamp, _, body = text.partition("\n")
        try:
            result = json.loads(body)
        except ValueError:
            continue
        metrics = result.get("metrics") if isinstance(result, dict) else None
        if not isinstance(metrics, dict) or "income_per_gpu_hour" not in metrics:
            continue                                   # a test's result, or another tool's file of that name
        results.append({"path": path, "t": float(stamp or 0), "gate": result.get("gate"), "income": metrics.get("income_per_gpu_hour"),
                        "concurrency": metrics.get("concurrency"), "window_s": metrics.get("window_seconds"),
                        "summary": str(result.get("summary") or "")[:400], "metrics": metrics})
    if not results:
        return 0
    root = run_dir / "checkpoints"
    n = len(list(root.glob("ckpt-*"))) + 1
    dest = root / f"ckpt-{n:03d}"
    dest.mkdir(parents=True, exist_ok=True)
    parts = " ".join(shlex.quote(p) for p in CKPT_PARTS)
    grab = (f"rm -rf {CKPT_DIR}/impl && mkdir -p {CKPT_DIR}/impl/workspace && cd {shlex.quote(work)} && "
            f"for p in {parts}; do [ -e \"$p\" ] && find \"$p\" -type f -size -20M -print0; done | "
            f"tar --null -T - -cf - 2>/dev/null | tar -xf - -C {CKPT_DIR}/impl/workspace 2>/dev/null; ")
    if engine:
        grab += (f"cd {shlex.quote(engine)} 2>/dev/null && {{ git rev-parse HEAD > {CKPT_DIR}/impl/engine-base.txt; "
                 f"git diff HEAD > {CKPT_DIR}/impl/engine.patch; git ls-files --others --exclude-standard -z | "
                 f"grep -zv -e __pycache__ -e '\\.pyc$' -e '\\.so$' -e '\\.pt$' -e '\\.o$' | "
                 f"tar --null -T - -czf {CKPT_DIR}/impl/engine-new-files.tar.gz 2>/dev/null; }}; ")
    grab += f"cd {CKPT_DIR}/impl && tar czf - . 2>/dev/null"
    data = sb.exec(grab, timeout=300).stdout
    if data:
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
            tar.extractall(dest / "implementation", filter="data")
    started = float(record.get("started_at") or 0)
    spent = sum(float(p.get("to") or 0) - float(p.get("from") or 0) for p in record.get("pauses") or [] if p.get("from") and p.get("to"))
    best = max([float(r["income"]) for r in results if r.get("gate") == 1 and isinstance(r.get("income"), (int, float))] or [0.0])
    meta = {"n": n, "t": time.time(), "minutes_into_run": round((time.time() - started - spent) / 60, 1) if started else None,
            "reward": best or None, "reward_is": "the best income per GPU-hour among this checkpoint's traffic results that passed "
            "their gate, on the agent's own (development) traffic; the graded reward is run.json's acceptance",
            "results": results}
    (dest / "checkpoint.json").write_text(json.dumps(meta, indent=1) + "\n")
    with open(root / "index.jsonl", "a") as f:
        f.write(json.dumps({k: meta[k] for k in ("n", "t", "minutes_into_run", "reward")}
                           | {"results": [{k: r[k] for k in ("path", "gate", "income", "concurrency", "window_s")} for r in results]}) + "\n")
    return len(results)


def save_engine(sb, env, run_dir):
    """The engine as the run left it, whatever the agent captured: this is the last moment that tree exists."""
    engine = env.task_interface().get("TASK_ENGINE")
    if not engine:
        return
    keep = f"{AGENT_LOGS}/engine-final"
    sh(sb, f"mkdir -p {keep}; cd {shlex.quote(engine)} && {{ git rev-parse HEAD; git status --short | head -2000; }} > {keep}/status.txt; "
           f"git diff HEAD > {keep}/tracked.patch; git ls-files --others --exclude-standard -z | "
           f"grep -zv -e __pycache__ -e '\\.pyc$' -e '\\.so$' -e '\\.pt$' | tar --null -T - -czf {keep}/new-files.tar.gz", timeout=300)


# The signs of a session refused for the account's usage, for a run on a lent Claude login: the harness's session error
# (it is removed when the next session starts) and the newest refused meter event of the agent's own event log.
USAGE_PROBE = (f"f={AGENT_LOGS}/session-error.txt; [ -s $f ] && echo \"usage-error: $(stat -c %Y $f) $(head -c 300 $f | tr '\\n' ' ')\"; "
               f"tail -c 400000 {AGENT_LOGS}/transcript.jsonl 2>/dev/null | grep -a '\"rate_limit_event\"' | "
               f"grep -a '\"status\":\"rejected\"' | tail -n 1 | grep -ao '\"uuid\":\"[^\"]*\"' | sed 's/^/usage-event: /'; ")


def usage_sign(probe, seen):
    """A sign in the drive loop's probe that a session was refused for usage and that was not acted on yet, else "".
    `seen` keeps the signs already passed on: a session error by its time, a meter event by its id."""
    for line in probe.splitlines():
        if line.startswith("usage-error: "):
            stamp, _, text = line[len("usage-error: "):].partition(" ")
            if stamp not in seen and (claude_login.USAGE_RE.search(text) or codex_login.USAGE_RE.search(text)):
                seen.add(stamp)
                return text.strip() or "the session failed for usage"
        elif line.startswith("usage-event: "):
            key = line[len("usage-event: "):].strip()
            if key and key not in seen:
                seen.add(key)
                return "the account refused a call (its meter event)"
    return ""


class PauseRequested(BaseException):
    """evaluation_results/evolve.py asked this run to pause, or the harness found the API key out of credit."""


def credit_pause_due(probe, deadline, now=None):
    """The harness's credit-exhausted note when the run should be suspended for it, else None. With little budget left a
    suspend and resume would cost more than the minutes it saves, so the harness keeps parking to the deadline."""
    notes = [line[len("credit: "):] for line in probe.splitlines() if line.startswith("credit: ")]
    if not notes or deadline - (now or time.time()) < CREDIT_PAUSE_FLOOR_S:
        return None
    return " ".join(notes).strip() or "the session failed for billing"


def stop_harness(sb):
    sh(sb, f"pg=$(cat {PIDFILE}); kill -TERM -- -$pg 2>/dev/null; for i in $(seq 30); do kill -0 -- -$pg 2>/dev/null || break; "
           f"sleep 1; done; kill -KILL -- -$pg 2>/dev/null; true", timeout=120)


def suspend(sb, env, record, run_dir):
    """Stop the agent and keep the whole machine, so that `run.py resume` carries on from here with the time that was left.
    The clock stops too: the budget is end-to-end, so host-initiated pauses do not consume engagement time."""
    stop_harness(sb)
    try:
        sync_run(sb, env, record, run_dir, timeout=1800)
    except SandboxLost:
        raise
    except Exception as e:  # noqa: BLE001 - the machine is kept (or snapshotted) whatever the host copy has
        log(f"sync before the pause failed (continuing): {type(e).__name__}: {e}")
    code, out = sh(sb, f"stat -c%s {AGENT_LOGS}/transcript.jsonl 2>/dev/null || echo 0", timeout=60)
    # A fault pause stops the clock where the outage began: the runner could not see the agent from then on.
    since = record.get("fault_from") if record.get("paused_for") == "fault" else None
    since = since or time.time()
    record.update(snapshot_transcript_bytes=int((out.strip().splitlines() or ["0"])[-1] or 0), phase="paused",
                  paused_at=since, remaining_s=max(60.0, record["deadline"] - since))
    try:
        record.update(snapshot_image_id=guard(sb, sb.snapshot), snapshot_at=time.time())
    except B.SnapshotWontFit as e:
        # Committing would fill the disk every container on this host writes to. A stopped container keeps its
        # filesystem, and resume commits it (salvage) once there is room.
        record["snapshot_image_id"] = None
        if sb.stop_keeping_filesystem():
            record["sandbox_kept_stopped"] = True
            log(f"no snapshot ({e}); the stopped sandbox keeps the machine, and resume commits it")
        else:
            log(f"no snapshot ({e}), so resume starts from the task image and the saved engine changes")
    except Exception as e:  # noqa: BLE001 - the engine's changes are saved on their own in finish_run
        record["snapshot_image_id"] = None
        log(f"no snapshot, so resume starts from the task image and the saved engine changes: {type(e).__name__}: {e}")
    save(record, run_dir)
    if record.get("snapshot_image_id") and (getattr(sb, "meta", None) or {}).get("backend") == "local":
        # Anyone with Docker access can prune the snapshot. The run's own layers are archived outside the Docker store
        # in the background: the pause does not wait for it.
        try:
            snapshot_archive.spawn_save(run_dir)
            log(f"archiving the snapshot's own layers under {snapshot_archive.ARCHIVE_ROOT}/{record['run_id']} "
                f"(runs/{record['run_id']}/snapshot-archive.log)")
        except OSError as e:
            log(f"could not start the snapshot archive: {e}")
    log(f"paused with {record['remaining_s'] / 60:.1f} min of budget left")


def stop_interrupted(sb, record, run_dir):
    """A signal: the agent stops first, so that nothing goes on spending while the run's files are saved."""
    record["phase"] = "interrupted"
    save(record, run_dir)
    try:
        stop_harness(sb)
    except Exception as e:  # noqa: BLE001
        log(f"could not stop the harness: {type(e).__name__}: {e}")


def restore_engine(sb, env, over_snapshot=False):
    """Put the engine's changes back when there was no snapshot to carry them, or the snapshot is older than the last
    engine save. Over a snapshot the tree already holds an older diff, so it goes back to the commit the save was taken
    against first (untracked files, built kernels among them, stay); if the save will not apply there, the snapshot's
    own diff goes back on. Returns what happened, for the log."""
    engine = env.task_interface().get("TASK_ENGINE")
    if not engine:
        return "no engine"
    keep, q = f"{AGENT_LOGS}/engine-final", shlex.quote(engine)
    apply = (f"{{ [ ! -s {keep}/tracked.patch ] || git apply --index {keep}/tracked.patch || git apply {keep}/tracked.patch; }} && "
             f"{{ [ ! -s {keep}/new-files.tar.gz ] || tar -xzf {keep}/new-files.tar.gz -C {q}; }}")
    if over_snapshot:
        apply = (f"want=$(head -1 {keep}/status.txt); [ \"$(git rev-parse HEAD)\" = \"$want\" ] || "
                 f"{{ echo \"engine HEAD is not $want: left as the snapshot had it\"; exit 3; }}; "
                 f"git diff --binary HEAD > /tmp/.snapshot-engine.patch && git reset -q --hard HEAD && "
                 f"{{ {apply} || {{ git reset -q --hard HEAD; git apply --index /tmp/.snapshot-engine.patch; "
                 f"echo 'the save did not apply: left as the snapshot had it'; exit 4; }}; }}")
    code, out = sh(sb, f"cd {q} && {apply}", timeout=300)
    return "restored" if code == 0 else f"not restored ({out.strip()[-200:] or code})"


def link_outcome(run_dir):
    """runs/<id>/outcome: the two things an engagement produced, side by side. `serving-system` is the deliverable
    (/workspace as collected); `harness` is the harness the agent ended on when its method saves one (S800's pages and
    settings after its Hermit stream: agents/s800-old/hermit/outcome.py). Links, not copies; nothing when there is neither."""
    run_dir = Path(run_dir)
    found = {"serving-system": run_dir / "files" / "workspace", "harness": run_dir / "files" / AGENT_LOGS.lstrip("/") / "s800-final"}
    found = {name: path for name, path in found.items() if path.is_dir()}
    if not found:
        return []
    out = run_dir / "outcome"
    out.mkdir(exist_ok=True)
    for name, path in found.items():
        link = out / name
        if link.is_symlink() or link.exists():
            link.unlink()
        link.symlink_to(os.path.relpath(path, out))
    (out / "README.md").write_text(
        "# What this engagement produced\n\n"
        + ("- `serving-system/`: the deliverable (`serve.sh`, `system.json`, `REPORT.md`, the patches), as acceptance read it.\n"
           if "serving-system" in found else "")
        + ("- `harness/`: the harness the agent ended on: its skill pages, settings and role pages, `CHANGES.md` (what was\n"
           "  changed during the run, and why) and `changes.patch`.\n" if "harness" in found else ""))
    return sorted(found)


def finish_run(sb, env, record, run_dir, backend=None):
    try:
        save_engine(sb, env, run_dir)
    except Exception as e:  # noqa: BLE001
        log(f"could not save the engine's changes: {e}")
    try:
        sync_run(sb, env, record, run_dir, timeout=1800)
        link_outcome(run_dir)
    except Exception as e:  # noqa: BLE001
        log(f"final sync failed: {e}")
    record["ended_at"] = time.time()
    save(record, run_dir)
    try:
        if not record.get("sandbox_kept_stopped"):      # a pause that could not snapshot keeps it for resume
            sb.terminate()
    except Exception:  # noqa: BLE001
        pass
    if backend is not None and record.get("phase") == "done":       # an interrupted run keeps them for resume
        try:
            backend.release_snapshots(record["run_id"])
            snapshot_archive.release(record["run_id"])
            if record.get("snapshot_image_id"):         # gone now: a reopen and resume must not start from its tag
                record["snapshot_image_id"] = None
                save(record, run_dir)
        except Exception as e:  # noqa: BLE001
            log(f"could not release snapshots: {e}")
    if record.get("phase") == "done":                  # finished and its records synced: draft what it can teach
        harvest_run(run_dir, record)
    log(f"done: {run_dir}")


# After a finished run, its records are drafted into lessons for an operator to edit and promote: the mistakes
# (tools/harvest_negatives.py) and the designs no skill card held that paid (tools/harvest_discoveries.py). Both write
# drafts under runs/_harvest/ only; nothing reaches a harness until an operator runs `--promote`.
HARVEST_TOOLS = (("negatives", "harvest_negatives.py"), ("discoveries", "harvest_discoveries.py"))
HARVEST_TIMEOUT_S = 900
NOT_ENGAGEMENTS = ("smoke", "aborted")


def harvest_plan(record, agents=None):
    """([the harvests to run], [why each one left out is left out]) for a run record. Nothing for a run that is not
    finished, a smoke or aborted run, one whose budget was overridden below the standard (the tools' own rule), one
    started with --no-harvest, or one whose harness keeps no records (agents/<name>/adapter/records). The discoveries
    only for a harness that has a discovered store (method.json `discovered`) and whose frozen config did not turn
    `discoveries` off."""
    agents = Path(agents or REPO / "agents")
    if record.get("phase") != "done":
        return [], ["the run did not finish"]
    if record.get("no_harvest"):
        return [], ["the run was started with --no-harvest"]
    if (record.get("tag") or "") in NOT_ENGAGEMENTS:
        return [], [f"the run is tagged {record['tag']}: it is no engagement"]
    override = record.get("budget_override_min")
    if override and override < run_names.STANDARD_MIN_MINUTES:
        return [], [f"its budget was overridden to {override:g} min, under the standard {run_names.STANDARD_MIN_MINUTES} min"]
    name = Path(str(record.get("agent_dir") or record.get("agent") or "")).name
    home = agents / name
    if not name or not (home / "adapter" / "records").is_dir():
        return [], [f"the harness {name or '?'} keeps no records (adapter/records)"]
    plan, skipped = ["negatives"], []
    try:
        has_store = bool(json.loads((home / "method.json").read_text()).get("discovered"))
    except (OSError, ValueError):
        has_store = False
    frozen = record.get("agent_config") if isinstance(record.get("agent_config"), dict) else {}
    if not has_store:
        skipped.append(f"discoveries: the harness {name} has no discovered store")
    elif str(frozen.get("discoveries", True)).lower() in ("false", "0"):
        skipped.append("discoveries: the run's config had `discoveries` off")
    else:
        plan.append("discoveries")
    return plan, skipped


def harvest_run(run_dir, record):
    """Run the harvests harvest_plan names on a finished run. A failed or slow harvest is logged and never fails the run."""
    try:
        plan, skipped = harvest_plan(record)
        for why in skipped:
            log(f"harvest: skipped: {why}")
        name = Path(str(record.get("agent_dir") or record.get("agent") or "")).name
        for kind, tool in HARVEST_TOOLS:
            if kind not in plan:
                continue
            calls = [[str(run_dir)]] + ([["--retire"]] if kind == "negatives" else [])
            for argv in calls:
                try:
                    r = subprocess.run([sys.executable, str(REPO / "tools" / tool), "--agent", name, *argv], cwd=REPO,
                                       capture_output=True, text=True, timeout=HARVEST_TIMEOUT_S)
                    out = (r.stdout + r.stderr).strip()
                    if argv == ["--retire"] and out == "no retirement proposals":
                        continue
                    log(f"harvest {kind}{' --retire' if argv == ['--retire'] else ''}"
                        + (f" (exit {r.returncode})" if r.returncode else "") + (f":\n{out[-2000:]}" if out else ""))
                except Exception as e:  # noqa: BLE001  a harvest never fails the run
                    log(f"harvest {kind} failed: {e}")
    except Exception as e:  # noqa: BLE001
        log(f"harvest failed: {e}")


REOPEN_SET_ASIDE = ("finish.json", "final", "acceptance")   # under /engagement: the finish, its snapshot, its grading
# Host-side review directories set aside on reopen so downstream aggregation scripts do not mistake an earlier partial review for the final one.
REOPEN_SET_ASIDE_HOST = ("review",)


def reopen(run_dir, reason, now=None, fault=False):
    """Turn a run the agent finished early back into one `resume` continues, to its original deadline.

    With `fault=True`, the run ended due to a host or runner fault rather than an agent decision. It retains the
    remaining budget at the time of the stop, just like a paused run, and `resume` restarts it with that remaining time.

    When reopening an early agent finish, the prior grading is archived under `reopened[-1].first_finish` (no longer
    the run's active result), and artifacts that would immediately re-trigger completion or leak grading outputs are
    moved aside under `reopened-<ts>/`."""
    now = time.time() if now is None else now
    record = json.loads((run_dir / "run.json").read_text())
    if record.get("phase") != "done":
        sys.exit(agent_phase_over(record) or f"{record['run_id']} is {record.get('phase')}, not finished: resume it instead")
    stopped = record.get("agent_stopped_at") or now
    left = record["deadline"] - (stopped if fault else now)
    if left < 600:
        sys.exit(f"{record['run_id']} has {left / 60:.0f} min left: nothing to reopen")
    aside = run_dir / f"reopened-{time.strftime('%Y%m%d-%H%M%S', time.gmtime(now))}"
    aside.mkdir()
    eng = run_dir / "files" / "engagement"
    moved = []
    for name in REOPEN_SET_ASIDE:
        if (eng / name).exists():
            shutil.move(str(eng / name), str(aside / name))
            moved.append(name)
    for name in REOPEN_SET_ASIDE_HOST:
        if (run_dir / name).exists():
            shutil.move(str(run_dir / name), str(aside / name))
            moved.append(name)
    first = {k: record.pop(k) for k in ("acceptance", "stop_reason", "agent_stopped_at", "ended_at") if k in record}
    record.setdefault("reopened", []).append({"at": now, "reason": reason, "set_aside": aside.name, "moved": moved,
                                              "first_finish": first, "fault": fault, "minutes_left": round(left / 60, 1)})
    if fault:
        record.update(phase="paused", paused_at=stopped, remaining_s=left, paused_for="fault", fault=reason,
                      reopen_pending=reason)
    else:
        record.update(phase="interrupted", reopen_pending=reason)
    (run_dir / "run.json").write_text(json.dumps(record, indent=2))
    return record


def reopen_main(argv):
    """runner/run.py reopen <run_id> --reason "...": continue a run the agent finished early, to its original deadline."""
    ap = argparse.ArgumentParser(prog="run.py reopen")
    ap.add_argument("run_id")
    ap.add_argument("--reason", required=True, help="told to the agent, and recorded: why its finish was overridden")
    ap.add_argument("--fault", action="store_true", help="a fault of the host or the runner ended it, not the agent: "
                    "it keeps the time it had when it was stopped")
    ap.add_argument("--no-resume", action="store_true", help="only reopen; resume with evaluation_results/evolve.py resume")
    args = ap.parse_args(argv)
    record = reopen(RUNS / args.run_id, args.reason, fault=args.fault)
    log(f"reopened {args.run_id} with {record['reopened'][-1]['minutes_left']} min left; the first grading "
        f"is kept in reopened[-1].first_finish")
    if args.no_resume:
        return 0
    try:
        return resume_main([args.run_id])
    finally:
        # The review of the first finish was set aside with it; review the whole run once it has ended again.
        review = REPO / "evaluation_results" / "review_run.py"
        if review.exists():
            subprocess.run([sys.executable, str(review), args.run_id], cwd=REPO)


def agent_phase_over(record):
    """Why a run is not resumed, when its agent has already stopped and what remained was acceptance; else None.
    A resume restarts the agent. Past its stop that would put it back in a machine that may already hold the grader's
    hidden set (/grader is uploaded when acceptance starts), grant extra time, and disrupt grading in progress.
    `reopen` explicitly clears the stop marker so a reopened run can be resumed."""
    if not record.get("agent_stopped_at"):
        return None
    run = record.get("run_id", "the run")
    return (f"{run} is not resumed: its agent stopped ({record.get('stop_reason') or 'reason not recorded'}) and it was in "
            f"acceptance (phase {record.get('phase')}). A resume would start the agent again beside the grader's files. "
            f"Grade what it delivered instead: `runner/run.py accept {run}`.")


def resume_main(argv):
    """runner/run.py resume <run_id>: continue an interrupted run — reattach if the sandbox lives, otherwise rebuild
    it from the last checkpoint and restart the harness with the time that was left."""
    ap = argparse.ArgumentParser(prog="run.py resume")
    ap.add_argument("run_id")
    ap.add_argument("--minutes-left", type=float, help="override the remaining budget")
    ap.add_argument("--extend-min", type=float, default=0.0,
                    help="move the deadline this much later: time the run lost that its clock did not stop for (an outage of "
                         "the agent's login, say); on a live sandbox the harness keeps running and reads the new deadline")
    ap.add_argument("--why", default="", help="why the deadline moves (with --extend-min), for the record")
    ap.add_argument("--auto-resume", type=int, default=2)
    ap.add_argument("--patch-file", action="append", default=[], metavar="PATH",
                    help="a file of the agent (relative to its directory) to replace at the resume, before the harness starts "
                         "again: its Python tools, hooks, docs and data only, never a running bash script")
    ap.add_argument("--patch-base", help="with --patch-file: the commit each file in the sandbox must match (sha), else nothing is patched")
    ap.add_argument("--patch-rev", help="with --patch-file: the commit (or branch) whose version is put in")
    ap.add_argument("--patch-why", default="", help="with --patch-file: why, for the note and the record")
    ap.add_argument("--no-harvest", action="store_true", help="draft no negative examples or discoveries when the run "
                    "finishes (tools/harvest_negatives.py, tools/harvest_discoveries.py); kept in run.json for later resumes")
    args = ap.parse_args(argv)
    run_dir = RUNS / args.run_id
    record = json.loads((run_dir / "run.json").read_text())
    if args.no_harvest:
        record["no_harvest"] = True
    patch = hotpatch_plan(record, args) if args.patch_file else None
    if record.get("phase") == "done":
        sys.exit(f"{args.run_id} already finished (reward "
                 f"{(record.get('acceptance') or {}).get('reward')}); nothing to resume")
    past_agent = agent_phase_over(record)
    if past_agent:
        sys.exit(past_agent)
    env = load_env(record["env"], record["task"], record["budget_s"] / 60, record.get("brief"))
    check_task_source(env, allow_local=(record.get("task_source") or {}).get("kind") == "local-build")
    # harness_config, not load_harness: that one resolves the secrets of the harness's DEFAULT endpoint first and exits when
    # its key is not on this host, though the run may be on another endpoint (a Claude login, OpenRouter).
    agent_dir, harness, config = harness_config(record.get("agent_dir") or record["agent"], [])
    config = record["agent_config"]
    # The run's own config, not the harness defaults -- including any --set overrides it started with. Secrets
    # are chosen by endpoint, so a run started against OpenRouter must resume with the OpenRouter key.
    secrets = resolve_secrets(harness, config)
    if "AGENT_API_KEY" in HOST_LOGIN:
        record["login"] = HOST_LOGIN["AGENT_API_KEY"]
    acceptance = env.acceptance() if record.get("accept") == "full" else None
    backend = B.get_backend(record.get("backend", "modal"))    # a run resumes where it ran
    # A run that was started on a GPU other than its task's did so by an explicit, recorded decision
    # (SERVING_ENV_ALLOW_GPU_MISMATCH); resuming that same run continues it on the same terms rather than asking
    # again. Grading it afresh (`accept`) is a new decision and still needs the flag.
    if (record.get("execution") or {}).get("gpu_mismatch") and not os.environ.get("SERVING_ENV_ALLOW_GPU_MISMATCH"):
        log(f"resuming on the terms it started with: {record['execution']['gpu_mismatch']}")
        os.environ["SERVING_ENV_ALLOW_GPU_MISMATCH"] = "1"

    # The budget is end-to-end wall-clock time, so the initial deadline normally stands. Paused runs are the exception:
    # pausing stops the clock, preserving remaining budget. --minutes-left explicitly overrides remaining time.
    paused = record.get("phase") == "paused"
    (run_dir / PAUSE_FILE).unlink(missing_ok=True)
    if paused:
        record.setdefault("pauses", []).append({"from": record.get("paused_at"), "to": time.time(),
                                                "for": record.pop("paused_for", None) or "operator",
                                                **({"why": record["fault"]} if record.get("fault") else {})})
        for key in ("credit_error", "fault", "fault_from", "usage_error", "usage_resume_at"):
            record.pop(key, None)
    remaining = (args.minutes_left * 60 if args.minutes_left else record["remaining_s"] if paused
                 else max(60.0, record["deadline"] - time.time())) + args.extend_min * 60

    sb, resumed = backend.attach(record["sandbox_id"]), True
    # A sandbox that is SHUTTING DOWN is neither alive nor gone: poll() still returns None, so sandbox_gone()
    # answers False, and the liveness probe below then raises SandboxLost -- out of the one function whose job
    # is to survive a lost sandbox, possibly with a usable snapshot already on disk.
    # Failing to ask the question means we cannot reattach, which is the same outcome as gone.
    harness_alive = False
    if sb is not None:
        try:
            harness_alive = sh(sb, f"kill -0 $(cat {PIDFILE}) 2>/dev/null", timeout=60)[0] == 0
        except SandboxLost as e:
            log(f"sandbox {record['sandbox_id']} went away while probing it ({e}); resuming from the snapshot")
            sb, harness_alive = None, False
    if harness_alive:
        log(f"reattaching to live sandbox {record['sandbox_id']}; the harness is still running")
        deadline = record["deadline"] + args.extend_min * 60
        if args.extend_min:
            # Propagate the updated deadline via the deadline file and task files so the harness, hooks, and tools pick it up.
            record.setdefault("deadline_moves", []).append({"at": time.time(), "from": record["deadline"], "to": deadline,
                                                            "by_min": args.extend_min, "why": args.why})
            record["deadline"] = deadline
            save(record, run_dir)
            log(f"the deadline moves {args.extend_min:.1f} min later, to {time.strftime('%m-%d %H:%M:%S', time.localtime(deadline))}"
                + (f": {args.why}" if args.why else ""))
            # the task's files state the deadline (context.md, engagement.json): written as start_harness writes them
            put_files(sb, env.task_files(record["run_id"], deadline - record.get("budget_s", deadline - record["started_at"])))
        put_files(sb, {f"{AGENT_LOGS}/{DEADLINE_FILE}": f"{int(deadline)}\n", f"{AGENT_LOGS}/{PAUSES_FILE}": pauses_text(record)})
        resumed = False                                   # nothing to restart: it never stopped
    else:
        if args.extend_min:
            record.setdefault("deadline_moves", []).append({"at": time.time(), "by_min": args.extend_min, "why": args.why,
                                                            "remaining_s": round(remaining)})
        snapshot_id = record.get("snapshot_image_id")
        if snapshot_id and not backend.image_exists(snapshot_id) and snapshot_archive.archived(args.run_id, snapshot_id):
            # Pruned from Docker, kept on /home: loaded back on its task image's layers, or rebuilt on the task image
            # as it is built now.
            restored = snapshot_archive.restore(args.run_id, snapshot_id, log=log)
            ensure = getattr(backend, "_ensure_image", None)
            if not restored and getattr(snapshot_archive.restore, "no_room", False):
                # The archive is the run's only full state: wait for room rather than resume without it.
                log("resume put off: no room on Docker's disk to restore the run's archived snapshot; the run stays paused")
                return 3
            if not restored and ensure:
                restored = snapshot_archive.restore(args.run_id, snapshot_id, base=ensure(build_image(env, agent_dir, config, harness)),
                                                    log=log)
            if not restored and getattr(snapshot_archive.restore, "no_room", False):
                log("resume put off: no room on Docker's disk to restore the run's archived snapshot; the run stays paused")
                return 3
        if snapshot_id and not backend.image_exists(snapshot_id):
            # The record names an image that is gone (pruned from the host's Docker store, or released). Starting it
            # failed the resume outright; the run's own directories and its last engine save are still on the host.
            log(f"the snapshot {snapshot_id} is no longer on this host: resuming from the task image, the run's saved "
                f"directories ({', '.join([AGENT_LOGS] + env.artifacts)}) and its last engine save. What only the snapshot "
                f"held is lost: packages the agent installed and files it wrote anywhere else.")
            snapshot_id = None
            record["snapshot_image_id"] = None
            save(record, run_dir)
        # A stopped container is the machine exactly as the agent left it. Starting it again costs nothing; committing
        # it (salvage) needs room for its layer on the Docker disk, so that is only for when its GPU has been taken.
        kept = None if snapshot_id else backend.restart_stopped(record["sandbox_id"])
        record.pop("sandbox_kept_stopped", None)
        if kept:
            sb = kept
            log(f"started the stopped sandbox {record['sandbox_id'][:12]} again in place; {remaining / 60:.1f} min of "
                f"budget left")
            record.setdefault("resumes", []).append({"at": time.time(), "remaining_s": round(remaining), "in_place": True})
            deadline = time.time() + remaining
            record["deadline"] = deadline
            save(record, run_dir)
            # Nothing is copied in or replayed. A flush its stop wrote holds this same state; set aside, so a later
            # rebuild does not put it over newer work.
            sh(sb, f"D={CHECKPOINT_DIR}/{args.run_id}; [ ! -f $D/PREEMPTED ] || "
                   f"mv -f $D/PREEMPTED $D/PREEMPTED.restored-$(date +%s)", timeout=60)
            put_files(sb, {"/engagement/resume-note.md": replay_mod.resume_note([], [], 0, in_place=True)})
            record["resume_commands"] = 0
        else:
            salvaged = None if snapshot_id else backend.salvage(record["sandbox_id"], args.run_id,
                                                                [AGENT_LOGS] + env.artifacts, run_dir / "files")
            if salvaged:
                # The stopped container is newer than any snapshot or sync: its transcript, now on the host, is where the
                # machine stands, so nothing is replayed on top of it.
                transcript = run_dir / "files" / AGENT_LOGS.lstrip("/") / "transcript.jsonl"
                snapshot_id = salvaged
                record.update(snapshot_image_id=salvaged, snapshot_at=transcript.stat().st_mtime if transcript.exists()
                              else time.time(), snapshot_transcript_bytes=transcript.stat().st_size if transcript.exists() else 0)
                save(record, run_dir)          # the container is gone now: a runner dying before create must still find it
                log(f"the stopped sandbox survived: committed it as {salvaged} and copied its files to the host")
            if snapshot_id:
                age = (time.time() - record.get("snapshot_at", 0)) / 60
                log(f"rebuilding from filesystem snapshot {snapshot_id} ({age:.1f} min old); "
                    f"{remaining / 60:.1f} min of budget left")
                image = snapshot_id
            else:
                log(f"rebuilding from the task image (no snapshot yet); {remaining / 60:.1f} min of budget left")
                image = build_image(env, agent_dir, config, harness)
            timeout = remaining + (acceptance["timeout_s"] if acceptance else 0) + 1800
            sb = create_sandbox(env, image, timeout, secrets, run_id=args.run_id, backend=backend, purpose="agent")
            start_gpu_holder(sb, time.time() + remaining)
            record["sandbox_id"], record["execution"] = sb.id, sb.meta
            record.setdefault("resumes", []).append({"at": time.time(), "remaining_s": round(remaining)})
            deadline = time.time() + remaining
            record["deadline"] = deadline
            save(record, run_dir)
            # A snapshot taken at or after the last host sync already contains all synced files; skip redundant re-upload.
            newer = bool(snapshot_id and record.get("snapshot_at", 0) >= record.get("checkpoint_at", 0))
            source, restored = restore_checkpoint(sb, env, run_dir, args.run_id, host_sync=not newer)
            log(f"restored {', '.join(restored) or 'nothing'} from {source}")
            # The restored agent logs carry the deadline file of before the pause, a deadline now past: the GPU holder reads it
            # over its TASK_DEADLINE and would take the finish phase as begun during the replay. start_harness writes the
            # final one once the clock starts.
            put_files(sb, {f"{AGENT_LOGS}/{DEADLINE_FILE}": f"{int(deadline)}\n"})
            # The engine tree is outside the synced paths. Without a snapshot it comes back from the last engine save; with
            # one older than that save (snapshots off, the run stopped long after its last), the save is newer too.
            engine_save = run_dir / "files" / AGENT_LOGS.lstrip("/") / "engine-final" / "status.txt"
            stale_snapshot = bool(snapshot_id and restore_checkpoint.from_host_sync and engine_save.exists()
                                  and engine_save.stat().st_mtime > record.get("snapshot_at", 0) + 60)
            if not snapshot_id and (paused or restore_checkpoint.from_host_sync):
                restore_engine(sb, env)
            elif stale_snapshot:
                log(f"the engine save is {(engine_save.stat().st_mtime - record.get('snapshot_at', 0)) / 60:.0f} min newer "
                    f"than the snapshot: engine {restore_engine(sb, env, over_snapshot=True)}")

            # The snapshot leaves the machine as it was at T, so replaying what the agent ran after T re-applies the same
            # transitions — including the ones no file copy restores. Measurements and server starts are skipped.
            transcript = run_dir / "files" / AGENT_LOGS.lstrip("/") / "transcript.jsonl"
            # Replay what came after the restored state: after the snapshot, or after the periodic save (whose files
            # already hold the effect of every earlier command -- replaying those would apply a patch twice).
            replay_from = restore_checkpoint.replay_from
            since = replay_mod.commands_since(transcript, replay_from if replay_from is not None
                                              else record.get("snapshot_transcript_bytes", 0))
            to_replay, skipped = replay_mod.classify(since)
            replayed = []
            if to_replay:
                log(f"replaying {len(to_replay)} command(s) run after the checkpoint ({len(skipped)} skipped)")
                replayed = replay_mod.replay(lambda c, t: sh(sb, c, timeout=t), to_replay)
                failures = [c for c, code in replayed if code != 0]
                log(f"  replayed {len(replayed) - len(failures)} ok, {len(failures)} failed")
                for command in failures[:5]:
                    log(f"  FAILED: {' '.join(command.split())[:120]}")
            if True:                      # always leave the note: the agent should know the machine was replaced
                from_sync = restore_checkpoint.from_host_sync and (not snapshot_id or stale_snapshot)
                since_ckpt = record.get("checkpoint_at" if from_sync else "snapshot_at", time.time())
                base_age = (time.time() - record.get("snapshot_at", time.time())) / 60 if stale_snapshot else None
                note = replay_mod.resume_note(replayed, skipped, (time.time() - since_ckpt) / 60, from_sync=from_sync,
                                              base_age_min=base_age)
                put_files(sb, {"/engagement/resume-note.md": note})
                record["resume_commands"] = len(since)
            if paused:
                # Paused runs have their clock stopped; exclude container rebuild and checkpoint restore overhead from agent time.
                took = time.time() + remaining - deadline
                deadline = time.time() + remaining
                record["deadline"] = deadline
                save(record, run_dir)
                log(f"the clock starts now, after the {took / 60:.1f} min rebuild; {remaining / 60:.1f} min of budget left")
        if patch:
            hotpatch_apply(sb, record, run_dir, patch, args.patch_why)
        start_harness(sb, env, record, run_dir, deadline, resumed=True)
        if record.pop("reopen_pending", None):
            save(record, run_dir)
        log(f"harness restarted; deadline in {remaining / 60:.1f} min")
    # Mark this frame finished before delegating to a nested resume so its `finally` block does not tear down the
    # newly resumed container or overwrite the updated run.json.
    finished = False
    try:
        drive(sb, env, record, run_dir, deadline, acceptance, activity_offset=record.get("activity_offset", 0))
    except SandboxLost as e:
        note_loss(sb, record, e)
        log(f"sandbox lost again: {e}")
        record["phase"] = "interrupted"
        keep_lost_sandbox(sb, record)
        save(record, run_dir)
        finish_run(sb, env, record, run_dir, backend)
        finished = True
        if args.auto_resume > 0:
            log("auto-resuming")
            return resume_main([args.run_id, "--auto-resume", str(args.auto_resume - 1)])
        sys.exit(f"interrupted; resume with: runner/run.py resume {args.run_id}")
    except PauseRequested:
        suspend(sb, env, record, run_dir)
    except KeyboardInterrupt:
        stop_interrupted(sb, record, run_dir)
        raise
    finally:
        if not finished:
            finish_run(sb, env, record, run_dir, backend)


def unwind_on_signal(signum, _frame):
    """Turn a kill signal into an unwind, so the `finally` that terminates the sandbox actually runs.

    Python's default SIGTERM disposition ends the process outright: no stack unwind, no `finally`, so
    finish_run() never fires and the sandbox outlives the runner that owns it. It then holds its GPU until
    the backend's own timeout -- budget + acceptance + 30 min, about thirteen hours for a 12-hour task -- while the
    stop looks like it worked. Ctrl-C was always fine (SIGINT already raises KeyboardInterrupt), which is why
    this went unnoticed: every path that exercised it used Ctrl-C, and the console's Stop button does not.

    KeyboardInterrupt rather than SystemExit because it is a BaseException the `except Exception` handlers
    around sync and terminate will not swallow. The handler disarms itself first, so a second signal during
    cleanup kills hard instead of hanging on a sandbox that is not answering."""
    signal.signal(signum, signal.SIG_DFL)
    raise KeyboardInterrupt(f"terminated by signal {signum}")


def main():
    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, unwind_on_signal)
    if len(sys.argv) > 1 and sys.argv[1] == "accept":
        return accept_main(sys.argv[2:])
    if len(sys.argv) > 1 and sys.argv[1] == "resume":
        return resume_main(sys.argv[2:])
    if len(sys.argv) > 1 and sys.argv[1] == "reopen":
        return reopen_main(sys.argv[2:])
    if len(sys.argv) > 1 and sys.argv[1] == "run":
        sys.argv.pop(1)
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", required=True, help="environment name under envs/, e.g. serving")
    ap.add_argument("--task", required=True, help="task under envs/<env>/tasks/, e.g. qwen3.8-27b-fp8-h200nvl0522-agentx-v2")
    ap.add_argument("--agent", required=True, help="harness name under agents/, e.g. claude-code, oracle, nop")
    ap.add_argument("--minutes", type=float, help="override the task's time budget")
    ap.add_argument("--accept", choices=["none", "full"], default="full")
    ap.add_argument("--brief", choices=["standard", "facts"], default=None,
                    help="which brief the agent gets: the standard one, or the same facts with the coaching removed "
                         "(the guidance comparison). Everything judged is identical; recorded in run.json")
    ap.add_argument("--backend", choices=B.names(), default=None,
                    help=f"where the sandbox runs (default: $SERVING_ENV_BACKEND, else the task's hardware, else {B.DEFAULT})")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="harness config override")
    ap.add_argument("--auto-resume", type=int, default=2, help="rebuild and continue this many times if the sandbox is lost")
    ap.add_argument("--run-id", help="default: <task>_<model>_<timestamp> (runner/run_names.py)")
    ap.add_argument("--tag", default="", help="what kind of run this is, for record_runs.py: '' (a graded evolve, the "
                    "default), smoke, continuous, gate, hermit, ...; --minutes under 240 without a tag makes it smoke")
    ap.add_argument("--seed-workspace", metavar="DIR", help="start with DIR's files in /workspace (an episode from a given "
                    "system: evaluation_results/episodes.py); a fresh start only")
    ap.add_argument("--no-harvest", action="store_true",
                    help="draft no negative examples or discoveries after the run finishes (by default a finished run's "
                         "records are drafted into runs/_harvest/ by tools/harvest_negatives.py and tools/harvest_discoveries.py "
                         "for an operator to promote); the runs of one experiment grid must not feed each other")
    ap.add_argument("--allow-local-task", action="store_true",
                    help="run a task from a local build (SERVING_ENV_LOCAL_TASKS) instead of its dataset entry -- for "
                         "tasks composed in the UI; recorded in run.json")
    args = ap.parse_args()

    agent_dir, harness, config, secrets = load_harness(args.agent, args.set)
    # An arm may name its brief (agents/vanilla: the facts brief); --brief overrides it.
    brief = args.brief or harness.get("brief")
    env = load_env(args.env, args.task, args.minutes, brief)
    check_task_source(env, args.allow_local_task)
    need = float(config.get("min_start_credit_usd") or 0) * (env.budget_s / 43200)
    left = credit.credit_left(config.get("base_url"), secrets.get("AGENT_API_KEY"))
    if need and left is not None and left < need:
        sys.exit(f"refusing to start: the API key has {credit.short(left)} left, and a run of {env.budget_s / 3600:g} h with "
                 f"this harness needs about ${need:.0f} (min_start_credit_usd, scaled to the budget). Started now, it would "
                 f"spend its clock paused for credit. Raise the key's limit, or pass --set min_start_credit_usd=0.")
    if left is not None:
        log(f"the API key has {credit.short(left)} left")
    run_id = args.run_id or run_names.run_name(args.task, config.get("model") or harness["name"])
    run_dir = RUNS / run_id
    run_dir.mkdir(parents=True)
    acceptance = env.acceptance() if args.accept == "full" else None
    backend = B.get_backend(args.backend, env.backend)
    # agent_dir, not just the name: `--agent` accepts a path, and resume must find the same harness. Recording only
    # the name made every run started from a path unresumable ("no agent harness 'sleeper'").
    agent_ref = str(agent_dir.relative_to(REPO)) if agent_dir.is_relative_to(REPO) else str(agent_dir)
    record = {"run_id": run_id, "env": args.env, "task": args.task, "agent": harness["name"], "agent_dir": agent_ref,
              "agent_config": config, "budget_s": env.budget_s, "accept": args.accept, "backend": backend.name,
              "brief": brief or "standard", "task_source": getattr(env, "source", None), "phase": "starting",
              "login": HOST_LOGIN.get("AGENT_API_KEY"),
              # record_runs.py puts a run in the results CSVs only untagged and on the task's own budget
              "tag": args.tag or ("smoke" if args.minutes and args.minutes < run_names.STANDARD_MIN_MINUTES else ""),
              "budget_override_min": args.minutes}
    if args.no_harvest:
        record["no_harvest"] = True
    if args.seed_workspace:
        seed = Path(args.seed_workspace).resolve()
        if not seed.is_dir():
            sys.exit(f"--seed-workspace: no directory {seed}")
        record["seed_workspace"] = {"from": str(seed), "files": sorted(str(f.relative_to(seed)) for f in seed.rglob("*") if f.is_file())}
    save(record, run_dir)

    log(f"run {run_id}: {args.env}/{args.task} with {harness['name']} ({json.dumps(config)}), "
        f"budget {env.budget_s / 60:g} min, acceptance {args.accept}, backend {backend.name}")
    timeout = env.budget_s + (acceptance["timeout_s"] if acceptance else 0) + 1800
    image = build_image(env, agent_dir, config, harness)

    def waiting(msg):
        record.update(phase="waiting_gpu", waiting_since=record.get("waiting_since") or time.time(), waiting_for=msg)
        save(record, run_dir)
    sb = create_sandbox(env, image, timeout, secrets, run_id=run_id, backend=backend, on_wait=waiting, purpose="agent")
    record.pop("waiting_for", None)
    record.update(sandbox_id=sb.id, execution=sb.meta, started_at=time.time(), phase="agent")
    record["deadline"] = record["started_at"] + env.budget_s
    save(record, run_dir)                       # from here on the run is resumable

    finished = False
    try:
        start_harness(sb, env, record, run_dir, record["deadline"])
        log(f"harness started; deadline in {env.budget_s / 60:g} min")
        drive(sb, env, record, run_dir, record["deadline"], acceptance)
    except SandboxLost as e:
        note_loss(sb, record, e)
        log(f"sandbox lost: {e}")
        record["phase"] = "interrupted"
        keep_lost_sandbox(sb, record)
        save(record, run_dir)
        finish_run(sb, env, record, run_dir, backend)
        finished = True
        if args.auto_resume > 0:
            log("auto-resuming")
            return resume_main([run_id, "--auto-resume", str(args.auto_resume - 1)])
        sys.exit(f"interrupted; resume with: runner/run.py resume {run_id}")
    except PauseRequested:
        suspend(sb, env, record, run_dir)
    except KeyboardInterrupt:
        stop_interrupted(sb, record, run_dir)
        raise
    finally:
        # A signal takes this path. Without it the sandbox outlives its runner, with the agent inside still working.
        if not finished:
            finish_run(sb, env, record, run_dir, backend)


if __name__ == "__main__":
    main()
