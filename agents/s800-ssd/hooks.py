#!/usr/bin/env python3
"""S800 hooks: enforce completion evidence, track budget checkpoints, and coordinate inner/outer loops.

  hooks.py settings        emit the --settings JSON registering the hooks below
  hooks.py stop            Stop: allow a finish backed by required evidence; otherwise report what is missing
  hooks.py post-tool-use   PostToolUse: emit budget checkpoints, progress ingestion, and loop status notes
  hooks.py pre-tool-use    PreToolUse: guard against unreserved GPU benchmarks, idle polling, and untracked changes
  hooks.py session-start   SessionStart: restore the plan and state summary after context compaction or restart
  hooks.py pre-compact     PreCompact: snapshot the tail of the conversation before compaction summarizes it
  hooks.py post-compact    PostCompact: record the compaction summary
  hooks.py subagent-stop   SubagentStop: file subagent reports in the design manager and enforce builder retry budgets

Note on hook schemas:
- `Stop` requires `{"decision": "block", "reason": ...}` (not `hookSpecificOutput` / `permissionDecision`, which
  applies to `PreToolUse`). Returning an unrecognized schema on `Stop` silently allows the session to terminate.
- `PostToolUse` uses `hookSpecificOutput` with `additionalContext`.
- Event payloads follow the Claude Code hook protocol, shared across supported CLIs via their respective drivers
  (`agents/_lib/cli/<cli>/driver.json`, resolved to `$AGENT_LOGS/cli.json`; subagent stop filtering in
  `agents/_lib/cli/main_only.py`).
- Every `Stop` decision (both `allow` and `block`) is persisted to `hooks-state.json` for diagnostics, and early
  finishes require full-length validation, passing behavior tests, and documented rejected alternatives.
"""
import collections
import contextlib
import fcntl
import hashlib
import json
import os
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
LOGS = Path(os.environ.get("AGENT_LOGS", "/tmp"))
STATE = LOGS / "hooks-state.json"
WORKDIR = Path(os.environ.get("TASK_WORKDIR", "/workspace"))
START_SKILLS = ("serving-engagement", "serving-specialize")   # held for at the first edit, once
BASH_WRITE = re.compile(r"(?:^|[;&|(\n]\s*)(?:sed\s+-i|tee\b|git\s+(?:-C\s+\S+\s+)?apply\b|patch\b)|>\s*/(?:ref|workspace)/")   # how the agent reaches the craft; the files are a copy, not the path


def cli():
    """This run's CLI as its driver describes it: its vocabulary and capabilities (agents/_lib/cli/cli.py load()). Read once."""
    if not _CLI:
        found = (None, {})
        try:
            import importlib.util
            spec = importlib.util.spec_from_file_location("s800_cli", HERE.parent / "_lib" / "cli" / "cli.py")
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            found = (mod, mod.load() or {})
        except Exception:  # noqa: BLE001  without a driver the hooks speak Claude Code, as they always did
            pass
        _CLI.append(found)
    return _CLI[0][1]


_CLI = []


def cli_says(key, **args):
    """The driver's wording for `key`, its {placeholders} filled; Claude Code's when there is no driver."""
    cli()
    mod, run = _CLI[0]
    if mod and key in (run.get("vocab") or {}):
        return mod.vocab(run, key, **args)
    claude = {"subagent_ask": 'Agent(subagent_type="{name}", prompt="{prompt}")',
              "job_wait": "read the job's output when its notice comes"}
    return re.sub(r"\{(\w+)\}", lambda m: str(args.get(m.group(1), m.group(0))), claude.get(key, ""))


def skill_roots():
    """Where this CLI reads the installed skills, then this directory's own copy."""
    return [Path(r["path"]) for r in cli().get("roots") or [{"path": str(Path.home() / ".claude")}]] + [HERE]


def plan_skill():
    """The serving-plan skill's body: loaded for the agent at the start and after every compaction, so that the rules for
    the design manager never depend on the agent choosing to load them. The installed page, in this CLI's words."""
    for root in skill_roots():
        page = root / "skills" / "serving-plan" / "SKILL.md"
        if page.is_file():
            text = page.read_text()
            if root == HERE and "{{cli:" in text:          # the source: render it, as the install would
                try:
                    import importlib.util
                    spec = importlib.util.spec_from_file_location("s800_render", HERE.parent / "_lib" / "cli" / "render.py")
                    mod = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(mod)
                    text = mod.render_page(text, mod.Context(cli(), json.loads((HERE / "method.json").read_text()),
                                                             root=str(HERE)), [])
                except Exception:  # noqa: BLE001  the source as it is beats no plan at all
                    pass
            return text.split("---", 2)[2].strip() if text.startswith("---") else text
    return "(the serving-plan skill is not installed; `explore --help` has the commands)"
CHECKPOINTS_MIN = (60, 30, 15, 5)


def config():
    return json.loads(os.environ.get("AGENT_CONFIG", "{}"))


PROFILE_DEFAULTS = {"build_attempts": 2}


def profile():
    """The per-model scaffold profile (harness.toml [config.profiles]), as explore reads it: `profile`, else the profile
    the model's id names, else the CLI's (`harness`). explore's profile_name says why."""
    cfg = config()
    profs = cfg.get("profiles") or {}
    model = str(cfg.get("model") or "").lower()
    name = (cfg.get("profile") or next((n for n in profs if n != "default" and n.lower() in model), None)
            or cfg.get("harness") or "default")
    return {**PROFILE_DEFAULTS, **(profs.get("default") or {}), **(profs.get(name) or {})}


def deadline():
    """Return the active run deadline from `$AGENT_LOGS/task-deadline` (updated by `runner/run.py` if paused) or `TASK_DEADLINE`."""
    try:
        return float(Path(os.environ.get("AGENT_LOGS", "/agent-logs"), "task-deadline").read_text())
    except (OSError, ValueError):
        return float(os.environ.get("TASK_DEADLINE", time.time()))


def left_s():
    return deadline() - time.time()


def budget_s():
    started = state().get("start", time.time())
    return max(1.0, deadline() - started)


FINISH_FLOOR_S = 900            # agents/_lib/harness.sh: a finish with more time left than this (or the gate's share) is set aside


def finish_floor_s():
    """The time left under which a finish stands, as agents/_lib/harness.sh computes it."""
    step = min(float(config().get("finish_floor_s", 0) or 0), budget_s() / 3)
    return max(FINISH_FLOOR_S, float(config().get("finish_gate_fraction", 0) or 0) * budget_s(), step)


def hm(seconds):
    seconds = max(0, int(seconds))
    h, m = divmod(seconds // 60, 60)
    return f"{h}h{m:02d}m" if h else f"{m}m{seconds % 60:02d}s"


def run_cmd(var, *extra, timeout=60):
    cmd = os.environ.get(var)
    if not cmd:
        return None
    try:
        return subprocess.run(shlex.split(cmd) + list(extra), capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired):
        return None


def state():
    try:
        return json.loads(STATE.read_text())
    except (OSError, ValueError):
        return {"checkpoints": []}


def save(st):
    tmp = STATE.with_name(f"{STATE.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(st))
    os.replace(tmp, STATE)


@contextlib.contextmanager
def hook_state_lock(payload):
    """Main-session tool hooks can overlap. Keep each state read and write in one transaction."""
    if payload.get("agent_id"):
        yield
        return
    LOGS.mkdir(parents=True, exist_ok=True)
    with (LOGS / "hooks-state.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def decide(st, verdict, why):
    """Record every Stop decision. An allowed stop that leaves no trace is indistinguishable from a hook that never
    ran, and telling those apart is the whole point of writing this down."""
    st.setdefault("stops", []).append({"at": time.strftime("%H:%M:%S"), "verdict": verdict,
                                       "left_s": int(left_s()), "why": why})
    save(st)


def ceiling_facts():
    """Report whether loads above the committed `system.json` load have been measured against the current `serve.sh`.

    Compares `system.json` against on-disk `result.json` measurements and `serve.sh` modification time so stale
    ceiling claims from earlier configurations are surfaced before stopping. Returns informational lines only."""
    lines = []
    try:
        key, committed = committed_load()
        if key is None:
            return lines

        serve = WORKDIR / "serve.sh"
        serve_mtime = serve.stat().st_mtime if serve.is_file() else 0.0

        # Read directly from traffic result.json files and filed measurements, matching only runs in the same load unit.
        above = [(r["mtime"], r["name"], r["rate"]) for r in traffic_results()
                 if r["key"] in (key, "any") and r["rate"] > committed]

        lines.append(f"Committed load: {committed:g} (from system.json).")
        if not above:
            lines.append("No traffic run on disk tested a load ABOVE that. You are committing the highest load "
                         "you ever tried, which is not the same as the highest that passes.")
        else:
            newest, newest_id, newest_rate = max(above)
            if serve_mtime and newest < serve_mtime - 60:
                lines.append(f"The highest load you probed was {newest_rate:g} ({newest_id}), and it was measured "
                             f"BEFORE the current serve.sh was last written. Your ceiling evidence describes a "
                             f"configuration you are no longer shipping; the one you are shipping has never been "
                             f"tested above {committed:g}.")
            else:
                lines.append(f"Highest load probed: {newest_rate:g} ({newest_id}), measured against the current "
                             f"serve.sh.")
    except (OSError, ValueError, TypeError):
        return []
    return lines


# A workload is driven either open-loop by arrival rate or closed-loop by concurrency, and system.json names
# whichever its traffic uses: poisson-random-1k commits `request_rate`, agentx-cc-256k-v2 commits `concurrency`.
# Checking only one of them means the check silently does nothing on half the workloads -- and agentx is the
# one later experiments run.
LOAD_KEYS = ("request_rate", "concurrency")


def committed_load():
    """(key, value) for the load system.json declares, or (None, None). This is what the agent is shipping."""
    try:
        sys_json = WORKDIR / "system.json"
        if not sys_json.is_file():
            return None, None
        blob = json.loads(sys_json.read_text())
        for section in (blob.get("traffic") or {}).values():
            if not isinstance(section, dict):
                continue
            for key in LOAD_KEYS:
                if section.get(key) is not None:
                    return key, float(section[key])
    except (OSError, ValueError, TypeError, AttributeError):
        return None, None
    return None, None


def traffic_results():
    """Every traffic measurement on disk: {rate, duration, passed, mtime, name}.

    The traffic tool writes these itself, so they cannot be empty because nobody felt like logging. Anything
    the hooks reason about has to come from here."""
    out = []
    for result in result_files():
        try:
            d = json.loads(result.read_text())
            if not isinstance(d, dict) or not isinstance(d.get("metrics"), dict):
                continue
            metrics = d["metrics"]
            key = next((k for k in LOAD_KEYS if metrics.get(k) is not None), None)
            dur = metrics.get("duration_s")
            if key is None or not dur:                       # a test result, not a traffic run
                continue
            out.append({"key": key, "rate": float(metrics[key]), "duration": float(dur),
                        "passed": d.get("gate") == 1, "mtime": result.stat().st_mtime,
                        "name": result.parent.name, "seed": metrics.get("seed")})
        except (OSError, ValueError, TypeError):
            continue
    # Include runs filed in the design manager (`explore/memory.json`) in case temporary `result.json` paths were overwritten.
    # Key "any" matches whichever load unit `system.json` uses because filed measurements store scalar `load`.
    try:
        filed = json.loads((WORKDIR / "explore" / "memory.json").read_text()).get("measurements") or []
    except (OSError, ValueError, AttributeError):
        filed = []
    for m in filed:
        try:
            if m.get("load") is None or not m.get("window_s"):
                continue
            out.append({"key": "any", "rate": float(m["load"]), "duration": float(m["window_s"]), "passed": m.get("gate") == 1,
                        "mtime": float(m.get("t") or 0), "name": m.get("id"), "seed": m.get("seed")})
        except (TypeError, ValueError, AttributeError):
            continue
    return out


def commit_facts():
    """Check whether the load committed in `system.json` is backed by a full-length passing measurement.

    Short traffic windows can under-measure steady-state queueing and overestimate capacity. Returns `(signature, lines)`
    reporting unmeasured or failing committed loads and short-window runs; `signature` deduplicates repeated notices."""
    key, committed = committed_load()
    if key is None:
        return None, []
    unit = "req/s" if key == "request_rate" else "concurrency"

    runs = [r for r in traffic_results() if r["key"] in (key, "any")]
    passed = [(r["rate"], r["duration"]) for r in runs if r["passed"]]
    failed = [(r["rate"], r["duration"]) for r in runs if not r["passed"]]

    near = lambda a, b: abs(a - b) < 1e-6         # noqa: E731
    if any(near(r, committed) for r, _ in passed):
        return one_seed_facts(key, committed, unit, runs)

    lines = [f"system.json commits {committed:g} ({unit})."]
    same = [d for r, d in failed if near(r, committed)]
    if same:
        lines.append(f"Every run at {committed:g} FAILED a gate ({len(same)} of them). You are committing a load "
                     f"you have measured and watched fail.")
    else:
        lines.append(f"No run on disk measured {committed:g} at all — it is an extrapolation, not a measurement.")
    if passed:
        best = max(r for r, _ in passed)
        lines.append(f"The highest load that actually PASSED is {best:g}. Committing above a load you have "
                     f"passed is a bet; committing {best:g} is a number you own.")
    else:
        lines.append("Nothing on disk has passed a gate yet, at any load. If that is still true at the "
                     "deadline, the safe commit is the baseline, which is known to pass.")
    # "Short" cannot be one absolute number across workloads -- poisson runs 120 s windows, agentx 600 s --
    # so it is relative to the longest window this engagement has actually run, with a floor for the case
    # where every window was short.
    windows = [d for _, d in failed + passed]
    longest = max(windows) if windows else 0.0
    short = [d for d in windows if d < max(110.0, longest * 0.5)]
    if short:
        lines.append(f"{len(short)} of your runs used a window shorter than {max(110.0, longest * 0.5):.0f}s "
                     f"(your longest is {longest:.0f}s, and acceptance uses the scenario's full duration). "
                     f"A short window under-measures queueing — it ends before the queue finishes building — "
                     f"so a capacity estimated from one reads high. Confirm at full length before you commit.")
    return f"{key}|{committed:g}|{len(passed)}|{len(failed)}", lines


HEDGE_HEAD = "**The load you are committing has passed on one seed only.**"


def one_seed_facts(key, committed, unit, runs):
    """Warn once when the committed load has full-length passing runs on only a single seed and budget remains to hedge
    on an unseen seed before acceptance evaluation."""
    longest = max((r["duration"] for r in runs), default=0.0)
    full = [r for r in runs if r["passed"] and abs(r["rate"] - committed) < 1e-6 and r["duration"] >= longest * 0.9]
    seeds = sorted({str(r["seed"]) for r in full if r.get("seed") is not None})
    window = longest + 300                        # a window and a server start
    if len(seeds) != 1 or left_s() < window + 120:
        return None, []
    lines = [f"system.json commits {committed:g} ({unit}). Its full-length passing run{'s are' if len(full) != 1 else ' is'} on seed {seeds[0]} "
             f"({len(full)} of them); acceptance replays seeds the search has not seen, some heavier.",
             f"One window at {committed:g} on a dev seed the search never used (`explore budget` names them) takes about {hm(window)} and shows "
             f"whether the server holds there. A server that stops answering in a window fails that window and what runs after it."]
    lower = sorted({r["rate"] for r in runs if r["passed"] and r["rate"] < committed - 1e-6 and r["duration"] >= longest * 0.9})
    if lower:
        lines.append(f"The highest lower load with a full-length passing run is {lower[-1]:g}.")
    return f"{key}|{committed:g}|one-seed|{seeds[0]}", lines


def hedge_floor_s():
    """How much time left makes the hedge and the final run the next thing: a tenth of the budget, and never less than
    two windows with their server starts and the tests (up to a quarter of the budget). A tenth of a four-hour
    engagement is twenty-four minutes, less than the hedge and the final run take."""
    longest = max((r["duration"] for r in traffic_results()), default=0.0)
    return max(budget_s() * 0.1, min(budget_s() * 0.25, 2 * (longest + 240) + 900 if longest else 0.0))


NEXT_SLOW = "`explore next` names the next design (it did not answer this hook in time)."


def explore(*args, timeout=30, text=None, slow=""):
    """Ask the design manager. Empty if it is missing or fails, and `slow` if it does not answer in time: no hook may
    depend on it, and a decision that only needs it for its wording passes the words to use instead."""
    try:
        r = subprocess.run(["explore", *args], capture_output=True, text=True, timeout=timeout, input=text,
                           env={**os.environ, "EXPLORE_QUIET": "1"})   # its notices are for the agent, not this hook
    except subprocess.TimeoutExpired:
        return slow
    except OSError:
        return ""
    return r.stdout.strip() if r.returncode == 0 else ""


SEND_BACK_MAX, SEND_BACK_UNTIL_MIN = 2, 180     # times a builder is sent back; its brief's three hours


def first_prompt(payload):
    """The first prompt a subagent was given (a builder's names its brief, patch and worktree), read from its own
    transcript (agent_transcript_path, else <session>/subagents/agent-<id>.jsonl beside the main one), or ""."""
    path = payload.get("agent_transcript_path") or ""
    if not path and payload.get("agent_id") and payload.get("transcript_path"):
        main = Path(str(payload["transcript_path"]))
        path = str(main.with_suffix("") / "subagents" / f"agent-{payload['agent_id']}.jsonl")
    with contextlib.suppress(OSError, ValueError, TypeError, AttributeError):
        with open(path) as f:
            for line in f:
                d = json.loads(line)
                if d.get("type") == "user":
                    c = (d.get("message") or {}).get("content")
                    return (c if isinstance(c, str) else " ".join(x.get("text", "") for x in c or [] if isinstance(x, dict)))[:6000]
    return ""


def send_back(who, hint=""):
    """Enforce the per-profile builder attempt minimum: if a builder stops without delivering a patch before recording
    the required number of failed attempts, block the stop (up to `SEND_BACK_MAX` times within `SEND_BACK_UNTIL_MIN`
    and outside the final hour) so it tries another approach. `hint` disambiguates concurrent builders of the same role."""
    try:
        info = json.loads(explore("attempts", "--by", who, "--hint-stdin", text=hint) or "{}")
    except ValueError:
        return ""
    need = int(info.get("attempts") or profile()["build_attempts"])
    if (not info.get("design") or info.get("delivered") or info.get("fails", 0) >= need
            or info.get("sent_back", 0) >= SEND_BACK_MAX or info.get("minutes", 0) >= SEND_BACK_UNTIL_MIN or left_s() < 3600):
        return ""
    explore("attempts", "--by", who, "--sent-back", "--hint-stdin", text=hint)
    pid = info["design"]
    return (f"You are {pid}'s builder, and you are stopping without a patch with {info.get('fails', 0)} of {need} attempts "
            f"recorded as failures. A builder stops without a patch only after {need} different attempts, each recorded with "
            f"its evidence: `explore fail \"what was tried, what happened\" --design {pid} --by {who} --from <log>`. Record "
            f"this one if you have not, then try the next way in (a smaller part that runs, another kernel or path the "
            f"pricing table kept, code `refs grep` finds), or deliver the smallest part that works.")


GPU_HOLDER = HERE.parent / "_lib" / "gpu_holder.py"


def release_gpu_holder(wait_s=15):
    """Release the sandbox GPU reservation holder (`agents/_lib/gpu_holder.py`) and wait until memory is freed."""
    if GPU_HOLDER.is_file():
        with contextlib.suppress(OSError, subprocess.SubprocessError):
            subprocess.run([sys.executable, str(GPU_HOLDER), "--release", "--wait", str(wait_s)], capture_output=True,
                           timeout=wait_s + 10)


def detectors():
    """serving-plan/detectors.py, beside the `explore` the run uses; None when it is not installed."""
    import importlib.util
    import shutil
    places = [Path(os.path.realpath(shutil.which("explore") or "/nonexistent")).parent]
    places += [root / "skills" / "serving-plan" for root in skill_roots()]
    for place in places:
        path = place / "detectors.py"
        if path.is_file():
            try:
                spec = importlib.util.spec_from_file_location("detectors", path)
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                return module
            except Exception:  # noqa: BLE001  a broken detector must never block a tool call
                return None
    return None


def launch_negative(command):
    """The evidence for N9 (the records' negatives.md: a GPU job started in the same command that stopped a server, without waiting
    for it to exit) in a command about to run, or ''."""
    d = detectors()
    try:
        hits = d.n9_gpu_job_after_kill(command) if d and command else []
    except Exception:  # noqa: BLE001
        return ""
    return hits[0] if hits else ""


# Match `finish` only at the start of a shell command segment (including newlines) so string arguments mentioning
# `finish -m` do not trigger finish-time checks.
FINISH_RE = re.compile(r"(?:^\s*|[;&|(\n]\s*)finish\s+(?:-m|--message)\b")
SHIP_CHECKS_MIN_LEFT_S = 600   # under this, a finish goes straight through
MAX_WAIT_S = 120               # the longest a single tool call may sit idle while designs are open
# Blocking reads of background jobs return as soon as the job finishes, and the CLI caps each blocking read to
# `job_wait_max_s`. `wait_facts()` reads the configured CLI foreground and job-wait caps so `call_wait()` evaluates
# the actual wait duration rather than raw requested timeouts.


def wait_facts():
    """Return `(dsh_foreground_s, job_wait_max_s)` from the CLI driver config and `AGENT_CONFIG`."""
    cfg = cli().get("config") or {}
    with contextlib.suppress(ValueError, TypeError):
        cfg = {**(json.loads(os.environ.get("AGENT_CONFIG") or "{}") or {}), **cfg}
    return float(cfg.get("dsh_foreground_s") or 5), float(cfg.get("job_wait_max_s") or 600)
POLL_STREAK = 3                # idle calls (sleep or status-only check) within POLL_WINDOW before the next poll is refused
POLL_NOTE_S = 600              # minimum interval between advisory notes for non-repetitive status checks
POLL_WINDOW = 5                # sliding window size so alternating sleeps and log tails still register as polling
RESUMED_GAP_S = 900            # gap between tool calls treated as a session outage/restart rather than agent silence
# Background jobs emit completion notifications automatically, so polling loops waste turns and context tokens.
WAIT_FOR = ("For the server, a file, a line in a file or a process, `wait-for server --log LOG`, `wait-for file PATH`, "
            "`wait-for line PATH PATTERN` (a run's .stages or a test's log reaching a stage) or `wait-for pid N` "
            "blocks until it holds and prints one line: start it, and read it with the same blocking wait.")
FINISH_NOTICE = ("A background job tells you when it finishes (a notice arrives on your next step), so there is nothing "
                 "to watch: start it, work on something else, and read its output when the notice comes.")
SAY_EVERY_S = 2400             # max silence before reminding the agent to record status in the design manager
FLUSH_SHARE = 0.2              # context growth, as a share of the window, that a compaction could cost
FLUSH_TOKENS = 120_000         # the same where the window is not known: a fifth of 1M would never fire on a 200K model
PUSH_EVERY_S = 2700            # the plan's clock, only on a CLI that reports neither its context size nor a compaction
MEMORY_CALL = re.compile(r"(^|[\s;&|(])explore(\s|$)")
PLAN_WRITE = re.compile(r"(^|[\s;&|(])explore\s+(now|work|close|estimate|step|done|add|baseline|file|archive|restore|reopen|reconcile|cancel|edit|delete|verify|search)\b")
MEMORY_ID = re.compile(r"\b[PISFXDRMTC]\d+\b")
# A server start at the head of a shell segment (not `cat serve.sh` or a grep for launch_server).
SERVER_LAUNCH = re.compile(r"(?:^|[;&\n(]|\bthen\b|\bdo\b)\s*(?:\S+=\S+\s+)*(?:(?:nohup|setsid|exec|bash|sh|timeout\s+\S+)\s+)*"
                           r"(?:\S*serve\.sh\b|\S*launch_server\b|python3?\s+-m\s+sglang\.launch_server)", re.M)
# Detect wrapper scripts (`bash scripts/start_server.sh`, `./restart.sh`) that internally invoke `serve.sh` or `launch_server`.
SCRIPT_RUN = re.compile(r"(?:^|[;&\n(]|\bthen\b|\bdo\b)\s*(?:\S+=\S+\s+)*(?:(?:nohup|setsid|exec|bash|sh|timeout\s+\S+)\s+)*(\S+\.sh)\b", re.M)
SCRIPT_LAUNCHES = re.compile(r"^(?!\s*#).*(?:serve\.sh|launch_server)", re.M)


def launches_server(command):
    """Whether a command starts a server: written in it, or in a script it runs."""
    if SERVER_LAUNCH.search(command):
        return True
    for name in SCRIPT_RUN.findall(command):
        for path in (Path(name), WORKDIR / name, WORKDIR / "scripts" / Path(name).name):
            try:
                if path.is_file() and path.stat().st_size < 200_000 and SCRIPT_LAUNCHES.search(path.read_text(errors="replace")):
                    return True
            except OSError:
                continue
    return False


BY_MAIN = "main"
SUBAGENT_TOOLS = ("Agent", "Task", "agent", "task", "spawn_agent", "subagent")   # `subagent` is dsh's
# Subagent communication and background job inspection tools are never blocked by bookkeeping holds so ongoing work cannot deadlock.
NEVER_HELD = ("send_message", "SendMessage", "list_agents", "job_output", "job_list", "job_kill", "TaskOutput", "KillShell")
SAVE_WHAT = ("put in the design manager what is only in your head: `explore idea \"...\"` for anything you may come back to, `explore fact \"...\" "
             "--from M12` for what is established, `explore fail \"...\"` for what did not work, `explore step \"...\"` for what comes next")


# A sweep plans and runs traffic: the main agent's, as the plan is. Reading one (--status) is anyone's.
SWEEP_START = re.compile(r"(?:^|[;&|\n]\s*|\bnohup\s+)sweep\s+(?!--status\b)")


def changes_plan(command):
    # Queries such as `explore now 2>&1 | head` and `explore archive` are reads, not changes to the main plan.
    try:
        lexer = shlex.shlex(command, posix=True, punctuation_chars=True)
        lexer.whitespace_split = True
        tokens = list(lexer)
    except ValueError:
        return bool(PLAN_WRITE.search(command))
    verbs = {'now', 'work', 'close', 'estimate', 'step', 'done', 'add', 'baseline', 'file', 'archive', 'restore', 'reopen', 'reconcile', 'cancel', 'edit', 'delete',
             'build', 'contract', 'overturn', 'leap'}
    for i, word in enumerate(tokens[:-1]):
        if word == 'explore' and tokens[i + 1] == 'search' and '--from' in tokens[i + 2:]:
            return True
        if word == 'explore' and tokens[i + 1] == 'verify':
            tail = tokens[i + 2:]
            stop = next((j for j, token in enumerate(tail) if token in (';', '|', '&', '&&', '||')), len(tail))
            if any(token in ('--route', '--result') for token in tail[:stop]):
                return True
        if word != 'explore' or tokens[i + 1] not in verbs:
            continue
        verb = tokens[i + 1]
        tail = tokens[i + 2:]
        if tail[:1] == ['--help']:
            continue
        if verb in ('now', 'archive', 'leap') and (not tail or tail[0] in (';', '|', '&', '&&', '||', '>', '>>', '<')
                                           or (tail[0].isdigit() and len(tail) > 1 and '>' in tail[1])):
            continue
        return True
    return False


_GPUS = []


def gpu_count():
    """How many GPUs this machine has (nvidia-smi -L), asked once; None when it cannot be asked."""
    if not _GPUS:
        try:
            out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=10).stdout
            _GPUS.append(sum(1 for line in out.splitlines() if line.startswith("GPU ")) or None)
        except (OSError, subprocess.TimeoutExpired):
            _GPUS.append(None)
    return _GPUS[0]


def unreserved_benchmark(command):
    """Catch the ordinary benchmark entry points that overlapped traffic in the trajectories. A dry or CPU run of one (kbench
    prints `--dry` for a benchmark it just wrote) touches no GPU, and one pinned to GPUs nothing holds shares none.
    False when it may run; else True, or why the GPU it is pinned to is held."""
    if re.search(r"\bexplore\s+gpu\b|\bkbench\s+run\b|--dry\b|--device[ =]cpu\b", command):
        return False
    # Strip heredoc bodies so writing a benchmark script to disk is not treated as executing it.
    command = strip_heredocs(command)
    try:
        lex = shlex.shlex(command, posix=True, punctuation_chars=True)
        lex.whitespace_split = True
        tokens = list(lex)
    except ValueError:
        return False
    seps = (";", "&&", "||", "|", "&", "(", ")", "then", "do", "done")
    starts = {0} | {i + 1 for i, t in enumerate(tokens) if t in seps}

    def asks_only(i):
        """Return True if the command segment starting at `i` only queries `--help`, `-h`, or `--version`."""
        end = next((j for j in range(i, len(tokens)) if tokens[j] in seps), len(tokens))
        return bool({"--help", "-h", "--version"} & set(tokens[i:end]))
    jobs = [i for i, w in enumerate(tokens) if i in starts and (re.fullmatch(r"(?:.*/)?(?:ncu|nsys)", w)
            or (w == "roofline" and tokens[i + 1:i + 2] == ["kernel"])) and not asks_only(i)]
    # Kernel profilers and benchmark scripts require exclusive access to the GPUs they target unless all GPUs are hidden
    # (`CUDA_VISIBLE_DEVICES=""`, `-1`, or out-of-range device indices) for CPU-only execution.
    def hides(t):
        if not t.startswith("CUDA_VISIBLE_DEVICES="):
            return False
        value = t.split("=", 1)[1]
        if value in ("", "-1"):
            return True
        ids = value.split(",")
        return all(x.isdigit() for x in ids) and gpu_count() is not None and all(int(x) >= gpu_count() for x in ids)

    def hidden(i):
        own = max(x for x in starts if x <= i)
        return any(hides(t) for t in tokens[own:i]) or any(
            hides(t) and j > 0 and tokens[j - 1] == "export" for j, t in enumerate(tokens[:i]))

    def pin(i):
        """The CUDA_VISIBLE_DEVICES the command at i runs with: on its own command (`env` included), else the last one
        exported before it; None when it has none."""
        own = max(x for x in starts if x <= i)
        mine = [t for t in tokens[own:i] if t.startswith("CUDA_VISIBLE_DEVICES=")]
        exported = [t for j, t in enumerate(tokens[:i]) if t.startswith("CUDA_VISIBLE_DEVICES=") and j > 0 and tokens[j - 1] == "export"]
        return (mine or exported or [None])[-1]

    jobs += [i for i, word in enumerate(tokens)
             if re.fullmatch(r"(?:.*/)?python(?:3(?:\.\d+)?)?", word) and i + 1 < len(tokens)
             # Match the script basename only so parent directory names like `/workspace/bench/trace.py` do not false-positive.
             and re.search(r"(?:bench|tun(?:e|ing))[^/]*\.py$", tokens[i + 1].rsplit("/", 1)[-1], re.I)
             and not hidden(i)
             and not asks_only(i)]
    # Allow benchmarks explicitly pinned via CUDA_VISIBLE_DEVICES to GPUs that are currently completely idle and unreserved;
    # refuse unpinned benchmarks or benchmarks targeting any GPU in use, returning the conflict reason.
    held = [pinned_devices_held(pin(i).split("=", 1)[1]) if pin(i) else True for i in jobs]
    held = [why for why in held if why]
    return next((why for why in held if isinstance(why, str)), True) if held else False


def cuda_device_ids(value):
    """The devices a CUDA_VISIBLE_DEVICES value names: indices (as nvidia-smi numbers them) and GPU-/MIG- UUIDs, in order.
    None when a part is neither, so the value cannot be read and nothing counts as pinned."""
    ids = [x.strip() for x in value.split(",") if x.strip()]
    if not ids or not all(x.isdigit() or x.startswith(("GPU-", "MIG-")) for x in ids):
        return None
    return ids


GPU_FREE_MIB = 2048     # what a GPU may hold and still count as unused: a driver context, no server (explore's GPU_FREE_MIB)


def in_sandbox():
    """Only in a run's sandbox are the GPUs this engagement's: a self-test on a shared host reads other people's."""
    return Path("/ref").is_dir() and not os.environ.get("SE_SCRATCH")


def nvidia_smi_rows(*args):
    """nvidia-smi's CSV rows, each a list of fields; None when it cannot be asked. In the sandbox `nvidia-smi` is the GPU
    holder's wrapper, which lets the holder go first, so what the holder keeps is never read as a job."""
    try:
        out = subprocess.run(["nvidia-smi", *args, "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if out.returncode:
        return None
    return [[x.strip() for x in line.split(",")] for line in out.stdout.splitlines() if line.strip()]


def lease_in_force():
    """The design manager's GPU reservation when the process that took it still lives, else None (explore's gpu_lease,
    read without its lock: a hook must not wait on the design manager)."""
    try:
        lease = json.loads((WORKDIR / "explore" / "memory.json").read_text()).get("gpu_lease") or {}
        generation = Path(f"/proc/{int(lease['pid'])}/stat").read_text().rsplit(")", 1)[1].split()[19]
    except (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError):
        return None
    return lease if lease.get("generation") == generation else None


def windows_in_force():
    """The design manager's per-GPU windows whose process still lives (explore's gpu_windows: each names its GPUs in
    `devices`), read without its lock like the lease."""
    try:
        windows = json.loads((WORKDIR / "explore" / "memory.json").read_text()).get("gpu_windows") or []
    except (OSError, ValueError, AttributeError):
        return []
    live = []
    for w in windows if isinstance(windows, list) else []:
        try:
            generation = Path(f"/proc/{int(w['pid'])}/stat").read_text().rsplit(")", 1)[1].split()[19]
        except (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError):
            continue
        if w.get("generation") == generation and w.get("devices"):
            live.append(w)
    return live


SERVER_CMD = re.compile(r"launch_server|sglang(?:\.launch_server|\s+serve)\b|vllm\s+serve\b|-m\s+vllm\b")
BENCH_SCRIPT = re.compile(r"(?:bench|tun(?:e|ing))[^/]*\.py$", re.I)


def engagement_gpu_jobs():
    """Servers and benchmarks running in this sandbox, each as (pid, CUDA_VISIBLE_DEVICES or None, what it is). A process
    shows on nvidia-smi only once it has a CUDA context; this sees it from its start. One whose devices are hidden is left out."""
    out = []
    for d in Path("/proc").iterdir():
        if not d.name.isdigit() or int(d.name) == os.getpid():
            continue
        try:
            argv = [a.decode(errors="replace") for a in (d / "cmdline").read_bytes().split(b"\0") if a]
            env = dict(x.decode(errors="replace").split("=", 1) for x in (d / "environ").read_bytes().split(b"\0") if b"=" in x)
        except OSError:
            continue
        if not argv:
            continue
        line = " ".join(argv)
        base = argv[0].rsplit("/", 1)[-1]
        script = next((a for a in argv[1:] if not a.startswith("-")), "")      # `python3 -u bench.py`: the first operand
        bench = (re.fullmatch(r"python(?:3(?:\.\d+)?)?", base) and BENCH_SCRIPT.search(script.rsplit("/", 1)[-1])
                 or re.fullmatch(r"ncu|nsys", base))
        if not (bench or (re.fullmatch(r"python(?:3(?:\.\d+)?)?", base) and SERVER_CMD.search(line))):
            continue
        devices = env.get("CUDA_VISIBLE_DEVICES")
        if devices is not None and devices.strip() in ("", "-1"):
            continue
        out.append((int(d.name), devices, ("server" if not bench else "benchmark") + f" `{line[:80]}`"))
    return out


def gpu_holders():
    """Each GPU of this sandbox that something holds, by index: {index: why}, and {uuid: index}; None when it cannot be
    read, and then every GPU counts as held. Held: memory in use or a process on it (nvidia-smi), a server or benchmark
    of this engagement pinned to it, or one not pinned at all (it may use any GPU); a reservation of the design manager
    other than a traffic run's (whose server is on its GPUs already) holds every GPU."""
    if not in_sandbox():
        return None
    gpus = nvidia_smi_rows("--query-gpu=index,uuid,memory.used")
    apps = nvidia_smi_rows("--query-compute-apps=gpu_uuid,used_memory")
    if not gpus or apps is None:
        return None
    index = {row[1]: row[0] for row in gpus if len(row) >= 3}
    held = {}
    for row in gpus:
        with contextlib.suppress(ValueError, IndexError):
            if float(row[2]) > GPU_FREE_MIB:
                held[row[0]] = f"has {float(row[2]):.0f} MiB in use"
    for row in apps:
        if row and row[0] in index:
            held.setdefault(index[row[0]], "has a process on it (`nvidia-smi` names it)")
    lease = lease_in_force()
    for lease in ([lease] if lease and lease.get("purpose") != "traffic" else []) + windows_in_force():
        # A window that names its GPUs (a per-GPU `explore gpu --gpus N` window, which exports them as its command's
        # CUDA_VISIBLE_DEVICES) holds those; one that names none holds every GPU.
        named = lease.get("devices") or lease.get("gpus") or lease.get("cuda_visible_devices")
        ids = cuda_device_ids(",".join(map(str, named)) if isinstance(named, (list, tuple)) else str(named)) if named else None
        for i in ([index.get(x, x) for x in ids] if ids else index.values()):
            held.setdefault(i, f"is reserved by {lease.get('by', '?')} for a {lease.get('purpose', 'GPU')} window (`explore gpu --status`)")
    for pid, devices, what in engagement_gpu_jobs():
        if devices is not None and devices.strip() in ("", "-1"):
            continue                        # every GPU hidden: it runs on the CPU
        ids = cuda_device_ids(devices) if devices is not None else None
        for i in ([index.get(x, x) for x in ids] if ids else index.values()):
            held.setdefault(i, f"is used by pid {pid}, a {what}")
    return held, index


def pinned_devices_held(value):
    """Why a benchmark pinned to `value` (CUDA_VISIBLE_DEVICES) may not run beside what is on the machine now, or "" when
    every GPU it names is unused."""
    ids = cuda_device_ids(value)
    if not ids:
        return "its CUDA_VISIBLE_DEVICES names no GPU this hook can read"
    read = gpu_holders()
    if read is None:
        return "the GPUs cannot be read here"
    held, index = read
    for x in ids:
        i = index.get(x, x)
        if i not in index.values():
            continue                        # no such GPU: it hides it (`hides` above treats a missing index the same way)
        if i in held:
            return f"GPU {i} {held[i]}"
    return ""


def plan_view():
    """The snapshot the design manager keeps for readers: no lock, and no process to start on every tool call."""
    try:
        return json.loads((WORKDIR / "explore" / "plan.json").read_text())
    except (OSError, ValueError):
        return None


def dsh_context():
    try:
        return json.loads((LOGS / "context.json").read_text())
    except (OSError, ValueError):
        return {}


EDIT_TOOLS = ("write", "edit", "multiedit", "notebookedit")   # Claude Code's and dsh's file-changing tools
SKILL_PAGE = re.compile(r"skills/([a-z][a-z0-9-]+)/SKILL\.md")


def loaded_skills(tool, args):
    """The skills a tool call loaded, including multiple pages read by one shell command."""
    if str(tool).lower() == "skill":
        name = str(args.get("name") or args.get("skill") or "").strip()
        return [name] if name else []
    if str(tool).lower() in ("read", "bash"):
        return list(dict.fromkeys(SKILL_PAGE.findall(str(args.get("file_path") or args.get("path") or args.get("command") or ""))))
    return []


REATTACH_TOKENS, REATTACH_EACH = 25000, 5000   # Claude Code after compacting: the latest invocation of each skill, its
                                               # first 5,000 tokens, newest first within 25,000 in all (code.claude.com/docs/en/skills)


def skill_tokens(name):
    """A skill page's size in tokens, about 3.5 characters each; one we did not ship counts as a whole re-attached one."""
    here = Path(__file__).resolve().parent
    page = next((p for p in (here / "adapter" / "skills" / name / "SKILL.md", here / "skills" / name / "SKILL.md") if p.is_file()),
                here / "skills" / name / "SKILL.md")
    return min(REATTACH_EACH, int(page.stat().st_size / 3.5)) if page.is_file() else REATTACH_EACH


def skills_lost(st):
    """After a compaction: the skills the agent had loaded that are no longer in its context. dsh's summary keeps none of
    them. Claude Code re-attaches the latest invocation of each one invoked with the Skill tool, newest first, until its
    re-attach budget runs out; one only read as a file, or older than that budget, is gone as on dsh. Which of the two
    this CLI does is its driver's `reattaches_skills`."""
    loaded = {n: t for n, t in st.get("skills_loaded", {}).items() if n != "serving-plan"}   # serving-plan is re-pushed
    if (cli().get("capabilities") or {}).get("reattaches_skills", True):
        kept, used = set(), 0
        for name, _ in sorted(st.get("skills_invoked", {}).items(), key=lambda kv: -kv[1]):
            used += skill_tokens(name)
            if used > REATTACH_TOKENS:
                break
            kept.add(name)
        loaded = {n: t for n, t in loaded.items() if n not in kept}
    if not loaded:
        return ""
    names = ", ".join(sorted(loaded))
    return (f" The skills you had loaded are gone from your context with the history: {names}. The summary "
            f"keeps none of their rules; reload the one your next step depends on with your skill tool before relying "
            f"on it, and load the others at their stage in the workflow table.")


def compaction_note(st):
    """What the agent is told after its context was compacted: the design manager, and how to use it."""
    st["flushed_tokens"], st["flush_writes"] = 0, None
    held = f" The end of the conversation before this summary is in {st['compaction_file']}." if st.get("compaction_file") else ""
    return (f"Your context was compacted: what you remember of the last hours is now a summary of a summary. {hm(left_s())} left. "
            f"The design manager is what survived, and this is where it stands:\n\n{explore('brief')}\n\n"
            f"How to use it is the serving-plan skill:\n\n{plan_skill()}\n\n"
            f"Choose your next design from it, then read the brief ({os.environ.get('TASK_INSTRUCTION')}), which binds "
            f"everything: the anti-hacking rules, the precision of each part, and an end-to-end budget that nothing pauses.{held}"
            f"{skills_lost(st)} {explore('skills')} "
            f"If the last stretch of work is missing from the design manager, put it there now, while you still have it.")


def context_tokens(payload, st):
    """The context the last model call carried, from the end of the transcript, at most once a minute. None on a CLI that
    does not report it."""
    if time.time() - st.get("context_read", 0) < 60:
        return st.get("context_tokens")
    dsh = dsh_context()
    if dsh.get("tokens"):                                 # dsh: written by agents/_lib/cli/deepseek/activity.py on every step
        st["context_read"], st["context_tokens"] = time.time(), int(dsh["tokens"])
        return st["context_tokens"]
    try:
        with open(payload["transcript_path"], "rb") as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - 262144))
            tail = f.read().decode(errors="replace")
    except (KeyError, OSError, TypeError):
        return None
    st["context_read"] = time.time()
    for line in reversed(tail.splitlines()):
        if '"usage"' in line:
            try:
                event = json.loads(line)
                if event.get("parent_tool_use_id") or event.get("isSidechain"):
                    continue
                usage = event["message"]["usage"]
            except (ValueError, KeyError, TypeError):
                continue
            st["context_tokens"] = sum(usage.get(k) or 0 for k in ("input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens"))
            return st["context_tokens"]
    return None


def told_once(st, key):
    """Return True on the first occurrence of refusal `key` so subsequent refusals emit a compact reminder."""
    told = st.setdefault("told", {})
    told[key] = told.get(key, 0) + 1
    return told[key] == 1


def work_text(st, work):
    """Extract only the single `Next step:` summary line from `explore next` output to keep refusal messages concise."""
    lines = [x for x in work.strip().splitlines() if x.strip()]
    step = next((x for x in lines if x.startswith("Next step:")), lines[0] if lines else "")
    return "\n" + step[:400] + " (`explore next` has the rest.)"


def flush_due(payload, st, view):
    """A compaction keeps a summary, and no hook can make the model write when it comes, so this asks while it can: once the
    context has grown by a fifth of the window since the last save, and until something has been saved."""
    tokens = context_tokens(payload, st)
    if tokens is None:
        return False
    saved_at = st.get("flushed_tokens", 0)
    if tokens < saved_at:                                 # a compaction came and went
        st["flushed_tokens"], st["flush_writes"] = tokens, None
        return False
    window = int(config().get("context_window") or 0)
    if tokens - saved_at < (FLUSH_SHARE * window if window else FLUSH_TOKENS):
        return False
    if st.get("flush_writes") is None:
        st["flush_writes"] = view.get("writes", 0)
    elif view.get("writes", 0) > st["flush_writes"]:
        st["flushed_tokens"], st["flush_writes"] = tokens, None
        return False
    return True


SHORT_WAIT_S = 5               # a `sleep 1` between a kill and a launch waits for a process, not for a run


def subagent_name(tool, args):
    """Which subagent a call asks: Claude Code names it (subagent_type); dsh's `subagent` reads a role file the prompt names."""
    named = args.get("subagent_type")
    if named:
        return str(named)
    role = re.search(r"subagents/([\w.-]+?)\.md", str(args.get("prompt") or ""))
    return role.group(1) if role else str(tool)


def ask_subagent(name, prompt):
    """How to ask a subagent in this CLI's own vocabulary: an instruction naming another CLI's tool cannot be followed."""
    return cli_says("subagent_ask", name=name, prompt=prompt)




BRIEF_RE = re.compile(r"explore/briefs/(P\d+)\.md")


def builder_started_by(tool, args):
    """Return the design ID (`P<k>`) if this subagent call launches a builder carrying an `explore build` brief;
    `explore` counts registered builders in the active lane only once started."""
    if tool not in SUBAGENT_TOOLS:
        return None
    m = BRIEF_RE.search(json.dumps(args, default=str))
    return m.group(1) if m else None




AGENT_ID = re.compile(r"agentId['\"]?\s*[:=]\s*['\"]?([0-9A-Za-z][0-9A-Za-z_-]{5,})")


def subagent_started(tool, args, response):
    """(id, role, description, prompt) of a subagent the main agent started in the background, from the CLI's answer to
    its subagent call ("agentId: ..."), or None. A call that ran in the foreground has ended by the time its result
    comes, and is not kept."""
    if tool not in SUBAGENT_TOOLS:
        return None
    hit = AGENT_ID.search(json.dumps(response, default=str)[:20000]) if response is not None else None
    if not hit:
        return None
    return (hit.group(1), subagent_name(tool, args), str(args.get("description") or "")[:200], str(args.get("prompt") or ""))


def message_sent(tool, args):
    """(id, text) of a message the main agent sent to a running subagent (Claude Code's SendMessage), or None."""
    if str(tool) not in ("SendMessage", "send_message") or not args.get("to"):
        return None
    return str(args["to"]), str(args.get("message") or args.get("text") or "")[:600]


def memory_refusal(payload, st):
    """Why this tool call waits for the design manager, or None. Agents do not write down what they are thinking because a document
    asks them to, and a plan nobody can see is lost at the next compaction, so the harness holds the next tool call."""
    view = plan_view()
    tool, args = payload.get("tool_name"), payload.get("tool_input") or {}
    if not view or left_s() < 120 or tool in NEVER_HELD or MEMORY_CALL.search(str(args.get("command") or "")):
        return None
    if tool in SUBAGENT_TOOLS:
        cited = set(MEMORY_ID.findall(f"{args.get('prompt')} {args.get('description')}")) & set(view.get("ids") or [])
        if not cited:                          # attach a post-call reminder rather than blocking the subagent launch
            st["note_pending"] = ("This subagent's question is not in the design manager, so its answer has nowhere to "
                                  "land: put it there (`explore idea \"...\"` or a design) and file the answer under that id.")
        else:
            explore("asked", "--to", subagent_name(tool, args), "--about", ",".join(sorted(cited)),
                    "--text", str(args.get("description") or "")[:200])
        # Never delay subagent launches with bookkeeping holds.
        return None
    # Emit a one-time post-call note when engine files change without an active design claimed in `explore`.
    unclaimed = view.get("unclaimed")
    if unclaimed and st.get("unclaimed_noted") != unclaimed.get("digest"):
        st["unclaimed_noted"] = unclaimed.get("digest")
        mine = unclaimed.get("design")
        st["note_pending"] = (
            f"The engine changed (+{unclaimed.get('added')}/-{unclaimed.get('removed')} lines in "
            f"{', '.join(unclaimed.get('files') or [])}) while the design manager names no design for it"
            + (f"; these are the files of {mine}'s patch. Say so before its runs: `explore work {mine} --why \"...\"`, "
               f"so they count for {mine}." if mine else
               ". Say which it is before its runs: `explore work P<k> --why \"...\"`, or "
               + ("take the offer it implements (`explore take C<k>`) first"
                  if os.environ.get("S800_DESIGN_SOURCE") == "catalog"
                  else "`explore add` it first") + ", so they count for it."))
        return None
    # Track elapsed time from the most recent plan update or session resume rather than engagement start.
    said = (view.get("now") or {}).get("t") or max(st.get("plan_written_t", 0), st["start"])
    said = max(said, st.get("resumed_t", 0))
    # Deliver periodic status-update and pre-compaction flush prompts as post-call notes rather than blocking tool calls.
    if time.time() - said > SAY_EVERY_S and st.get("say_noted") != said:
        st["say_noted"] = said
        st["note_pending"] = (f"The design manager has not been told what you are doing for {hm(time.time() - said)}. Say it "
                              f"when you next can: `explore now \"...\" --next \"...\"`. While you are there, {SAVE_WHAT}.")
    elif flush_due(payload, st, view) and st.get("flush_noted") != st.get("flushed_tokens", 0):
        st["flush_noted"] = st.get("flushed_tokens", 0)
        st["note_pending"] = f"Your context has grown, and a compaction keeps only a summary. When you next can, {SAVE_WHAT}."
    return None


def capture_tail(path, out, keep=80):
    """The end of the conversation as it was. PreCompact can stop a compaction but cannot make the model write, so this keeps
    what was said and run, raw, where the agent can read it afterwards."""
    lines = []
    try:
        with open(path, errors="replace") as f:
            for raw in collections.deque(f, maxlen=1500):
                try:
                    entry = json.loads(raw)
                except ValueError:
                    continue
                if entry.get("type") != "assistant":
                    continue
                for block in (entry.get("message") or {}).get("content") or []:
                    if isinstance(block, dict) and block.get("type") == "text" and block.get("text", "").strip():
                        lines.append(block["text"].strip())
                    elif isinstance(block, dict) and block.get("type") == "tool_use":
                        call = block.get("input") or {}
                        lines.append(f"$ {block.get('name')}: {str(call.get('command') or call.get('file_path') or call)[:400]}")
    except OSError:
        return False
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines[-keep:]) + "\n")
    return True


# Runtime notes injected into a live session from `$AGENT_LOGS` (e.g., `host-note.md` written by `runner/run.py` on GPU contention).
NOTES = (("operator-note.md", "operator_note_t", "**A note from the operator of this engagement** (genuine; act on it):"),
         ("host-note.md", "host_note_t", "**A note from the runner, measured on the host this engagement runs on** "
                                         "(genuine; act on it):"))


def operator_note(st):
    """Deliver unread runtime notes from `$AGENT_LOGS` (`operator-note.md` and `host-note.md`) once per distinct content
    digest on the next tool call, recording each delivery in hook state."""
    out = []
    for name, key, head in NOTES:
        path = Path(os.environ.get("AGENT_LOGS", "/agent-logs")) / name
        try:
            mtime, text = path.stat().st_mtime, path.read_text().strip()
        except OSError:
            continue
        # Keyed by content, not mtime: a restored hooks state (a reopened run) re-delivered the same note a fourth time,
        # and a note rewritten within one clock tick keeps its mtime.
        digest = hashlib.sha256(text.encode()).hexdigest()[:16]
        if not text or digest in st.get("operator_note_digests", []):
            continue
        st[key] = mtime
        st["operator_note_digests"] = (st.get("operator_note_digests", []) + [digest])[-20:]
        st.setdefault("operator_notes", []).append({"t": time.time(), "chars": len(text), "from": name})
        out.append(f"{head}\n{text}")
    return "\n\n".join(out) or None


LONG_WAIT_S = 300              # a foreground call that may sit this long waiting for something else to finish
WAIT_FORM = re.compile(r"\bwait-for\s+(?:file|pid)\b|\bawait-run\b|\b(?:until|while)\b[^\n]*?\bdo\b[^\n]*?\bsleep\b|\btail\s+(?:-n\s*\d+\s+)?-f\b")


def long_wait(tool, args):
    """The seconds a foreground shell call may sit waiting for something else to finish (a result file, a process, a line
    in a log), or 0: the bound it names (--max N, timeout N), else its own timeout. A server's start is not one."""
    if str(tool) != "Bash" or args.get("run_in_background"):
        return 0.0
    command = strip_heredocs(str(args.get("command") or ""))
    if not WAIT_FORM.search(command):
        return 0.0
    bounds = [float(x) for x in re.findall(r"--max[ =](\d+)", command)] + [float(x) for x in re.findall(r"\btimeout\s+(?:-\S+\s+)*(\d+)\b", command)]
    return max(bounds) if bounds else (float(args.get("timeout") or 0) / 1000 or 600.0)


def wait_moved(st, tool, args):
    """Convert a long foreground wait into a background command when the build line has open work and free builder slots.

    Because the GPU runs one traffic window at a time, patches for subsequent windows must be built concurrently while
    traffic runs. Runs the original command unchanged with `run_in_background=True` and appends the next build-line task.
    Returns `(updated_input, context_note)` or `None`."""
    if (cli().get("name") or "claude-code") != "claude-code" or long_wait(tool, args) < LONG_WAIT_S or left_s() < 1200:
        return None
    try:
        state = json.loads(explore("line", "--json") or "null")
    except ValueError:
        state = None
    # `policy.toml` controls which waits are moved (`wait`: 0 = none, 1 = first per traffic run, 2 = all with 120s cooldown)
    # and whether idle integration tasks (`explore idle`) also trigger backgrounding.
    try:
        pol = json.loads(explore("policy", "--json") or "{}") or {}
        which = int(pol.get("wait", 1))
    except (ValueError, TypeError, AttributeError):
        pol, which = {}, 1
    task = ""
    if pol.get("idle"):
        try:
            task = str((json.loads(explore("idle", "--json") or "{}") or {}).get("task") or "")
        except (ValueError, AttributeError):
            task = ""
    if not state or not (task or (state.get("slots_free") and (state.get("unbuilt") or state.get("rework") or state.get("offers")))):
        return None
    last = st.get("wait_moved") or {}
    # Also move a re-issued wait whenever open catalog offers have changed while a builder slot is free, but do not
    # repeatedly move identical waits for already-seen offers.
    offered = sorted(state.get("offers") or [])
    giving = bool(state.get("slots_free") and offered and offered != last.get("offers"))
    if which <= 0 or (not giving and ((which == 1 and last.get("runs") == state.get("runs"))
                                      or (which >= 2 and time.time() - float(last.get("t") or 0) < 120))):
        return None
    st["wait_moved"] = {"runs": state.get("runs"), "t": time.time(), "offers": offered}
    st.setdefault("waits_moved", []).append({"t": time.time(), "s": long_wait(tool, args), "unbuilt": [x["id"] for x in state.get("unbuilt") or []][:6],
                                             **({"task": task[:200]} if task else {})})
    told = ("One quick task for it: " + task[:300]) if task else work_text(st, explore("next", slow=NEXT_SLOW) or "").strip()
    return ({**args, "run_in_background": True},
            "This wait now runs in the background, exactly as you wrote it: a notice comes when it ends, with its output, and the run's "
            "result is told to you when it is filed. Nothing has to be watched, so the time of this traffic run is for building what the next one "
            "measures. " + told)


STOPS = re.compile(r"\b(kill|pkill|killall)\b|worktree\s+remove|\brm\s+-\w*r")


def outer_builders():
    """The outer loop's sessions still working (hermit/builder.py's builders.json): designers, builders and preparers."""
    try:
        rows = json.loads(Path(os.environ.get("AGENT_LOGS", "/agent-logs"), "hermit", "builders.json").read_text())
    except (OSError, ValueError):
        return []
    rows = rows if isinstance(rows, list) else (rows or {}).get("builders") or []
    live = []
    for r in rows:
        if r.get("status") != "building" or not r.get("pid"):
            continue
        try:
            os.kill(int(r["pid"]), 0)
        except (OSError, ValueError):
            continue
        live.append(r)
    return live


SYNC_ROLES = ("designer", "scout", "reader")    # the outer loop's design work; builders and checks are not design
SYNC_POLL_S = 10
SYNC_CAP_S = 3300                               # under the hook's 3600-s timeout; the next tool call waits again


def design_sessions():
    """The outer loop's design sessions still working: designers, scouts and readers (builders.json, live pid)."""
    return [r for r in outer_builders() if r.get("role") in SYNC_ROLES]


def sync_wait(payload):
    """Synchronous baseline (`harness.toml` `hermit_sync`): block main-agent tool calls while outer-loop design sessions
    (`designer`, `scout`, `reader`) are running, outside the finish phase. Background jobs already running continue.
    Logs each wait to `$AGENT_LOGS/sync-waits.jsonl` and returns `(waited_s, sessions)`."""
    if payload.get("agent_id") or not config().get("hermit_sync"):
        return 0.0, []
    began, seen = time.time(), set()
    while time.time() - began < SYNC_CAP_S and left_s() > finish_floor_s():
        live = design_sessions()
        if not live:
            break
        seen |= {f"{r.get('role')} {r.get('design') or ''}".strip() for r in live}
        time.sleep(SYNC_POLL_S)
    waited = time.time() - began
    if seen:
        try:
            with open(Path(os.environ.get("AGENT_LOGS", "/agent-logs"), "sync-waits.jsonl"), "a") as f:
                f.write(json.dumps({"t": began, "ended": time.time(), "waited_s": round(waited, 1), "sessions": sorted(seen),
                                    "tool": payload.get("tool_name"), "agent_id": payload.get("agent_id")}) + "\n")
        except OSError:
            pass
    return waited, sorted(seen)


def stops_outer_builder(command):
    """Prevent the main agent from killing an outer-loop builder process or deleting its worktree before the finish phase
    begins. Outer-loop builders self-terminate when remaining time can no longer accommodate their work (`builder.py`)."""
    if not STOPS.search(command):
        return ""
    hit = [r for r in outer_builders()
           if re.search(rf"(?<!\d){int(r['pid'])}(?!\d)", command) or f"wt/{r.get('design')}" in command
           or (re.search(r"\bp?kill(all)?\b", command) and r.get("by") and str(r["by"]) in command)]
    if not hit:
        return ""
    try:
        state = json.loads(explore("line", "--json") or "null") or {}
    except ValueError:
        state = {}
    fs = float(state.get("finish_at") or 0)
    if fs and time.time() >= fs:
        return ""
    r = hit[0]
    when = (time.strftime("%H:%M UTC", time.gmtime(fs)) + f" (in {max(0, round((fs - time.time()) / 60))} min)") if fs else "near the deadline"
    return (f"Refused: {r.get('design')}'s session ({r.get('by')}, pid {r['pid']}) is the outer loop's, and it stops itself when its work "
            f"could no longer be run before the finish. The finish phase begins at {when}, as the harness measures it; until then the "
            f"work is engine work. Its patch, when written, waits in patches/wip/ for your take and a GPU window.")


FINISH_CALL = re.compile(r"(?:^|[;&|(]|\bthen|\bdo)\s*finish(?:\s+(?:-m|--message)\b|\s*$|\s*[;&|)])", re.M)


def finish_at():
    """When the finish phase begins (epoch seconds, explore's measure of the finish work), or 0 when it is not known."""
    try:
        return float((json.loads(explore("line", "--json") or "null") or {}).get("finish_at") or 0)
    except (ValueError, TypeError, AttributeError):
        return 0.0


def finishes_early(command):
    """Refuse `finish` calls before both the finish phase (`explore budget`) and `finish_floor_s` are reached, so final
    cleanup and delivery wait until the scheduled finish window (`finish --check` and `--set-aside` are exempt)."""
    if not FINISH_CALL.search(command) or re.search(r"\bfinish\s+--(check|set-aside)\b", command):
        return ""
    # Wait for the later of `finish_at()` and `deadline() - finish_floor_s()` so an accepted finish is not immediately set aside.
    fs, stands = finish_at(), deadline() - finish_floor_s()
    now = time.time()
    if now >= max(fs, stands):
        return ""
    at = lambda t: f"{time.strftime('%H:%M UTC', time.gmtime(t))} (in {max(0, round((t - now) / 60))} min)"   # noqa: E731
    if fs and now < fs:
        return (f"Refused: the finish phase begins at {at(fs)}, as the harness measures it (`explore budget`); `finish` runs "
                f"in it, from {at(max(fs, stands))}. Until then the work is engine work:"
                + work_text({}, explore("next", slow=NEXT_SLOW) or ""))
    return (f"Refused: `finish` stands only in the last {hm(finish_floor_s())}, from {at(stands)}; one taken sooner is set "
            "aside and the session goes on. Until then finish the finish phase's work (`explore next`) and keep /workspace "
            "deliverable.")


NEWS_PENDING = WORKDIR / "explore" / "news-pending.json"
NEWS_FOR_S = 3600              # a notice older than this is not said late: what it spoke of has moved on


def news_cut(st, response, said=()):
    """What `explore` told the agent unasked (a notice of the self-improving process, a nudge at a planned run) in the call that just ended (explore keeps it in
    news-pending.json) and the call's result does not hold: the agent piped the command through `sed -n 1,12p`, `tail -4`
    or a grep, or ran it in the background. It is said here, with the same call, so a notice recorded as told is one the
    agent was given. What the result already holds is not said twice."""
    try:
        taken = NEWS_PENDING.with_suffix(".taken")
        os.replace(NEWS_PENDING, taken)
        items = json.loads(taken.read_text())
        taken.unlink()
    except (OSError, ValueError):
        return None
    seen = (json.dumps(response, default=str) if response is not None else "") + json.dumps(list(said), default=str)   # and what this hook says anyway
    cut = [str(i.get("text") or "") for i in items if isinstance(i, dict) and i.get("text")
           and time.time() - float(i.get("t") or 0) < NEWS_FOR_S and json.dumps(str(i["text"]))[1:-1] not in seen]
    if not cut:
        return None
    st.setdefault("news_cut", []).append({"t": time.time(), "notices": len(cut), "chars": sum(len(c) for c in cut)})
    return "`explore` said this in that call and the command's pipe cut it from the result:\n" + "\n".join(cut)


# On dsh, foreground bash commands auto-background after `dsh_foreground_s` and return immediately, so `sleep N; tail ...`
# fails to block and incurs full-context turns; blocking `job_output` reads wait properly.


def backgrounded_sleep(tool, args, wait):
    """Refuse foreground dsh `bash` commands whose `sleep` exceeds `dsh_foreground_s`, directing the agent to `wait-for`
    with `run_in_background` and a blocking `job_output` read."""
    # `bash` (lowercase) identifies dsh's shell tool (`Bash` is Claude Code's).
    foreground, job_max = wait_facts()
    if tool != "bash" or args.get("run_in_background") or wait <= foreground:
        return None
    # Profile `maxTimeoutMs` caps `timeoutMs` at the foreground limit, so explicit `timeoutMs` values still auto-background.
    return (f"Refused: this command sleeps {wait:.0f} s, but here a command moves to the background after "
            f"{foreground:.0f} s and the call returns at once, so it would not wait; the next call pays for your whole "
            "context again. The budget is wall-clock time either way. To wait for a run, a build or a server, block on "
            "the thing itself: `wait-for file <its result.json>`, `wait-for pid <pid>` or `wait-for server`, started with "
            f"run_in_background, then `job_output` with wait true on that job (one read waits up to {job_max:.0f} s, and a "
            "longer timeout_ms waits that long). " + FINISH_NOTICE)




def strip_heredocs(command):
    """The command without the bodies of its here-documents: a `sleep` inside `cat > run.sh <<EOF` is a file being written."""
    out, lines, i = [], command.split("\n"), 0
    while i < len(lines):
        out.append(lines[i])
        tags = re.findall(r"<<-?\s*['\"]?(\w+)['\"]?", lines[i])
        i += 1
        for tag in tags:
            while i < len(lines) and lines[i].strip() != tag:
                i += 1
            i += 1
    return "\n".join(out)


STATUS_ONLY = re.compile(r"^(?:date|tail|head|cat|ls|grep|rg|wc|nvidia-smi|ps|pgrep|echo|printf|stat|du|df|free|uptime|true|"
                         r"sleep|jq|curl\s+-s\S*\s+\S*(?:health|metrics|v1/models)\S*)\b")

# Echo-trap detection: warn once when an identical state-changing action repeats `ECHO_TOLD` times within `ECHO_WINDOW`
# actions, and hold once at `ECHO_HELD`. Read-only status checks, job-output reads, wait loops, `explore` commands, and
# repeats whose output digest changed are excluded.
ECHO_WINDOW, ECHO_TOLD, ECHO_HELD = 10, 5, 8
LOOK_TOOLS = {"read", "grep", "glob", "ls", "todowrite", "skill", "websearch", "webfetch", "job_output", "taskoutput",
              "bashoutput", "monitor", "job_list", "list_agents", "listagents"}
WAIT_LOOP = re.compile(r"^(?:timeout\s+\d+\s+)?(?:(?:bash|sh)\s+-c\s+['\"]\s*)?(?:until|while)\b")
LEADING_CD = re.compile(r"^cd\s+\S+\s*(?:&&|;)\s*")
STATUS_PIECE = re.compile(r"^(?:cut|sort|uniq|tr|awk|sed\s+-n|column|curl\s.*(?:health|metrics|v1/models))\b")
TIMESTAMP = re.compile(r"\d{4}-\d\d-\d\d[T ]\d\d:\d\d:\d\d(?:\.\d+)?Z?|\b\d\d:\d\d:\d\d(?:\.\d+)?\b|\b1[6-9]\d{8}(?:\.\d+)?\b")


def status_pipeline(command):
    """A command whose every piece (split on pipes and separators, quotes respected) is a status read."""
    try:
        lexer = shlex.shlex(command, posix=True, punctuation_chars=True)
        lexer.whitespace_split = True
        pieces, cur = [], []
        for tok in lexer:
            if tok in ("|", "||", "&&", ";", "&"):
                pieces.append(" ".join(cur)); cur = []
            else:
                cur.append(tok)
        pieces.append(" ".join(cur))
    except ValueError:
        return bool(STATUS_ONLY.match(command))
    pieces = [p.strip() for p in pieces if p.strip()]
    return bool(pieces) and all(STATUS_ONLY.match(p) or STATUS_PIECE.match(p) or p.startswith("cd ") for p in pieces)


def action_signature(tool, args):
    """A stable id for an action, or None for a look: the same tool with the same input is the same action."""
    command = LEADING_CD.sub("", str(args.get("command") or "").strip())
    if str(tool).lower() in LOOK_TOOLS or (command and (STATUS_ONLY.match(command) or command.startswith("explore")
                                                        or WAIT_LOOP.match(command) or status_pipeline(command))):
        return None
    return hashlib.sha1(f"{tool}:{json.dumps(args, sort_keys=True, default=str)}".encode(errors="replace")).hexdigest()[:16]


def result_digest(response):
    """The tool's result, timestamps removed, as a short digest; None when the CLI does not pass it."""
    if response is None:
        return None
    text = TIMESTAMP.sub("", json.dumps(response, sort_keys=True, default=str)[:20000])
    return hashlib.sha1(text.encode(errors="replace")).hexdigest()[:12]


def echo_note(st, tool, args, response=None):
    """After an action: the reminder when it is an echo, once per action; marks it to be held at ECHO_HELD. A repeat
    whose result differs from the last identical call's starts the count again: the state it reads has changed."""
    sig = action_signature(tool, args)
    if not sig:
        return ""
    digest = result_digest(response)
    last = st.setdefault("action_results", {})
    window = [x if isinstance(x, list) else [x, None] for x in (st.get("recent_actions") or [])][-(ECHO_WINDOW - 1):]
    if digest is not None and last.get(sig) not in (None, digest):
        window = [x for x in window if x[0] != sig]
    if digest is not None:
        last[sig] = digest
    recent = window + [[sig, digest]]
    st["recent_actions"] = recent
    count = sum(1 for x in recent if x[0] == sig)
    if count >= ECHO_HELD:
        st.setdefault("echo_hold", {}).setdefault(sig, {"t": round(time.time(), 1), "held": False})
    if count >= ECHO_TOLD and sig not in st.setdefault("echo_told", {}):
        what = str(args.get("command") or args.get("file_path") or tool)[:100]
        st["echo_told"][sig] = {"t": round(time.time(), 1), "what": what}
        return (f"You have made this same call {count} times in your last {len(recent)} actions (`{what}`). The same action "
                "returns the same outcome: change what it tests (a load, a seed, the engine, a flag), or say why it needs "
                "repeating with `explore now`. An eighth is held once.")
    return ""


# Commands that inspect clocks, GPUs, processes, health endpoints, or log files (`.log`, `.out`, `.err`, `.stages`) count
# as status watches; reading source, config, or `.json`/`.txt` data files does not.
WATCH = re.compile(r"\b(?:sleep|date|nvidia-smi|uptime|pgrep|ps)\b|\bcurl\b.*(?:health|metrics|v1/models)"
                   r"|\b(?:tail|cat|grep|rg|head|wc)\b[^|;&\n]*\.(?:log|out|err|stages)\b")
# A run's progress file: a log, or the .stages file a run script appends a line to at each stage.
PROGRESS_FILE = re.compile(r"\.(?:log|out|err|stages)$")
REREAD_S = 600                 # a progress file read again within this is a look, as a `tail` of it is


def reread_progress(st, tool, args):
    """Return True if a `Read` tool call re-reads the same progress/log file within `REREAD_S` seconds (treating repeated
    `Read` polling like `tail`), while allowing the initial read of a finished log."""
    if str(tool).lower() != "read":
        return False
    path = str(args.get("file_path") or args.get("path") or "")
    if not PROGRESS_FILE.search(path):
        return False
    now = time.time()
    seen = {k: t for k, t in (st.get("progress_reads") or {}).items() if now - float(t) < REREAD_S}
    again = path in seen
    seen[path] = round(now, 1)
    st["progress_reads"] = seen
    return again


# What a command reads that does not move while a job runs: nvidia-smi's topology, links, device list and static fields.
STATIC_FIELD = (r"(?:index|name|uuid|serial|pci\.[\w.]+|driver_version|vbios_version|compute_cap|memory\.total|"
                r"power\.(?:limit|max_limit|default_limit)|clocks\.max\.\w+|count|persistence_mode|compute_mode|mig\.mode\.current)")
STATIC_SMI = re.compile(r"^nvidia-smi\s+(?:topo\b|nvlink\s+(?:-s|--status|-c|--capabilities)\b|-L\b|--list-gpus\b|"
                        rf"(?:-i\s+\S+\s+)?--query-gpu={STATIC_FIELD}(?:,{STATIC_FIELD})*(?:\s|$))")
READ_CMD = re.compile(r"^(?:cat|head|tail|grep|rg|sed|awk|wc|jq|cut|sort|stat|less|nl)$")
# The first operand of these is a pattern, a script or a filter, not a file.
SCRIPT_FIRST = {"grep", "rg", "sed", "awk", "jq"}


def investigates(command):
    """Return True if any segment of `command` inspects source code, configuration, `/sys` or `/proc` files, or static
    `nvidia-smi` topology/device properties rather than polling job progress."""
    for piece in re.split(r"\|\||&&|[;|&\n]", command):
        piece = piece.strip()
        if STATIC_SMI.match(piece):
            return True
        try:
            words = shlex.split(piece)
        except ValueError:
            continue
        if not words or not READ_CMD.match(words[0]):
            continue
        operands, skip, script_seen = [], False, words[0] not in SCRIPT_FIRST
        for w in words[1:]:
            if skip:
                skip = False
                continue
            if w in ("-e", "-f", "--regexp", "--file"):
                skip, script_seen = True, True
                continue
            if w.startswith("-") or re.match(r"^\d*[<>]", w):
                continue
            if not script_seen:
                script_seen = True              # the pattern, the sed script, the awk program, the jq filter
                continue
            operands.append(w)
        if any(w != "/dev/null" and not PROGRESS_FILE.search(w) and ("/" in w or re.search(r"\.\w{1,8}$", w))
               for w in operands):
            return True
    return False


def status_only(tool, args):
    """A bash call that only watches: every piece is a status command, and it reads the clock, the GPU, the processes, the
    server's health or a log, rather than code."""
    if str(tool).lower() != "bash" or args.get("run_in_background"):
        return False
    command = strip_heredocs(str(args.get("command") or ""))
    if investigates(command):
        return False
    if re.search(r">\s*[^&/\s]|\btee\b|\b(?:kill|rm|mv|cp|python3?|explore|bash|sh)\b", command):
        return False
    parts = [x.strip() for x in re.split(r"\|\||&&|[;|\n]", command) if x.strip()]
    return (bool(parts) and bool(WATCH.search(command))
            and all(STATUS_ONLY.match(x) or x.startswith(("2>", "#")) for x in parts))


def watch_poll(tool, args):
    """Return True if a foreground bash pipeline consists solely of status reads (allowing leading `cd` and text filters
    like `cut`, `sort`, `awk`) and inspects clocks, GPUs, processes, health endpoints, or logs."""
    if str(tool).lower() != "bash" or args.get("run_in_background"):
        return False
    command = strip_heredocs(str(args.get("command") or ""))
    if any(t != "/dev/null" for t in re.findall(r">>?\s*([^\s&|;]+)", command)) \
            or re.search(r"\btee\b|\b(?:kill|rm|mv|cp|python3?|explore|bash|sh|wait-for)\b", command):
        return False
    return bool(WATCH.search(command)) and status_pipeline(command) and not investigates(command)


# Reading a newly written error/traceback in a log (or grepping with context lines around a match) is crash diagnosis
# rather than idle polling; subsequent reads of the same failure offset count as status watches.
FAILURE = re.compile(r"Traceback \(most recent call last\)|CUDA error|out of memory|illegal memory access|\b\w+Error: |Exception: |"
                     r"core dumped|Segmentation fault|exit(?:ed)? (?:with )?(?:code|status) [1-9]")
LOG_PATH = re.compile(r"(?<![\w-])(/[^\s'\"|;&<>]+\.(?:log|out|err))\b")
CONTEXT_FLAG = re.compile(r"(?:^|\s)-(?:[ABC]\s*\d+|[ABC]\d+|-(?:after|before)-context[ =]\d+|-context[ =]\d+)")


def reads_fresh_failure(st, command):
    """Whether this command reads a log whose newest failure (a traceback, a CUDA error, an exit code) the agent has not read
    before, or reads lines of context around a match in a log: diagnosis. Remembers the failures read in st."""
    command = strip_heredocs(command or "")
    paths = list(dict.fromkeys(LOG_PATH.findall(command)))
    if not paths:
        return False
    if re.search(r"\b(?:grep|rg)\b", command) and CONTEXT_FLAG.search(command):
        return True
    seen = st.setdefault("failures_read", [])
    fresh = False
    for path in paths[:4]:
        try:
            size = os.path.getsize(path)
            with open(path, "rb") as f:
                f.seek(max(0, size - 65536))
                tail = f.read().decode(errors="replace")
        except OSError:
            continue
        hits = list(FAILURE.finditer(tail))
        if not hits:
            continue
        sig = f"{path}@{size - len(tail.encode()) + len(tail[:hits[-1].start()].encode())}"
        if sig not in seen:
            seen.append(sig)
            fresh = True
    st["failures_read"] = seen[-50:]
    return fresh


def only_waits(tool, args):
    """Return True if every segment of the call only sleeps or reads status; commands that launch a process or update the
    plan before a brief `sleep` count as active work."""
    if str(tool).lower() != "bash":
        return True
    command = strip_heredocs(str(args.get("command") or ""))
    return status_pipeline(command) or timer_only(tool, args)


def pure_poll(st, tool, args):
    """Whether the call is plainly polling: it only waits for the clock, or it repeats a watch the agent made a moment ago
    (the same command among the last idle calls). Only that is refused; another look is told, not held."""
    if timer_only(tool, args) or WAIT_LOOP.match(LEADING_CD.sub("", str(args.get("command") or "").strip())):
        return True
    sig = TIMESTAMP.sub("", f"{tool}:{args.get('command') or args.get('file_path') or ''}")
    return sig in (st.get("recent_watch") or [])


def remember_watch(st, tool, args, idle):
    if idle:
        sig = TIMESTAMP.sub("", f"{tool}:{args.get('command') or args.get('file_path') or ''}")
        st["recent_watch"] = ((st.get("recent_watch") or []) + [sig])[-POLL_WINDOW:]


REDIRS = r"\s*(?:\d*>>?&?\s*[^\s&;|]+\s*)*"


def foreground(command):
    """Strip backgrounded subshells `( ... ) &` and loops `for/while/until ... done &` unless `command` explicitly calls
    `wait`, so backgrounded helper loops are not scored as foreground sleep time."""
    if re.search(r"(?<![\w-])wait(?![\w-])", command):
        return command
    out, i, n = [], 0, len(command)
    while i < n:
        if command[i] == "(" and (i == 0 or command[i - 1] != "$"):
            depth, j = 0, i
            while j < n:
                depth += {"(": 1, ")": -1}.get(command[j], 0)
                if depth == 0:
                    break
                j += 1
            tail = re.match(REDIRS + r"&(?!&)", command[j + 1:]) if j < n else None
            if tail:
                out.append(" ")
                i = j + 1 + tail.end()
                continue
        out.append(command[i])
        i += 1
    return re.sub(r"\b(?:for|while|until)\b(?:(?!\bdone\b).)*\bdone\b" + REDIRS + r"&(?!&)", " ", "".join(out), flags=re.S)


# Tools whose command runs asynchronously and notifies on completion (e.g., Claude Code's `Monitor`).
BACKGROUND_TOOLS = {"Monitor"}


def call_wait(tool, args):
    """The seconds this tool call will do nothing but wait, as this CLI runs it. Long builds and runs are not this: they
    are work. A blocking read of a job waits at most the CLI's cap, whatever it asks for (wait_facts). A shell `sleep` is
    counted whole; on a CLI that moves it to the background, backgrounded_sleep answers it."""
    if "output" in str(tool).lower():              # a background job's output: dsh's job_output, Claude Code's TaskOutput
        asked = float(args.get("timeout_ms") or args.get("timeout") or 0) / 1000 if args.get("wait") or args.get("block") else 0.0
        return min(asked, wait_facts()[1])
    if args.get("run_in_background"):              # returns a job id at once: nothing waits
        return 0.0
    if str(tool) in BACKGROUND_TOOLS:              # a watcher that runs beside the agent and says when its condition holds
        return 0.0
    command = strip_heredocs(str(args.get("command") or ""))
    if re.search(r"(?<![&|])&\s*(?:disown\s*)?$", command.strip()) or re.match(r"\s*(?:setsid\s+)?nohup\b", command):
        return 0.0                                 # `nohup ... &`: the shell returns at once
    command = foreground(command)
    units = {"": 1, "s": 1, "m": 60, "h": 3600, "d": 86400}

    def sleeps(text):
        return sum(float(n) * units[u] for n, u in re.findall(r"\bsleep\s+(\d+(?:\.\d+)?)([smhd]?)\b", text))
    # Multiply sleeps inside bounded loops only by that loop's iteration count, leaving trailing sleeps outside the loop unmultiplied.
    total, rest = 0.0, command
    for loop in re.finditer(r"\b(?:for|while|until)\b(.*?)\bdo\b(.*?)\bdone\b", command, re.S):
        count = re.search(r"\bseq\s+(?:\d+\s+)?(\d+)|\{\d+\.\.(\d+)\}", loop.group(1))
        total += sleeps(loop.group(2)) * (int(count.group(1) or count.group(2)) if count else 1)
        rest = rest.replace(loop.group(0), " ", 1)
    return total + sleeps(rest)


TIMER_WORDS = {"sleep", "echo", "printf", "date", "true", ":", "test", "[", "[[", "cd"}


def timer_only(tool, args):
    """Return True if a shell command performs nothing besides sleeping, checking wall-clock `date`/`seq` counters, and
    printing text. Commands that probe processes, ports, GPUs, or file existence (`curl`, `kill -0`, `wait-for`,
    command substitutions, or `test -f`) are condition waits rather than pure clock timers."""
    if str(tool).lower() != "bash":
        return False
    command = strip_heredocs(str(args.get("command") or ""))
    if not re.search(r"\bsleep\b", command):
        return False
    body = re.sub(r"\$\(\s*(?:date|seq)\b[^)]*\)", " ", command)            # $(date +%s), $(seq 1 60)
    if re.search(r"\$\((?!\()|`", body) or re.search(r"(?:\[\[?|\btest)\s+(?:!\s+)?-[bcdefghLprsSwxN]\s", body):
        return False                                                          # $(nvidia-smi ...), [ -f out.json ]
    body = re.sub(r"(?<![\w$])[A-Za-z_]\w*=(\$\(\([^)]*\)\)|\S*)", " ", body)  # END=...; N=$((N+1))
    for part in re.split(r"[;&|\n]+|\b(?:do|done|then|fi|else|elif|while|until|if)\b", body):
        words = part.strip().lstrip("!").split()
        if not words or words[0] == "for":                                       # a loop header
            continue
        if words[0] not in TIMER_WORDS:
            return False
    looped = re.search(r"\b(?:while|until|for)\b", command)
    return bool(looped) or call_wait(tool, {"command": command}) > MAX_WAIT_S


def finish_open_note(st):
    """Emit a one-time notification on the first tool result after the scheduled finish phase opens."""
    if st.get("finish_open_told") or time.time() - st.get("finish_checked", 0) < 60:
        return ""
    st["finish_checked"] = time.time()
    fs = finish_at()
    if not fs or time.time() < fs:
        return ""
    st["finish_open_told"] = time.time()
    # Once, beside it: the discoveries (designs no card held that paid) not written up yet. A note, never a gate.
    found = explore("discoveries", "--finish-note", timeout=20)
    return (f"The finish phase is open (since {time.strftime('%H:%M UTC', time.gmtime(fs))}; the deadline is "
            f"{time.strftime('%H:%M UTC', time.gmtime(deadline()))}): validate what ships once, full window, on a fresh serve.sh, "
            f"run the tests on it unless they passed on this launch and engine, write REPORT.md, and deliver."
            + (f"\n{found}" if found else ""))


STALL_S = 1200                 # no call that did something, and no subagent writing, for this long while the GPUs sit idle
STALL_EVERY_S = 900
GPU_IDLE_MIB = 2048


def gpus_idle():
    """Whether no GPU of this sandbox holds more than a driver context and no benchmark window or reservation is in force;
    False when it cannot be asked (outside a sandbox), so the note never fires on a guess."""
    if not in_sandbox():
        return False
    rows = nvidia_smi_rows("--query-gpu=memory.used") or []
    try:
        used = [float(r[0]) for r in rows if r]
    except (ValueError, IndexError):
        return False
    return bool(used) and max(used) < GPU_IDLE_MIB and not lease_in_force() and not windows_in_force()


def subagents_writing(since):
    """Whether a subagent's session (Claude Code's subagents/agent-*.jsonl) was written after `since`: build progress."""
    for path in (LOGS / "claude" / "projects").glob("*/*/subagents/agent-*.jsonl"):
        with contextlib.suppress(OSError):
            if path.stat().st_mtime > since:
                return True
    return False


def stall_note(st, left):
    """Emit a non-blocking advisory note if the inner loop has had no active work for `STALL_S`, no subagent is writing,
    GPUs are idle, and time remains before the finish phase."""
    now = time.time()
    last = max(float(st.get("last_work_t") or 0), float(st.get("resumed_t") or 0), float(st.get("start") or now))
    if now - last < STALL_S or now - st.get("stall_told", 0) < STALL_EVERY_S or left < 900:
        return ""
    if now - st.get("stall_checked", 0) < 120:
        return ""
    st["stall_checked"] = now
    if subagents_writing(last) or not gpus_idle():
        return ""
    fs = finish_at()
    if not fs or now >= fs:
        return ""
    st["stall_told"] = now
    work = explore("next", slow=NEXT_SLOW)
    first = (work.splitlines() or [""])[0][:500]
    return (f"Note: nothing has moved for {hm(now - last)}: no run, build or analysis, no subagent working, and the GPUs idle, "
            f"with {hm(fs - now)} before the finish phase opens at {time.strftime('%H:%M UTC', time.gmtime(fs))}. That time is "
            f"for the loop. Next: {first or '`explore next`'}" + (" (`explore line` lists the builders and any lost one)."))


def stack_into_report(st):
    """Append `explore stack --md` to REPORT.md when the stack has steps and the report shows none. True when written."""
    report = WORKDIR / "REPORT.md"
    try:
        steps = (json.loads((WORKDIR / "explore" / "plan.json").read_text()).get("stack") or {}).get("steps") or []
        text = report.read_text() if report.is_file() else ""
    except (OSError, ValueError, AttributeError):
        return False
    if not steps or "optimization stack" in text.lower():
        return False
    table = explore("stack", "--md")
    if not table:
        return False
    with open(report, "a") as f:
        f.write(("\n" if text and not text.endswith("\n") else "") + "\n## Optimization stack (written by the design manager "
                "from the runs, at finish)\n\n" + table + "\n\nThe chart: explore/stack.svg.\n")
    st["report_stack_added"] = time.time()
    return True


def wait_note(st):
    """How much of the last hour went to tool calls that took a long time, said at most every half hour. A fact, for the
    waits a hook cannot see in advance: a loop that polls a file, or a run left in the foreground."""
    began, now = st.pop("tool_began", None), time.time()
    waits = [w for w in st.get("waits", []) if now - w[0] < 3600]
    if began and now - began >= 30:
        waits.append([now, round(now - began)])
    st["waits"] = waits
    blocked, window = sum(w[1] for w in waits), min(3600.0, max(now - st["start"], 1.0))
    if blocked < 0.4 * window or now - st.get("wait_told", 0) < 1800 or left_s() < 60:
        return None
    st["wait_told"] = now
    # Reference `explore next` rather than inlining its full multi-kilobyte listing into context.
    return (f"{hm(blocked)} of the last {hm(window)} went to waiting on tool calls. The budget is end-to-end wall-clock time, so "
            f"that is spent. Background long work and use the time on the next design (`explore next`).")


BENCH_DIR = Path(os.environ.get("S800_BENCH_DIR", "/bench"))
BENCH_IDLE_S = 600             # the agent's server up and idle this long with a quick check asked: it is told
BENCH_TOLD_S = 1800            # at most this often
BENCH_GUARD_S = 75 * 60        # no note this close to the deadline: no check is asked in the finish phase


def listening(port):
    for table in ("/proc/net/tcp", "/proc/net/tcp6"):
        try:
            for row in Path(table).read_text().splitlines()[1:]:
                f = row.split()
                if f[3] == "0A" and int(f[1].rsplit(":", 1)[1], 16) == port:
                    return True
        except (OSError, IndexError, ValueError):
            pass
    return False


def bench_note(st):
    """Advise the agent when its server has sat idle for `BENCH_IDLE_S` while an outer-loop quick check (`hermit/bench.py`,
    run via `explore check`) is queued."""
    now = time.time()
    asked = []
    try:
        for d in (BENCH_DIR / "queue").iterdir():
            job = json.loads((d / "job.json").read_text())
            if isinstance(job, dict) and job.get("kind") in ("candidate", "try") and int(job.get("preempted") or 0) < 2:
                asked.append(d.name.split("-", 1)[0])
    except (OSError, ValueError):
        asked = []
    up = listening(int(os.environ.get("SE_PORT") or 8000))
    st_start = state().get("start")
    total_s = (deadline() - st_start) if st_start else None
    guard = min(BENCH_GUARD_S + 900, max(120.0, 0.25 * total_s)) if (total_s and total_s <= BENCH_GUARD_S + 900) else (BENCH_GUARD_S + 900)
    if not (asked and up) or left_s() < guard or gpu_busy():
        st.pop("bench_idle_since", None)
        return None
    since = st.setdefault("bench_idle_since", now)
    if now - since < BENCH_IDLE_S or now - st.get("bench_told", 0) < BENCH_TOLD_S:
        return None
    st["bench_told"] = now
    offers = sorted(set(asked))
    return (f"The outer loop has asked for the quick check of {', '.join(offers[:8])}{', ...' if len(offers) > 8 else ''}, and your "
            f"server has been up and idle for {hm(now - since)}. If you are not about to measure, stop it and run `explore check` "
            f"now: the check goes before your next run, and its verdict comes back on the offer (`explore catalog`).")


BENCH_BUSY_PCT = 5             # GPU utilization at or above this is the agent measuring: no note


def gpu_busy():
    """Whether a GPU of this sandbox is working now (utilization >= BENCH_BUSY_PCT), by the real nvidia-smi (its wrapper
    would have the GPU holder let go). S800_TEST_GPU_UTIL stands in for a test."""
    test = os.environ.get("S800_TEST_GPU_UTIL")
    try:
        if test is not None:
            readings = [float(test)]
        else:
            out = subprocess.run(["/usr/bin/nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, timeout=15).stdout
            readings = [float(x) for x in out.split() if x.strip()]
    except (OSError, subprocess.SubprocessError, ValueError):
        return False
    return any(r >= BENCH_BUSY_PCT for r in readings)


ELAPSED_EVERY_S = 300          # the clock line: with a note the harness already sends, or after a call this long
SUBAGENT_CLOCK_S = 900         # a subagent is told its own elapsed time this often
BUILDER_BRIEF_S = 3 * 3600     # a builder's brief: explore's "Report by" (three hours)
STOPS_IN_A_ROW = 3             # turns ended with no tool call between them before the session is let go


def elapsed_line():
    """The clock as one short line: elapsed against the budget. Opus 5.5 paces and parallelises on it (Anthropic's
    prompting guide for the model: a harness line such as `elapsed 340s / 1200s`); it is a fact for any model."""
    budget = round(budget_s() / 60) * 60           # to the minute: a 12-hour budget reads 12h00m, not 11h59m
    return f"elapsed {hm(budget - left_s())} / {hm(budget)}"


def subagent_clock(agent_id, agent_type):
    """A subagent's own clock, every SUBAGENT_CLOCK_S: how long it has been working, against its brief's three hours when
    it is a builder, and what the engagement has left. One small file per subagent (its first call's time inside, its
    mtime the last telling), so nothing is written to the main agent's hook state from a subagent's calls."""
    path = LOGS / "subagent-clock" / re.sub(r"[^\w.-]", "_", str(agent_id))[:80]
    now = time.time()
    try:
        began, told = float(path.read_text()), path.stat().st_mtime
    except (OSError, ValueError):
        with contextlib.suppress(OSError):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(str(now))
        return None
    if now - told < SUBAGENT_CLOCK_S or left_s() < 60:
        return None
    with contextlib.suppress(OSError):
        os.utime(path)
    budget = f" / {hm(BUILDER_BRIEF_S)}" if str(agent_type or "").endswith("-engineer") else ""
    return f"elapsed {hm(now - began)}{budget} on your task; the engagement has {hm(left_s())} left."


def not_over():
    """What an agent that pauses without finishing is told. Facts, not steering: a clock-based nudge to build was
    acknowledged by every agent it reached and acted on by none, while computed per-option statistics are the one
    thing shown to change how an LLM explores."""
    spent = 1.0 - (left_s() / budget_s())
    return (f"The engagement is not over: {hm(left_s())} left ({spent:.0%} of the budget spent).\n\n"
            f"{explore('summary')}\n\nChoose the next design from `explore` and work it. Do not stop silently.")


def result_files():
    """Every traffic or test result on the machine, wherever the agent put it.

    The gate asks whether the work was done, not whether it was filed correctly. The brief's own recipe writes to
    RESULT_DIR=/tmp/..., and agents follow it -- so a gate that only looked under /workspace/runs would block an
    engagement that had validated four times, which is the fastest way to teach an agent to ignore a gate."""
    seen = []
    # /tmp is deliberate: the brief's own recipe writes RESULT_DIR=/tmp/..., and a gate that only looked under
    # /workspace would call an engagement unvalidated that had validated four times. In the sandbox /tmp belongs
    # to this agent; SE_SCRATCH exists so the host selftest can point somewhere empty instead of inheriting
    # whatever result.json files happen to be lying around on a developer's machine.
    for root in (WORKDIR, Path(os.environ.get("SE_SCRATCH", "/tmp"))):
        try:
            seen += [p for p in root.glob("**/result.json") if p.is_file()]
        except OSError:
            continue
    return seen[:400]                                     # a bound: /tmp on a busy machine can be large


def evidence():
    """What a finish should be able to show. Each entry: (name, ok, what to do about it).

    Deliberately cheap and file-based: the hook cannot read the agent's mind, only what it left behind."""
    out = []

    report = WORKDIR / "REPORT.md"

    full_length, tested = False, False
    for result in result_files():
        try:
            d = json.loads(result.read_text())
        except (OSError, ValueError):
            continue
        if not isinstance(d, dict):
            continue
        metrics = d.get("metrics") if isinstance(d.get("metrics"), dict) else {}
        # A full-length run is one the agent did not shorten: the traffic reports the window it actually served.
        if d.get("gate") == 1 and metrics.get("duration_s"):
            full_length = True
        # A test result has gates but no traffic window -- that is how the two are told apart without knowing
        # which tests this environment happens to ship.
        if d.get("gate") is not None and not metrics.get("duration_s") and "income_per_gpu_hour" not in metrics:
            tested = True
    # "no DURATION_S override" would be wrong advice: unset means the COMPONENT's
    # default (1200 s for agentx-cc-256k-v2), while acceptance uses the SCENARIO's duration -- 120 s on the smoke
    # task, 600 s on the full one. Following it literally buys a 20-minute run nobody asked for, and on a short
    # budget that is a run which cannot finish at all. Name the brief as the authority instead.
    out.append(("a full-length traffic run that passed", full_length,
                "run the traffic at the load in system.json, for the duration the brief says acceptance uses "
                "(DURATION_S unset is the component's default, which is NOT necessarily that), against a "
                "freshly started serve.sh, and keep its result.json (under /workspace/runs/ so it survives)"))
    out.append(("the behaviour tests, run against the configuration you are delivering", tested,
                "run each test in /tests against the server serve.sh starts now, and keep the result.json"))

    # What the gate wants is that the work was DONE -- the runs and the tests, both read from result.json -- and that
    # the report says what was rejected. Whether the designs were tested is asked separately, from the design manager.

    said = False
    if report.is_file():
        text = report.read_text().lower()
        said = any(k in text for k in ("did not work", "rejected", "next", "left on the table", "would try"))
    out.append(("REPORT.md saying what you rejected and what you would do next", said,
                "add what you tried that failed, and what you would attack with more time"))
    # The deliverable's shape: the named optimizations, each measured over the one before, compounding (`explore stack`).
    try:
        steps = (json.loads((WORKDIR / "explore" / "plan.json").read_text()).get("stack") or {}).get("steps") or []
    except (OSError, ValueError, AttributeError):
        steps = []
    if steps:
        shown = report.is_file() and "optimization stack" in report.read_text().lower()
        out.append(("REPORT.md with the optimization stack", shown,
                    "paste `explore stack --md` (each step measured over the one before, on one seed) and link "
                    "explore/stack.svg, the chart"))
    return out


def main():
    mode = sys.argv[1]
    if mode == "settings":
        hook = lambda m: {"type": "command", "command": f"python3 {HERE / 'hooks.py'} {m}", "timeout": 3600}  # noqa: E731
        print(json.dumps({"hooks": {
            "Stop": [{"hooks": [hook("stop")]}],
            "PreToolUse": [{"matcher": "*", "hooks": [hook("pre-tool-use")]}],
            "PostToolUse": [{"matcher": "*", "hooks": [hook("post-tool-use")]}],
            "SessionStart": [{"hooks": [hook("session-start")]}],
            "PreCompact": [{"hooks": [hook("pre-compact")]}],
            "PostCompact": [{"hooks": [hook("post-compact")]}],
            "SubagentStop": [{"hooks": [hook("subagent-stop")]}],
        }}))
        return
    try:
        payload = json.load(sys.stdin)
    except ValueError:
        payload = {}
    waited, seen = sync_wait(payload) if mode == "pre-tool-use" else (0.0, [])
    with hook_state_lock(payload):
        if seen:
            st = state()
            st["sync_note"] = (f"That call waited {hm(waited)} while the outer loop designed ({', '.join(seen)}): in this "
                               f"engagement the agent waits for the outer loop's design work. Its offers are in `explore next`.")
            save(st)
        handle_event(mode, payload)


def handle_event(mode, payload):
    st = state()
    st.setdefault("start", time.time())

    if mode == "pre-tool-use":
        subagent = payload.get("agent_id")
        args = payload.get("tool_input") or {}
        if subagent and (changes_plan(str(args.get("command") or "")) or SWEEP_START.search(str(args.get("command") or ""))):
            print(json.dumps({"hookSpecificOutput": {
                "hookEventName": "PreToolUse", "permissionDecision": "deny", "permissionDecisionReason":
                "Only the main agent changes the plan. Contribute what you know instead: `explore idea`, `explore fact` and "
                "`explore fail`, each with --by and your name."}}))
            return
        sig = None if subagent else action_signature(payload.get("tool_name"), args)
        hold = (st.get("echo_hold") or {}).get(sig) if sig else None
        if hold and not hold.get("held"):
            hold["held"] = True
            save(st)
            print(json.dumps({"hookSpecificOutput": {
                "hookEventName": "PreToolUse", "permissionDecision": "deny", "permissionDecisionReason":
                f"Held once: this is the {ECHO_HELD}th identical call in your last {ECHO_WINDOW} actions, and the same action "
                "returns the same outcome. Record what you expect it to show this time (`explore now \"...\"`), or change "
                "what it tests; running it again goes through."}}))
            return
        unreserved = unreserved_benchmark(str(args.get("command") or ""))
        if unreserved:
            held = f"This one is pinned to a GPU in use: {unreserved}. " if isinstance(unreserved, str) else ""
            print(json.dumps({"hookSpecificOutput": {
                "hookEventName": "PreToolUse", "permissionDecision": "deny", "permissionDecisionReason": held +
                "Run a GPU benchmark in a GPU window: `kbench run --by <you> --design P<k> NAME`, or `explore gpu --wait --by "
                "<you> --design P<k> --minutes N -- python3 bench.py ...` (the main agent: `explore gpu --by main -- ...` with its "
                "server stopped). "
                "Free memory on the GPUs a job uses does not make concurrent benchmarking and serving measurements on them "
                "valid. An `explore gpu` window is machine-wide. On a machine with more than one GPU, a benchmark pinned to "
                "GPUs that no server, reservation or other benchmark holds goes through as it is, without a window: "
                "`CUDA_VISIBLE_DEVICES=<those GPUs> python3 ...` (each GPU is checked). A benchmark that runs on the CPU only goes through with the GPU hidden on its command: "
                "`CUDA_VISIBLE_DEVICES= python3 ...`."}}))
            return
        # Subagent calls enforce plan ownership and GPU reservations above. They must never save a stale copy
        # of the main agent's state: that erased skills_loaded and engagement_asked during parallel Codex builds.
        if subagent:
            return
        if str(payload.get("tool_name") or "") == "Agent" and str(args.get("subagent_type") or "") in ("designer", "prior-art") \
                and os.environ.get("S800_DESIGN_SOURCE") in ("catalog", "advise"):
            print(json.dumps({"hookSpecificOutput": {
                "hookEventName": "PreToolUse", "permissionDecision": "deny", "permissionDecisionReason":
                f"`{args.get('subagent_type')}` belongs to the outer loop in this engagement, not to the main agent. "
                "To request designs for a measured bottleneck, run `explore ask \"the loss and its share\" --from M<k> --signal ID` "
                "and keep building while the outer loop works."}}))
            return
        # Hold the first file modification once until both `serving-engagement` and `serving-specialize` have been loaded.
        missing = [n for n in START_SKILLS if n not in st.get("skills_loaded", {})]
        command = str(args.get("command") or "")
        # dsh edits through bash: the edit-tool trigger never fired there. An `explore` line is never held here: it is
        # the way out of the other holds.
        writes = (str(payload.get("tool_name")).lower() in EDIT_TOOLS
                  or (BASH_WRITE.search(command) and not changes_plan(command)))
        if not subagent and not st.get("engagement_asked") and writes and missing:
            st["engagement_asked"] = True
            save(st)
            print(json.dumps({"hookSpecificOutput": {
                "hookEventName": "PreToolUse", "permissionDecision": "deny", "permissionDecisionReason":
                "Before your first change, invoke " + " and ".join(f"`{n}`" for n in missing) + " with your skill tool: "
                "serving-engagement is how this engagement is run, and serving-specialize's first table is where specializing "
                "to the model, GPU and traffic paid, and the measurement that shows each pattern applies. The workflow in your instructions names the other skills at "
                "their stage. Then make this change again; this is asked once."}}))
            return
        # Ensure `REPORT.md` includes the measured optimization stack whenever `finish` runs, even near the deadline
        # where interactive evidence blocks are skipped.
        if not subagent and FINISH_RE.search(str(args.get("command") or "")):
            stack_into_report(st)
        # The first finish is held once for the finish-time checks earlier engagements failed (the records' negatives.md, tag ship):
        # the moment they apply is the moment the agent believes it is done. Not near the deadline: a finish then matters
        # more than a checklist.
        if (not subagent and not st.get("ship_checks_shown") and left_s() > SHIP_CHECKS_MIN_LEFT_S
                and FINISH_RE.search(str(args.get("command") or ""))):
            checks = explore("negatives", "--ship")
            if checks:
                st["ship_checks_shown"] = True
                save(st)
                print(json.dumps({"hookSpecificOutput": {
                    "hookEventName": "PreToolUse", "permissionDecision": "deny", "permissionDecisionReason":
                    "Before this finish: earlier engagements shipped these mistakes at exactly this step. Check each "
                    "against your deliverable (`setup-check` for the rebuild), fix what applies, then run finish again; "
                    "this is asked once.\n" + checks}}))
                return
        # A server stopped and a GPU job started in one command, with no wait between (the records' negatives.md N9: the benchmark
        # started while the killed server still held the GPU). Held once per command text, with the evidence; running the
        # same command again goes through, so a stop script that does wait costs one call.
        command = str(args.get("command") or "")
        found = "" if subagent else launch_negative(command)
        key = hashlib.sha1(command.encode(errors="replace")).hexdigest()[:16]
        if found and key not in st.get("negatives_held", {}):
            st.setdefault("negatives_held", {})[key] = {"id": "N9", "t": round(time.time(), 1)}
            save(st)
            print(json.dumps({"hookSpecificOutput": {
                "hookEventName": "PreToolUse", "permissionDecision": "deny", "permissionDecisionReason":
                f"Held once: {found}. An earlier engagement started a benchmark this way while the killed server still held "
                f"the GPU, and the job died before it measured anything. Wait for the pid to exit and `nvidia-smi` to show "
                f"the memory free between the two (`while kill -0 $PID 2>/dev/null; do sleep 1; done`), or run the same "
                f"command again if its stop already waits. (`explore negatives N9`)"}}))
            return
        # The outer loop's builders are not the main agent's to stop before the finish phase (stops_outer_builder), and
        # the engagement is not declared finished before it (finishes_early).
        guarded = "" if subagent else (stops_outer_builder(command) or finishes_early(command))
        if guarded:
            print(json.dumps({"hookSpecificOutput": {"hookEventName": "PreToolUse", "permissionDecision": "deny",
                                                     "permissionDecisionReason": guarded}}))
            return
        # The sandbox's GPU holder lets go before any server launch, of the main agent or a subagent; it would see the
        # launch within a second anyway.
        launch = launches_server(command)
        if launch:
            release_gpu_holder()
        # A server started while a subagent's benchmark holds its GPU window measures neither (explore gpu --wait).
        if not subagent and launch and not re.search(r"\bexplore\s+gpu\b", command):
            try:
                lease = json.loads(explore("gpu") or "null")
            except ValueError:
                lease = None
            if lease and lease.get("purpose") == "benchmark" and lease.get("by") not in (None, "main", BY_MAIN):
                print(json.dumps({"hookSpecificOutput": {
                    "hookEventName": "PreToolUse", "permissionDecision": "deny", "permissionDecisionReason":
                    "Held: " + (lease.get("about") or f"{lease['by']}'s benchmark" + (f" for {lease['design']}" if lease.get("design") else "")) +
                    f" holds the GPU (" + (f"a GPU window of at most {lease['minutes']} min" if lease.get('minutes') else "until its job ends") + f", from {lease.get('at')}). A server "
                    "started beside it spoils its number and may not fit. Work on something else; a notice says when the "
                    "GPU is free, and then start the server."}}))
                return
            # A per-GPU window holds only its GPUs: a server pinned to others starts beside it, one on its GPUs (or not
            # pinned, which takes every GPU) waits for it.
            pin = re.search(r"\bCUDA_VISIBLE_DEVICES=(\S*)", command)
            wanted = set(cuda_device_ids(pin.group(1)) or []) if pin else None
            for w in windows_in_force():
                devices = {str(d) for d in (w["devices"] if isinstance(w["devices"], (list, tuple)) else str(w["devices"]).split(","))}
                if wanted is None or wanted & devices:
                    print(json.dumps({"hookSpecificOutput": {
                        "hookEventName": "PreToolUse", "permissionDecision": "deny", "permissionDecisionReason":
                        f"Held: {w.get('by', '?')}'s benchmark" + (f" for {w['design']}" if w.get("design") else "") +
                        f" holds GPU {','.join(sorted(devices))} (" + (f"a window of at most {w['minutes']} min" if w.get("minutes") else "until its job ends")
                        + f", from {w.get('at')}). A server on those GPUs spoils its number and may not fit: pin the server to "
                        "other GPUs (CUDA_VISIBLE_DEVICES) if it fits on them, or work on something else until the window ends "
                        "(`explore gpu --windows`)."}}))
                    return
        # A long wait on something else, with the build line not full: it goes on in the background and the agent builds.
        moved = None if subagent else wait_moved(st, payload.get("tool_name"), args)
        if moved:
            save(st)
            print(json.dumps({"hookSpecificOutput": {"hookEventName": "PreToolUse", "permissionDecision": "allow",
                                                     "updatedInput": moved[0], "additionalContext": moved[1]}}))
            return
        # A long wait is refused before any hold: the refusal names the clock, and a hold would only delay the same wait.
        wait = call_wait(payload.get("tool_name"), args)
        # A command that only waits for a clock time is refused wherever it would run: nothing here starts at a time.
        if not subagent and left_s() > 900 and timer_only(payload.get("tool_name"), args):
            work = explore("next", slow=NEXT_SLOW)
            st["timer_refusals"] = st.get("timer_refusals", 0) + 1
            save(st)
            nothing_open = not work or work.startswith("No open designs")
            print(json.dumps({"hookSpecificOutput": {
                "hookEventName": "PreToolUse", "permissionDecision": "deny", "permissionDecisionReason":
                "Refused: this command does nothing but wait for a clock time, on a wall-clock budget. Nothing in this engagement starts at a "
                "time: the finish phase is not a moment to wait for, and until the deadline the time is for improving the "
                "system. " + ("No design is open: `explore revisit` lists the ones that failed for a reason a new attempt "
                              + ("can fix, `explore catalog` lists the outer loop's offers for what binds, with the skills' cards that match it as "
                                 "a reference, and `explore ask` asks the outer loop for new ones." if os.environ.get("S800_DESIGN_SOURCE") in ("catalog", "advise") else
                                 "can fix, `explore catalog` lists what earlier engagements left open, and the designer proposes new ones (ask it).")
                              if nothing_open else
                              "Next:" + work_text(st, work))}}))
            return
        backgrounded = backgrounded_sleep(payload.get("tool_name"), args, wait)
        if backgrounded and not subagent:
            st["backgrounded_sleeps"] = st.get("backgrounded_sleeps", 0) + 1
            save(st)
            print(json.dumps({"hookSpecificOutput": {
                "hookEventName": "PreToolUse", "permissionDecision": "deny", "permissionDecisionReason": backgrounded}}))
            return
        tool = payload.get("tool_name")
        # A blocking read of a background job is the way to wait that the adapter teaches, and it ends when the job does,
        # so it is not counted as a poll; a `sleep` and a status-only check are. The refusal for them named this very
        # pattern, then refused it five times in one run as "the last 3 calls only waited".
        job_wait = "output" in str(tool).lower()
        limit = wait_facts()[1] if job_wait else MAX_WAIT_S
        # Blocking reads of background jobs (`job_output` on dsh, blocking `TaskOutput` on Claude Code) wait until completion
        # and are not counted as polling; non-blocking `TaskOutput` peeks count as polls.
        peek = job_wait and str(tool) != "job_output" and not args.get("block", True)
        reread = False if subagent else reread_progress(st, tool, args)
        diagnosis = not subagent and str(tool).lower() == "bash" and reads_fresh_failure(st, str(args.get("command") or ""))
        idle = not diagnosis and (peek or reread or (not job_wait and (((SHORT_WAIT_S < wait <= MAX_WAIT_S) and only_waits(tool, args))
                                                                       or status_only(tool, args) or watch_poll(tool, args))))
        if not subagent and not idle:
            st["last_work_t"] = time.time()            # the stall note's clock: a call that did something
        polling = False
        if not subagent:
            now = time.time()
            if now - st.get("last_tool_t", now) > RESUMED_GAP_S:
                st["resumed_t"] = now                    # an outage or a restart: the hold timers start again from here
            st["last_tool_t"] = now
            if MEMORY_CALL.search(str(args.get("command") or "")):
                st["plan_written_t"] = now
            if wait <= limit:                            # a longer one is refused below, and is not a poll that ran
                recent = (st.get("recent_idle", []) + [bool(idle)])[-POLL_WINDOW:]
                st["recent_idle"] = recent
                st["polls"] = sum(recent)
                polling = idle and sum(recent) >= POLL_STREAK
        if polling and not subagent and not pure_poll(st, tool, args):
            # Non-repetitive status checks emit a throttled advisory note rather than blocking the tool call.
            if time.time() - st.get("poll_noted", 0) >= POLL_NOTE_S:
                st["poll_noted"] = time.time()
                st["note_pending"] = (f"Note: {sum(st['recent_idle'])} of your last {POLL_WINDOW} calls only looked (a tail, a "
                                      f"status read). {FINISH_NOTICE} If you are waiting for one job, {cli_says('job_wait')}; "
                                      f"otherwise the next change is the work (`explore next`).")
            polling = False
        if not subagent:
            remember_watch(st, tool, args, idle)
        work = explore("next", slow=NEXT_SLOW) if (wait > limit or polling) and left_s() > 60 else ""
        if polling and work and not work.startswith("No open designs") and wait <= limit:
            idle_n = sum(st["recent_idle"])                # counted with the call being refused, as the rule counts
            st["recent_idle"] = st["recent_idle"][:-1]   # the refused call did not run
            save(st)
            how = cli_says("job_wait")
            first = told_once(st, "poll")
            print(json.dumps({"hookSpecificOutput": {
                "hookEventName": "PreToolUse", "permissionDecision": "deny", "permissionDecisionReason":
                (f"Refused: {idle_n} of your last {POLL_WINDOW} tool calls only waited or only looked "
                 f"(a sleep, a tail, a health check). {FINISH_NOTICE} To wait for one job, {how}. {WAIT_FOR} The budget "
                 f"is end-to-end wall-clock time. Write the next change meanwhile:" if first else
                 f"Refused again: {idle_n} of your last {POLL_WINDOW} calls only waited or looked, on wall-clock time. "
                 f"A background job tells you when it finishes. To wait "
                 f"for one job, {how}; for a server, a file, a line in a file (`wait-for line PATH PATTERN`) or a process, `wait-for`. Next:") + work_text(st, work)}}))
            save(st)
            return
        if work and not work.startswith("No open designs") and not subagent:
            if not subagent:
                st["tool_began"] = time.time()
                save(st)
            first = told_once(st, "long_wait")
            print(json.dumps({"hookSpecificOutput": {
                "hookEventName": "PreToolUse", "permissionDecision": "deny", "permissionDecisionReason":
                (f"Refused: this would sit idle for {hm(wait)}. The budget is end-to-end wall-clock time, so waiting spends it, "
                 f"and a run keeps going without you. {FINISH_NOTICE} Use the time on the next design. Write its code, read "
                 f"the engine, or ask a subagent:" if first else
                 f"Refused again: a {hm(wait)} wait spends the wall-clock budget. {FINISH_NOTICE} Next:") + work_text(st, work)}}))
            save(st)
            return
        held = None if subagent else memory_refusal(payload, st)
        if not subagent:
            st["tool_began"] = time.time()
        if held:
            reason = " ".join(held.split()[1:5])
            st.setdefault("holds", {})[reason] = st.get("holds", {}).get(reason, 0) + 1
        save(st)
        if held:
            print(json.dumps({"hookSpecificOutput": {"hookEventName": "PreToolUse", "permissionDecision": "deny",
                                                     "permissionDecisionReason": held}}))
        return

    if mode == "stop":
        done = run_cmd("TASK_DONE_CMD")
        finished = done is not None and done.returncode == 0
        if left_s() <= 60:
            decide(st, "allow", "deadline")
            return
        if finished:
            fraction_left = left_s() / budget_s()
            gate = config().get("finish_gate", True)
            threshold = float(config().get("finish_gate_fraction", 0.6))
            missing = [(name, fix) for name, ok, fix in evidence() if not ok]
            # Say which path allowed the stop. "evidence ok" was printed for both, so a gate that never ran looked
            # exactly like one that ran and was satisfied -- the ambiguity this hook exists to remove.
            if not gate:
                decide(st, "allow", f"finished with {hm(left_s())} left; gate disabled")
                return
            # The one thing that is not asked once. A design nobody ever measured is not a judgement, it is a gap, and the
            # runs that stopped hours early all stopped with their engine designs priced on paper. The deadline still ends
            # the engagement; this only refuses to end it sooner.
            never = explore("untested") if fraction_left > 0.05 else ""
            if never:
                decide(st, "block", f"finished with {hm(left_s())} left; designs never tested")
                print(json.dumps({"decision": "block", "reason":
                                  f"Not finished: {hm(left_s())} of the budget is left, and these designs in the exploration "
                                  f"memory have never been tested:\n{never}\n\nTake the first ones up: build the smallest part that runs (yourself, or a builder: `explore build P<k> --by <engineer>`) and measure it (`explore work P<k> --try ... --runs 1`). Do not give a design up because you think it cannot be finished in the time "
                                  f"left or because it looks risky: build the smallest part that runs and measure that. Keep "
                                  f"your deliverable working while you do. A design leaves this list only when a real run of it is "
                                  f"filed under it: a prototype, a simulation or a script that prices it does not take it off. "
                                  f"A design that cannot run here at all (the engine refuses its launch, a kernel rejects its "
                                  f"shape, the data it needs does not exist) closes on the failure that showed it: `explore "
                                  f"close P<k> --verdict infeasible --failure X<k> --scope ... --evidence ...`. "
                                  f"More runs of a configuration you already validated are not work on these designs and "
                                  f"do not take them off. This gate has no second-ask exit; only the deadline ends the engagement sooner."}))
                return
            if fraction_left < threshold:
                decide(st, "allow", f"finished with {hm(left_s())} left "
                                    f"({fraction_left:.0%} of budget, under the {threshold:.0%} gate)")
                return
            # Also block early finishes when designs failed for uninvestigated crashes, unexercised code paths, or gate misses
            # that do not refute the underlying mechanism.
            again = explore("revisit")
            if again:
                decide(st, "block", f"finished with {hm(left_s())} left; designs to revisit")
                print(json.dumps({"decision": "block", "reason":
                                  f"Not finished: {hm(left_s())} of the budget is left, and these designs failed for a reason "
                                  f"that does not refute them:\n{again}\n\nRevisit them, the first ones first: fix what failed "
                                  f"(yourself, or a builder briefed with it) and measure the fix. A crash is a bug in "
                                  f"the patch until its log shows otherwise, and a run whose ARMED line never printed tested "
                                  f"nothing of the design. Keep your deliverable working while you do. A design leaves this "
                                  f"list when a run of it counts, or when it closes on that evidence. This gate has no "
                                  f"second-ask exit; only the deadline ends the engagement sooner."}))
                return

            # When all existing designs are tested and none remain to revisit, block early finishes so the agent continues
            # exploring new designs until the finish window (`finish_floor_s`); margin questions are shown once, and
            # subsequent early finishes direct the agent to request or take new designs.
            decide(st, "block", f"finished with {hm(left_s())} left; new designs"
                                f"{'' if not missing else f'; missing {len(missing)}'}")
            ask = ask_subagent("designer", "Propose new engine designs above the config layer at the loss that binds now, "
                                           "each with the code it would change, one of them a leap in parts if none is "
                                           "being built, and say which closed or failed designs "
                                           "failed for a reason a new attempt could fix. Read `explore tally`, `explore map` "
                                           "and `roofline run` for the latest runs.")
            if st.get("gate_shown"):
                print(json.dumps({"decision": "block", "reason":
                                  f"Not finished: {hm(left_s())} of the budget is left, and the engagement runs to the "
                                  f"deadline (a finish stands only in the last {hm(finish_floor_s())}). Every design in "
                                  f"the design manager has a run that counts, so the next work is a new one: open a loop "
                                  f"on what binds now, " + (
                                      "take a design from the catalog (`explore catalog --signal ID`, then `explore take C<k>`), or ask "
                                      "the outer loop for one (`explore ask`) when nothing there fits; "
                                      if os.environ.get("S800_DESIGN_SOURCE") in ("catalog", "advise") else
                                      f"take a candidate from the catalog (`explore catalog`) or ask the designer with {ask}, promote the "
                                      f"strongest proposal (`explore proposals`, `explore add --idea I<k>`), ")
                                  + "brief a builder on it, and measure it. Keep your deliverable working."}))
                return
            lines = [f"You are stopping with {hm(left_s())} of the budget left — {fraction_left:.0%} of it unspent. "
                     f"Unspent budget earns nothing, and the engagement runs to the deadline: a finish is taken only in "
                     f"the last {hm(finish_floor_s())}. Answer these, then carry on with `explore next`."]
            if missing:
                lines.append("\nThe evidence for a finish is not all on disk:")
                lines += [f"  - missing: {name}\n      -> {fix}" for name, fix in missing]

            lines.append("\n**Re-derive every margin, on the configuration you are actually shipping.** A margin is "
                         "a measurement, not a rule you adopted earlier, and every number behind a ceiling claim "
                         "goes stale the moment the configuration changes. For each gate: what is the limit, what "
                         "did the delivered build measure, and what is the spread across repeated runs at that "
                         "load? If the gap between your measurement and the limit is wider than that spread, you "
                         "are holding back income you have already earned — say what you are protecting against, "
                         "or go take it.")
            facts = ceiling_facts()
            if facts:
                lines.append("\nWhat is on disk right now:")
                lines += [f"  - {f}" for f in facts]
            lines.append(f"\nThen say plainly how you would spend the remaining {hm(left_s())} if you had to, from the "
                         "design manager. Rank by what each design could be worth if it works and by the cheapest test "
                         "that would settle it. Paper estimates here have been wrong both ways: 7 of 9 too high, and the "
                         "biggest lever 2–3× too low. Measure a change rather than skipping it: try it on one paired seed; "
                         "a new best is hedged once on the heaviest you know, and the finish phase runs what ships once more, on a dev seed the search never used. A ceiling is a resource `roofline run` measured at its limit, and even "
                         "then it belongs to this design: a limit in your architecture is an argument for changing the "
                         f"architecture (the serving-specialize and serving-scheduler skills). designs.md beside serving-plan maps what "
                         f"you measured to the designs not yet tried; a kernel question belongs to the kda subagent; whether the field "
                         f"already solved this is the outer loop's research. Every design here has a run that counts, "
                         f"so the next is a new one: " + (
                             "take one from the design manager's catalog (`explore catalog --signal ID`, `explore take C<k>`), or ask the "
                             "outer loop for designs (`explore ask \"the loss and its share\" --from M<k> --signal ID`), and build it."
                             if os.environ.get("S800_DESIGN_SOURCE") in ("catalog", "advise") else
                             f"ask the designer with {ask}, promote the strongest proposal (`explore add --idea I<k>`), and build it."))
            memory = explore("summary")
            if memory:
                lines.append("\n" + memory)
            st["gate_shown"] = True
            save(st)
            print(json.dumps({"decision": "block", "reason": "\n".join(lines)}))
            return
        # Unfinished turn stop with budget remaining: block up to STOPS_IN_A_ROW consecutive tool-free stops, then yield
        # to `run.sh`'s session loop to resume with backoff. PostToolUse handles ongoing per-call progress guidance.
        st["stops_in_a_row"] = st.get("stops_in_a_row", 0) + 1
        if st["stops_in_a_row"] > STOPS_IN_A_ROW:
            st["stops_in_a_row"] = 0
            decide(st, "allow", f"{STOPS_IN_A_ROW} stops in a row with no tool call; the session loop continues it")
            return
        decide(st, "block", "not finished, time remains")
        print(json.dumps({"decision": "block", "reason": not_over()}))

    elif mode == "post-tool-use":
        if payload.get("agent_id"):               # budget notes are for the agent holding the budget; a subagent gets its clock
            note = subagent_clock(payload["agent_id"], payload.get("agent_type"))
            if note:
                print(json.dumps({"hookSpecificOutput": {"hookEventName": "PostToolUse", "additionalContext": note}}))
            return
        parts = []
        left = left_s()
        took = time.time() - st["tool_began"] if st.get("tool_began") else 0.0
        st["stops_in_a_row"] = 0                  # a tool call: the agent is working
        # `finish` prints "snapshotted as the final deliverable" whatever the clock says; with more than the floor left the
        # harness sets that finish aside and the engagement goes on, so say so where the agent reads it.
        command = str((payload.get("tool_input") or {}).get("command") or "")
        built = builder_started_by(payload.get("tool_name"), payload.get("tool_input") or {})
        if built:
            explore("build", built, "--started")
        started = subagent_started(payload.get("tool_name"), payload.get("tool_input") or {}, payload.get("tool_response"))
        if started:
            explore("subagent", "start", started[0], "--by", started[1], "--what", started[2], text=started[3])
        sent = message_sent(payload.get("tool_name"), payload.get("tool_input") or {})
        if sent:
            explore("subagent", "message", sent[0], text=sent[1])
        for skill in loaded_skills(payload.get("tool_name"), payload.get("tool_input") or {}):
            st.setdefault("skills_loaded", {})[skill] = time.time()
            if str(payload.get("tool_name")).lower() == "skill":   # what Claude Code re-attaches after compacting
                st.setdefault("skills_invoked", {})[skill] = time.time()
        if FINISH_RE.search(command) and left > finish_floor_s():
            parts.append(f"That finish is provisional: with {hm(left)} left the engagement goes on to its deadline, and only "
                         f"a finish in the last {hm(finish_floor_s())} stands. Keep /workspace deliverable and carry on with "
                         f"`explore next`.")
        if left < 300 and not st.get("report_stack_added") and not st.get("report_stack_checked"):
            st["report_stack_checked"] = True       # an engagement that ends at its deadline, unfinished, gets it too
            stack_into_report(st)
        wait_note(st)          # update cumulative wait accounting in state (foreground waits are actively backgrounded via wait_moved)
        note = bench_note(st)
        if note:
            parts.append(note)
        if st.get("sync_note"):
            parts.append(st.pop("sync_note"))
        note = echo_note(st, payload.get("tool_name"), payload.get("tool_input") or {}, payload.get("tool_response"))
        if note:
            parts.append(note)
        for m in CHECKPOINTS_MIN:
            key = f"left-{m}"
            # Only a warning that is true and useful: "60 minutes left" on a 30-minute engagement is neither, and
            # an agent that catches its instrumentation lying will stop believing the rest of it. It did.
            if m * 60 >= budget_s():
                continue
            if left <= m * 60 and key not in st["checkpoints"]:
                st["checkpoints"] = sorted(set(st["checkpoints"]) | {f"left-{k}" for k in CHECKPOINTS_MIN if k >= m})
                parts.append(f"{m} minutes left before the deadline.")
                break
        for fraction in config().get("checkpoint_fractions", [0.25, 0.5, 0.75]):
            key = f"spent-{fraction}"
            if left <= budget_s() * (1 - float(fraction)) and key not in st["checkpoints"]:
                st["checkpoints"].append(key)
                # Emit elapsed fraction only; the full plan brief is restored on compaction rather than fixed clock intervals.
                parts.append(f"{int(float(fraction) * 100)}% of the budget is spent, {hm(left)} left.")
                break
        if "last-tenth" not in st["checkpoints"] and left <= budget_s() * 0.25 and left <= hedge_floor_s():
            st["checkpoints"].append("last-tenth")
            fs = finish_at()
            parts.append(f"{hm(left)} left. The finish phase begins "
                         + (f"at {time.strftime('%H:%M UTC', time.gmtime(fs))}" if fs else "near the deadline")
                         + " (`explore budget`); the harness says when. In it: one full-window run of what serve.sh "
                         "launches, freshly started, on a dev seed the search never used; the behaviour tests on that same "
                         "configuration; `setup-check`; REPORT.md; `finish`. If you already have both runs for what serve.sh "
                         "launches now (the same settings and engine), they stand: name them in REPORT.md rather than running "
                         "them again. Until it begins, `explore next`.")

        # Every traffic result goes into the design manager as it appears, so the record is the harness's and
        # not the agent's to remember. This is also where a plateau is reported, once, as a fact. PostToolUse is
        # the channel because it fires on every tool call; Stop fired three times in a twelve-hour run.
        if time.time() - st.get("explore_checked", 0) > 45:
            try:
                lines = json.loads(explore("ingest") or "{}").get("lines", [])
            except ValueError:
                lines = []
            lost = [x for x in lines if x.startswith("Lost subagents")]      # at the top: work nobody is doing
            parts = lost + parts + [x for x in lines if x not in lost]
            st["explore_checked"] = time.time()
        note = finish_open_note(st)
        if note:
            parts.insert(0, note)
        note = stall_note(st, left)
        if note:
            parts.append(note)

        if left > hedge_floor_s() and time.time() - st.get("verification_checked", 0) > 90:
            st["verification_checked"] = time.time()
            advice = explore("verify").strip()
            # Emit verification guidance only when the recommended paired check changes (`explore next` also surfaces it).
            if advice.startswith("Next paired check:") and advice != st.get("verification_advice"):
                parts.append(advice)
                st.update(verification_advice=advice, verification_told=time.time())

        # Restore `explore brief` when context token count drops by half (indicating compaction on CLIs without a hook)
        # or on `PUSH_EVERY_S` when token counts are unavailable.
        tokens = context_tokens(payload, st)
        fell = tokens is not None and tokens < 0.5 * st.get("brief_tokens", 0)
        if int(dsh_context().get("compactions") or 0) > st.get("compactions_seen", 0):
            fell = False                           # the compaction note below brings the plan back
            st["brief_tokens"] = tokens or 0
        elif tokens is not None:
            st["brief_tokens"] = tokens if fell else max(tokens, st.get("brief_tokens", 0))
        if fell or (tokens is None and time.time() - st.get("brief_pushed", st["start"]) > PUSH_EVERY_S):
            st["brief_pushed"] = time.time()
            brief = explore("brief")
            if brief:
                parts.append(brief)

        # And the check that would have caught the run that scored zero, at the moment it could still act.
        # Held until the back half: before that the agent is expected to be holding an unvalidated baseline.
        # Throttled: commit_facts() walks every result.json under $TASK_WORKDIR and /tmp, which costs most of a
        # second on a busy machine. Once a minute is far more often than a commit decision changes, and it keeps
        # this off the critical path of a tool call.
        if left <= budget_s() * 0.5 and time.time() - st.get("commit_checked", 0) > 60:
            st["commit_checked"] = time.time()
            signature, facts = commit_facts()
            if signature and st.get("commit_sig") != signature:
                st["commit_sig"] = signature
                parts.append((HEDGE_HEAD if "|one-seed|" in signature else "**The load you are committing is not backed by a passing run.**") + "\n"
                             + "\n".join(f"  - {f}" for f in facts))
        # dsh compacts without a hook: activity.py counts the compactions, and the plan comes back on the next tool call.
        seen = int(dsh_context().get("compactions") or 0)
        if seen > st.get("compactions_seen", 0):
            st["compactions_seen"] = seen
            st["brief_pushed"] = time.time()
            explore("compacted", "--trigger", "auto", "--file", "")
            parts.insert(0, compaction_note(st))
        if st.get("note_pending"):
            parts.append(st.pop("note_pending"))
        note = operator_note(st)
        if note:
            parts.insert(0, note)
        note = news_cut(st, payload.get("tool_response"), parts)
        if note:
            parts.append(note)
        # The clock, with whatever the harness says anyway and after a call that took minutes (a blocking wait, a build),
        # at most every ELAPSED_EVERY_S. Not on every call: a line after each tool result reads as noise, and Sonnet 5.5
        # can take frequent harness text there for an injection (Anthropic's prompting guide for the model).
        if (parts or took >= ELAPSED_EVERY_S) and time.time() - st.get("elapsed_told", 0) >= ELAPSED_EVERY_S and left > 60:
            st["elapsed_told"] = time.time()
            parts.append(elapsed_line())
        save(st)
        if parts:
            print(json.dumps({"hookSpecificOutput": {"hookEventName": "PostToolUse",
                                                     "additionalContext": "\n".join(parts)}}))

    elif mode == "pre-compact":
        number = st.get("compactions", 0) + 1
        st["compactions"] = number
        out = WORKDIR / "explore" / "compactions" / f"C{number}.md"
        kept = capture_tail(payload.get("transcript_path") or "", out)
        st["compaction_file"] = str(out) if kept else ""
        save(st)
        explore("compacted", "--trigger", str(payload.get("trigger") or ""), "--file", st["compaction_file"])

    elif mode == "post-compact":
        summary_text = payload.get("compact_summary")
        if summary_text and st.get("compaction_file"):
            Path(st["compaction_file"]).with_suffix(".summary.md").write_text(str(summary_text))

    elif mode == "subagent-stop":
        who, said = payload.get("agent_type"), payload.get("last_assistant_message")
        if payload.get("agent_id"):
            explore("subagent", "stop", str(payload["agent_id"]))
        back = send_back(str(who), first_prompt(payload) or str(said or "")) if who and said else ""
        if back:                                  # the builder goes on; its report is filed when it really stops
            print(json.dumps({"decision": "block", "reason": back}))
            return
        if who and said:                          # a compaction ends as a subagent with no name
            explore("report", "--by", str(who), text=str(said))

    elif mode == "session-start":
        st["brief_tokens"] = 0                     # the plan comes back with this note; the context starts again
        # A session that starts again (a resume after a pause, the session loop's restart; not a compaction) has lost every
        # background subagent of the one before: they are marked lost, and the first tool result lists them.
        if payload.get("source") in ("startup", "resume"):
            if st.get("last_tool_t"):
                explore("subagent", "restart", "--why", f"a session {payload.get('source')}")
                st["explore_checked"] = 0          # the next tool call asks explore at once, so the list comes first
            save(st)
            return
        note = compaction_note(st)
        save(st)
        print(json.dumps({"hookSpecificOutput": {"hookEventName": "SessionStart", "additionalContext": note}}))


if __name__ == "__main__":
    main()
