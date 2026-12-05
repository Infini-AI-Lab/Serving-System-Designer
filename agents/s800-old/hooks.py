#!/usr/bin/env python3
"""S800 hooks: keep the engagement honest about stopping, and keep the loops in view.

  hooks.py settings        the --settings JSON registering the hooks below
  hooks.py stop            Stop: allow a finish that has evidence behind it; otherwise say what is missing
  hooks.py post-tool-use   PostToolUse: budget checkpoints, by wall clock and by fraction spent
  hooks.py pre-tool-use    PreToolUse: refuse long idle waits, and work the design manager has not been told about
  hooks.py session-start   SessionStart after a compaction: put the plan back in front of the agent
  hooks.py pre-compact     PreCompact: keep the end of the conversation as it was, before a summary replaces it
  hooks.py post-compact    PostCompact: keep the summary
  hooks.py subagent-stop   SubagentStop: file what the subagent brought back in the design manager, whole

**The Stop block shape is `{"decision": "block", "reason": ...}`, and it is VERIFIED. Do not "modernise" it.**
The hook reference also describes a `hookSpecificOutput` / `permissionDecision` form, but that one belongs to
PreToolUse; Stop uses the older pair, and changing it would silently disable stop-blocking because an unrecognized
response lets the stop through without error. PostToolUse below uses `hookSpecificOutput`; the two formats are not
interchangeable.

The events and responses follow Claude Code's hook protocol: `dsh` runs them via its `dsh-hooks-claude-code` plugin
and Codex reads the same schema, keeping this module CLI-agnostic. Subagent Stop filtering is handled in
`agents/_lib/cli/main_only.py`, while CLI-specific wording and capabilities come from the resolved driver spec
(`agents/_lib/cli/<cli>/driver.json` -> `$AGENT_LOGS/cli.json`).

Two differences from `agents/claude-code/hooks.py`:

* **Every Stop decision is logged.** Recording both `allow` and `block` decisions in state distinguishes an allowed
  stop from a hook that never ran.
* **An early finish must show supporting validation.** An agent with most of its budget remaining may stop once full
  validation evidence exists, whereas finishes lacking full-length traffic runs, behavior tests on the shipped
  configuration, or documented trade-offs are blocked.
"""
import collections
import contextlib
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
# Loop index lives in CLAUDE.md rather than hook constants so it remains visible to the agent across compactions.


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


def left_s():
    return float(os.environ.get("TASK_DEADLINE", time.time())) - time.time()


def budget_s():
    started = state().get("start", time.time())
    return max(1.0, float(os.environ.get("TASK_DEADLINE", time.time())) - started)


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
    STATE.write_text(json.dumps(st))


def decide(st, verdict, why):
    """Record every Stop decision. An allowed stop that leaves no trace is indistinguishable from a hook that never
    ran, and telling those apart is the whole point of writing this down."""
    st.setdefault("stops", []).append({"at": time.strftime("%H:%M:%S"), "verdict": verdict,
                                       "left_s": int(left_s()), "why": why})
    save(st)


def ceiling_facts():
    """Facts about the committed load derived from result files on disk.

    Checks what load `system.json` commits and whether any higher load was probed after `serve.sh` was last modified.
    Returns factual lines to show the agent rather than a pass/fail verdict."""
    lines = []
    try:
        key, committed = committed_load()
        if key is None:
            return lines

        serve = WORKDIR / "serve.sh"
        serve_mtime = serve.stat().st_mtime if serve.is_file() else 0.0

        # Read directly from `result.json` files written by the traffic runner rather than agent-maintained notes,
        # filtering to runs measured in the same load unit (`request_rate` vs `concurrency`).
        above = [(r["mtime"], r["name"], r["rate"]) for r in traffic_results()
                 if r["key"] == key and r["rate"] > committed]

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
    return out


def commit_facts():
    """Check whether the load committed in `system.json` is backed by a passing full-length traffic run.

    Short windows under-measure queueing delay when queues take longer than the window to build, and unmeasured
    interpolated loads can fail latency gates at evaluation time. Returns `(signature, lines)` so callers emit
    updates only when the underlying state changes."""
    key, committed = committed_load()
    if key is None:
        return None, []
    unit = "req/s" if key == "request_rate" else "concurrency"

    runs = [r for r in traffic_results() if r["key"] == key]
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
    """Report once when the committed load has passed full-length validation on only a single seed while time remains
    for a second-seed check, since evaluation replays unseen seeds that may have heavier cache or queue pressure."""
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


def send_back(who):
    """Enforce the per-profile build-attempt cap: if a builder stops without a patch before recording the required
    number of distinct failed attempts, block the stop (at most twice within its three-hour brief and outside the
    final hour of the engagement) so it tries an alternative implementation."""
    try:
        info = json.loads(explore("attempts", "--by", who) or "{}")
    except ValueError:
        return ""
    need = int(info.get("attempts") or profile()["build_attempts"])
    if (not info.get("design") or info.get("delivered") or info.get("fails", 0) >= need
            or info.get("sent_back", 0) >= SEND_BACK_MAX or info.get("minutes", 0) >= SEND_BACK_UNTIL_MIN or left_s() < 3600):
        return ""
    explore("attempts", "--by", who, "--sent-back")
    pid = info["design"]
    return (f"You are {pid}'s builder, and you are stopping without a patch with {info.get('fails', 0)} of {need} attempts "
            f"recorded as failures. A builder stops without a patch only after {need} different attempts, each recorded with "
            f"its evidence: `explore fail \"what was tried, what happened\" --design {pid} --by {who} --from <log>`. Record "
            f"this one if you have not, then try the next way in (a smaller part that runs, another kernel or path the "
            f"pricing table kept, code `refs grep` finds), or deliver the smallest part that works.")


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
    """The evidence for N9 (negatives.md: a GPU job started in the same command that stopped a server, without waiting
    for it to exit) in a command about to run, or ''."""
    d = detectors()
    try:
        hits = d.n9_gpu_job_after_kill(command) if d and command else []
    except Exception:  # noqa: BLE001
        return ""
    return hits[0] if hits else ""


# Match `finish` only at the start of a shell command segment (including newlines) so arguments mentioning `finish -m`
# inside status strings do not trigger finish-time checks.
FINISH_RE = re.compile(r"(?:^\s*|[;&|(\n]\s*)finish\s+(?:-m|--message)\b")
SHIP_CHECKS_MIN_LEFT_S = 600   # under this, a finish goes straight through
MAX_WAIT_S = 120               # the longest a single tool call may sit idle while designs are open
# Blocking reads of background jobs terminate as soon as the job finishes, and CLIs clamp requested timeouts to their
# own `job_wait_max_s` cap. `wait_facts()` reads the active driver's cap so `call_wait()` evaluates the effective wait
# duration rather than rejecting requests that the CLI will clamp automatically.


def wait_facts():
    """How this CLI runs a wait, from its driver's config (cli.json; profile.py configures dsh from the same values):
    (seconds a foreground command runs before the CLI moves it to a background job, the longest one blocking read of a
    background job waits: a longer request is cut to it)."""
    cfg = cli().get("config") or {}
    with contextlib.suppress(ValueError, TypeError):
        cfg = {**(json.loads(os.environ.get("AGENT_CONFIG") or "{}") or {}), **cfg}
    return float(cfg.get("dsh_foreground_s") or 5), float(cfg.get("job_wait_max_s") or 600)
POLL_STREAK = 3                # idle calls (a `sleep`, a status-only check) among the last POLL_WINDOW before the next is refused
POLL_WINDOW = 5                # sliding window over recent calls so alternating sleeps and status checks still trigger refusal
RESUMED_GAP_S = 900            # a gap this long between tool calls is an outage or a restart, not the agent's silence
# Background jobs emit completion notifications automatically, making manual sleep-and-tail polling loops unnecessary.
WAIT_FOR = ("For the server, a file or a process, `wait-for server --log LOG`, `wait-for file PATH` or `wait-for pid N` "
            "blocks until it holds and prints one line: start it, and read it with the same blocking wait.")
FINISH_NOTICE = ("A background job tells you when it finishes (a notice arrives on your next step), so there is nothing "
                 "to watch: start it, work on something else, and read its output when the notice comes.")
SAY_EVERY_S = 2400             # max interval before reminding the agent to record current status in `explore`
FLUSH_SHARE = 0.2              # context growth, as a share of the window, that a compaction could cost
FLUSH_TOKENS = 120_000         # the same where the window is not known: a fifth of 1M would never fire on a 200K model
PUSH_EVERY_S = 2700            # the plan's clock, only on a CLI that reports neither its context size nor a compaction
MEMORY_CALL = re.compile(r"(^|[\s;&|(])explore(\s|$)")
PLAN_WRITE = re.compile(r"(^|[\s;&|(])explore\s+(now|work|close|estimate|step|done|add|baseline|file|archive|restore|reopen|reconcile|cancel|edit|delete)\b")
MEMORY_ID = re.compile(r"\b[PISFXDRMTC]\d+\b")
# A server start at the head of a shell segment (not `cat serve.sh` or a grep for launch_server).
SERVER_LAUNCH = re.compile(r"(?:^|[;&\n(]|\bthen\b|\bdo\b)\s*(?:\S+=\S+\s+)*(?:(?:nohup|setsid|exec|bash|sh|timeout\s+\S+)\s+)*"
                           r"(?:\S*serve\.sh\b|\S*launch_server\b|python3?\s+-m\s+sglang\.launch_server)", re.M)
BY_MAIN = "main"
SUBAGENT_TOOLS = ("Agent", "Task", "agent", "task", "spawn_agent", "subagent")   # `subagent` is dsh's
# Subagent messaging and background-job control tools are never blocked by bookkeeping holds to avoid deadlocks.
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
    prints `--dry` for a benchmark it just wrote) touches no GPU."""
    if re.search(r"\bexplore\s+gpu\b|\bkbench\s+run\b|--dry\b|--device[ =]cpu\b", command):
        return False
    # Strip heredoc bodies so benchmark commands written into a script file are not mistaken for immediate execution.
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
        """Return True when the command at token index `i` only queries `--help`, `-h`, or `--version`."""
        end = next((j for j in range(i, len(tokens)) if tokens[j] in seps), len(tokens))
        return bool({"--help", "-h", "--version"} & set(tokens[i:end]))
    profiler = any(i in starts and (re.fullmatch(r"(?:.*/)?(?:ncu|nsys)", w)
                                    or (w == "roofline" and tokens[i + 1:i + 2] == ["kernel"])) and not asks_only(i)
                   for i, w in enumerate(tokens))     # a kernel profile is a GPU job of its own: it needs the GPU alone
    # Benchmarks invoked with GPUs hidden (`CUDA_VISIBLE_DEVICES=` / `-1`) or restricted to nonexistent device indices
    # run on CPU only and do not contend for the GPU.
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
    return profiler or any(re.fullmatch(r"(?:.*/)?python(?:3(?:\.\d+)?)?", word) and i + 1 < len(tokens)
                           # Match the script basename so non-benchmark scripts under a `bench/` directory are not flagged.
                           and re.search(r"(?:bench|tun(?:e|ing))[^/]*\.py$", tokens[i + 1].rsplit("/", 1)[-1], re.I)
                           and not hidden(i)
                           and not asks_only(i)
                           for i, word in enumerate(tokens))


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


def skill_loaded(tool, args):
    """The skill a tool call loaded: the skill tool (dsh `skill`, Claude Code `Skill`), or a read of its SKILL.md."""
    if str(tool).lower() == "skill":
        return str(args.get("name") or args.get("skill") or "").strip() or None
    if str(tool).lower() in ("read", "bash"):
        m = SKILL_PAGE.search(str(args.get("file_path") or args.get("path") or args.get("command") or ""))
        return m.group(1) if m else None
    return None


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
    """Return True on the first refusal of `key` so the full explanation is sent once and subsequent refusals stay brief."""
    told = st.setdefault("told", {})
    told[key] = told.get(key, 0) + 1
    return told[key] == 1


def work_text(st, work):
    """`explore next` in full when it changed since it was last attached to a refusal; one line when it did not."""
    digest = hashlib.sha1(work.encode(errors="replace")).hexdigest()[:12]
    if st.get("work_told") == digest:
        return "\n" + work.strip().splitlines()[0][:200] + " (`explore next` has the rest; unchanged since last shown)"
    st["work_told"] = digest
    return "\n" + work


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
    """Return the design ID when a subagent call launches a builder brief written by `explore build`, else None.
    `explore` counts a registered builder as active once its subagent session starts."""
    if tool not in SUBAGENT_TOOLS:
        return None
    m = BRIEF_RE.search(json.dumps(args, default=str))
    return m.group(1) if m else None




def memory_refusal(payload, st):
    """Why this tool call waits for the design manager, or None. Agents do not write down what they are thinking because a document
    asks them to, and a plan nobody can see is lost at the next compaction, so the harness holds the next tool call."""
    view = plan_view()
    tool, args = payload.get("tool_name"), payload.get("tool_input") or {}
    if not view or left_s() < 120 or tool in NEVER_HELD or MEMORY_CALL.search(str(args.get("command") or "")):
        return None
    if tool in SUBAGENT_TOOLS:
        cited = set(MEMORY_ID.findall(f"{args.get('prompt')} {args.get('description')}")) & set(view.get("ids") or [])
        if not cited:                          # attach a post-call reminder rather than blocking subagent launch
            st["note_pending"] = ("This subagent's question is not in the design manager, so its answer has nowhere to "
                                  "land: put it there (`explore idea \"...\"` or a design) and file the answer under that id.")
        else:
            explore("asked", "--to", subagent_name(tool, args), "--about", ",".join(sorted(cited)),
                    "--text", str(args.get("description") or "")[:200])
        # Subagent launches perform primary design, build, or pricing work and are not delayed by bookkeeping holds.
        return None
    # Emit a post-call note once per unclaimed engine digest rather than blocking commands that inspect or apply patches.
    unclaimed = view.get("unclaimed")
    if unclaimed and st.get("unclaimed_noted") != unclaimed.get("digest"):
        st["unclaimed_noted"] = unclaimed.get("digest")
        mine = unclaimed.get("design")
        st["note_pending"] = (
            f"The engine changed (+{unclaimed.get('added')}/-{unclaimed.get('removed')} lines in "
            f"{', '.join(unclaimed.get('files') or [])}) while the design manager names no design for it"
            + (f"; these are the files of {mine}'s patch. Say so before its runs: `explore work {mine} --why \"...\"`, "
               f"so they count for {mine}." if mine else
               ". Say which it is before its runs: `explore work P<k> --why \"...\"`, or `explore add` it first, so they "
               "count for it."))
        return None
    # Not the start of the engagement when the active design closed (that read "not told for 9h30m"), and not across an
    # outage: the last time the plan was written or the session came back.
    said = (view.get("now") or {}).get("t") or max(st.get("plan_written_t", 0), st["start"])
    said = max(said, st.get("resumed_t", 0))
    # Progress and pre-compaction save prompts are delivered once as post-call notes rather than pre-call blocks.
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


# External notes injected into a running session from `$AGENT_LOGS/` (e.g. `operator-note.md` or `host-note.md` written
# by `runner/run.py` when external GPU contention starts or clears).
NOTES = (("operator-note.md", "operator_note_t", "**A note from the operator of this engagement** (genuine; act on it):"),
         ("host-note.md", "host_note_t", "**A note from the runner, measured on the host this engagement runs on** "
                                         "(genuine; act on it):"))


def operator_note(st):
    """Deliver external session notes (`operator-note.md` and `host-note.md` under `$AGENT_LOGS`) once per unique
    content digest on the next tool call, recording each delivery in hook state."""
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
    """Move a long foreground wait into the background when `explore line` has open designs and free builder slots.

    The original command runs unchanged with `run_in_background=True` so the agent receives a completion notice when
    it finishes and can use the traffic window's wall-clock time to prepare or launch builders for subsequent windows
    (at most once per traffic run under the default policy).
    Returns `(updated_input, context_note)`, or None."""
    if (cli().get("name") or "claude-code") != "claude-code" or long_wait(tool, args) < LONG_WAIT_S or left_s() < 1200:
        return None
    try:
        state = json.loads(explore("line", "--json") or "null")
    except ValueError:
        state = None
    if not state or not state.get("slots_free") or not (state.get("unbuilt") or state.get("rework")):
        return None
    # Which waits are moved is the harness's policy (the self-improving process revises it, hermit/revise.py): none, the
    # first of each traffic run, or every one, and then not two within two minutes (an agent that re-issues its wait).
    try:
        which = int((json.loads(explore("policy", "--json") or "{}") or {}).get("wait", 1))
    except (ValueError, TypeError):
        which = 1
    last = st.get("wait_moved") or {}
    if which <= 0 or (which == 1 and last.get("runs") == state.get("runs")) or (which >= 2 and time.time() - float(last.get("t") or 0) < 120):
        return None
    st["wait_moved"] = {"runs": state.get("runs"), "t": time.time()}
    st.setdefault("waits_moved", []).append({"t": time.time(), "s": long_wait(tool, args), "unbuilt": [x["id"] for x in state.get("unbuilt") or []][:6]})
    line = explore("line") or ""
    return ({**args, "run_in_background": True},
            "This wait now runs in the background, exactly as you wrote it: a notice comes when it ends, with its output, and the run's "
            "result is told to you when it is filed. Nothing has to be watched, so this window's time is for what the next window "
            "measures. " + line)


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


# `dsh` moves foreground bash commands into background jobs after `dsh_foreground_s` seconds and returns immediately,
# so foreground `sleep` commands return early and cause repeated full-context turns instead of blocking; `job_output`
# with `wait=true` performs an actual blocking wait.


def backgrounded_sleep(tool, args, wait):
    """Return a refusal message when a foreground `dsh` bash command sleeps longer than `dsh_foreground_s`, else None."""
    # `bash` (lowercase) identifies `dsh` (`Bash` is Claude Code); `wait_facts()` reads the active CLI config from `cli.json`.
    foreground, job_max = wait_facts()
    if tool != "bash" or args.get("run_in_background") or wait <= foreground:
        return None
    # `dsh` clamps `timeoutMs` to `maxTimeoutMs` (`dsh_foreground_s`), so passing a large `timeoutMs` still backgrounds early.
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

# The echo trap (RAGEN, 2025): an agent that repeats the same action expecting a different outcome. Detected, not
# predicted: an identical call ECHO_TOLD times in the last ECHO_WINDOW actions is said once; ECHO_HELD times holds the next
# identical call once. Looks (status commands, reads, `explore` lines) are not actions and never count.
# Exclude job/subagent output reads, wait loops, status-only pipelines, and calls whose output digest changed so only
# genuine repeated side-effecting actions count toward echo detection.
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


# What makes a look a watch: the clock, the GPU, the processes, the server's health, or a log or result being read. Reading a
# source file with cat or grep is reading the engine, which is work, and is not counted.
# Only log tails (`.log`, `.out`, `.err`), health checks, and process/GPU status commands count as polling; reading
# `.json`, `.txt`, or source files is treated as normal inspection.
WATCH = re.compile(r"\b(?:sleep|date|nvidia-smi|uptime|pgrep|ps)\b|\bcurl\b.*(?:health|metrics|v1/models)"
                   r"|\b(?:tail|cat|grep|rg|head|wc)\b[^|;&\n]*\.(?:log|out|err)\b")


def status_only(tool, args):
    """A bash call that only watches: every piece is a status command, and it reads the clock, the GPU, the processes, the
    server's health or a log, rather than code."""
    if str(tool).lower() != "bash" or args.get("run_in_background"):
        return False
    command = strip_heredocs(str(args.get("command") or ""))
    if re.search(r">\s*[^&/\s]|\btee\b|\b(?:kill|rm|mv|cp|python3?|explore|bash|sh)\b", command):
        return False
    parts = [x.strip() for x in re.split(r"\|\||&&|[;|\n]", command) if x.strip()]
    return (bool(parts) and bool(WATCH.search(command))
            and all(STATUS_ONLY.match(x) or x.startswith(("2>", "#")) for x in parts))


def watch_poll(tool, args):
    """Return True for compound bash pipelines composed exclusively of status/formatting stages (`cd`, `cut`, `sort`,
    `awk`, etc.) where at least one stage polls the clock, GPU, processes, server health, or log files."""
    if str(tool).lower() != "bash" or args.get("run_in_background"):
        return False
    command = strip_heredocs(str(args.get("command") or ""))
    if any(t != "/dev/null" for t in re.findall(r">>?\s*([^\s&|;]+)", command)) \
            or re.search(r"\btee\b|\b(?:kill|rm|mv|cp|python3?|explore|bash|sh|wait-for)\b", command):
        return False
    return bool(WATCH.search(command)) and status_pipeline(command)


REDIRS = r"\s*(?:\d*>>?&?\s*[^\s&;|]+\s*)*"


def foreground(command):
    """Strip subshells `( ... ) &` and loops `for/while ... done &` that run asynchronously in the background without
    a subsequent `wait`, so background watchers are not counted as foreground sleep time."""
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


def call_wait(tool, args):
    """The seconds this tool call will do nothing but wait, as this CLI runs it. Long builds and runs are not this: they
    are work. A blocking read of a job waits at most the CLI's cap, whatever it asks for (wait_facts). A shell `sleep` is
    counted whole; on a CLI that moves it to the background, backgrounded_sleep answers it."""
    if "output" in str(tool).lower():              # a background job's output: dsh's job_output, Claude Code's TaskOutput
        asked = float(args.get("timeout_ms") or args.get("timeout") or 0) / 1000 if args.get("wait") or args.get("block") else 0.0
        return min(asked, wait_facts()[1])
    if args.get("run_in_background"):              # returns a job id at once: nothing waits
        return 0.0
    command = strip_heredocs(str(args.get("command") or ""))
    if re.search(r"(?<![&|])&\s*(?:disown\s*)?$", command.strip()) or re.match(r"\s*(?:setsid\s+)?nohup\b", command):
        return 0.0                                 # `nohup ... &`: the shell returns at once
    command = foreground(command)
    units = {"": 1, "s": 1, "m": 60, "h": 3600, "d": 86400}

    def sleeps(text):
        return sum(float(n) * units[u] for n, u in re.findall(r"\bsleep\s+(\d+(?:\.\d+)?)([smhd]?)\b", text))
    # Multiply sleeps inside a loop by the loop's iteration count without multiplying sleeps outside the loop body.
    total, rest = 0.0, command
    for loop in re.finditer(r"\b(?:for|while|until)\b(.*?)\bdo\b(.*?)\bdone\b", command, re.S):
        count = re.search(r"\bseq\s+(?:\d+\s+)?(\d+)|\{\d+\.\.(\d+)\}", loop.group(1))
        total += sleeps(loop.group(2)) * (int(count.group(1) or count.group(2)) if count else 1)
        rest = rest.replace(loop.group(0), " ", 1)
    return total + sleeps(rest)


TIMER_WORDS = {"sleep", "echo", "printf", "date", "true", ":", "test", "[", "[[", "cd"}


def timer_only(tool, args):
    """Return True when a shell command only sleeps or polls wall-clock time/counters without running commands, checking
    server/process state, or testing file existence."""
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
    # Point the agent to `explore next` rather than inlining its full output on every wait warning.
    return (f"{hm(blocked)} of the last {hm(window)} went to waiting on tool calls. The budget is end-to-end wall-clock time, so "
            f"that is spent. Background long work and use the time on the next design (`explore next`).")


ELAPSED_EVERY_S = 300          # the clock line: with a note the harness already sends, or after a call this long
SUBAGENT_CLOCK_S = 900         # a subagent is told its own elapsed time this often
BUILDER_BRIEF_S = 3 * 3600     # a builder's brief: explore's "Report by" (three hours)
STOPS_IN_A_ROW = 3             # turns ended with no tool call between them before the session is let go


def elapsed_line():
    """Format elapsed wall-clock time against the total budget (`elapsed X / Y`) as a concise pacing signal."""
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
    # Direct the agent to the duration specified in the engagement brief rather than leaving `DURATION_S` unset,
    # since component defaults may differ from the evaluation scenario's window length.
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
            "SessionStart": [{"matcher": "compact", "hooks": [hook("session-start")]}],
            "PreCompact": [{"hooks": [hook("pre-compact")]}],
            "PostCompact": [{"hooks": [hook("post-compact")]}],
            "SubagentStop": [{"hooks": [hook("subagent-stop")]}],
        }}))
        return
    try:
        payload = json.load(sys.stdin)
    except ValueError:
        payload = {}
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
        if unreserved_benchmark(str(args.get("command") or "")):
            print(json.dumps({"hookSpecificOutput": {
                "hookEventName": "PreToolUse", "permissionDecision": "deny", "permissionDecisionReason":
                "Run a GPU benchmark in a reserved window: `kbench run --by <you> --design P<k> NAME`, or `explore gpu --wait --by "
                "<you> --design P<k> --minutes N -- python3 bench.py ...` (the main agent: `explore gpu --by main -- ...` with its "
                "server stopped). "
                "Free GPU memory does not make concurrent benchmarking and serving measurements valid. A benchmark that "
                "runs on the CPU only goes through with the GPU hidden on its command: `CUDA_VISIBLE_DEVICES= python3 ...`."}}))
            return
        # Hold the first file-modifying call once if `serving-engagement` or `serving-specialize` has not been loaded yet,
        # ensuring engagement workflow rules and architecture-specific patterns are in context before code changes begin.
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
        # Append `explore stack --md` to REPORT.md whenever `finish` runs and the report lacks an optimization stack,
        # including late finishes near the deadline that bypass full evidence blocking.
        if not subagent and FINISH_RE.search(str(args.get("command") or "")):
            stack_into_report(st)
        # The first finish is held once for the finish-time checks earlier engagements failed (negatives.md, tag ship):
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
        # A server stopped and a GPU job started in one command, with no wait between (negatives.md N9: the benchmark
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
        # A server started while a subagent's benchmark holds its GPU window measures neither (explore gpu --wait).
        if not subagent and SERVER_LAUNCH.search(command) and not re.search(r"\bexplore\s+gpu\b", command):
            try:
                lease = json.loads(explore("gpu") or "null")
            except ValueError:
                lease = None
            if lease and lease.get("purpose") == "benchmark" and lease.get("by") not in (None, "main", BY_MAIN):
                print(json.dumps({"hookSpecificOutput": {
                    "hookEventName": "PreToolUse", "permissionDecision": "deny", "permissionDecisionReason":
                    f"Held: {lease['by']}'s benchmark" + (f" for {lease['design']}" if lease.get("design") else "") +
                    f" holds the GPU (" + (f"a window of at most {lease['minutes']} min" if lease.get('minutes') else "until its job ends") + f", from {lease.get('at')}). A server "
                    "started beside it spoils its number and may not fit. Work on something else; a notice says when the "
                    "GPU is free, and then start the server."}}))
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
                              "can fix, `explore catalog` lists what earlier engagements left open, and the designer proposes new ones (ask it)." if nothing_open else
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
        # Non-blocking job output checks (`TaskOutput` with `block=False`) act like status polls, whereas `dsh`'s
        # `job_output` blocks on running jobs and is treated as a wait rather than a poll.
        peek = job_wait and str(tool) != "job_output" and not args.get("block", True)
        idle = peek or (not job_wait and ((SHORT_WAIT_S < wait <= MAX_WAIT_S) or status_only(tool, args)
                                          or watch_poll(tool, args)))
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
                 f"for one job, {how}; for a server, a file or a process, `wait-for`. Next:") + work_text(st, work)}}))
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
            # Block early finishes when designs failed only due to debuggable issues (uninspected crashes, patches whose
            # `ARMED` marker never fired, or failed gates) rather than refuting measurements.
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

            # When all tracked designs are tested and none need revisiting, require proposing new designs until the
            # remaining budget enters the final finish window; show the margin-review prompt once and point to `designer` thereafter.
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
                                  f"deadline (a finish is taken in the last {hm(threshold * budget_s())}). Every design in "
                                  f"the design manager has a run that counts, so the next work is a new one: open a loop "
                                  f"on what binds now, take a candidate from the catalog (`explore catalog`) or ask the "
                                  f"designer with {ask}, promote the strongest proposal (`explore proposals`, `explore add "
                                  f"--idea I<k>`), brief a builder on it, and measure it. Keep your deliverable working."}))
                return
            lines = [f"You are stopping with {hm(left_s())} of the budget left — {fraction_left:.0%} of it unspent. "
                     f"Unspent budget earns nothing, and the engagement runs to the deadline: a finish is taken only in "
                     f"the last {hm(threshold * budget_s())}. Answer these, then carry on with `explore next`."]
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
                         "a new best is hedged once on the heaviest you know, and the finish phase confirms finalists. A ceiling is a resource `roofline run` measured at its limit, and even "
                         "then it belongs to this design: a limit in your architecture is an argument for changing the "
                         f"architecture (the serving-specialize and serving-scheduler skills). designs.md beside serving-plan maps what "
                         f"you measured to the designs not yet tried; a kernel question belongs to the kda subagent; whether the field "
                         f"already solved this belongs to the prior-art subagent. Every design here has a run that counts, "
                         f"so the next is a new one: ask the designer with {ask}, promote the strongest proposal (`explore "
                         f"add --idea I<k>`), and build it.")
            memory = explore("summary")
            if memory:
                lines.append("\n" + memory)
            st["gate_shown"] = True
            save(st)
            print(json.dumps({"decision": "block", "reason": "\n".join(lines)}))
            return
        # Agent not finished and time remains: `Stop` fires only when a model turn ends without a tool call (whereas
        # `PostToolUse` carries per-call budget steering). After `STOPS_IN_A_ROW` consecutive empty turns, allow the
        # session to exit so `run.sh`'s outer supervision loop can restart it with backoff.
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
        skill = skill_loaded(payload.get("tool_name"), payload.get("tool_input") or {})
        if skill:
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
        note = wait_note(st)
        if note:
            parts.append(note)
        note = echo_note(st, payload.get("tool_name"), payload.get("tool_input") or {}, payload.get("tool_response"))
        if note:
            parts.append(note)
        for m in CHECKPOINTS_MIN:
            key = f"left-{m}"
            # Skip minute-based countdown warnings that exceed the total engagement budget.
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
                # Emit only the elapsed fraction here; the full plan summary is re-injected on compaction rather than on the clock.
                parts.append(f"{int(float(fraction) * 100)}% of the budget is spent, {hm(left)} left.")
                break
        if "last-tenth" not in st["checkpoints"] and left <= budget_s() * 0.25 and left <= hedge_floor_s():
            st["checkpoints"].append("last-tenth")
            parts.append(f"{hm(left)} left, {'the last tenth of the budget' if left <= budget_s() * 0.1 else 'about what the hedge and the final run take'}. First the hedge `explore budget` names (the top two on dev "
                         "seeds the search never used); what you ship needs one full-length run "
                         "against a freshly started serve.sh, and the tests on that same configuration. If you already "
                         "have both for what serve.sh launches now (the same flags and engine), they stand: name them in "
                         "REPORT.md rather than running them again, and spend the time on `explore next`.")

        # Every traffic result goes into the design manager as it appears, so the record is the harness's and
        # not the agent's to remember. This is also where a plateau is reported, once, as a fact. PostToolUse is
        # the channel because it fires on every tool call; Stop fired three times in a twelve-hour run.
        if time.time() - st.get("explore_checked", 0) > 45:
            try:
                parts += json.loads(explore("ingest") or "{}").get("lines", [])
            except ValueError:
                pass
            st["explore_checked"] = time.time()

        # Re-inject `explore brief` when context token count drops by half (indicating compaction), falling back to
        # `PUSH_EVERY_S` only on CLIs that report neither context size nor compaction events.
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
        back = send_back(str(who)) if who and said else ""
        if back:                                  # the builder goes on; its report is filed when it really stops
            print(json.dumps({"decision": "block", "reason": back}))
            return
        if who and said:                          # a compaction ends as a subagent with no name
            explore("report", "--by", str(who), text=str(said))

    elif mode == "session-start":
        st["brief_tokens"] = 0                     # the plan comes back with this note; the context starts again
        note = compaction_note(st)
        save(st)
        print(json.dumps({"hookSpecificOutput": {"hookEventName": "SessionStart", "additionalContext": note}}))


if __name__ == "__main__":
    main()
