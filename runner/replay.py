"""Reading an agent's trajectory, for resuming after preemption.

A rebuilt machine comes back from a filesystem snapshot taken at T, so it is in exactly the state it was in when the
agent ran its next command. Replaying the commands it ran after T therefore reproduces the same transitions it caused
— including the ones a file copy cannot restore, like a package installed or a library built. Re-running is safe for
the same reason: a command is applied to the state it was originally applied to, not on top of its own effect.

Two kinds are skipped, neither for safety:
  * measurements (a traffic or test plugin): minutes of GPU time whose only lasting output is a result file that the
    checkpoint already restored;
  * starting a long-lived process (a server): it would be orphaned, holding the GPU, while the agent believes nothing
    is running. The agent is told to restart it.
Everything else runs in order, and the agent is shown what was replayed, what was skipped, and what failed.
"""
import json
import re
from pathlib import Path
import shlex

# Skipped when replaying, with the reason the agent is shown.
MEASUREMENT = re.compile(r"(?:bash|sh)\s+/(?:traffic|tests)/[^/\s]+/run\.sh|RESULT_DIR=\S")
SERVER = re.compile(r"\bsetsid\b|\bnohup\b|(?:^|\s|&&\s*)(?:bash\s+)?serve\.sh|launch_server")
FINISH = re.compile(r"\bfinish\b\s+(-m|--check)")
READ_VERB = re.compile(r"^\s*(cat|ls|head|tail|grep|rg|find|wc|date|nvidia-smi|ss|ps|df|free|echo|sleep|which|env|"
                       r"stat|du|pwd|uname|printenv|nproc|lsof|top|md5sum|sha256sum)\b")
DEVNULL = re.compile(r"\s*\d?>\s*/dev/null")                 # discarding output is still read-only
WRITES = re.compile(r"[^0-9&]>\s*\S|>>|\btee\b|\s-i\b")      # a redirection or an in-place edit makes it not read-only


def skip_reason(command):
    if MEASUREMENT.search(command):
        return "a measurement; its result file was restored"
    if SERVER.search(command):
        return "starts a server; restart it yourself"
    if FINISH.search(command):
        return "declares the engagement over"
    if READ_VERB.match(command) and not WRITES.search(DEVNULL.sub("", command)):
        return "read-only"
    return None


def _commands(events):
    """Bash commands from the transcript shapes of the CLIs we ship harnesses for."""
    for event in events:
        action = event.get("action")
        if isinstance(action, dict) and action.get("command") and event.get("tool_name") in ("terminal", "bash", None):
            yield str(action["command"])                                     # openhands
        if event.get("type") == "assistant":
            for block in event.get("message", {}).get("content", []):
                if block.get("type") == "tool_use" and block.get("name") == "Bash":
                    yield str(block.get("input", {}).get("command", ""))     # claude code
        if event.get("type") == "tool_use":
            state = (event.get("part") or {}).get("state") or {}
            if (state.get("input") or {}).get("command"):
                yield str(state["input"]["command"])                         # opencode
        if event.get("type") == "tool_call" and event.get("tool") == "bash":
            yield str((event.get("input") or {}).get("command", ""))         # dsh
        if event.get("type") == "item.started" and (event.get("item") or {}).get("type") == "command_execution":
            yield str(event["item"].get("command", ""))                      # codex


def commands_since(transcript_path, byte_offset=0):
    """Every bash command the agent ran after `byte_offset` of its transcript (recorded when the snapshot was taken)."""
    events = []
    try:
        # The offset was recorded at snapshot time; a flush taken before that snapshot leaves a shorter transcript,
        # so clamp rather than seek past the end (which would silently report "nothing happened").
        size = Path(transcript_path).stat().st_size
        with open(transcript_path, "rb") as f:
            f.seek(min(byte_offset, size))
            for raw in f:
                try:
                    events.append(json.loads(raw))
                except ValueError:
                    continue
    except OSError:
        return []
    return [c.strip() for c in _commands(events) if c and c.strip()]


def classify(commands):
    """-> (to_replay, skipped) where skipped is [(command, reason)]. Order is preserved: the point is to re-apply the
    agent's own sequence to the state it started from."""
    to_replay, skipped = [], []
    for command in commands:
        reason = skip_reason(command)
        (skipped.append((command, reason)) if reason else to_replay.append(command))
    return to_replay, skipped


def replay(run_shell, commands, timeout=900):
    """Run each command on the rebuilt machine; returns [(command, exit_code)]. Failures are reported, not fatal:
    the agent is told what did not come back."""
    results = []
    for command in commands:
        code, _ = run_shell(f"cd /workspace 2>/dev/null; {command}", timeout)
        results.append((command, code))
    return results


def resume_note(replayed, skipped, snapshot_age_min, limit=20, from_sync=False, base_age_min=None, in_place=False):
    """What the agent is told about the gap between the checkpoint and the interruption."""
    if in_place:
        lines = ["Your machine was stopped and started again as it was: every file is where you left it, the engine"
                 " and anything you installed or built included."]
    elif from_sync:
        base = ("the task image" if base_age_min is None else
                f"a snapshot of your machine taken about {base_age_min:.0f} minutes ago")
        since = "the task image" if base_age_min is None else "that snapshot"
        lines = [f"The machine was rebuilt from {base}. Your run's directories (/workspace, /engagement and the"
                 f" agent logs) were restored from a copy about {snapshot_age_min:.0f} minutes old, and the engine's"
                 f" source edits from the last engine save. Anything else you changed outside those paths since {since}"
                 " -- a package installed, a library built -- is gone: re-run your setup.sh and rebuild what you need."]
    elif not replayed and not skipped:
        lines = [f"The machine was rebuilt from a checkpoint about {snapshot_age_min:.0f} minutes old, and you had"
                 " run nothing after it, so the filesystem is as you left it."]
    else:
        lines = [f"The machine was rebuilt from a checkpoint about {snapshot_age_min:.0f} minutes old. The commands"
                 " you ran after it were replayed on top, so the filesystem should be as you left it."]
    ok = [c for c, code in replayed if code == 0]
    bad = [c for c, code in replayed if code != 0]
    if ok:
        lines.append(f"Replayed successfully ({len(ok)}):")
        lines += [f"  $ {' '.join(c.split())[:160]}" for c in ok[-limit:]]
    if bad:
        lines.append("Replayed and FAILED — these did not take effect:")
        lines += [f"  $ {' '.join(c.split())[:160]}" for c in bad]
    if skipped:
        lines.append("Deliberately not replayed:")
        seen = set()
        for command, reason in skipped[-limit:]:
            if reason in seen and reason == "read-only":
                continue
            seen.add(reason)
            lines.append(f"  [{reason}] $ {' '.join(command.split())[:120]}")
    lines.append("Nothing is running any more: no server, no background job. Check the machine matches what you"
                 " expect before trusting it, then continue.")
    return "\n".join(lines)


def quote(command):
    return shlex.quote(command)
