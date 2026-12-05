#!/usr/bin/env python3
"""Claude Code hooks for the minimal arm: they state the time and hold the run to the contract, and advise nothing.

  hooks.py settings        print the --settings JSON that registers the hooks below
  hooks.py stop            Stop: allow stopping once TASK_DONE_CMD succeeds or TASK_DEADLINE has passed; otherwise wait
                           for running work (TASK_NOTES_CMD --wait), then block with the time left and any notes
  hooks.py post-tool-use   PostToolUse: relay new notes and time checkpoints as additional context
  hooks.py pre-tool-use    PreToolUse: refuse a tool call that would only wait (a long sleep); the budget is wall-clock
  hooks.py session-start   SessionStart after a compaction: re-orient
"""
import json
import os
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
STATE = Path(os.environ.get("AGENT_LOGS", "/tmp")) / "hooks-state.json"
CHECKPOINTS_MIN = (60, 30, 15, 5)
MAX_WAIT_S = 120               # the longest a single tool call may sit idle: the same rule as agents/s800-old


def asked_wait(tool, args):
    """The seconds this tool call plans to do nothing but wait. Builds and runs are not this: they are work."""
    if "output" in str(tool).lower():
        return float(args.get("timeout_ms") or args.get("timeout") or 0) / 1000 if args.get("wait") or args.get("block") else 0.0
    command = str(args.get("command") or "")
    units = {"": 1, "s": 1, "m": 60, "h": 3600, "d": 86400}
    total = sum(float(n) * units[u] for n, u in re.findall(r"\bsleep\s+(\d+(?:\.\d+)?)([smhd]?)\b", command))
    loop = re.search(r"\bseq\s+(?:\d+\s+)?(\d+)|\{\d+\.\.(\d+)\}", command)
    return total * int(loop.group(1) or loop.group(2)) if total and loop else total


def config():
    return json.loads(os.environ.get("AGENT_CONFIG", "{}"))


def left_s():
    return float(os.environ.get("TASK_DEADLINE", time.time())) - time.time()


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


def notes(wait_s=0):
    extra = ("--wait", str(int(wait_s))) if wait_s > 0 else ()
    res = run_cmd("TASK_NOTES_CMD", *extra, timeout=wait_s + 60)
    return res.stdout.strip() if res and res.returncode == 0 else ""


def state():
    try:
        return json.loads(STATE.read_text())
    except (OSError, ValueError):
        return {"checkpoints": []}


def save(st):
    STATE.write_text(json.dumps(st))


def checkpoint_notes(st):
    out = []
    left = left_s()
    if "start" not in st:  # checkpoints already behind us when the session starts are not news
        st["checkpoints"] += [f"left-{m}" for m in CHECKPOINTS_MIN if left <= m * 60]
    for m in CHECKPOINTS_MIN:
        key = f"left-{m}"
        if left <= m * 60 and key not in st["checkpoints"]:
            st["checkpoints"] += [f"left-{k}" for k in CHECKPOINTS_MIN if k >= m]
            out.append(f"{m} minutes left before the deadline.")
            break
    hour = int((time.time() - st.setdefault("start", time.time())) // 3600)
    if hour >= 1 and f"hour-{hour}" not in st["checkpoints"] and left > 3600:
        st["checkpoints"].append(f"hour-{hour}")
        out.append(f"{hour} h elapsed; {hm(left)} left.")
    return out


def emit(event, text):
    print(json.dumps({"hookSpecificOutput": {"hookEventName": event, "additionalContext": text}}))


def main():
    mode = sys.argv[1]
    if mode == "settings":
        hook = lambda m: {"type": "command", "command": f"python3 {HERE / 'hooks.py'} {m}", "timeout": 3600}  # noqa: E731
        print(json.dumps({"hooks": {
            "Stop": [{"hooks": [hook("stop")]}],
            "PostToolUse": [{"matcher": "*", "hooks": [hook("post-tool-use")]}],
            "PreToolUse": [{"matcher": "*", "hooks": [hook("pre-tool-use")]}],
            "SessionStart": [{"matcher": "compact", "hooks": [hook("session-start")]}],
        }}))
        return
    try:
        payload = json.load(sys.stdin)
    except ValueError:
        payload = {}
    st = state()
    if mode == "pre-tool-use":
        wait = asked_wait(payload.get("tool_name"), payload.get("tool_input") or {})
        if wait > MAX_WAIT_S and left_s() > 60:
            print(json.dumps({"hookSpecificOutput": {
                "hookEventName": "PreToolUse", "permissionDecision": "deny", "permissionDecisionReason":
                f"Refused: this would sit idle for {hm(wait)}. The budget is end-to-end wall-clock time, so waiting spends it, "
                f"and a run keeps going without you. Start long work in the background, check on it in polls of up to "
                f"{MAX_WAIT_S} s, and use the time on the next change."}}))
        return
    if mode == "stop":
        done = run_cmd("TASK_DONE_CMD")
        if (done is not None and done.returncode == 0) or left_s() <= 60:
            return                                              # allow the stop
        # Wait for work the agent started (e.g. an evaluation) before nudging it, so it resumes with the result.
        wait = min(float(config().get("notes_wait_s", 1200)), max(0.0, left_s() - 60))
        text = notes(wait)
        st["blocks"] = st.get("blocks", 0) + 1
        save(st)
        reason = (f"The engagement is open: {hm(left_s())} left, and unspent budget earns nothing. It ends at the deadline, "
                  f"or when you declare it finished the way {os.environ.get('TASK_INSTRUCTION', 'the brief')} describes, with "
                  f"the full-length traffic run and the tests done on the configuration you deliver."
                  + (f"\nNew notes:\n{text}" if text else ""))
        print(json.dumps({"decision": "block", "reason": reason}))
    elif mode == "post-tool-use":
        parts = checkpoint_notes(st)
        text = notes()
        if text:
            parts.append(text)
        save(st)
        if parts:
            emit("PostToolUse", "\n".join(parts))
    elif mode == "session-start":
        save(st)
        emit("SessionStart", f"Your context was compacted: what you remember of the last hours is a summary. {hm(left_s())} left. "
                             f"Re-read the brief ({os.environ.get('TASK_INSTRUCTION')}), which binds everything: the anti-hacking rules, "
                             f"the precision of each part, and an end-to-end budget that nothing pauses. Your files under /workspace "
                             f"are the record of what you did; read them before changing anything.")


if __name__ == "__main__":
    main()
