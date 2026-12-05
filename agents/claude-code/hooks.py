#!/usr/bin/env python3
"""Claude Code hooks that keep the agent on the task, using only the task interface (TASK_* variables).

  hooks.py settings        print the --settings JSON that registers the hooks below
  hooks.py stop            Stop: allow stopping once TASK_DONE_CMD succeeds or TASK_DEADLINE has passed; otherwise wait
                           for running work (TASK_NOTES_CMD --wait), then block with the time left and any notes
  hooks.py post-tool-use   PostToolUse: relay new notes and time checkpoints as additional context
  hooks.py session-start   SessionStart after a compaction: re-orient
"""
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
STATE = Path(os.environ.get("AGENT_LOGS", "/tmp")) / "hooks-state.json"
CHECKPOINTS_MIN = (60, 30, 15, 5)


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
            "SessionStart": [{"matcher": "compact", "hooks": [hook("session-start")]}],
        }}))
        return
    try:
        json.load(sys.stdin)
    except ValueError:
        pass
    st = state()
    if mode == "stop":
        done = run_cmd("TASK_DONE_CMD")
        if (done is not None and done.returncode == 0) or left_s() <= 60:
            return                                              # allow the stop
        # Wait for work the agent started (e.g. an evaluation) before nudging it, so it resumes with the result.
        wait = min(float(config().get("notes_wait_s", 1200)), max(0.0, left_s() - 60))
        text = notes(wait)
        st["blocks"] = st.get("blocks", 0) + 1
        save(st)
        reason = (f"The engagement is not over: {hm(left_s())} left. Do not stop yet — continue with the most valuable "
                  f"next step toward the goal in {os.environ.get('TASK_INSTRUCTION', 'the brief')}."
                  + (f"\nNew notes:\n{text}" if text else "")
                  + ("\nIf you are certain nothing left is worth the time, declare the task finished the way the brief "
                     "describes, then stop." if os.environ.get("TASK_DONE_CMD") else ""))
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
        emit("SessionStart", f"Your context was compacted. {hm(left_s())} left. Re-read the brief "
                             f"({os.environ.get('TASK_INSTRUCTION')}) and your own notes before continuing.")


if __name__ == "__main__":
    main()
