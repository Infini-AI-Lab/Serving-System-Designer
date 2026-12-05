#!/usr/bin/env python3
"""Hooks for the baseline arm: they state the clock and keep the session open until the deadline or `finish`. They
refuse nothing and advise nothing.
  hooks.py settings        print the --settings JSON that registers the hooks below
  hooks.py stop            Stop: allow once TASK_DONE_CMD succeeds or the deadline has passed; otherwise say the time left
  hooks.py post-tool-use   PostToolUse: time checkpoints as additional context
  hooks.py session-start   SessionStart after a compaction: the time left and where the brief is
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


def left_s():
    return float(os.environ.get("TASK_DEADLINE", time.time())) - time.time()


def hm(seconds):
    seconds = max(0, int(seconds))
    h, m = divmod(seconds // 60, 60)
    return f"{h}h{m:02d}m" if h else f"{m}m{seconds % 60:02d}s"


def finished():
    cmd = os.environ.get("TASK_DONE_CMD")
    if not cmd:
        return False
    try:
        return subprocess.run(shlex.split(cmd), capture_output=True, timeout=60).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def state():
    try:
        return json.loads(STATE.read_text())
    except (OSError, ValueError):
        return {"checkpoints": []}


def save(st):
    STATE.write_text(json.dumps(st))


def checkpoint_notes(st):
    """The clock, as facts: the last hour's marks and each elapsed hour."""
    out, left = [], left_s()
    if "start" not in st:                  # marks already behind us when the session starts are not news
        st["checkpoints"] += [f"left-{m}" for m in CHECKPOINTS_MIN if left <= m * 60]
    for m in CHECKPOINTS_MIN:
        if left <= m * 60 and f"left-{m}" not in st["checkpoints"]:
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
        hook = lambda m: {"type": "command", "command": f"python3 {HERE / 'hooks.py'} {m}", "timeout": 120}  # noqa: E731
        print(json.dumps({"hooks": {
            "Stop": [{"hooks": [hook("stop")]}],
            "PostToolUse": [{"matcher": "*", "hooks": [hook("post-tool-use")]}],
            "SessionStart": [{"matcher": "compact", "hooks": [hook("session-start")]}],
        }}))
        return
    try:
        payload = json.load(sys.stdin)
    except ValueError:
        payload = {}
    del payload
    st = state()
    if mode == "stop":
        if finished() or left_s() <= 60:
            return                                              # allow the stop
        st["blocks"] = st.get("blocks", 0) + 1
        save(st)
        print(json.dumps({"decision": "block", "reason":
                          f"The engagement is open: {hm(left_s())} left. It ends at the deadline, or when you run `finish` "
                          f"as {os.environ.get('TASK_INSTRUCTION', 'the brief')} describes."}))
    elif mode == "post-tool-use":
        parts = checkpoint_notes(st)
        save(st)
        if parts:
            emit("PostToolUse", "\n".join(parts))
    elif mode == "session-start":
        save(st)
        emit("SessionStart", f"Your context was compacted. {hm(left_s())} left. The brief is "
                             f"{os.environ.get('TASK_INSTRUCTION')}; your files under /workspace are as you left them.")


if __name__ == "__main__":
    main()
