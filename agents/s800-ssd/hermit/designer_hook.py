#!/usr/bin/env python3
"""Remind an outer-loop designer session to file an initial offer promptly when the main agent is blocked or nearly
blocked waiting on catalog offers.

Claude Code invokes this after each designer tool call via `PostToolUse` (`builder.role_session`), and Codex invokes it
after each `explore` command (`explore` `designer_reminder`, `--text`). Reads `S800_AGENT_WAITS` (`builder.agent_waits`)
and `explore/memory.json`, emitting a reminder only when:
  - the main agent is waiting (or about to wait) on the outer loop and the wait record was updated within `FRESH_S`;
  - no offer has been filed since the wait began (or since this designer session started, if later);
  - at least `REMIND_S` seconds have elapsed since the previous reminder.

Errors are suppressed so hook execution never interrupts a designer tool call.
"""
import json
import os
import sys
import time
from pathlib import Path

REMIND_S = 300.0            # a designer is reminded at most this often while the agent waits on the outer loop
FRESH_S = 900.0             # a wait the stream read longer ago than this is not acted on: the stream stopped reading


def read(path, default):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError, TypeError):
        return default


def reminder(now=None):
    """The reminder to give now, or ""."""
    now = float(now or time.time())
    waits = read(os.environ.get("S800_AGENT_WAITS") or "", {})
    if not isinstance(waits, dict) or not waits.get("waiting") or now - float(waits.get("t") or 0) > FRESH_S:
        return ""
    t0 = float(os.environ.get("S800_DESIGNER_T0") or now)
    began = float(waits.get("since") or now)
    since = max(t0, began)
    mem = read(Path(os.environ.get("TASK_WORKDIR") or "/workspace") / "explore" / "memory.json", {})
    if any(isinstance(o, dict) and float(o.get("t") or 0) >= since for o in (mem.get("offers") or []) if isinstance(mem, dict)):
        return ""
    state_path = os.environ.get("S800_DESIGNER_STATE") or ""
    state = read(state_path, {}) if state_path else {}
    last = float(state.get("last") or 0)
    due = last + REMIND_S if last else (since if began > t0 + 60 else t0 + REMIND_S)
    if now < due:
        return ""
    n = int(state.get("n") or 0) + 1
    if state_path:
        try:
            Path(state_path).write_text(json.dumps({"last": now, "n": n}) + "\n")
        except OSError:
            pass
    waited = (now - began) / 60
    ran = isinstance(mem, dict) and any(isinstance(m, dict) and m.get("gate") == 1 for m in mem.get("measurements") or [])
    return ((f"Reminder {n}: " if n > 1 else "")
            + f"the main agent {'waits' if waits.get('blocked') else 'is about to wait'} on the outer loop"
            + (f" ({waited:.0f} min so far)" if waited >= 1 else "") + f": {waits.get('why') or 'no offer it can take fits what binds'}. "
            "File the best offer you have worked through now (`explore offer`, with its sources and quick check; `--answers A<k>` "
            "for an ask" + ("" if ran else "; no run is measured yet, so `--from boot` cites the engine's boot log: do not wait for "
                             "the first run") + "), then go on with the next: a further offer can refine it, and the agent takes this one "
            "while you work. An offer reaches the agent within a minute of filing.")


def main():
    if "--text" in sys.argv[1:]:
        said = reminder()
        if said:
            print(said)
        return
    try:
        sys.stdin.read()
    except (OSError, ValueError):
        pass
    said = reminder()
    if said:
        print(json.dumps({"hookSpecificOutput": {"hookEventName": "PostToolUse", "additionalContext": said}}))


if __name__ == "__main__":
    try:
        main()
    except Exception:  # noqa: BLE001  never the reason a tool call fails
        pass
