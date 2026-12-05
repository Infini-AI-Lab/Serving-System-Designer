#!/usr/bin/env python3
"""`main_only.py <hooks.py> <event>`: pass a hook event to that hooks.py only when it comes from the main session.

Claude Code has a separate SubagentStop event. dsh fires Stop from the agent loop every agent shares, and Codex runs
hooks on its subagent threads, so without this a finish gate would answer a finished subagent with "the engagement is
not over" and hold it open until the deadline, and a subagent's tool call could use up a checkpoint meant for the main
session. The adapter's activity.py writes the main session's id as soon as the CLI announces it. Shared by every agent
(agents/_lib is in each image), so the hooks file is an argument."""
import json
import os
import subprocess
import sys
from pathlib import Path

# `--subagent-tool-use` forwards subagent PreToolUse events as well, tagging `agent_id` with the child session id to
# match Claude Code's payload format so hooks.py can enforce subagent-specific guards (such as read-only plan state and
# benchmark lease checks). Stop and compaction events remain restricted to the main session.
forward = "--subagent-tool-use" in sys.argv
argv = [a for a in sys.argv[1:] if a != "--subagent-tool-use"]
hooks, event = argv[0], argv[1]
raw = sys.stdin.read()
try:
    main = Path(os.environ["AGENT_LOGS"], "main-session-id").read_text().strip()
except (KeyError, OSError):
    main = ""
try:
    payload = json.loads(raw)
    session = payload.get("session_id")
except (ValueError, AttributeError):
    payload = {}
    session = None
# Codex 0.164 also identifies child threads by agent_id while session_id stays the parent's. Their Stop and
# compaction events must not run the main session's finish gate or rewrite its context state.
if payload.get("agent_id") and event in ("stop", "session-start", "pre-compact", "post-compact"):
    sys.exit(0)
if main and session and session != main:
    if not (forward and event == "pre-tool-use"):
        sys.exit(0)
    payload = json.loads(raw)
    payload.setdefault("agent_id", session)
    raw = json.dumps(payload)
sys.exit(subprocess.run([sys.executable, hooks, event], input=raw, text=True).returncode)
