#!/usr/bin/env python3
"""Turn opencode's `run --format json` events (stdin) into $AGENT_LOGS/transcript.jsonl (raw) and one readable line
per event on stdout, which the runner shows as progress."""
import json
import os
import sys

RAW = open(os.path.join(os.environ["AGENT_LOGS"], "transcript.jsonl"), "a", buffering=1)


def line(event):
    kind = event.get("type")
    part = event.get("part") or {}
    if kind == "tool_use":
        state = part.get("state") or {}
        inp = state.get("input") or {}
        detail = inp.get("command") or inp.get("filePath") or inp.get("pattern") or json.dumps(inp)
        return f"tool {part.get('tool')}: " + " ".join(str(detail).split())[:200]
    if kind in ("text", "message") and part.get("text", "").strip():
        return "agent: " + part["text"].strip().replace("\n", " ")[:300]
    if kind == "error":
        return "error: " + json.dumps(event)[:300]
    return None


for raw in sys.stdin:
    RAW.write(raw)
    try:
        event = json.loads(raw)
    except ValueError:
        continue
    text = line(event)
    if text:
        print(text, flush=True)
