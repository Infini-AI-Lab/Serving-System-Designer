#!/usr/bin/env python3
"""Turn Claude Code's stream-json (stdin) into $AGENT_LOGS/transcript.jsonl (raw) and one readable line per event on
stdout, which the harness appends to $AGENT_LOGS/activity.log for the runner to show as progress."""
import json
import os
import sys

RAW = open(os.path.join(os.environ["AGENT_LOGS"], "transcript.jsonl"), "a", buffering=1)


def lines(event):
    kind = event.get("type")
    if kind == "assistant":
        for block in event.get("message", {}).get("content", []):
            if block.get("type") == "text" and block.get("text", "").strip():
                yield "agent: " + block["text"].strip().replace("\n", " ")[:300]
            elif block.get("type") == "tool_use":
                inp = block.get("input", {})
                detail = inp.get("command") or inp.get("file_path") or inp.get("pattern") or json.dumps(inp)
                yield f"tool {block.get('name')}: " + " ".join(str(detail).split())[:200]
    elif kind == "user" and "hook" in json.dumps(event)[:2000].lower():
        yield "hook feedback delivered"
    elif kind == "result":
        # `subtype` remains "success" even when `is_error` is true (for example, on HTTP 403/401 errors).
        # Record the failure in session-error.txt so the outer harness loop can classify unrecoverable errors
        # instead of treating the exit as a clean completion.
        cost = f"turns {event.get('num_turns')}, cost ${event.get('total_cost_usd')}"
        if event.get("is_error"):
            detail = " ".join(str(event.get("result", "")).split())[:300]
            with open(os.path.join(os.environ["AGENT_LOGS"], "session-error.txt"), "w") as f:
                f.write(detail)
            yield f"agent session FAILED: {detail} ({cost})"
        else:
            yield f"agent session ended: {event.get('subtype')}, {cost}"


for raw in sys.stdin:
    RAW.write(raw)
    try:
        event = json.loads(raw)
    except ValueError:
        continue
    for text in lines(event):
        print(text, flush=True)
