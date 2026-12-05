#!/usr/bin/env python3
"""Turn `codex exec --json` (stdin) into $AGENT_LOGS/transcript.jsonl (raw) and one readable line per event on stdout,
which the harness appends to $AGENT_LOGS/activity.log for the runner to show as progress."""
import json
import os
import re
import sys

LOGS = os.environ["AGENT_LOGS"]
RAW = open(os.path.join(LOGS, "transcript.jsonl"), "a", buffering=1)
SHELL = re.compile(r"^/bin/(?:ba)?sh -l?c '(.*)'$", re.S)
NOTICE = ("--dangerously-bypass-hook-trust", "Model metadata for")   # the setup we chose, not a failure


def failed(detail):
    detail = " ".join(str(detail).split())[:300]
    with open(os.path.join(LOGS, "session-error.txt"), "w") as f:     # the harness decides from this whether to retry
        f.write(detail)
    return f"agent session FAILED: {detail}"


def tool(item):
    kind = item.get("type")
    if kind == "command_execution":
        command = str(item.get("command", ""))
        found = SHELL.match(command)
        return "shell", found.group(1) if found else command
    if kind == "file_change":
        return "edit", ", ".join(str(c.get("path")) for c in item.get("changes") or [])
    if kind in ("mcp_tool_call", "collab_tool_call", "web_search"):
        return kind, item.get("tool") or item.get("query") or json.dumps(item)
    return None


def lines(event):
    kind = event.get("type")
    item = event.get("item") or {}
    if kind == "thread.started":
        with open(os.path.join(LOGS, "main-session-id"), "w") as f:   # main_only.py and `exec resume` read this
            f.write(str(event.get("thread_id", "")))
    elif kind == "item.started" and item.get("type") == "command_execution" or \
            kind == "item.completed" and item.get("type") not in (None, "command_execution") and tool(item):
        name, detail = tool(item)
        yield f"tool {name}: " + " ".join(str(detail).split())[:200]
    elif kind == "item.completed" and item.get("type") == "agent_message" and str(item.get("text", "")).strip():
        yield "agent: " + item["text"].strip().replace("\n", " ")[:300]
    elif kind == "item.completed" and item.get("type") == "error" \
            and not any(n in str(item.get("message")) for n in NOTICE):
        yield "agent note: " + " ".join(str(item.get("message")).split())[:300]
    elif kind == "turn.completed":
        usage = event.get("usage") or {}
        yield (f"agent session ended: completed, input {usage.get('input_tokens')}, "
               f"cached {usage.get('cached_input_tokens')}, output {usage.get('output_tokens')}")
    elif kind == "turn.failed":
        yield failed((event.get("error") or {}).get("message", event))
    elif kind == "error":
        yield failed(event.get("message", event))


for raw in sys.stdin:
    RAW.write(raw)
    try:
        event = json.loads(raw)
    except ValueError:
        continue
    for text in lines(event):
        print(text, flush=True)
