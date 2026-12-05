#!/usr/bin/env python3
"""Turn Claude Code's stream-json (stdin) into $AGENT_LOGS/transcript.jsonl (raw) and one readable line per event on
stdout, which the harness appends to $AGENT_LOGS/activity.log for the runner to show as progress.

With MEMORY_TRACE_DIR naming a method's memory_trace module (S800: its serving-plan skill; the driver sets it from
method.json), the documentation-effort tracker sees every event too."""
import fcntl
import json
import os
import sys
from pathlib import Path

RAW = Path(os.environ["AGENT_LOGS"]) / "transcript.jsonl"
EFFORT = None
try:
    if not os.environ.get("MEMORY_TRACE_DIR"):
        raise ImportError("no memory trace for this method")
    sys.path.insert(0, os.environ["MEMORY_TRACE_DIR"])
    from memory_trace import DocumentationTracker, append_event, append_text
    EFFORT = DocumentationTracker(os.environ["AGENT_LOGS"])
except Exception:  # noqa: BLE001  telemetry never stops the agent's output: a broken tracker ended every session through the pipe
    EFFORT = None

    def append_text(path, text):
        """The transcript's append lock, shared with any other writer of it, so lines cannot mix."""
        with open(path, "a") as stream:
            fcntl.flock(stream, fcntl.LOCK_EX)
            stream.write(text)
            stream.flush()


def lines(event):
    kind = event.get("type")
    child = event.get("parent_tool_use_id")
    who = f"[{event.get('subagent_type') or 'subagent'}:{event.get('agent_id') or child}] " if child else ""
    if kind == "assistant":
        for block in event.get("message", {}).get("content", []):
            if block.get("type") == "text" and block.get("text", "").strip():
                yield "agent: " + who + block["text"].strip().replace("\n", " ")[:300]
            elif block.get("type") == "tool_use":
                inp = block.get("input", {})
                detail = inp.get("command") or inp.get("file_path") or inp.get("pattern") or json.dumps(inp)
                yield f"tool {block.get('name')}: " + who + " ".join(str(detail).split())[:200]
    elif kind == "user" and "hook" in json.dumps(event)[:2000].lower():
        yield "hook feedback delivered"
    elif kind == "result":
        # `subtype` remains "success" even when `is_error` is true (for example, on HTTP 403/401 errors).
        # Record the failure in session-error.txt so the outer harness loop can classify unrecoverable errors
        # instead of treating the exit as a clean completion.
        cost = f"turns {event.get('num_turns')}, cost ${event.get('total_cost_usd')}"
        if event.get("is_error"):
            detail = " ".join(str(event.get("result", "")).split())[:300]
            if not child:
                with open(os.path.join(os.environ["AGENT_LOGS"], "session-error.txt"), "w") as f:
                    f.write(detail)
            yield f"agent session FAILED: {who}{detail} ({cost})"
        else:
            yield f"agent session ended: {event.get('subtype')}, {cost}"


for raw in sys.stdin:
    append_text(RAW, raw if raw.endswith('\n') else raw + '\n')
    try:
        event = json.loads(raw)
    except ValueError:
        continue
    if EFFORT is not None:
        try:
            EFFORT.observe(event)
            note = EFFORT.warning()
            if note:
                append_event(Path(os.environ["AGENT_LOGS"]) / "memory-changes.jsonl",
                             {"type": "documentation_budget", "timestamp": EFFORT.data['updated_at'], "reason": note})
        except (OSError, TypeError, ValueError):
            pass                # telemetry never interrupts the model's serving work
    for text in lines(event):
        print(text, flush=True)
