#!/usr/bin/env python3
"""Turn `dsh --profile headless --json` (stdin) into $AGENT_LOGS/transcript.jsonl (raw) and one readable line per event on
stdout, which the harness appends to $AGENT_LOGS/activity.log for the runner to show as progress.

Shared by every agent on dsh (agents/_lib is in each image). With MEMORY_TRACE_DIR naming S800's serving-plan skill, the
documentation-effort tracker sees dsh's tool calls too, translated into the shape it reads (Claude Code's), as it does
on Claude Code."""
import datetime
import fcntl
import json
import os
import sys

LOGS = os.environ["AGENT_LOGS"]
RAW = os.path.join(LOGS, "transcript.jsonl")
usage = {"steps": 0, "input": 0, "cached": 0, "output": 0}
# The context the last model call carried, and how many compactions there have been, for the hooks: dsh runs no compaction
# hook and gives hooks no readable transcript (transcript_path is always ''), so without this a hook can neither re-push the
# plan after a compaction nor see the context grow. A compaction shows as the context falling by half or more.
CONTEXT = os.path.join(LOGS, "context.json")
# Only a sufficiently full context can undergo compaction: 100k tokens on a 1M window, scaled proportionally to 40% of
# smaller context windows where dsh compacts below 100k.
try:
    WINDOW = int(json.loads(os.environ.get("AGENT_CONFIG") or "{}").get("context_window") or 0)
except (ValueError, TypeError, AttributeError):
    WINDOW = 0
COMPACTED_FROM = min(100_000, int(0.4 * WINDOW)) if WINDOW else 100_000
try:
    context = json.load(open(CONTEXT))
except (OSError, ValueError):
    context = {"tokens": 0, "compactions": 0}
TRACKER = None
if os.environ.get("MEMORY_TRACE_DIR"):
    try:
        sys.path.insert(0, os.environ["MEMORY_TRACE_DIR"])
        from memory_trace import DocumentationTracker, append_event
        TRACKER = DocumentationTracker(LOGS)
    except Exception:  # noqa: BLE001  telemetry never stops the agent's output
        TRACKER = None


def append_raw(text):
    """The transcript is shared with the memory trace's writer: hold the same append lock, so lines cannot mix."""
    with open(RAW, "a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        stream.write(text if text.endswith("\n") else text + "\n")
        stream.flush()


def failed(detail):
    detail = " ".join(str(detail).split())[:300]
    with open(os.path.join(LOGS, "session-error.txt"), "w") as f:      # the harness decides from this whether to retry
        f.write(detail)
    return f"agent session FAILED: {detail}"


def lines(event):
    kind = event.get("type")
    if kind == "session":
        with open(os.path.join(LOGS, "main-session-id"), "w") as f:    # main_only.py and --session-id read this
            f.write(str(event.get("sessionId", "")))
    elif kind == "text" and str(event.get("text", "")).strip():
        yield "agent: " + event["text"].strip().replace("\n", " ")[:300]
    elif kind == "tool_call":
        inp = event.get("input") or {}
        detail = inp.get("command") or inp.get("file_path") or inp.get("pattern") or inp.get("description") \
            or json.dumps(inp)
        yield f"tool {event.get('tool')}: " + " ".join(str(detail).split())[:200]
    elif kind == "status" and event.get("phase") == "step_end":
        step = event.get("usage") or {}
        usage["steps"] += 1
        usage["input"] += step.get("inputTokens") or 0
        usage["cached"] += step.get("cacheReadTokens") or 0
        usage["output"] += step.get("outputTokens") or 0
        tokens = (step.get("inputTokens") or 0) + (step.get("cacheReadTokens") or 0)
        if tokens:                                  # a failed call reports nothing, and is not a compaction
            if context.get("tokens", 0) > COMPACTED_FROM and tokens < 0.5 * context["tokens"]:
                context["compactions"] = context.get("compactions", 0) + 1
                context["compacted_t"] = datetime.datetime.now(datetime.timezone.utc).timestamp()
            context.update(tokens=tokens, t=datetime.datetime.now(datetime.timezone.utc).timestamp())
            try:
                with open(CONTEXT + ".tmp", "w") as f:
                    json.dump(context, f)
                os.replace(CONTEXT + ".tmp", CONTEXT)
            except OSError:
                pass
    elif kind == "status" and event.get("phase") == "turn_end":
        reason = event.get("reason") or {}
        tally = (f"steps {usage['steps']}, input {usage['input']}, cached {usage['cached']}, "
                 f"output {usage['output']}")
        if reason.get("kind") == "error":
            yield failed((reason.get("error") or {}).get("message", reason)) + f" ({tally})"
        else:
            yield f"agent session ended: {reason.get('kind')}, {tally}"
    elif kind == "error":
        yield failed(event.get("message", event))


def as_claude(event):
    """The tracker's view of a dsh event: a tool call as an assistant tool_use, its result as a user tool_result."""
    now = datetime.datetime.now(datetime.timezone.utc).isoformat()
    call = event.get("callId")
    if event.get("type") == "tool_call" and call and event.get("tool") == "bash":
        return {"type": "assistant", "timestamp": now, "message": {"id": call, "content": [
            {"type": "tool_use", "id": call, "input": {"command": (event.get("input") or {}).get("command", "")}}]}}
    if event.get("type") == "tool_result" and call:
        return {"type": "user", "timestamp": now, "message": {"content": [{"type": "tool_result", "tool_use_id": call}]}}
    return None


for raw in sys.stdin:
    append_raw(raw)
    try:
        event = json.loads(raw)
    except ValueError:
        continue
    if TRACKER is not None:
        try:
            seen = as_claude(event)
            if seen:
                TRACKER.observe(seen)
                note = TRACKER.warning()
                if note:
                    append_event(os.path.join(LOGS, "memory-changes.jsonl"),
                                 {"type": "documentation_budget", "timestamp": TRACKER.data["updated_at"], "reason": note})
        except (OSError, TypeError, ValueError):
            pass
    for text in lines(event):
        print(text, flush=True)
