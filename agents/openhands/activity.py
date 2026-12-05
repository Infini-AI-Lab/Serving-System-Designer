#!/usr/bin/env python3
"""Turn the OpenHands CLI's headless output (stdin) into $AGENT_LOGS/transcript.jsonl (its JSON events) and one
readable line per event on stdout, which the harness appends to $AGENT_LOGS/activity.log for the runner to show.

The stream mixes JSONL events with rendered panels, so non-JSON lines are dropped. Events look like
  {"action": {"command": "...", "kind": "TerminalAction"}, "thought": "...", "tool_name": "terminal"}
  {"action": {"message": "...", "kind": "FinishAction"}}          <- the agent's own "I am done" signal
  {"llm_message": {...}, "kind": "MessageEvent"}
A FinishAction is also written to $AGENT_LOGS/finish-intent.txt: OpenHands says it is done in its own vocabulary,
and the harness relays that to the environment's finish command."""
import json
import os
import sys

LOGS = os.environ["AGENT_LOGS"]
RAW = open(os.path.join(LOGS, "transcript.jsonl"), "a", buffering=1)


def text_of(message):
    """The text of an llm_message, whose content is a list of blocks."""
    if isinstance(message, str):
        return message
    if isinstance(message, dict):
        content = message.get("content")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            return " ".join(b.get("text", "") for b in content if isinstance(b, dict))
    return ""


def line(event):
    action = event.get("action")
    if isinstance(action, dict):
        kind = action.get("kind", "")
        tool = event.get("tool_name") or kind
        # The file editor also uses a "command" field (create / str_replace / view), so the tool decides the label.
        if action.get("path") or action.get("file_path"):
            what = action.get("command") or ""
            return f"tool {tool}: {what} " .rstrip() + " " + str(action.get("path") or action["file_path"])[:200]
        if action.get("command") and tool in ("terminal", "bash", "TerminalAction", "execute_bash"):
            return "tool bash: " + " ".join(str(action["command"]).split())[:200]
        if action.get("command"):
            return f"tool {tool}: " + " ".join(str(action["command"]).split())[:200]
        if kind == "FinishAction":
            message = str(action.get("message", "")).strip()
            with open(os.path.join(LOGS, "finish-intent.txt"), "w") as f:      # read by run.sh after the turn
                f.write(message)
            return "agent declared the task finished: " + " ".join(message.split())[:300]
        if kind:
            return f"tool {event.get('tool_name') or kind}"
    body = text_of(event.get("llm_message")).strip()
    if body and event.get("source") != "user":
        return "agent: " + " ".join(body.split())[:300]
    thought = str(event.get("thought") or "").strip()
    if thought:
        return "agent: " + " ".join(thought.split())[:300]
    return None


for raw in sys.stdin:
    try:
        event = json.loads(raw)
    except ValueError:
        continue
    RAW.write(raw if raw.endswith("\n") else raw + "\n")
    rendered = line(event)
    if rendered:
        print(rendered, flush=True)
