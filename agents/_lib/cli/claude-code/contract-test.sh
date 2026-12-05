#!/bin/bash
# The contract between the harness and Claude Code, checked end to end against the real CLI and a scripted model
# (agents/_lib/fake_anthropic.py). Everything the hooks, the driver and the activity filter assume of the CLI is asked of
# it here, so a new version is checked by running this, not by reading its changelog:
#   - the tools the harness names exist (Bash, Read, Edit, Write, Skill, the subagent tool);
#   - PreToolUse: the payload's fields, and a deny whose reason reaches the model;
#   - PostToolUse: the payload's fields, and additionalContext that reaches the model;
#   - a subagent's tool calls carry agent_id and agent_type, the main agent's do not; SubagentStop names the subagent
#     and carries its last message;
#   - Stop: {"decision": "block", "reason"} continues the session with the reason, and a second stop ends it;
#   - the always-on file and a skill's body reach the model;
#   - the stream-json events the activity filter reads (init, tool calls, the result with its cost).
# Not covered: the compaction hooks (PreCompact, PostCompact, SessionStart after a compaction), which need a full context.
# No API is called and no key is used. Run it in an image that has the Claude Code to check, as root, never on a host:
#   docker run --rm --network none --add-host openrouter.ai.test:127.0.0.1 -v $PWD/agents:/agents:ro \
#     --entrypoint bash <image> /agents/_lib/cli/claude-code/contract-test.sh
# upgrade-check.sh runs it, with the other real-CLI tests, on any version.
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); LIB="$HERE/../.."
W=$(mktemp -d); PORT=18774
mkdir -p "$W/logs" "$W/work" "$W/claude/agents" "$W/claude/skills/probe"
printf -- '---\nname: probe\ndescription: A probe skill.\n---\nPROBE-SKILL-BODY\n' > "$W/claude/skills/probe/SKILL.md"
echo "ALWAYS-ON-MARKER: the always-on page." > "$W/claude/CLAUDE.md"
printf -- '---\nname: helper\ndescription: A helper for the contract test.\ntools: Bash\n---\nHELPER-PAGE: run what you are asked.\n' > "$W/claude/agents/helper.md"
# The hook: records every payload, and answers as S800's hooks do.
cat > "$W/hook.py" <<'PY'
import json, os, sys
mode, log = sys.argv[1], os.environ["CONTRACT_LOG"]
try:
    payload = json.load(sys.stdin)
except ValueError:
    payload = {}
with open(log, "a") as f:
    f.write(json.dumps({"mode": mode, "payload": payload}) + "\n")
command = str((payload.get("tool_input") or {}).get("command") or "")
if mode == "pre-tool-use" and "DENY-ME" in command:
    print(json.dumps({"hookSpecificOutput": {"hookEventName": "PreToolUse", "permissionDecision": "deny",
                                             "permissionDecisionReason": "CONTRACT-DENY-REASON"}}))
elif mode == "post-tool-use" and "NOTE-ME" in command:
    print(json.dumps({"hookSpecificOutput": {"hookEventName": "PostToolUse", "additionalContext": "CONTRACT-NOTE"}}))
elif mode == "stop":
    flag = log + ".stopped"
    if not os.path.exists(flag):
        open(flag, "w").close()
        print(json.dumps({"decision": "block", "reason": "CONTRACT-STOP-REASON"}))
PY
python3 - "$W" <<'PY'
import json, sys
w = sys.argv[1]
hook = lambda m: {"type": "command", "command": f"python3 {w}/hook.py {m}", "timeout": 60}
json.dump({"hooks": {"Stop": [{"hooks": [hook("stop")]}],
                     "PreToolUse": [{"matcher": "*", "hooks": [hook("pre-tool-use")]}],
                     "PostToolUse": [{"matcher": "*", "hooks": [hook("post-tool-use")]}],
                     "SubagentStop": [{"hooks": [hook("subagent-stop")]}]}}, open(f"{w}/settings.json", "w"))
json.dump({"main": [[{"name": "Bash", "input": {"command": "echo DENY-ME", "description": "denied"}}],
                    [{"name": "Bash", "input": {"command": "echo NOTE-ME", "description": "noted"}}],
                    [{"name": "Skill", "input": {"skill": "probe"}}],
                    [{"name": "Agent", "input": {"subagent_type": "helper", "description": "help", "prompt": "run it"}}],
                    "MAIN-DONE"],
           "sub": [[{"name": "Bash", "input": {"command": "echo SUB-CALL", "description": "sub"}}], "SUB-DONE"]},
          open(f"{w}/script.json", "w"))
PY
python3 "$LIB/fake_anthropic.py" $PORT "$W/script.json" & FAKE=$!
trap 'kill $FAKE 2> /dev/null; rm -rf "$W"' EXIT
sleep 1
(
  source "$LIB/harness.sh"; source "$HERE/driver.sh"
  MODEL=claude-opus-5-5
  export AGENT_LOGS="$W/logs" AGENT_API_KEY=stub-not-a-key BASE_URL="http://openrouter.ai.test:$PORT" MODEL EFFORT=max \
    AGENT_CONFIG='{"model": "'$MODEL'", "base_url": "http://openrouter.ai.test:'$PORT'"}' CONTRACT_LOG="$W/hooks.jsonl"
  export CLAUDE_CONFIG_DIR="$W/claude" HOME="$W"
  driver_configure
  cd "$W/work" && timeout 300 claude -p --output-format stream-json --verbose --permission-mode bypassPermissions \
    --effort "$EFFORT" --max-budget-usd 1000000 --max-turns 20 --settings "$W/settings.json" "start" \
    < /dev/null > "$W/out.jsonl" 2> "$W/err.log"
  echo "$?" > "$W/exit"
  echo "claude exited $(cat "$W/exit") ($(claude --version 2> /dev/null))"
)
AGENT_LOGS="$W/logs" python3 "$HERE/activity.py" < "$W/out.jsonl" > "$W/activity.log" 2> "$W/activity.err"
python3 - "$W" <<'PY'
import json, os, sys
w = sys.argv[1]
read = lambda name: [json.loads(l) for l in open(f"{w}/{name}") if l.strip().startswith("{")] if os.path.exists(f"{w}/{name}") else []
reqs, hooks, events = read("script.json.requests.jsonl"), read("hooks.jsonl"), read("out.jsonl")
text = lambda r: json.dumps(r.get("system")) + json.dumps(r.get("messages"))
main = [r for r in reqs if any(t.get("name") == "Skill" for t in r.get("tools") or [])]
sub = [r for r in reqs if "HELPER-PAGE" in json.dumps(r.get("system"))]
checks = []
def check(name, ok, detail=""):
    checks.append((name, bool(ok), detail))

names = sorted({t.get("name") for r in main for t in r.get("tools") or []})
for want in ("Bash", "Read", "Edit", "Write", "Skill"):
    check(f"the {want} tool exists", want in names, f"tools: {names}")
check("a subagent tool exists (Agent or Task)", {"Agent", "Task"} & set(names), f"tools: {names}")
check("the always-on file reaches the main agent", main and "ALWAYS-ON-MARKER" in text(main[0]))
by = lambda mode: [h["payload"] for h in hooks if h["mode"] == mode]
pre, post, stop, substop = by("pre-tool-use"), by("post-tool-use"), by("stop"), by("subagent-stop")
bash_pre = [p for p in pre if p.get("tool_name") == "Bash"]
check("PreToolUse names the tool and its input", bash_pre and all(isinstance(p.get("tool_input"), dict) and p["tool_input"].get("command") for p in bash_pre),
      f"keys: {sorted(pre[0]) if pre else None}")
check("a PreToolUse deny reaches the model with its reason", any("CONTRACT-DENY-REASON" in text(r) for r in main))
check("a denied call does not run", not any("DENY-ME" in json.dumps(p.get("tool_input")) for p in post))
noted = [p for p in post if "NOTE-ME" in json.dumps(p.get("tool_input"))]
check("PostToolUse carries the tool, its input and its response", noted and "tool_response" in noted[0] and noted[0].get("tool_name") == "Bash",
      f"keys: {sorted(post[0]) if post else None}")
check("PostToolUse additionalContext reaches the model", any("CONTRACT-NOTE" in text(r) for r in main))
check("a hook payload names the transcript", all(p.get("transcript_path") for p in pre[:1] + stop[:1]), f"keys: {sorted(pre[0]) if pre else None}")
check("a skill's body reaches the model", any("PROBE-SKILL-BODY" in text(r) for r in main))
sub_pre = [p for p in pre if "SUB-CALL" in json.dumps(p.get("tool_input"))]
check("a subagent's tool call carries agent_id and agent_type", sub_pre and sub_pre[0].get("agent_id") and sub_pre[0].get("agent_type") == "helper",
      f"payload: { {k: sub_pre[0].get(k) for k in ('agent_id', 'agent_type')} if sub_pre else None}")
check("the main agent's tool calls carry no agent_id", all(not p.get("agent_id") for p in pre if "SUB-CALL" not in json.dumps(p.get("tool_input"))))
sub_call = [p for p in pre if p.get("tool_name") in ("Agent", "Task")]
check("the subagent call names its role (subagent_type)", sub_call and (sub_call[0].get("tool_input") or {}).get("subagent_type") == "helper")
check("the subagent runs from its role page", bool(sub))
check("SubagentStop names the subagent and carries its last message",
      substop and substop[0].get("agent_type") == "helper" and "SUB-DONE" in str(substop[0].get("last_assistant_message")),
      f"keys: {sorted(substop[0]) if substop else None}")
check("the subagent's result reaches the main agent", any("SUB-DONE" in text(r) for r in main))
# A third Stop is the turn that follows a background subagent's completion notice: the session goes on after an allowed stop
# while a subagent runs.
check("Stop fires at each end of turn, and says when it follows a block (stop_hook_active)",
      len(stop) >= 2 and not stop[0].get("stop_hook_active") and stop[1].get("stop_hook_active") is True,
      f"{len(stop)} Stop events: {[(p.get('stop_hook_active'), p.get('agent_id'), str(p.get('last_assistant_message'))[:20]) for p in stop]}")
check("a Stop block continues the session with its reason", any("CONTRACT-STOP-REASON" in text(r) for r in main))
code = open(f"{w}/exit").read().strip() if os.path.exists(f"{w}/exit") else "?"
check("the session ends with exit code 0 once the stop is allowed", code == "0", f"exit {code}")
init = next((e for e in events if e.get("type") == "system" and e.get("subtype") == "init"), {})
result = next((e for e in reversed(events) if e.get("type") == "result"), {})
check("the stream opens with an init event that has a session id", init.get("session_id"))
check("the stream ends with a result that has its cost and turns", "total_cost_usd" in result and "num_turns" in result and result.get("is_error") is False,
      f"keys: {sorted(result)}")
lines = open(f"{w}/activity.log").read().splitlines() if os.path.exists(f"{w}/activity.log") else []
check("the activity filter reads the tool calls from the stream", sum(1 for l in lines if l.startswith("tool ")) >= 3,
      f"{sum(1 for l in lines if l.startswith('tool '))} tool lines")
bad = [(n, d) for n, ok, d in checks if not ok]
for n, ok, d in checks:
    print(f"  {'ok  ' if ok else 'FAIL'} {n}" + (f"  [{d}]" if d and not ok else ""))
print(f"  the main agent's tools: {', '.join(names)}")
print(f"ok: Claude Code keeps the harness's contract ({len(checks)} checks)" if not bad else f"FAIL: {len(bad)} of {len(checks)} checks")
sys.exit(1 if bad else 0)
PY
