#!/bin/bash
# Drive run.sh against a stub `claude` on the host: no model, no sandbox, seconds. It checks the property that a
# single invocation cannot give you -- the harness owns the deadline. A CLI that exits early, for any reason, must be
# restarted while time remains and the task is not finished.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(mktemp -d)"; trap 'rm -rf "$ROOT"' EXIT
# run.sh writes skills and CLAUDE.md under $HOME/.claude; isolate HOME so running this test does not modify the
# caller's user-level configuration.
export HOME="$ROOT/home"; mkdir -p "$HOME"
mkdir -p "$ROOT/bin" "$ROOT/logs" "$ROOT/workspace"
echo "the brief" > "$ROOT/instruction.md"

# Stub CLI that records each invocation and exits immediately to test unexpected early-exit recovery.
cat > "$ROOT/bin/claude" <<STUB
#!/bin/bash
echo "\$@" >> "$ROOT/logs/invocations.txt"
echo "\${BASH_DEFAULT_TIMEOUT_MS:-unset} \${BASH_MAX_TIMEOUT_MS:-unset}" > "$ROOT/logs/bash-limits.txt"
cat > /dev/null
exit \${STUB_EXIT:-0}
STUB
chmod +x "$ROOT/bin/claude"

run_harness() {   # $1: seconds of budget; env STUB_EXIT sets the stub's exit code
  rm -f "$ROOT/logs/invocations.txt" "$ROOT/logs/harness.log"
  PATH="$ROOT/bin:$PATH" \
  TASK_INSTRUCTION="$ROOT/instruction.md" TASK_WORKDIR="$ROOT/workspace" \
  TASK_DEADLINE="$(python3 -c "import time; print(int(time.time()) + $1)")" \
  TASK_DONE_CMD="test -f $ROOT/done" AGENT_LOGS="$ROOT/logs" OPENROUTER_API_KEY=stub \
  AGENT_CONFIG='{"model":"stub","base_url":"http://stub","effort":"max","max_budget_usd":1,"max_retries":3}' \
    timeout 200 bash "$HERE/run.sh" || true
  wc -l < "$ROOT/logs/invocations.txt" 2>/dev/null || echo 0
}

# 1. A CLI that exits 0 without the task being finished must be restarted, not accepted as the end.
n=$(run_harness 150)
[ "$n" -ge 2 ] || { echo "FAIL: the harness ran the CLI $n time(s); a clean early exit must be continued"; exit 1; }
grep -q -- "--continue" "$ROOT/logs/invocations.txt" || { echo "FAIL: the restart did not continue the session"; exit 1; }
echo "ok: an early exit is restarted with --continue ($n sessions before the deadline)"
# Bash timeout limits must exceed the CLI's 600 s background cap so full traffic runs can complete.
[ "$(cat "$ROOT/logs/bash-limits.txt")" = "1800000 14400000" ] || { echo "FAIL: the CLI got Bash limits $(cat "$ROOT/logs/bash-limits.txt")"; exit 1; }
echo "ok: the CLI may run a Bash job for 30 min by default and up to 4 h"

# 2. Repeated failures stop after max_retries rather than spinning forever.
n=$(STUB_EXIT=1 run_harness 600)
[ "$n" -le 4 ] || { echo "FAIL: $n sessions; max_retries=3 should stop it"; exit 1; }
grep -q "giving up" "$ROOT/logs/harness.log" || { echo "FAIL: no 'giving up' after repeated failures"; exit 1; }
echo "ok: repeated failures give up after max_retries"

# 3. A finished task ends the loop immediately.
touch "$ROOT/done"; n=$(run_harness 600)
[ "$n" -eq 1 ] || { echo "FAIL: $n sessions; a finished task must stop after the first"; exit 1; }
grep -q "declared finished" "$ROOT/logs/harness.log" || { echo "FAIL: finish was not detected"; exit 1; }
echo "ok: a declared-finished task stops the loop"

# 4. Nothing is installed beyond the CLI: the always-on page points at the brief, there are no skills, subagents or method
# words, and the first prompt is the brief itself, unedited.
CM="$HOME/.claude/CLAUDE.md"
grep -qF "The brief: \`$ROOT/instruction.md\`" "$CM" || { echo "FAIL: CLAUDE.md does not point at the brief"; exit 1; }
for w in explore skill subagent "paired seeds" "Precision stays" "Keep improving" "A more capable model" "serving-" "kernel-"; do
  grep -qi -- "$w" "$CM" && { echo "FAIL: the baseline's CLAUDE.md says '$w'"; exit 1; }
done
[ -z "$(ls -A "$HOME/.claude/skills" 2>/dev/null)" ] || { echo "FAIL: skills installed: $(ls "$HOME/.claude/skills")"; exit 1; }
[ -z "$(ls -A "$HOME/.claude/agents" 2>/dev/null)" ] || { echo "FAIL: subagents installed: $(ls "$HOME/.claude/agents")"; exit 1; }
cmp -s "$ROOT/logs/prompts/initial.txt" "$ROOT/instruction.md" || { echo "FAIL: the first prompt is not the brief, unedited"; exit 1; }
echo "ok: nothing installed beyond the CLI; the always-on page points at the brief; the first prompt is the brief"

# 5. The hooks refuse nothing and advise nothing: no PreToolUse at all; Stop says the time left until the deadline or a
# finish; PostToolUse says the clock.
python3 "$HERE/hooks.py" settings | python3 -c "import json,sys; h=json.load(sys.stdin)['hooks']; assert set(h) == {'Stop','PostToolUse','SessionStart'}, h" \
  || { echo "FAIL: the baseline registers a hook beyond the clock"; exit 1; }
hk() { TASK_DEADLINE="$(python3 -c "import time; print(int(time.time()) + $2)")" AGENT_LOGS="$ROOT/logs" TASK_DONE_CMD="test -f $ROOT/done" \
       TASK_INSTRUCTION="$ROOT/instruction.md" python3 "$HERE/hooks.py" "$1" <<< '{}'; }
rm -f "$ROOT/done" "$ROOT/logs/hooks-state.json"
out=$(hk stop 7200); grep -q '"block"' <<< "$out" && grep -q "1h59m left\|2h00m left" <<< "$out" || { echo "FAIL: Stop did not say the time left: $out"; exit 1; }
for w in design measure seed revisit idea; do grep -qi "$w" <<< "$out" && { echo "FAIL: Stop advises ('$w'): $out"; exit 1; }; done
touch "$ROOT/done"; [ -z "$(hk stop 7200)" ] || { echo "FAIL: Stop held a finished engagement"; exit 1; }; rm -f "$ROOT/done"
[ -z "$(hk stop 30)" ] || { echo "FAIL: Stop held past the deadline"; exit 1; }
python3 -c "import json,time; json.dump({'checkpoints': ['left-60'], 'start': time.time() - 5 * 3600}, open('$ROOT/logs/hooks-state.json', 'w'))"
out=$(hk post-tool-use 1500); grep -q "30 minutes left before the deadline" <<< "$out" || { echo "FAIL: no 30-minute mark: $out"; exit 1; }
[ -z "$(hk post-tool-use 1500)" ] || { echo "FAIL: the 30-minute mark was repeated"; exit 1; }
echo "ok: the hooks refuse nothing and advise nothing: the time left at Stop, the clock's marks after a tool"
# 6. On dsh (harness=deepseek): the same nothing, through the shared profile, translator and main-session hook filter;
# the second session resumes the first by id, and the brief stays off the command line.
D="$ROOT/dsh"; mkdir -p "$D/logs" "$D/work" "$D/bin" "$D/dsh-home/profiles/headless"
echo "[]" > "$D/dsh-home/profiles/headless/cordis.patch.yml"
cat > "$D/bin/dsh" <<STUB
#!/bin/bash
printf '%s\n' "\$*" >> "$D/argv"
cat >> "$D/stdin"
cat <<'J'
{"type":"session","sessionId":"session-main","cwd":"/x"}
{"type":"text","text":"working on it"}
{"type":"tool_call","callId":"c1","tool":"bash","input":{"command":"ls /workspace"}}
{"type":"status","phase":"step_end","turn":1,"step":1,"usage":{"inputTokens":10,"outputTokens":2,"cacheReadTokens":5}}
{"type":"status","phase":"turn_end","turn":1,"reason":{"kind":"completed"}}
J
if [ -f "$D/ran" ]; then touch "$D/done"; fi
touch "$D/ran"
STUB
chmod +x "$D/bin/dsh"
PATH="$D/bin:$PATH" TASK_INSTRUCTION="$ROOT/instruction.md" TASK_WORKDIR="$D/work" AGENT_LOGS="$D/logs" \
TASK_DEADLINE="$(python3 -c "import time; print(int(time.time()) + 120)")" TASK_DONE_CMD="test -f $D/done" \
DSH_PROFILE_HOME="$D/dsh-home" OPENROUTER_API_KEY=stub-key TASK_CONTRACT=/engagement/contract.md \
AGENT_CONFIG='{"harness":"deepseek","model":"deepseek/deepseek-x","base_url":"http://127.0.0.1:1/api","effort":"max","max_retries":2,"context_window":1048576,"dsh_foreground_s":5}' \
  timeout 100 bash "$HERE/run.sh" > "$D/out" 2>&1 || true
ctx="$D/logs/dsh/s800-context.md"
f() { echo "FAIL: dsh: $*"; cat "$D/out" | tail -5; exit 1; }
[ -f "$ctx" ] || f "no always-on file at $ctx"
for phrase in "How this session is wired" "The brief: \`$ROOT/instruction.md\`"; do
  grep -qF "$phrase" "$ctx" || f "the always-on file lost: $phrase"
done
for w in explore "paired seeds" "Precision stays" "Keep improving" "A more capable model" "serving-" "kernel-"; do
  grep -qi -- "$w" "$ctx" && f "the baseline's always-on file says '$w'"
done
[ -z "$(ls -A "$D/logs/dsh/skills" 2>/dev/null)" ] || f "skills installed: $(ls "$D/logs/dsh/skills")"
grep -q "main_only.py $HERE/hooks.py" "$D/logs/dsh/hooks.json" || f "hooks bypass the main-session filter"
python3 - "$D/logs/dsh/profiles/headless/cordis.patch.yml" <<'PY' || f "the profile patch is wrong"
import json, sys
patch = json.load(open(sys.argv[1]))
gw = next(r for r in patch if r.get("id") == "llm-pi-ai")["config"]["providers"]["gateway"]
assert gw["baseURL"] == "http://127.0.0.1:1/api/v1" and gw["apiKeyEnv"] == "AGENT_API_KEY", gw
assert gw["models"][0]["contextWindow"] == 1048576, gw["models"][0]
assert "How this session is wired" in next(r for r in patch if r.get("id") == "system-prompt")["config"]["personaSuffix"]
PY
grep -q "THE-BRIEF\|the brief" "$D/argv" && f "the brief is on the command line"
grep -q "the brief" "$D/stdin" || f "the brief never reached the agent"
sed -n 1p "$D/argv" | grep -q -- "--session-id" && f "the first session tried to resume"
sed -n 2p "$D/argv" | grep -q -- "--session-id session-main" || f "the second session did not resume by id"
grep -q "^tool bash: ls /workspace" "$D/logs/activity.log" || f "a tool call did not reach the activity log"
grep -q "steps 1, input 10, cached 5, output 2" "$D/logs/activity.log" || f "the token tally is wrong"
grep -q "declared finished" "$D/logs/harness.log" || f "the loop did not stop on the finish"
[ -z "$(ls -A "$D/work")" ] || f "the harness wrote into the deliverable"
echo "ok: on dsh the same nothing; one session resumed by id; the brief off the command line"

# 7. A finish with budget left is resumed (serverbench's lifecycle): the environment sets it aside and the same session
# goes on with the time left. A finish that followed no work waits a little longer each time, and never stands.
D="$ROOT/resume"; mkdir -p "$D/logs" "$D/work" "$D/bin" "$D/dsh-home/profiles/headless" "$D/eng"
echo "[]" > "$D/dsh-home/profiles/headless/cordis.patch.yml"
cat > "$D/bin/dsh" <<STUB
#!/bin/bash
printf '%s\n' "\$*" >> "$D/argv"
cat > /dev/null
cat <<'J'
{"type":"session","sessionId":"session-main","cwd":"/x"}
{"type":"tool_call","callId":"c1","tool":"bash","input":{"command":"finish -m done"}}
{"type":"status","phase":"turn_end","turn":1,"reason":{"kind":"completed"}}
J
touch "$D/eng/finish.json"
STUB
cat > "$D/bin/set-aside" <<STUB
#!/bin/bash
n=\$(ls -d "$D"/eng/early-finish-* 2>/dev/null | wc -l); mkdir "$D/eng/early-finish-\$((n + 1))"
mv "$D/eng/finish.json" "$D/eng/early-finish-\$((n + 1))/" && echo "$D/eng/early-finish-\$((n + 1))"
STUB
chmod +x "$D/bin/dsh" "$D/bin/set-aside"
PATH="$D/bin:$PATH" TASK_INSTRUCTION="$ROOT/instruction.md" TASK_WORKDIR="$D/work" AGENT_LOGS="$D/logs" \
TASK_DEADLINE="$(python3 -c "import time; print(int(time.time()) + 3600)")" TASK_DONE_CMD="test -f $D/eng/finish.json" \
TASK_SET_ASIDE_FINISH_CMD="set-aside" TASK_FINISH_CMD="finish -m" FINISH_IDLE_GAP_S=1 \
DSH_PROFILE_HOME="$D/dsh-home" OPENROUTER_API_KEY=stub-key TASK_CONTRACT=/engagement/contract.md \
AGENT_CONFIG='{"harness":"deepseek","model":"deepseek/deepseek-x","base_url":"http://127.0.0.1:1/api","effort":"max","max_retries":2,"context_window":1048576,"dsh_foreground_s":5}' \
  timeout 20 bash "$HERE/run.sh" > "$D/out" 2>&1 || true
f() { echo "FAIL: resume after finish: $*"; tail -8 "$D/logs/harness.log"; exit 1; }
[ "$(ls -d "$D"/eng/early-finish-* 2>/dev/null | wc -l)" -ge 3 ] || f "three or more early finishes set aside expected, found $(ls "$D/eng")"
grep -q "resuming the session" "$D/logs/harness.log" || f "no resume was logged"
grep -q "that finish followed no work; waiting" "$D/logs/harness.log" || f "an idle finish did not wait"
grep -q "the finish stands\|declared finished\"" "$D/logs/harness.log" && f "an early finish stood"
sed -n 2p "$D/argv" | grep -q -- "--session-id session-main" || f "the resumed session was not the same one"
P="$D/logs/prompts/finished-early.txt"
grep -q "nothing has been graded" "$P" && grep -q "graded is $D/work as it stands at the deadline" "$P" || f "the resume prompt lost what is graded: $(cat "$P")"
grep -qiE "revisit|design|idea" "$P" && f "the resume prompt advises: $(cat "$P")"
echo "ok: a finish with budget left is set aside and the same session resumed, with the facts only; idle finishes wait and never stand"
python3 "$HERE/../check_parity.py" || { echo "FAIL: an arm differs from agents/s800-old in what is not its method"; exit 1; }
bash "$(dirname "$0")/../_lib/harness-selftest.sh" || f "the shared harness: credit pause, error classes, stop marker"
echo "PASS"
