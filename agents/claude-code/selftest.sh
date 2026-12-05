#!/bin/bash
# Drive run.sh against a stub `claude` on the host: no model, no sandbox, seconds. It checks the property that a
# single invocation cannot give you -- the harness owns the deadline. A CLI that exits early, for any reason, must be
# restarted while time remains and the task is not finished.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(mktemp -d)"; trap 'rm -rf "$ROOT"' EXIT
mkdir -p "$ROOT/bin" "$ROOT/logs" "$ROOT/workspace"
echo "the brief" > "$ROOT/instruction.md"

# Stub CLI that records each invocation and exits immediately to test unexpected early-exit recovery.
cat > "$ROOT/bin/claude" <<STUB
#!/bin/bash
echo "\$@" >> "$ROOT/logs/invocations.txt"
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
echo "PASS"
