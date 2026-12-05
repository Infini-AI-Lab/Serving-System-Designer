#!/bin/bash
# Drive run.sh against a stub `openhands` on the host: no model, no sandbox, seconds. Verifies both initial startup
# on a fresh workspace and session restoration after preemption rebuild, asserting the CLI is invoked with the expected
# `--resume` arguments.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(mktemp -d)"; trap 'rm -rf "$ROOT"' EXIT
mkdir -p "$ROOT/bin" "$ROOT/logs" "$ROOT/workspace"

cat > "$ROOT/bin/openhands" <<'STUB'
#!/bin/bash
# Record the flags this turn was invoked with, emit one event, and leave a conversation directory behind.
echo "$@" >> "$OPENHANDS_PERSISTENCE_DIR/../invocations.txt"
mkdir -p "$OPENHANDS_PERSISTENCE_DIR/conversations/conv-stub"
echo '{"action":{"command":"echo hi"},"tool_name":"terminal"}'
STUB
chmod +x "$ROOT/bin/openhands"
echo "the brief" > "$ROOT/instruction.md"

run_harness() {   # $1: expected substring of the first invocation's flags ("" = none); TASK_RESUMED from the caller
  rm -f "$ROOT/logs/invocations.txt"
  PATH="$ROOT/bin:$PATH" \
  TASK_INSTRUCTION="$ROOT/instruction.md" TASK_WORKDIR="$ROOT/workspace" \
  TASK_DEADLINE="$(python3 -c 'import time; print(int(time.time()) + 90)')" \
  TASK_DONE_CMD="test -f $ROOT/done" AGENT_LOGS="$ROOT/logs" OPENROUTER_API_KEY=stub \
  AGENT_CONFIG='{"model":"stub","base_url":"http://stub","turn_timeout_s":30,"max_retries":2}' \
    timeout 60 bash "$HERE/run.sh" &
  local pid=$!
  for _ in $(seq 40); do [ -s "$ROOT/logs/invocations.txt" ] && break; sleep 0.5; done
  touch "$ROOT/done"; wait $pid || true
  local first; first="$(head -1 "$ROOT/logs/invocations.txt" 2>/dev/null || true)"
  [ -n "$first" ] || { echo "FAIL: the harness never invoked openhands (it died first)"; tail -5 "$ROOT/logs/harness.log" 2>/dev/null; exit 1; }
  case "$first" in *"$1"*) ;; *) echo "FAIL: expected '$1' in the first turn's flags, got: $first"; exit 1;; esac
}

# 1. fresh machine: no conversations directory exists yet, and the first turn must not resume anything.
run_harness ""
grep -q -- "--resume" <<< "$(head -1 "$ROOT/logs/invocations.txt")" && { echo "FAIL: a fresh run tried to resume"; exit 1; }
echo "ok: fresh start reaches the CLI with no --resume"

# 2. rebuilt machine: a restored conversation on disk, TASK_RESUMED set -> resume that id, not --last.
rm -f "$ROOT/done"
mkdir -p "$ROOT/logs/openhands/conversations/conv-restored"
TASK_RESUMED=1 run_harness "--resume conv-restored"
echo "ok: a resumed run reopens the restored conversation by id"
echo "PASS"
