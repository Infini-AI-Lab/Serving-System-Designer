#!/bin/bash
# Run opencode on the task described by the TASK_* variables (runner/ARCHITECTURE.md §2).
#
# opencode's `run` ends after each turn, so the harness drives the loop: the brief first, then `--continue` with the
# time left, until the task is declared finished (TASK_DONE_CMD) or the deadline arrives. The prompt always goes in
# on stdin, never on the command line, so a `pkill -f <pattern>` inside the sandbox cannot match this process.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../_lib/harness.sh"          # cfg, left, done_yet, tools_so_far, prompt_* (agents/CONTRACT.md)
harness_init
MODEL="$(cfg model)"; VARIANT="$(cfg variant)"
TURN_TIMEOUT="$(cfg turn_timeout_s)"; MAX_RETRIES="$(cfg max_retries)"

# Keep opencode's state and config out of /workspace: the deliverable must contain only the agent's own work.
# opencode reads the provider key straight from the environment. The runner resolves whichever key matches
# the configured endpoint into AGENT_API_KEY, so pass that through under the name opencode looks for.
export OPENROUTER_API_KEY="${AGENT_API_KEY:-${OPENROUTER_API_KEY:?set AGENT_API_KEY}}"

export XDG_DATA_HOME="$AGENT_LOGS/opencode/data" XDG_CONFIG_HOME="$AGENT_LOGS/opencode/config" \
       XDG_CACHE_HOME="$AGENT_LOGS/opencode/cache" XDG_STATE_HOME="$AGENT_LOGS/opencode/state" \
       OPENCODE_CONFIG="$AGENT_LOGS/opencode/opencode.json"
mkdir -p "$XDG_DATA_HOME" "$XDG_CONFIG_HOME" "$XDG_CACHE_HOME" "$XDG_STATE_HOME"
MODEL="$MODEL" python3 - <<'PY' > "$OPENCODE_CONFIG"
import json, os
config = {"$schema": "https://opencode.ai/config.json",
          "model": os.environ["MODEL"],
          "permission": {"bash": "allow", "edit": "allow", "webfetch": "allow"}}
context = os.environ.get("TASK_CONTEXT")           # kept in context every turn, like an AGENTS.md
if context and os.path.exists(context):
    config["instructions"] = [context]
print(json.dumps(config, indent=2))
PY

opencode_turn() {     # $1: a file holding the prompt; $2...: extra flags
  local prompt_file="$1"; shift
  set +e
  timeout "$TURN_TIMEOUT" opencode run --dir "$TASK_WORKDIR" --auto --format json \
      --model "$MODEL" ${VARIANT:+--variant "$VARIANT"} "$@" < "$prompt_file" \
    2>> "$AGENT_LOGS/opencode.stderr.log" | python3 "$HERE/activity.py" >> "$AGENT_LOGS/activity.log"
  local status=${PIPESTATUS[0]}
  set -e
  return $status
}


# Pacing: a turn where the agent only talks means it has nothing to do, so back off before prodding it again
# (a tight loop burns tokens and produces "still holding" turns). Real work resets the backoff.
MIN_GAP_S=10; IDLE_BASE_S=60; IDLE_MAX_S=600

turn=0; failures=0; idle=0
cp "$TASK_INSTRUCTION" "$AGENT_LOGS/turn-prompt.txt"
# A resumed run (the machine was preempted and rebuilt): continue the restored session rather than re-reading the
# brief, and say what happened. RESUME_FLAG is empty for a normal start.
RESUME_FLAG=""
if [ -n "${TASK_RESUMED:-}" ] && [ -d "$XDG_DATA_HOME/opencode" ]; then
  RESUME_FLAG="--continue"
  remaining_min=$(python3 -c "import os,time; print(max(1, int((float(os.environ['TASK_DEADLINE']) - time.time()) / 60)))")
  { echo "You were interrupted: the machine running this engagement was preempted and has been replaced. Your"
    echo "workspace, your notes and this conversation were restored from a checkpoint taken up to two minutes"
    echo "before the interruption, so the last thing you did may be missing."
    echo "Nothing is running any more: no server, no background job. Re-read your notes and the state of"
    echo "$TASK_WORKDIR before trusting your memory, then continue with $remaining_min minutes left."
    echo "The brief is unchanged, in $TASK_INSTRUCTION."
  } > "$AGENT_LOGS/turn-prompt.txt"
  echo "[harness] resuming the restored session, $remaining_min min left" >> "$AGENT_LOGS/harness.log"
fi
while : ; do
  turn=$((turn + 1))
  tools_before=$(tools_so_far)
  echo "[harness] turn $turn, $(left)s left" >> "$AGENT_LOGS/harness.log"
  if opencode_turn "$AGENT_LOGS/turn-prompt.txt" $([ $turn -gt 1 ] && echo --continue || echo $RESUME_FLAG); then
    failures=0
    if [ "$(tools_so_far)" -gt "$tools_before" ]; then idle=0; else idle=$((idle + 1)); fi
  else
    failures=$((failures + 1))
    echo "[harness] turn $turn failed ($failures/$MAX_RETRIES)" >> "$AGENT_LOGS/harness.log"
    [ "$failures" -ge "$MAX_RETRIES" ] && { echo "[harness] giving up after $failures failed turns" >> "$AGENT_LOGS/harness.log"; exit 1; }
    sleep $((failures * 10))
  fi
  if done_yet; then echo "[harness] the task was declared finished" >> "$AGENT_LOGS/harness.log"; break; fi
  remaining=$(left)
  [ "$remaining" -le 60 ] && { echo "[harness] deadline reached" >> "$AGENT_LOGS/harness.log"; break; }
  gap=$MIN_GAP_S
  if [ "$idle" -gt 0 ]; then
    gap=$(python3 -c "print(min($IDLE_MAX_S, $IDLE_BASE_S * 2 ** ($idle - 1)))")
    echo "[harness] $idle turn(s) without tool use; waiting ${gap}s before the next nudge" >> "$AGENT_LOGS/harness.log"
  fi
  [ "$gap" -ge "$((remaining - 60))" ] && gap=$((remaining - 60))
  [ "$gap" -gt 0 ] && sleep "$gap"
  # The next turn: keep going, with the time left and how to declare the work done.
  { echo "You are mid-engagement, working on the task in $TASK_INSTRUCTION. There are $((remaining / 60)) minutes"
    echo "left before the deadline. Continue with the most valuable next step toward the goal; re-read your own"
    echo "notes first if you have lost track."
    if [ "$idle" -gt 0 ]; then
      echo "Your last turn did no work. If the deliverable is final and nothing left is worth the remaining time,"
      echo "say so by declaring the task finished rather than repeating yourself."
    fi
    [ -n "${TASK_FINISH_CMD:-}" ] && echo "When the deliverable is final and nothing left is worth the time, run: $TASK_FINISH_CMD \"a one-paragraph summary\""
  } > "$AGENT_LOGS/turn-prompt.txt"
done
echo "[harness] done after $turn turns" >> "$AGENT_LOGS/harness.log"
