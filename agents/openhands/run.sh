#!/bin/bash
# Run the OpenHands CLI on the task described by the TASK_* variables (runner/ARCHITECTURE.md §2).
#
# `openhands --headless` ends when the agent finishes its task, so the harness drives the loop: the brief first, then
# `--resume --last` with the time left, until the task is declared finished (TASK_DONE_CMD) or the deadline arrives.
# The prompt is always passed as a FILE (-f), never on the command line, so a `pkill -f <pattern>` inside the sandbox
# cannot match this process.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../_lib/harness.sh"          # cfg, left, done_yet, tools_so_far, prompt_* (agents/CONTRACT.md)
harness_init
TURN_TIMEOUT="$(cfg turn_timeout_s)"; MAX_RETRIES="$(cfg max_retries)"

# The LLM, via --override-with-envs; OpenHands takes litellm-style model names.
export LLM_MODEL="$(cfg model)" LLM_BASE_URL="$(cfg base_url)" LLM_API_KEY="${AGENT_API_KEY:-${OPENROUTER_API_KEY:?set AGENT_API_KEY}}"
unset OPENROUTER_API_KEY
# Keep settings, conversations and caches out of /workspace: the deliverable must hold only the agent's own work.
export OPENHANDS_PERSISTENCE_DIR="$AGENT_LOGS/openhands" OPENHANDS_SUPPRESS_BANNER=1 \
       OPENHANDS_WORK_DIR="$TASK_WORKDIR" HOME="${HOME:-/root}"
mkdir -p "$OPENHANDS_PERSISTENCE_DIR"
# Do not write TASK_CONTEXT to AGENTS.md inside `/workspace`, because `/workspace` is the graded deliverable
# (contract rule 4); pass context via the `prompt_*` helpers instead.

openhands_turn() {    # $1: file holding the prompt; $2...: extra flags
  local prompt_file="$1"; shift
  set +e
  timeout "$TURN_TIMEOUT" openhands --headless --json --override-with-envs -f "$prompt_file" "$@" \
    2>> "$AGENT_LOGS/openhands.stderr.log" | python3 "$HERE/activity.py" >> "$AGENT_LOGS/activity.log"
  local status=${PIPESTATUS[0]}
  set -e
  return $status
}

# The conversation OpenHands wrote most recently, or empty. `|| true`: before the first turn the directory does not
# exist yet, and an unguarded failing pipeline under `set -e` would kill the harness on its first line.
latest_conversation() { ls -1t "$OPENHANDS_PERSISTENCE_DIR/conversations" 2>/dev/null | head -1 || true; }

# Pacing: a turn that used no tools means the agent had nothing to do, so back off before prodding it again.
MIN_GAP_S=10; IDLE_BASE_S=60; IDLE_MAX_S=600

cd "$TASK_WORKDIR"
turn=0; failures=0; idle=0
cp "$TASK_INSTRUCTION" "$AGENT_LOGS/turn-prompt.txt"
# A resumed run (the machine was preempted and rebuilt): continue the restored session rather than re-reading the
# brief, and say what happened. RESUME_FLAG is empty for a normal start.
# `--resume --last` cannot see a conversation restored from another machine — it reports "No conversations found to
# resume" and exits 0, which would look like an agent with nothing to say. Resume the id on disk instead.
RESUME_FLAG=""
CONVERSATION="$(latest_conversation)"
if [ -n "${TASK_RESUMED:-}" ] && [ -n "$CONVERSATION" ]; then
  RESUME_FLAG="--resume $CONVERSATION"
  remaining_min=$(python3 -c "import os,time; print(max(1, int((float(os.environ['TASK_DEADLINE']) - time.time()) / 60)))")
  { context
    echo "You were interrupted: the machine running this engagement was preempted and has been replaced. Your"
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
  rm -f "$AGENT_LOGS/finish-intent.txt"
  echo "[harness] turn $turn, $(left)s left" >> "$AGENT_LOGS/harness.log"
  # After the first turn, continue the conversation this process started; on a resumed run, turn 1 continues the
  # restored one. If a resumed turn produces nothing at all, the conversation could not be reopened: fall back to
  # the brief so the agent works rather than idling.
  TURN_FLAGS="$RESUME_FLAG"
  [ $turn -gt 1 ] && TURN_FLAGS="--resume ${SESSION:-$CONVERSATION}"
  events_before=$(stat -c%s "$AGENT_LOGS/transcript.jsonl" 2>/dev/null || echo 0)
  if openhands_turn "$AGENT_LOGS/turn-prompt.txt" $TURN_FLAGS; then
    failures=0
    events_after=$(stat -c%s "$AGENT_LOGS/transcript.jsonl" 2>/dev/null || echo 0)
    if [ "$events_after" -le "$events_before" ] && [ -n "$TURN_FLAGS" ]; then
      echo "[harness] the turn produced no events with '$TURN_FLAGS'; starting a fresh conversation from the brief" \
        >> "$AGENT_LOGS/harness.log"
      RESUME_FLAG=""; CONVERSATION=""; SESSION=""
      cp "$TASK_INSTRUCTION" "$AGENT_LOGS/turn-prompt.txt"
      continue
    fi
    SESSION="$(latest_conversation)"
    if [ "$(tools_so_far)" -gt "$tools_before" ]; then idle=0; else idle=$((idle + 1)); fi
  else
    failures=$((failures + 1))
    echo "[harness] turn $turn failed ($failures/$MAX_RETRIES)" >> "$AGENT_LOGS/harness.log"
    [ "$failures" -ge "$MAX_RETRIES" ] && { echo "[harness] giving up after $failures failed turns" >> "$AGENT_LOGS/harness.log"; exit 1; }
    sleep $((failures * 10))
  fi
  # OpenHands signals completion with its own FinishAction rather than a shell command. That is a real declaration
  # with a summary, so the harness relays it to the environment's finish command, keeping the agent's own words.
  if ! done_yet && [ -n "${TASK_FINISH_CMD:-}" ] && [ -s "$AGENT_LOGS/finish-intent.txt" ]; then
    echo "[harness] relaying the agent's FinishAction to $TASK_FINISH_CMD" >> "$AGENT_LOGS/harness.log"
    $TASK_FINISH_CMD "$(cat "$AGENT_LOGS/finish-intent.txt")" >> "$AGENT_LOGS/harness.log" 2>&1 || true
    rm -f "$AGENT_LOGS/finish-intent.txt"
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
  { context
    echo "You are mid-engagement, working on the task in $TASK_INSTRUCTION. There are $((remaining / 60)) minutes"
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
