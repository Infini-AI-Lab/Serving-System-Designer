#!/bin/bash
# S800, minimal: the same Claude Code loop, preflight and retry policy as agents/s800-old, with the method taken out.
# It gets the two reference skills under skills/, the engagement's rules in CLAUDE.md (anti-hacking, the clock, how a
# change is judged: the same rules agents/s800-old states, without its method), the process-safety page, and the
# environment's own context file. No design manager, no planner, no subagents, no prsearch, no finish gate, no
# loops. Run it with --brief facts. What depends on the CLI is its driver, the same one agents/s800-old runs on
# (agents/_lib/cli/<cli>/; method.json says what this arm installs).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../_lib/harness.sh"          # cfg, left, done_yet, tools_so_far, prompt_* (agents/CONTRACT.md)
harness_init
MODEL="$(cfg model)"; EFFORT="$(cfg effort)"; BUDGET="$(cfg max_budget_usd)"; BASE_URL="$(cfg base_url)"
# The CLI, as agents/s800-old's `harness` setting names it: claude-code (the default) or deepseek (dsh). Everything that is
# not the CLI -- the rules, the two skills, the hooks, the loop -- is the same on both, so the arm stays one arm.
export HOME="${HOME:-/root}"
source "$HERE/../_lib/cli/cli.sh"           # the driver: agents/_lib/cli/README.md
if ! cli_load "$HERE"; then
  echo "harness: agent could not start: s800-minimal has no harness $(cfg harness) (claude-code or deepseek)" >> "$AGENT_LOGS/activity.log"
  exit 1
fi
driver_setup
# The two skills (KDA's ncu-report-skill too, when the image has it), named as the CLI wants them, and the start/stop
# recipe and the kill cases (process_safety.md, shared with agents/s800-old), into every root the CLI reads. On dsh the rules
# keep Claude Code's tool names, as agents/s800-old's documents do, and the driver's preface says what each one is here.
cli_install

for root in "${INSTALL_ROOTS[@]}"; do       # Claude Code: the same two roots agents/s800-old writes, for the same reason
  # The always-on page: the rules of the engagement (anti-hacking, the clock, how a change is judged), the three things
  # the brief states that must outlive compaction, and the environment's own context file. No method, no memory.
  { cli_preface "$root"
    cli_context "$root"
    echo; echo "## What you have"; echo
    echo "Two reference skills, loaded on demand by $(cli_vocab skill_tool) or read by path:"; echo
    echo '```'; for doc in "$root/skills"/*/SKILL.md; do [ -f "$doc" ] && echo "$doc"; done; echo '```'
    echo; echo "## Three things to get right"; echo
    if [ -n "${TASK_CONTRACT:-}" ]; then
      echo "**The contract: \`$TASK_CONTRACT\`.** What your server must implement: the endpoint, the required fields,"
      echo "readiness (\`GET /health\` 200 only once it serves at full speed, after warmup), and the \`usage\` counters your"
      echo "income is computed from. Read it before you write \`serve.sh\`, and again before you change how requests are"
      echo "served. Missing one required field scores zero however fast the system is, and nothing warns you."; echo
    fi
    echo "**Never kill by name.** \`pkill -f\`, \`killall\` and pattern loops match \`$CLI_NAME\`, the pipe your output goes"
    echo "through, and the shell running the command itself, whose argv holds the very words you are matching on. Any of"
    echo "them ends the engagement instantly, and you are graded on whatever \`/workspace\` holds at that second. Kill the"
    echo "PID or process group you recorded, or find the server by its port: \`ss -ltnp 'sport = :8000'\`, then"
    echo "\`kill -TERM -- -<pid>\`. The cases, and the start/stop recipe that avoids them, are in \`$root/process_safety.md\`;"
    echo "read it before your first \`kill\`."; echo
    echo "**A preemption is not a finish signal.** A command failing for no reason, a server vanishing or output stopping"
    echo "mid-stream can be the machine being reclaimed, with no warning. You are told when you are restored: your workspace"
    echo "comes back, running work does not. Restart the server, re-run what was in flight, and carry on."
    if [ -n "${TASK_CONTEXT:-}" ] && [ -f "$TASK_CONTEXT" ]; then echo; echo "## From the environment"; echo; cat "$TASK_CONTEXT"; fi
  } > "$root/$ALWAYS_ON"
done
python3 "$HERE/hooks.py" settings > "$AGENT_LOGS/settings.json"

export AGENT_API_KEY="${AGENT_API_KEY:-${OPENROUTER_API_KEY:?set AGENT_API_KEY}}"
unset OPENROUTER_API_KEY
# The endpoint, model, effort and context window, and the hooks through the main-session filter where the CLI needs it, as
# agents/s800-old's driver writes them. A Claude OAuth token (sk-ant-oat...) is a Claude Code LOGIN on the subscription, never
# an API key: the driver gives it its own variable and the default endpoint.
driver_configure

cd "$TASK_WORKDIR"

# A resumed run (the machine was preempted and rebuilt): continue the restored session instead of re-reading the
# brief from scratch. --continue picks up the most recent conversation in $CLAUDE_CONFIG_DIR, which was restored.
PROMPT="$(prompt_initial)"; CONTINUE=""
if [ -n "${TASK_RESUMED:-}" ] && driver_has_session; then
  CONTINUE="--continue"
  PROMPT="$(prompt_resume)"
  hlog "resuming the restored session, $(left_min) min left"
else
  # A short orientation before the brief, as agents/s800-old gives one: what is here and what binds, nothing about method.
  { cat <<EOF
# Before you start

You are running under the S800-minimal harness. Your ${ALWAYS_ON_NAME//\`/} states the rules that bind every turn: the anti-hacking
rules and the precision of each part, an end-to-end budget that nothing pauses, how a change is judged (measured, on
paired seeds), and that the engagement runs to the deadline. You have two reference skills (serving-system-evolution,
kernel-evolution) and \`process_safety.md\`, the start/stop recipe; read the latter before your first kill. Your files
under /workspace are your only record: keep a REPORT.md of what you changed, measured and rejected as you go.

--- the engagement brief follows ---

EOF
    cat "$PROMPT"; } > "$PROMPT.minimal"
  mv "$PROMPT.minimal" "$PROMPT"
fi

# The Stop hook keeps a single session alive to preserve context, while this outer loop restarts the CLI if it exits
# unexpectedly (for example on a dropped stream, crash, or SDK error) before `done_yet()` succeeds or the deadline arrives.
# Pacing: back off when a restarted session performs no tool calls so idle turns do not spin on the API.
MIN_GAP_S=10; IDLE_BASE_S=60; IDLE_MAX_S=600
# Verify the API key and model endpoint before spending GPU time, using the shared preflight check
# (agents/_lib/cli/cli.sh cli_preflight, or the CLI login check).
if ! check=$(cli_preflight); then
  hlog "refusing to start: $check"
  echo "harness: agent could not start: $check" >> "$AGENT_LOGS/activity.log"   # "harness:": not the agent's activity (runner/run.py)
  exit 1
fi
[ -n "$check" ] && hlog "$check"
# The CLI reads its key from one variable; where that is not AGENT_API_KEY (Claude Code's), it does not get a second copy.
[ "$KEY_ENV" = AGENT_API_KEY ] || unset AGENT_API_KEY

# Failed sessions in a row before the harness gives up; 0 (the arms' default) retries until the deadline.
MAX_RETRIES="$(cfg max_retries)"; MAX_RETRIES="${MAX_RETRIES:-0}"
harness_supervised
session=0; failures=0; idle=0; fresh=""
while : ; do
  session=$((session + 1))
  tools_before=$(tools_so_far); session_began=$(date +%s)
  rm -f "$AGENT_LOGS/session-error.txt"
  hlog "session $session, $(left)s left"
  # The prompt goes in on stdin: nothing task-related appears on a command line. The stream is split by activity.py
  # into the raw transcript and $AGENT_LOGS/activity.log, the progress the runner shows.
  set +e
  driver_session "$PROMPT" "$CONTINUE"
  status=$?
  set -e
  if done_yet; then
    if resume_finish "$(( $(date +%s) - session_began ))" "$(( $(tools_so_far) - tools_before ))"; then
      CONTINUE="--continue"; continue
    fi
    harness_stopped "the task was declared finished"; break
  fi
  remaining=$(left)
  if [ "$remaining" -le 60 ]; then harness_stopped "deadline reached"; break; fi
  # No credit is a pause (park_for_credit); a rejected key or a model the endpoint will not serve ends the engagement.
  case "$(session_error_kind)" in
    billing)
      if park_for_credit; then
        failures=0; CONTINUE="--continue"; PROMPT="$(prompt_after_credit)"; continue
      fi
      harness_stopped "deadline reached while paused for credit"; break ;;
    login)
      if park_for_login; then
        failures=0; CONTINUE="--continue"; PROMPT="$(prompt_after_login)"; continue
      fi
      harness_stopped "deadline reached while waiting for a new login"; break ;;
    terminal)
      harness_stopped "unrecoverable: $(head -c 500 "$AGENT_LOGS/session-error.txt")"; break ;;
    overflow)       # resumed, the same too-full conversation would fail at once, until the deadline
      hlog "session $session overflowed its context window; the next one is a new conversation"
      fresh=1; status=0 ;;          # not a failed session: max_retries counts the ones a retry could not mend
  esac
  if [ "$session" -ge "$MAX_SESSIONS" ]; then harness_stopped "$session sessions: the runaway ceiling"; break; fi
  if [ "$(tools_so_far)" -gt "$tools_before" ]; then idle=0; else idle=$((idle + 1)); fi
  if [ "$status" -ne 0 ]; then
    failures=$((failures + 1))
    gap=$(retry_gap "$failures")
    hlog "session $session exited $status ($failures failed in a row); retrying in ${gap}s, as long as time is left"
    if [ "$MAX_RETRIES" -gt 0 ] && [ "$failures" -ge "$MAX_RETRIES" ]; then
      harness_stopped "giving up after $failures failed sessions (max_retries)"; break
    fi
  else
    failures=0
    hlog "the session ended with $((remaining / 60)) min left and the task not finished; continuing it"
    gap=$MIN_GAP_S
    if [ "$idle" -gt 0 ]; then
      gap=$(python3 -c "print(min($IDLE_MAX_S, $IDLE_BASE_S * 2 ** ($idle - 1)))")
      hlog "$idle session(s) without tool use; waiting ${gap}s"
    fi
  fi
  [ "$gap" -ge "$((remaining - 60))" ] && gap=$((remaining - 60))
  [ "$gap" -gt 0 ] && sleep "$gap"
  # Continue the same conversation rather than replaying the brief.
  CONTINUE="--continue"
  PROMPT="$(prompt_restart "$((remaining / 60))")"
  if [ -n "$fresh" ]; then CONTINUE=""; fresh=""; PROMPT="$(prompt_fresh "$((remaining / 60))" "$PROMPTS/initial.txt")"; fi
done
hlog "done after $session session(s)"
