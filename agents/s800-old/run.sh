#!/bin/bash
# S800: the optimization-loop materials, a KDA kernel subagent, and a finish gate that asks an early stop for its
# evidence, on the CLI the `harness` setting names. The contract is agents/CONTRACT.md.
#
#   * method.json -- what this method installs, for any CLI: its skills, subagents, hooks, tools and the words its pages
#                    use where CLIs differ. agents/_lib/cli/install_method.py reads it.
#   * adapter/   -- everything of S800 that learns, as one Hermit adapter under its ADAPTER.md: the pages of the skills
#                   (the loops, the method, profiling, kernels), the method's settings, the designer, kda and prior-art
#                   role pages. Only this directory may be changed by a learner (adapter/README.md, hermit/README.md).
#   * skills/    -- the skills' tools and their data (explore, sweep, roofline, ...), installed with the adapter's pages
#                   into one directory a skill. Both are copied to $AGENT_LOGS/s800 (NOT $TASK_WORKDIR, which is graded
#                   as the deliverable) and named in the first prompt.
#   * subagents/ -- the fixed role pages: the reviewer and one engineer per project.
#   * hooks.py   -- logs every Stop decision, and asks for evidence behind a finish that leaves most of the budget.
#   * agents/_lib/cli/<cli>/ -- the driver of each CLI: everything that depends on which CLI runs, and this file knows
#                   nothing about any one CLI (agents/_lib/cli/README.md).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../_lib/harness.sh"          # cfg, left, done_yet, tools_so_far, prompt_* (agents/CONTRACT.md)
harness_init
MODEL="$(cfg model)"; EFFORT="$(cfg effort)"; BUDGET="$(cfg max_budget_usd)"; BASE_URL="$(cfg base_url)"

export HOME="${HOME:-/root}"
source "$HERE/../_lib/cli/cli.sh"           # cli_load, cli_install, cli_preface, cli_context, cli_preflight (README.md there)
if ! cli_load "$HERE"; then
  hlog "refusing to start: $CLI_ERROR"
  echo "harness: agent could not start: $CLI_ERROR" >> "$AGENT_LOGS/activity.log"
  exit 1
fi
driver_setup
# THE SWITCH for S800 improving itself during this run (the Hermit stream, agents/s800-old/hermit): harness.toml's
# hermit_stream, or `--set hermit_stream=true|false` for one run. It is read here, once, before anything is installed.
# On, and Hermit importable here (install.sh's hermit_package): the adapter's own parts are installed, its section is in
# the always-on file, the stream is started beside the agent, and the run's adapter is saved as an outcome. Off, or on
# without Hermit: none of that. The agent gets plain S800, and nothing below that belongs to self-improving runs.
HERMIT_PY="${S800_HERMIT_PYTHON:-/opt/hermit/bin/python}"
HERMIT_ON=""
if [ "$(cfg hermit_stream)" != True ]; then
  hlog "the Hermit stream is off (hermit_stream): plain S800 for this run"
elif ! "$HERMIT_PY" -c "import hermit" 2> /dev/null; then
  hlog "the Hermit stream is on but Hermit is not installed here ($HERMIT_PY; harness.toml's hermit_package): plain S800 for this run"
else
  HERMIT_ON=1
fi
export S800_ADAPTER="${HERMIT_ON:-0}"            # install_method.py: method.json's adapter.when_on
# The skills, the subagent role pages (shared parts put back in; harness.toml subagents_off leaves out the roles no
# engagement has asked for, each of which costs a description in the agent's tool list on every call), the learned
# layer of a harness standing on this one, and process_safety.md: into every root the CLI reads, in its words.
cli_install

# The always-on layer, kept short because it costs context every turn. The environment's own context file, if it gave
# one, is appended: it is what the task wants kept in view.
always_on() {                       # $1: an install root
  local root="$1"
  cli_preface "$root"
  cli_context "$root"
  # With the Hermit stream on: the adapter's own page (agents/s800-old/adapter/ADAPTER.md, installed in this CLI's words),
  # which says a stream follows the engagement and what it may change. It is the one part of this file the stream may
  # change (hermit/pipeline.py writes it here again). With the stream off it is not installed and nothing is added.
  if [ -n "$HERMIT_ON" ] && [ -f "$root/ADAPTER.md" ]; then echo; cat "$root/ADAPTER.md"; fi
  # The engine as this task installed it, and where the pages differ from it (agents/s800-old/skill_flags.py --notes): the
  # pages are checked against one SGLang version and a task pins its own, so a new pin needs no edit to any page.
  if [ -d "${TASK_ENGINE:-/ref/sglang}/python/sglang" ]; then
    echo; python3 "$HERE/skill_flags.py" --notes --engine "${TASK_ENGINE:-/ref/sglang}" 2> /dev/null || true
  fi
  echo; echo "## Where the skills live"; echo
  cli_vocab skills_intro companions="designs.md, leap.md, time.md, method.md, profiling.md"; echo
  echo '```'
  for doc in "$root/skills"/*/*.md; do [ -f "$doc" ] && echo "$doc"; done
  echo '```'
  # Keep critical engagement invariants in the always-on context so they survive conversation compaction:
  # contract compliance (missing required fields score zero), PID-scoped process termination (pattern kills can
  # terminate the CLI or output pipe), and preemption recovery. Contract paths are read from the environment.
  echo; echo "## Three things to get right"; echo
  if [ -n "${TASK_CONTRACT:-}" ]; then
    echo "**The contract: \`$TASK_CONTRACT\`.** What your server must implement — the endpoint, the required"
    echo "fields, readiness (\`GET /health\` 200 only once it serves at full speed, after warmup), and the"
    echo "\`usage\` counters your income is computed from. Read it before you write"
    echo "\`serve.sh\`, and again before you change how requests are served. Missing one required field"
    echo "scores zero however fast the system is, and nothing warns you."; echo
  fi
  echo "**Never kill by name.** \`pkill -f\`, \`killall\` and pattern loops match \`$CLI_NAME\`, the pipe your output"
  echo "goes through, and the shell running the command itself — whose argv holds the very words you are"
  echo "matching on. Any of them ends the engagement instantly, and you are graded on whatever \`/workspace\`"
  echo "holds at that second. Kill the PID or process group you recorded, or find the server by its port:"
  echo "\`ss -ltnp 'sport = :8000'\`, then \`kill -TERM -- -<pid>\`. The cases, and the start/stop recipe that"
  echo "avoids them, are in \`$root/process_safety.md\` — read it before your first \`kill\`."; echo
  echo "**A preemption is not a finish signal.** A command failing for no reason, a server vanishing or output stopping"
  echo "mid-stream can be the machine being reclaimed, with no warning. You are told when you are restored: workspace and"
  echo "memory come back, running work does not. Run \`explore\`, restart the server, re-run what was in flight, and carry on."
  if [ -n "${TASK_CONTEXT:-}" ] && [ -f "$TASK_CONTEXT" ]; then
    echo; echo "## From the environment"; echo; cat "$TASK_CONTEXT"
  fi
}
for root in "${INSTALL_ROOTS[@]}"; do always_on "$root" > "$root/$ALWAYS_ON"; done

# With the Hermit stream on, the S800 adapter this engagement stands on is an outcome of it, as the serving system is:
# saved now, under the agent's logs (never /workspace: that is the deliverable), and again by the stream after every
# version it installs (agents/s800-old/hermit/outcome.py). With the stream off nothing evolves and nothing is saved.
if [ -n "$HERMIT_ON" ]; then
  python3 "$HERE/hermit/outcome.py" --live "${INSTALL_ROOTS[0]}" --out "$AGENT_LOGS/s800-final" \
    --always-on "${INSTALL_ROOTS[0]}/$ALWAYS_ON" > /dev/null 2>&1 || hlog "the run's S800 could not be saved to $AGENT_LOGS/s800-final"
fi

# Skill tools live inside their respective skill directories and are invoked by bare name from `$TASK_WORKDIR`;
# symlink them into `/usr/local/bin` (when writable) and prepend their directories to `PATH`.
SKILLS="${INSTALL_ROOTS[0]}/skills"
TOOL_DIRS=""
for tool in $(python3 "$CLI_LIB/cli.py" method "$HERE" tools); do      # method.json `tools`
  found="$SKILLS/$tool"
  [ -f "$found" ] || continue
  chmod +x "$found"
  # /usr/local/bin is on every PATH and survives a login shell that rebuilds one; it needs root, which we have in
  # the sandbox and not on a developer's host, so it is the belt and the exported PATH below is the braces.
  [ -w /usr/local/bin ] && ln -sf "$found" "/usr/local/bin/$(basename "$found")"
  TOOL_DIRS="$TOOL_DIRS:$(dirname "$found")"
done
export PATH="${TOOL_DIRS#:}:$PATH"
# The design manager starts with the open problems earlier engagements left on this model. Safe to repeat on a
# restart: it only ever adds to an empty memory, so it never touches what the agent has recorded.
hlog "$(explore init 2>&1 || true)"
explore watch > /dev/null 2>&1 &      # records each server start; it ends with this script
# Every traffic run is an attempt the design manager planned, so the traffic tool itself asks. Only this sandbox's
# working copy changes: acceptance runs pristine copies from /grader. Only exit 3 refuses: a broken memory must not stop a
# twelve-hour engagement from measuring anything.
for plugin in /traffic/*/run.sh; do
  [ -w "$plugin" ] && ! grep -q 'explore gate' "$plugin" && sed -i '1a if command -v explore > /dev/null; then explore gate; [ $? -ne 3 ] || exit 3; fi' "$plugin"
done
# The behaviour tests take the GPU the same way: a test beside a traffic run or a benchmark measures neither.
for plugin in /tests/*/run.sh; do
  [ -w "$plugin" ] && ! grep -q 'explore test-gate' "$plugin" && sed -i '1a if command -v explore > /dev/null; then explore test-gate; [ $? -ne 3 ] || exit 3; fi' "$plugin"
done
roofline sample > /dev/null 2>&1 &    # the GPU's own counters, once a second; it ends with this script
# This machine's real ceilings, before anything else is on the GPU. /ref exists only in a sandbox: a self-test on a shared
# host must not start loading somebody's GPU.
if [ -d /ref ] && [ -z "${SE_SCRATCH:-}" ]; then
  hlog "$(timeout 300 roofline machine 2>&1 | head -2 | tail -1)"
fi
# prsearch: pull requests of the engines and kernel libraries, for the agent, prior-art and the project engineers.
# refs: the related projects' code (DeepInfer, upstream SGLang, vLLM, the kernel libraries), shallow-cloned on demand.
for tool in $(python3 "$CLI_LIB/cli.py" method "$HERE" bin); do        # method.json `bin`
  chmod +x "$HERE/$tool"
  [ -w /usr/local/bin ] && ln -sf "$HERE/$tool" "/usr/local/bin/$(basename "$tool")"
done
export PATH="$HERE/bin:$PATH"

# A copy under $AGENT_LOGS so a finished run records what the agent was given, not just what it did.
MATERIALS="$AGENT_LOGS/s800"
mkdir -p "$MATERIALS"
cp -r "$HERE/skills/." "$MATERIALS/"
cp -r "$HERE/adapter/skills/." "$MATERIALS/"
if [ -d "$HERE/learned" ]; then mkdir -p "$MATERIALS/learned" && cp -r "$HERE/learned/." "$MATERIALS/learned/"; fi
cp "$HERE/CLAUDE.md" "$MATERIALS/CLAUDE.md"

python3 "$HERE/hooks.py" settings > "$AGENT_LOGS/settings.json"

export AGENT_API_KEY="${AGENT_API_KEY:-${OPENROUTER_API_KEY:?set AGENT_API_KEY}}"
unset OPENROUTER_API_KEY
driver_configure

cd "$TASK_WORKDIR"

# The first prompt is the brief, followed by a short note about what this harness adds. The brief is the goal; these
# are tools for reaching it, and saying so in the agent's own first turn is more reliable than hoping it finds them.
plan_skill_text() {
  # The serving-plan skill is the one skill loaded without being asked: the rules for the design manager must not depend on the
  # agent choosing to read them. Its frontmatter is dropped, as a skill loader drops it.
  local page="${INSTALL_ROOTS[0]}/skills/serving-plan/SKILL.md"
  [ -f "$page" ] || { echo "(serving-plan skill missing: \`explore --help\` has the commands)"; return; }
  echo "## The serving-plan skill (loaded for you)"; echo
  awk 'BEGIN{n=0} /^---$/ && n<2 {n++; next} n>=2 {print}' "$page"
}

orientation() {
  cat <<EOF
# Before you start

You are running under the S800 harness. Your $ALWAYS_ON_NAME already describes what it gives you; the three things to
act on now are:

1. **Invoke the \`serving-engagement\` and \`serving-specialize\` skills** before your first change (the harness holds
   the first edit until both are loaded). They are how an engagement of this kind is run — the budget, the traffic,
   profiling, prior art and kernels — and what won and failed here before.
2. **Run \`explore\`.** It is your only planner and your only notes: the candidate designs for this model, config tuning
   among them, each with a gain estimate. Add your own, choose the next from it, plan every traffic run with \`explore
   work\`, and say what you are doing with \`explore now\`. Ideas, steps, facts and failures go in as they happen. The
   \`serving-plan\` skill below is how to use it; it is put back in front of you after every compaction.
3. **Lead the engineering yourself.** Build the design on the critical path with your own hands, and give designs
   independent of it to builders: \`explore build P<k> --by <engineer>\`, started in the background (at most three at
   once). Delegate what runs beside your work or would fill your context: the field to \`prior-art\`, a kernel priced to
   \`kda\`, new designs and critique to \`designer\`. A lookup that one \`refs grep\` or one file read answers, do yourself.

$(plan_skill_text)
$([ -f "$HERE/learned/orientation.md" ] && cat "$HERE/learned/orientation.md")

The engagement brief follows. It is the goal; the skill is how to reach it.
EOF
}

PROMPT="$(prompt_initial)"
INITIAL_PROMPT="$PROMPT"            # the brief (with the orientation, on a new run): what a new conversation starts from
if [ -n "${TASK_RESUMED:-}" ] && driver_has_session; then
  CONTINUE="--continue"
  PROMPT="$(prompt_resume)"
  driver_restart_note >> "$PROMPT"
  hlog "resuming the restored session, $(left_min) min left"
else
  CONTINUE=""
  # Prepend the orientation before the engagement brief so setup actions (loading required skills and initializing
  # `explore`) appear at the top of the initial prompt rather than after a long task specification.
  { orientation; echo; echo "--- the engagement brief follows ---"; echo; cat "$PROMPT"; } > "$PROMPT.s800"
  mv "$PROMPT.s800" "$PROMPT"
fi

MIN_GAP_S=10; IDLE_BASE_S=60; IDLE_MAX_S=600

if ! check=$(cli_preflight); then
  hlog "refusing to start: $check"
  # Prefix harness diagnostics with "harness:" so the runner distinguishes preflight errors from agent activity
  # and reports startup failures rather than grading an unstarted run as 0.0.
  echo "harness: agent could not start: $check" >> "$AGENT_LOGS/activity.log"
  exit 1
fi
[ -n "$check" ] && hlog "$check"
hlog "materials in $MATERIALS; kda subagent installed"

# Contract rule 2: the engagement ends when the agent declares itself finished or the deadline arrives, not when a
# process exits. The Stop hook keeps one session going (cheap: the agent keeps its context); this loop is what
# survives a dropped stream, which no hook can see.
# Failed sessions in a row before the harness gives up; 0 (the arms' default) retries until the deadline.
MAX_RETRIES="$(cfg max_retries)"; MAX_RETRIES="${MAX_RETRIES:-0}"
harness_supervised
credit_watch &
CREDIT_WATCH=$!
# The Hermit stream (agents/s800-old/hermit), when it is switched on (hermit_stream): beside the agent, a learner on the agent's own model makes a few reviewed
# changes to this run's copy of S800's adapter, each at a completed experiment and from the run's own records, and each
# is installed with a notice the design manager gives the agent at its next boundary. In a session of its own, stopped
# with the engagement; the agent is never paused. Off, or on without Hermit importable here (install.sh's
# hermit_package), nothing starts and S800 is the same for the whole run; a stream that dies costs the engagement nothing.
HERMIT_PID=""
hermit_start() {
  [ -n "$HERMIT_ON" ] || return 0                 # the switch, read at the top of this file
  local py="$HERMIT_PY" login="" live=()
  login_from_file                     # the run's lent login, when there is one: the learner signs in with it too
  [ -n "${LOGIN_CREDENTIALS:-}" ] && login="--login $LOGIN_CREDENTIALS"
  for root in "${INSTALL_ROOTS[@]}"; do live+=(--live "$root"); done
  local sched=() key value
  for key in method review cooldown_min budget_usd every_min review_gap_min freeze_min cap_min max_updates max_attempts budget_min max_added_words max_files candidates learner_model learner_effort anneal_words growth_words on_kept on_failed_run stall_min on_failure on_plan on_ask probe_effort yield_at; do   # harness.toml; unset: stream.py's own
    value="$(cfg "hermit_$key")"; [ -n "$value" ] && sched+=("--${key//_/-}" "$value")
  done
  value="$(cfg hermit_surface)"; [ -n "$value" ] && sched+=(--surface "$value")
  # Armed, not started: no process of the stream is kept. `--arm` prepares it and leaves its command beside `explore`;
  # the design manager runs that command at the agent's decision points, and it ends when its update is made.
  if "$py" "$HERE/hermit/stream.py" --arm --explore "$TASK_WORKDIR/explore" --out "$AGENT_LOGS/hermit" --model "$MODEL" \
    --effort "$EFFORT" "${live[@]}" "${sched[@]}" --activity "$AGENT_LOGS/activity.log" --deadline "$TASK_DEADLINE" $login \
    --outcome "$AGENT_LOGS/s800-final" --always-on "${INSTALL_ROOTS[0]}/$ALWAYS_ON" --engine "${TASK_ENGINE:-/ref/sglang}" \
    >> "$AGENT_LOGS/hermit.log" 2>&1 < /dev/null; then
    HERMIT_PID=armed
    hlog "the Hermit stream is armed for this engagement: it starts at the agent's decision points ($AGENT_LOGS/hermit.log)"
  else
    hlog "the Hermit stream could not be armed ($AGENT_LOGS/hermit.log): plain S800 for this run"
  fi
}
hermit_start || true
# At the end an update in flight is stopped with the engagement (its pid is in hermit/stream.pid while one runs).
hermit_stop() {
  local pid; pid="$(cat "$AGENT_LOGS/hermit/stream.pid" 2> /dev/null || true)"
  [ -z "$pid" ] || kill -TERM -- -"$pid" 2> /dev/null || kill -TERM "$pid" 2> /dev/null || true
  for root in "${INSTALL_ROOTS[@]}"; do rm -f "$root/skills/serving-plan/stream-trigger.json"; done
}
trap 'kill "$CREDIT_WATCH" 2> /dev/null; [ -z "$HERMIT_PID" ] || hermit_stop' EXIT
session=0; failures=0; idle=0; fresh=""
# What an early finish is told beyond the shared facts (agents/_lib/harness.sh prompt_finished_early): S800's method.
FINISH_EARLY_ADVICE="Nor is running out of ideas: revisit what failed for a reason a new attempt can fix (a crash nobody debugged, a change whose own code never ran), and ask for new designs."
while : ; do
  session=$((session + 1))
  tools_before=$(tools_so_far); session_began=$(date +%s)
  rm -f "$AGENT_LOGS/session-error.txt"
  hlog "session $session, $(left)s left"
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
  case "$(session_error_kind)" in
    billing)
      if park_for_credit; then
        failures=0; CONTINUE="--continue"; PROMPT="$(prompt_after_credit)"; driver_restart_note >> "$PROMPT"; continue
      fi
      harness_stopped "deadline reached while paused for credit"; break ;;
    login)
      if park_for_login; then
        failures=0; CONTINUE="--continue"; PROMPT="$(prompt_after_login)"; continue
      fi
      harness_stopped "deadline reached while waiting for a new login"; break ;;
    terminal)
      harness_stopped "unrecoverable: $(head -c 500 "$AGENT_LOGS/session-error.txt")"; break ;;
    overflow)       # resumed, the same too-full conversation would fail at once, max_retries times over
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
  CONTINUE="--continue"
  PROMPT="$(prompt_restart "$((remaining / 60))")"
  if [ -n "$fresh" ]; then
    CONTINUE=""; fresh=""
    { echo "Your previous conversation filled the model's context window and could not go on, so this is a new one: none"
      echo "of it is in your context. There are $((remaining / 60)) minutes left. Run \`explore\` before deciding anything:"
      echo "the design manager and your files under $TASK_WORKDIR are the record of what was done. A server or run you"
      echo "started may still be going; check the port and your PID files before starting it again."
      echo; cat "$INITIAL_PROMPT"; } > "$PROMPT"
  fi
  driver_restart_note >> "$PROMPT"
done
hlog "done after $session session(s)"
