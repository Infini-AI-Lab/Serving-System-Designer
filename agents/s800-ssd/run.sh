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
# compile caches: begin
# One fixed directory for every compile and JIT cache the agent's servers and benchmarks write, so the second start of
# an engine (a sweep variant, a load step, a relaunch after a patch) loads its kernels instead of compiling them again,
# and a kernel a benchmark compiled is the one the server finds. The names and the layout are SGLang's own
# (python/sglang/srt/environ.py: SGLANG_CACHE_DIR, SGLANG_JIT_CACHE_DIR, SGLANG_DG_CACHE_DIR and
# third_party_cache_defaults; DeepGEMM reads DG_JIT_CACHE_DIR, FlashInfer appends .cache/flashinfer to its workspace
# base): set here, they hold whichever process imports Triton, Inductor, FlashInfer or DeepGEMM first, which the
# engine's own redirect does not when a library was imported before it. Outside /workspace, which is the graded
# deliverable, copied at every checkpoint and synced to the host: the caches run to gigabytes. A cache changes how long
# a start takes, never what is served. A value already set wins (S800_COMPILE_CACHE moves the whole directory).
COMPILE_CACHE="${S800_COMPILE_CACHE:-$HOME/.cache/s800-compile}/sglang"
: "${SGLANG_CACHE_DIR:=$COMPILE_CACHE}" "${SGLANG_JIT_CACHE_DIR:=$COMPILE_CACHE/jit}" \
  "${SGLANG_DG_CACHE_DIR:=$COMPILE_CACHE/deep_gemm}" "${DG_JIT_CACHE_DIR:=$COMPILE_CACHE/deep_gemm}" \
  "${TRITON_CACHE_DIR:=$COMPILE_CACHE/triton}" "${TORCHINDUCTOR_CACHE_DIR:=$COMPILE_CACHE/inductor}" \
  "${TILELANG_CACHE_DIR:=$COMPILE_CACHE/tilelang}" "${CUDA_CACHE_PATH:=$COMPILE_CACHE/nv}" \
  "${FLASHINFER_WORKSPACE_BASE:=$COMPILE_CACHE}"
export SGLANG_CACHE_DIR SGLANG_JIT_CACHE_DIR SGLANG_DG_CACHE_DIR DG_JIT_CACHE_DIR TRITON_CACHE_DIR TORCHINDUCTOR_CACHE_DIR \
  TILELANG_CACHE_DIR CUDA_CACHE_PATH FLASHINFER_WORKSPACE_BASE
mkdir -p "$SGLANG_CACHE_DIR" 2> /dev/null || true
# compile caches: end
source "$HERE/../_lib/cli/cli.sh"           # cli_load, cli_install, cli_preface, cli_context, cli_preflight (README.md there)
if ! cli_load "$HERE"; then
  hlog "refusing to start: $CLI_ERROR"
  echo "harness: agent could not start: $CLI_ERROR" >> "$AGENT_LOGS/activity.log"
  exit 1
fi
driver_setup
# THE SWITCH for S800 improving itself during this run (the Hermit stream, agents/s800-ssd/hermit): harness.toml's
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
# Inner/outer loop design source: `catalog` restricts non-config designs to outer-loop offers (`explore take`, `explore ask`;
# `explore offer`), `advise` adds outer-loop offers alongside agent-authored designs, and `any` allows direct design creation
# (always used when the Hermit stream is off).
DESIGN_SOURCE="$(cfg design_source)"
[ "${HERMIT_ON:-0}" = 1 ] || DESIGN_SOURCE=any
export S800_DESIGN_SOURCE="${DESIGN_SOURCE:-catalog}"
if [ "${HERMIT_ON:-0}" != 1 ]; then PAGE_MODE=single; elif [ "$S800_DESIGN_SOURCE" = catalog ]; then PAGE_MODE=catalog; else PAGE_MODE=advise; fi
# Discoveries (harness.toml's discoveries, on by default): a design no card holds that pays is recorded and written up,
# both loops' pages encourage designing past the cards (page_mode.py's `discoveries` passages, method.json's env-gated
# clauses), and the cards discovered in earlier engagements install with the skills (each skill's discovered.md, beside
# its techniques.md; install_method.py drops them while the switch is off).
# Off: none of it, for explore, the hooks, the stream and the install alike.
case "$(cfg discoveries)" in False|false|0) export S800_DISCOVERIES=0 ;; *) export S800_DISCOVERIES=1; PAGE_MODE="$PAGE_MODE,discoveries" ;; esac
# Render the mode-specific session goal (`goal.md` filtered via `page_mode.py`) consumed by the CLI driver on the initial session.
mkdir -p "$AGENT_LOGS"
python3 "$HERE/page_mode.py" "$PAGE_MODE" < "$HERE/goal.md" > "$AGENT_LOGS/goal.md"
export AGENT_GOAL_FILE="$AGENT_LOGS/goal.md"
# The skills, the subagent role pages (shared parts put back in; harness.toml subagents_off leaves out the roles no
# engagement has asked for, each of which costs a description in the agent's tool list on every call), the learned
# layer of a harness standing on this one, and process_safety.md: into every root the CLI reads, in its words.
cli_install

# The always-on layer, kept short because it costs context every turn. The environment's own context file, if it gave
# one, is appended: it is what the task wants kept in view.
always_on() {                       # $1: an install root
  local root="$1"
  cli_preface "$root"
  # The page's wording for this engagement's loops (page_mode.py): the outer loop designs (catalog), it designs beside an
  # agent that also takes techniques and designs of its own (advise), or no outer loop runs (single).
  cli_context "$root" | python3 "$HERE/page_mode.py" "$PAGE_MODE"
  # With the Hermit stream on: the adapter's own page (agents/s800-ssd/adapter/ADAPTER.md, installed in this CLI's words),
  # which says a stream follows the engagement and what it may change. It is the one part of this file the stream may
  # change (hermit/pipeline.py writes it here again). With the stream off it is not installed and nothing is added.
  if [ -n "$HERMIT_ON" ] && [ -f "$root/ADAPTER.md" ]; then echo; cat "$root/ADAPTER.md"; fi
  # The engine as this task installed it, and where the pages differ from it (agents/s800-ssd/skill_flags.py --notes): the
  # pages are checked against one SGLang version and a task pins its own, so a new pin needs no edit to any page.
  if [ -d "${TASK_ENGINE:-/ref/sglang}/python/sglang" ]; then
    echo; python3 "$HERE/skill_flags.py" --notes --engine "${TASK_ENGINE:-/ref/sglang}" 2> /dev/null || true
  fi
  echo; echo "## Where the skills live"; echo
  cli_vocab skills_intro companions="designs.md, leap.md, time.md, method.md, profiling.md"; echo
  echo '```'
  for doc in "$root/skills"/*/*.md; do [ -f "$doc" ] && case "$doc" in */discovered.md|*/discovered-cards.md) ;; *) echo "$doc" ;; esac; done
  echo '```'
  # The records (adapter/records, installed beside skills/): earlier engagements' examples, mistakes and patterns, one store.
  if [ -d "$root/records" ]; then
    echo "The records, one store of what engagements before this one measured and got wrong, a reference for both loops (\`explore examples\`, \`explore negatives\`):"
    echo '```'
    for doc in "$root/records"/*.md; do [ -f "$doc" ] && [ "$(basename "$doc")" != README.md ] && echo "$doc"; done
    echo '```'
  fi
  echo "Each layer skill's techniques.md holds reference cards, looked up when a profile's loss matches one (\`techniques --signal ID\`): not the space of designs, and a design no card holds is as valid."
  # The cards discovered in engagements before this one (each skill's discovered.md, installed with the skills only with
  # discoveries on): listed apart, never mixed into a skill's techniques.md.
  if [ "${S800_DISCOVERIES:-1}" = 1 ] && ls "$root/skills"/*/discovered.md > /dev/null 2>&1; then
    echo "Cards discovered in engagements before this one, each a reference from the run it came from, kept apart from the skills' own (\`techniques\` lists them under their own heading):"
    echo '```'
    for doc in "$root/skills"/*/discovered.md "$root/skills"/serving-research/discovered-cards.md; do [ -f "$doc" ] && echo "$doc"; done
    echo '```'
  fi
  # Three rules that are stated in the brief and needed long after it. The brief is the first message and does
  # not survive compaction; measured on four finished runs, every agent opened the contract exactly once, in
  # one case 142 messages into a 240,580-message run. Each of these costs the whole engagement when it is
  # forgotten -- a server that misses the contract scores zero, a pattern kill ends the session, and a
  # preemption read as an ending stops a run with hours left. The contract's path comes from the
  # environment, so this stays true for a task that keeps it somewhere else.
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
# version it installs (agents/s800-ssd/hermit/outcome.py). With the stream off nothing evolves and nothing is saved.
if [ -n "$HERMIT_ON" ]; then
  python3 "$HERE/hermit/outcome.py" --live "${INSTALL_ROOTS[0]}" --out "$AGENT_LOGS/s800-final" \
    --always-on "${INSTALL_ROOTS[0]}/$ALWAYS_ON" > /dev/null 2>&1 || hlog "the run's S800 could not be saved to $AGENT_LOGS/s800-final"
fi

# Each tool lives in the skill that explains it, and is invoked by bare name from an agent whose cwd is $TASK_WORKDIR.
# A skill directory is not on anyone's PATH, so without this every one of them is "command not found" -- which is
# exactly how they were shipped the first time, and the file-exists check did not notice.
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
explore watch --parent $$ > /dev/null 2>&1 &      # records each server start; it ends with this script ($$: see cmd_watch)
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
roofline sample --parent $$ > /dev/null 2>&1 &    # the GPU's own counters, once a second; it ends with this script
# Measure hardware roofline ceilings before starting workloads (`/ref` guards against running on a shared host outside a sandbox).
# Release the sandbox GPU reservation holder first so `roofline machine` sees free GPU memory.
if [ -d /ref ] && [ -z "${SE_SCRATCH:-}" ]; then
  [ -f /opt/_lib/gpu_holder.py ] && python3 /opt/_lib/gpu_holder.py --release --wait 15 > /dev/null 2>&1 || true
  hlog "$(timeout 420 roofline machine 2>&1 | head -2 | tail -1)"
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
if [ -d "$HERE/adapter/records" ]; then mkdir -p "$MATERIALS/records" && cp -r "$HERE/adapter/records/." "$MATERIALS/records/"; fi
# The discovered cards came with the adapter's skills; with discoveries off the agent was given none of them.
if [ "${S800_DISCOVERIES:-1}" != 1 ]; then rm -f "$MATERIALS"/*/discovered.md "$MATERIALS"/serving-research/discovered-cards.md; fi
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
  # rendered for this engagement's loops, as the always-on page and the goal are (page_mode.py)
  python3 "$HERE/page_mode.py" "$PAGE_MODE" <<EOF
# Before you start

You are running under the S800 harness. Your $ALWAYS_ON_NAME already describes what it gives you; the three things to
act on now are:

1. **Invoke the \`serving-engagement\` and \`serving-specialize\` skills** before your first change (the harness holds
   the first edit until both are loaded). They are how an engagement of this kind is run — the budget, the traffic,
   profiling, prior art and kernels — and what won and failed here before.
2. **Run \`explore\`, the design manager.** It is your only plan and your only notes: the designs for this model, config
   tuning among them, each with a gain estimate.
<!-- when: catalog -->
   Designs above config are the outer loop's offers (\`explore take C<k>\`; \`explore ask\` asks for one).
<!-- when: advise single -->
   Add your own (\`explore add\`) or take a technique (\`explore take "NAME"\`).
<!-- end -->
   Choose the next design from it, plan every traffic run with \`explore work\`, and say what you are doing with
   \`explore now\`. Ideas, steps, facts and failures go in as they happen. The \`serving-plan\` skill below is how to
   use it; it is put back in front of you after every compaction.
3. **Lead the engineering yourself.** Build the design on the critical path with your own hands, and give designs
   independent of it to builders: \`explore build P<k> --by <engineer>\`, started in the background (at most three at
   once). Delegate what runs beside your work or would fill your context: a kernel priced to \`kda\`.
<!-- when: catalog advise -->
   The field's research and new designs are the outer loop's (\`explore ask\`), and its offers carry their sources.
<!-- when: single -->
   The field's research goes to the \`designer\` and \`prior-art\` subagents.
<!-- end -->
   A lookup that one \`refs grep\` or one file read answers, do yourself.

$(plan_skill_text)
$([ -f "$HERE/learned/orientation.md" ] && cat "$HERE/learned/orientation.md")

The engagement brief follows: what is graded and the task's rules. Your goal is the reward it defines, by the deadline;
the skills are how to reach it.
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
  # The orientation goes FIRST, and asks for an action rather than describing a resource. Appended after a
  # three-thousand-word brief it was never reached: the first S800 run opened none of the eight materials, formed
  # its plan from the brief alone, and the harness's contribution was an unread directory.
  { orientation; echo; echo "--- the engagement brief follows ---"; echo; cat "$PROMPT"; } > "$PROMPT.s800"
  mv "$PROMPT.s800" "$PROMPT"
fi

MIN_GAP_S=10; IDLE_BASE_S=60; IDLE_MAX_S=600

if ! check=$(cli_preflight); then
  hlog "refusing to start: $check"
  # "harness:" marks this as the harness talking about itself. The runner counts unmarked lines as evidence
  # the agent did something, and without the marker this very message was that evidence -- so a preflight
  # failure looked like a run that had started, and got graded 0.0 instead of reported as a failure to start.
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
# Arm the Hermit outer loop (`agents/s800-ssd/hermit`) when `hermit_stream` is enabled and `hermit` is importable.
# Reviews run asynchronously alongside the main agent and install validated adapter updates with notices surfaced by `explore`.
# `hermit_watch` polls every `HERMIT_WATCH_S` seconds to re-arm or trigger the stream if needed (`hermit/stream.py --watch`).
HERMIT_PID=""
HERMIT_ARGS=()
HERMIT_WATCH_S=${HERMIT_WATCH_S:-120}
hermit_start() {
  [ -n "$HERMIT_ON" ] || return 0                 # the switch, read at the top of this file
  local py="$HERMIT_PY" login="" live=()
  login_from_file                     # the run's lent login, when there is one: the learner signs in with it too
  [ -n "${LOGIN_CREDENTIALS:-}" ] && login="--login $LOGIN_CREDENTIALS"
  for root in "${INSTALL_ROOTS[@]}"; do live+=(--live "$root"); done
  local sched=() key value
  for key in method profile_focus review cooldown_min budget_usd build build_usd point_usd every_min review_gap_min freeze_min cap_min max_updates max_attempts budget_min max_added_words max_files candidates learner_model learner_effort anneal_words growth_words on_kept on_failed_run stall_min on_failure on_plan on_ask probe_effort yield_at; do   # harness.toml; unset: stream.py's own
    value="$(cfg "hermit_$key")"; [ -n "$value" ] && sched+=("--${key//_/-}" "$value")
  done
  value="$(cfg hermit_surface)"; [ -n "$value" ] && sched+=(--surface "$value")
  # Armed, not started: no process of the stream is kept. `--arm` prepares it and leaves its command beside `explore`;
  # the design manager runs that command at the agent's decision points, and it ends when its update is made.
  HERMIT_ARGS=(--explore "$TASK_WORKDIR/explore" --out "$AGENT_LOGS/hermit" --model "$MODEL" \
    --effort "$EFFORT" "${live[@]}" "${sched[@]}" --activity "$AGENT_LOGS/activity.log" --deadline "$TASK_DEADLINE" $login \
    --outcome "$AGENT_LOGS/s800-final" --always-on "${INSTALL_ROOTS[0]}/$ALWAYS_ON" --engine "${TASK_ENGINE:-/ref/sglang}")
  if "$py" "$HERE/hermit/stream.py" --arm "${HERMIT_ARGS[@]}" >> "$AGENT_LOGS/hermit.log" 2>&1 < /dev/null; then
    HERMIT_PID=armed
    hlog "the Hermit stream is armed for this engagement: it starts at the agent's decision points ($AGENT_LOGS/hermit.log)"
  else
    hlog "the Hermit stream could not be armed ($AGENT_LOGS/hermit.log): plain S800 for this run"
  fi
}
hermit_start || true
# The stream's watchdog: one look every HERMIT_WATCH_S while the engagement runs (a stream that was never armed is armed
# by it too). What it did goes to harness.log here and to hermit.log by the stream itself. Ends with the harness.
hermit_watch() {
  local said
  while sleep "$HERMIT_WATCH_S"; do
    [ "$(left)" -gt 60 ] || break
    said="$("$HERMIT_PY" "$HERE/hermit/stream.py" --watch "${HERMIT_ARGS[@]}" 2>> "$AGENT_LOGS/hermit.log" < /dev/null)" || true
    [ -n "$said" ] && hlog "$said"
  done
}
HERMIT_WATCH=""
if [ -n "$HERMIT_ON" ] && [ "${#HERMIT_ARGS[@]}" -gt 0 ]; then hermit_watch & HERMIT_WATCH=$!; fi
# At the end an update in flight is stopped with the engagement (its pid is in hermit/stream.pid while one runs).
hermit_stop() {
  local pid; pid="$(cat "$AGENT_LOGS/hermit/stream.pid" 2> /dev/null || true)"
  [ -z "$pid" ] || kill -TERM -- -"$pid" 2> /dev/null || kill -TERM "$pid" 2> /dev/null || true
  for root in "${INSTALL_ROOTS[@]}"; do rm -f "$root/skills/serving-plan/stream-trigger.json"; done
}
trap 'kill "$CREDIT_WATCH" 2> /dev/null; [ -z "$HERMIT_WATCH" ] || kill "$HERMIT_WATCH" 2> /dev/null; [ -z "$HERMIT_PID" ] || hermit_stop' EXIT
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
  # The first session opened with the CLI's goal (the drivers' AGENT_GOAL_FILE). If it called no tool, the CLI did not
  # take the goal, or the model never read the brief: the next session is a new one that starts from the brief itself.
  if [ "$session" = 1 ] && [ -e "$AGENT_LOGS/goal-tried" ] && [ "$(tools_so_far)" -le "$tools_before" ]; then
    hlog "the goal session called no tool; the next session is a new one with the brief"
    fresh=1
  fi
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
  if [ -n "$fresh" ] && [ "$session" = 1 ] && [ -e "$AGENT_LOGS/goal-tried" ]; then
    CONTINUE=""; fresh=""; cp "$INITIAL_PROMPT" "$PROMPT"
  elif [ -n "$fresh" ]; then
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
