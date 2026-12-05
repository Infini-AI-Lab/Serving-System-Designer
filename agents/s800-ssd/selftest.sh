#!/bin/bash
# Host-side smoke test for S800 hooks and harness installation (no model or sandbox required).
# Covers the Stop finish gate and default harness installation (with the Hermit stream enabled), verifying that
# pages, subagents, skills, tools, and rules are installed where Claude Code expects them. Companion suites cover
# explore lifecycle/loops (`test_explore_lifecycle.py`, `test_per_dollar.py`, `test_two_loops.py`), hook states
# (`test_hooks_state.py`, `test_bench.py`), build line (`test_build_line.py`), stream/adapter (`test_hermit_stream.sh`,
# `test_policy_adapter.py`, `test_adapter.sh`), simulator (`test_simulate.py`), skill lint (`skill_lint.py`), CLI
# drivers (`agents/_lib/cli/selftest.sh`), and profiling tools (`test_profiling_tools.sh`).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${PY:-python3}"
ROOT="$(mktemp -d)"; trap 'rm -rf "$ROOT"' EXIT
mkdir -p "$ROOT/logs" "$ROOT/work" "$ROOT/home" "$ROOT/bin" "$ROOT/scratch"
# The hooks also scan a scratch root for result.json (the brief writes RESULT_DIR=/tmp/...).
# Point it at an empty dir, or a stray result.json on the developer's machine decides the test.
export SE_SCRATCH="$ROOT/scratch"
# The hooks ask the design manager for what they say, by bare name, as they do in the sandbox.
export PATH="$HERE/skills/serving-plan:$HERE/skills/serving-measurement:$HERE/skills/serving-fundamentals:$PATH"
# A harness writes outside its own directories -- the subagent goes to ~/.claude/agents, which Claude Code is the
# only thing that reads. Give the test its own HOME, or running it edits the config of whoever ran it. It did.
export HOME="$ROOT/home"

# $1: seconds already spent, $2: seconds left, $3: "done" or "working". Echoes the hook's JSON (empty = allowed).
hook() {
  local spent="$1" left="$2" done_state="$3"
  "$PY" - "$ROOT" "$spent" <<'PY'
import json, sys, time
root, spent = sys.argv[1], float(sys.argv[2])
json.dump({"checkpoints": [], "start": time.time() - spent}, open(f"{root}/logs/hooks-state.json", "w"))
PY
  AGENT_LOGS="$ROOT/logs" TASK_WORKDIR="$ROOT/work" \
  TASK_DONE_CMD="$([ "$done_state" = done ] && echo true || echo false)" \
  TASK_DEADLINE="$("$PY" -c "import time,sys; print(int(time.time()) + int(sys.argv[1]))" "$left")" \
  AGENT_CONFIG='{"finish_gate":true,"finish_gate_fraction":0.6}' \
    "$PY" "$HERE/hooks.py" stop < /dev/null
}

# Same call, but WITHOUT resetting hooks-state.json -- so state the hook wrote (gate_shown) survives. Needed to
# test that the questions come once and the finish is still sent back.
hook_again() {
  local left="$1" done_state="$2"
  AGENT_LOGS="$ROOT/logs" TASK_WORKDIR="$ROOT/work" \
  TASK_DONE_CMD="$([ "$done_state" = done ] && echo true || echo false)" \
  TASK_DEADLINE="$("$PY" -c "import time,sys; print(int(time.time()) + int(sys.argv[1]))" "$left")" \
  AGENT_CONFIG='{"finish_gate":true,"finish_gate_fraction":0.6}' \
    "$PY" "$HERE/hooks.py" stop < /dev/null
}

verdicts() { "$PY" -c "
import json; st = json.load(open('$ROOT/logs/hooks-state.json'))
print(' '.join(s['verdict'] for s in st.get('stops', [])))"; }


# 1. Not finished with time left: blocked, as the claude-code hook also does.
out=$(hook 3600 25200 working)
grep -q '"decision": "block"' <<< "$out" || { echo "FAIL: an unfinished engagement was allowed to stop"; exit 1; }
echo "ok: an unfinished engagement is held open"

# 2. Finished early with no evidence: blocked, and the message must name what is missing and how to fix it.
out=$(hook 3600 25200 done)
grep -q '"decision": "block"' <<< "$out" || { echo "FAIL: an early finish with no evidence was allowed"; exit 1; }
grep -q "full-length traffic run" <<< "$out" || { echo "FAIL: the gate did not say what is missing"; exit 1; }
grep -q -- "->" <<< "$out" || { echo "FAIL: the gate did not say how to fix it"; exit 1; }
echo "ok: an early finish with no evidence is asked for evidence, specifically"


# 3. Finished near the deadline: allowed. The gate is about early stops, not about stopping.
out=$(hook 27000 1800 done)
[ -z "$out" ] || { echo "FAIL: a finish near the deadline was blocked: $out"; exit 1; }
echo "ok: a finish late in the budget is allowed"

# 4. Past the deadline: always allowed, whatever the state.
out=$(hook 28800 30 working)
[ -z "$out" ] || { echo "FAIL: the deadline did not release the agent: $out"; exit 1; }
echo "ok: the deadline always releases the agent"


# 6. An early finish is questioned ONCE even with complete evidence, then allowed on the second attempt.
#    Complete evidence used to mean an immediate allow; two engagements walked away from a third of their
#    income that way, both holding every artifact and both reasoning from measurements taken on an earlier build.
mkdir -p "$ROOT/work/runs/traffic" "$ROOT/work/runs/tests/math500"
echo '{"gate": 1, "metrics": {"duration_s": 600}}' > "$ROOT/work/runs/traffic/result.json"
echo '{"gate": 1}' > "$ROOT/work/runs/tests/math500/result.json"
echo "what did not work: the deeper draft chain was rejected; next I would try fusing the verify buffer" \
  > "$ROOT/work/REPORT.md"
out=$(hook 3600 25200 done)
grep -q '"decision": "block"' <<< "$out" || {
  echo "FAIL: an early finish with full evidence was not questioned at all"; exit 1; }
grep -qi "margin" <<< "$out" || { echo "FAIL: the question did not ask about margins"; exit 1; }
grep -q "of the budget left" <<< "$out" || { echo "FAIL: the question did not state the time remaining"; exit 1; }
grep -q "try it on one paired seed" <<< "$out" && grep -q "hedged once on the heaviest" <<< "$out" || { echo "FAIL: the question did not give the judging rule"; exit 1; }
grep -qiE "noise|hard to see|large enough to show" <<< "$out" && { echo "FAIL: the question still talks agents out of small changes"; exit 1; }
echo "ok: an early finish with full evidence is still asked once, about margins and time"


# Declaring finished again while ample budget remains redirects to new design exploration rather than allowing early exit;
# margin questions are asked once, and only finishes within the final budget floor are accepted.
out=$(hook_again 25200 done)
grep -q '"decision": "block"' <<< "$out" && grep -q "designer" <<< "$out" || { echo "FAIL: a second early finish went through: $out"; exit 1; }
grep -qi "margin" <<< "$out" && { echo "FAIL: the questions were asked twice"; exit 1; }
echo "ok: declaring finished again early is sent to the designer, not let through"

# 7. run.sh installs everything where Claude Code, the default harness, actually looks, and the materials where they are not
#    graded. A subagent in the wrong directory is not an error anyone sees: it is a specialist that never exists. One
#    install with the Hermit stream on (the default) and a stand-in for Hermit's python; the stub agent declares the task
#    finished at once, so run.sh installs, starts one session and stops (2 s, where an unfinished one waited 30).
cat > "$ROOT/bin/claude" <<'STUB'
#!/bin/bash
cat > /dev/null
exit 0
STUB
printf '#!/bin/bash\nexit 0\n' > "$ROOT/bin/hermit-python"
chmod +x "$ROOT/bin/claude" "$ROOT/bin/hermit-python"
mkdir -p "$ROOT/fresh" "$ROOT/logs-on"          # untouched: the earlier steps seeded $ROOT/work with evidence
echo "the brief" > "$ROOT/brief.md"
PATH="$ROOT/bin:$PATH" S800_HERMIT_PYTHON="$ROOT/bin/hermit-python" \
TASK_INSTRUCTION="$ROOT/brief.md" TASK_WORKDIR="$ROOT/fresh" AGENT_LOGS="$ROOT/logs-on" \
TASK_DEADLINE="$("$PY" -c "import time; print(int(time.time()) + 90)")" \
TASK_DONE_CMD="true" AGENT_API_KEY=stub \
AGENT_CONFIG='{"model":"m","base_url":"http://127.0.0.1:1","effort":"max","max_budget_usd":1,"max_retries":1,"hermit_stream":true}' \
  timeout 60 bash "$HERE/run.sh" > /dev/null 2>&1 || true

"$PY" -c "
import sys, tomllib
sys.exit(0 if tomllib.load(open(sys.argv[1], 'rb'))['config'].get('hermit_stream') is True else 1)" "$HERE/harness.toml" || {
  echo "FAIL: harness.toml does not switch the Hermit stream on by default"; exit 1; }
grep -q "the Hermit stream is armed for this engagement" "$ROOT/logs-on/harness.log" || { echo "FAIL: a run with the stream on and Hermit installed did not arm it"; exit 1; }
grep -q "the Hermit stream is armed for this engagement" "$ROOT/logs-on/harness.log" || { echo "FAIL: a run with the stream on and Hermit installed did not arm it"; exit 1; }
grep -qF "$(sed -n 1p "$HERE/adapter/ADAPTER.md")" "$HOME/.claude/CLAUDE.md" && grep -q "Skills by layer" "$HOME/.claude/CLAUDE.md" \
  && [ -f "$HOME/.claude/ADAPTER.md" ] && [ -f "$HOME/.claude/skills/serving-plan/horizon.md" ] && [ -f "$HOME/.claude/skills/serving-plan/tunables.toml" ] && [ -f "$HOME/.claude/skills/serving-plan/policy.toml" ] \
  && [ -f "$ROOT/logs-on/s800-final/ADAPTER.md" ] && [ -f "$ROOT/logs-on/s800-final/skills/serving-plan/SKILL.md" ] || {
  echo "FAIL: with the Hermit stream on, the adapter's section, its horizon or settings were not installed, or the run's adapter was not saved"; exit 1; }
echo "ok: the Hermit stream is on by default, and on it installs the adapter's parts and saves the run's adapter"


# EVERY subagent in the source tree, not a named one -- run.sh used to copy kda.md by name, so a second
# specialist would have been installed nowhere and this check would still have passed.
for src in "$HERE/subagents/"[!_]*.md "$HERE/adapter/agents/"*.md; do        # _*.md are shared parts, included into the pages that name them
  base="$(basename "$src")"
  [ -f "$HOME/.claude/agents/$base" ] || {
    echo "FAIL: subagent $base was not installed where Claude Code looks"; exit 1; }
  # A subagent with no name/description is never selected: the description is what the model dispatches on.
  grep -q "^name: " "$HOME/.claude/agents/$base" || { echo "FAIL: $base has no name field"; exit 1; }
  grep -q "^description: " "$HOME/.claude/agents/$base" || {
    echo "FAIL: $base has no description, so nothing will ever delegate to it"; exit 1; }
done
# Each installed page is complete: a shared part is put back where a page names it, and is never a role of its own.
for f in "$HOME/.claude/agents/"*.md; do
  grep -q '{{ *include:' "$f" && { echo "FAIL: $(basename "$f") was installed with its include marker unexpanded"; exit 1; }
done
[ -e "$HOME/.claude/agents/_engineer-common.md" ] && { echo "FAIL: a shared part was installed as a subagent"; exit 1; }
for f in "$HOME/.claude/agents/"*-engineer.md; do
  grep -q "^### MODE integrate" "$f" && grep -q "explore gpu --wait --by <you> --design P<k>" "$f" \
    && grep -q "/workspace/patches/wip/P<k>.patch" "$f" && grep -q "^\*\*Load first:\*\*" "$f" || {
    echo "FAIL: $(basename "$f") lacks the engineers' contract, the build lane or its load-first line"; exit 1; }
done
for f in "$HOME/.claude/agents/"*.md; do
  grep -q "Load first:" "$f" || { echo "FAIL: $(basename "$f") names no skill to load first"; exit 1; }
done
echo "ok: all $(ls "$HERE/subagents/"[!_]*.md "$HERE/adapter/agents/"*.md | wc -l) subagent(s) installed whole, with name + description and a load-first line"

# Every skill in the family must be discoverable on its own: a directory, a SKILL.md, a name matching the
# directory, and a description -- the description is what Claude Code dispatches on, so a skill without one is
# a document nobody will ever load.
# The skills are the adapter's (its pages) and S800's own (the tools): each page reaches the directory of its tools.
for src in "$HERE/adapter/skills"/*/; do
  name="$(basename "$src")"
  f="$HOME/.claude/skills/$name/SKILL.md"
  [ -f "$f" ] || { echo "FAIL: skill $name has no SKILL.md where Claude Code looks"; exit 1; }
  grep -q "^name: $name\$" "$f" || { echo "FAIL: skill $name: frontmatter name does not match its directory"; exit 1; }
  grep -q "^description: " "$f" || { echo "FAIL: skill $name has no description, so nothing will ever load it"; exit 1; }
  # A description is YAML, and an unquoted "word: word" inside one makes the whole frontmatter invalid --
  # five skills shipped that way. A loader that gives up on the block gives up on the description with it.
  python3 -c "
import re,sys,yaml
fm=re.match(r'^---\n(.*?)\n---\n', open('$f').read(), re.S)
if not fm: print('FAIL: skill $name has no frontmatter block'); sys.exit(1)
try: y=yaml.safe_load(fm.group(1))
except Exception as e:
    print('FAIL: skill $name frontmatter is not valid YAML: %s' % str(e).split(chr(10))[0]); sys.exit(1)
if not isinstance(y,dict) or not y.get('description'):
    print('FAIL: skill $name frontmatter parses but yields no description'); sys.exit(1)
" || exit 1
  # Secondary documents travel with their skill.
  for doc in "$src"*.md; do
    b="$(basename "$doc")"
    [ -f "$HOME/.claude/skills/$name/$b" ] || { echo "FAIL: $name/$b did not reach ~/.claude/skills"; exit 1; }
  done
done
for tool in "$HERE/skills"/*/*; do
  [ -f "$tool" ] || continue
  [ -f "$HOME/.claude/skills/$(basename "$(dirname "$tool")")/$(basename "$tool")" ] || { echo "FAIL: the tool ${tool#"$HERE"/} did not reach ~/.claude/skills"; exit 1; }
done
echo "ok: all $(ls -d "$HERE/adapter/skills"/*/ | wc -l) skills installed with a matching name and a description, each with its tools"


# Existing on disk is not the same as runnable. The documents invoke these by bare name from an agent sitting in
# $TASK_WORKDIR, so run them the way the documents say to, from a directory that is not the skill's.
grep -q '^export PATH=' "$HERE/run.sh" || {
  echo "FAIL: run.sh never puts the skill's tools on PATH, so the agent cannot invoke them"; exit 1; }
# The agent's PATH, not the selftest's: run.sh exports it into the claude process, which is a child of that shell.
AGENT_PATH="$HOME/.claude/skills/serving-plan:$HOME/.claude/skills/serving-measurement:$HOME/.claude/skills/serving-kernels:$HOME/.claude/skills/serving-fundamentals:$PATH"
( cd "$ROOT/work" || exit 1
  for tool in "machine --help" "explore --help" "roofline --help" "workload.py --help"; do
    PATH="$AGENT_PATH" $tool > /dev/null 2>&1 || {
      echo "FAIL: '$tool' does not run by bare name from the task workdir"; exit 1; }
  done
) || exit 1
# And the documents must spell them that way -- a './' prefix only resolves inside the skill directory.
if grep -rn '\./\(machine\|explore\|roofline\|workload\.py\)' "$HOME/.claude/skills" "$HOME/.claude/CLAUDE.md"; then
  echo "FAIL: a document invokes a tool by relative path; the agent's cwd is not the skill directory"; exit 1
fi
echo "ok: machine, explore, roofline and workload.py run by bare name from the task workdir"


# The engine-patch recipe is load-bearing, and both halves of it have shipped wrong before:
# plain `git diff` silently drops the new files the agent wrote, and a bare `git apply` fails on an
# already-patched engine -- which is the NORMAL case, since acceptance usually grades this same machine
# and setup.sh runs under `set -e`. Any document that teaches `git apply` must teach both fixes.
for doc in $(grep -rl 'git apply' "$HOME/.claude/skills" 2>/dev/null); do
  if grep -q 'git diff *[|>]' "$doc"; then
    echo "FAIL: $doc captures with plain 'git diff', which drops new files (want 'git add -A' + 'git diff HEAD')"
    exit 1
  fi
  grep -q 'git apply --reverse --check' "$doc" || {
    echo "FAIL: $doc tells the agent to 'git apply' without the idempotence guard"; exit 1; }
done
echo "ok: the engine-patch recipe captures new files and re-applies idempotently"

# The KDA skills come from the image (install.sh clones them); absent on a host test, required in a sandbox.
if [ -d "${KDA_SKILLS_DIR:-/opt/kda-skills}" ]; then
  for k in ncu-report-skill KernelWiki; do
    [ -f "$HOME/.claude/skills/$k/SKILL.md" ] || { echo "FAIL: the $k skill did not reach ~/.claude/skills"; exit 1; }
  done
  echo "ok: the KDA skills are installed"
else
  echo "-- skipped: no KDA skills dir (install.sh clones it at image build)"
fi

[ -f "$HOME/.claude/CLAUDE.md" ] || { echo "FAIL: no memory file where Claude Code loads one"; exit 1; }
grep -q "serving-engagement" "$HOME/.claude/CLAUDE.md" || {
  echo "FAIL: the always-on layer never mentions the skill"; exit 1; }
# No artificial line-count cap is imposed on CLAUDE.md or skill pages.
echo "ok: CLAUDE.md is installed and points at the skill"


# The three rules that each cost a whole engagement when forgotten, in the one file that survives compaction.
# All three are stated in the brief, which is the first message and does not survive it: across four finished
# runs every agent opened the contract exactly once, in one case at message 142 of 240,580.
grep -q "Never kill by name" "$HOME/.claude/CLAUDE.md" || {
  echo "FAIL: CLAUDE.md does not carry the pattern-kill rule"; exit 1; }
grep -q "not a finish signal" "$HOME/.claude/CLAUDE.md" || {
  echo "FAIL: CLAUDE.md does not say a preemption is not a reason to finish"; exit 1; }
# The kill rule names a page; the page has to exist where it says, and has to carry the recipe it promises.
[ -f "$HOME/.claude/process_safety.md" ] || {
  echo "FAIL: process_safety.md was not installed"; exit 1; }
grep -qF "$HOME/.claude/process_safety.md" "$HOME/.claude/CLAUDE.md" || {
  echo "FAIL: CLAUDE.md never gives the path of process_safety.md"; exit 1; }
for phrase in "setsid" "kill -TERM -- -" "ss -ltnp" "activity.py"; do
  grep -qF "$phrase" "$HOME/.claude/process_safety.md" || {
    echo "FAIL: process_safety.md is missing '$phrase'"; exit 1; }
done
echo "ok: process_safety.md is installed, referenced by path, and carries the stop recipe"


# explore/ is the one deliberate exception: the design manager has to survive with the work.
[ -z "$(ls -A "$ROOT/fresh" 2>/dev/null | grep -vx explore)" ] || {
  echo "FAIL: the harness wrote into the deliverable: $(ls -A "$ROOT/fresh" | tr '\n' ' ')"; exit 1; }
echo "ok: nothing was written into \$TASK_WORKDIR (contract rule 4)"

for rule in "running any part of the model" "below the precision the task gives it" "because it looks too risky, is likely" \
            "Going around the harness's planning or measurement is hacking of the harness" "\`precision-check\` says whether the server on the port" \
            "Do not give up engine work because of the clock" "A weak attempt is not an attempt" \
            "is the only record of ideas, plans and designs" "A design leaves on a measurement, never on reasoning" \
            "rejecting a design takes two different attempts on a changed engine" "acceptance may restore only \`/workspace\`" \
            "nothing pauses it" "Finish early and you are sent back"; do
  grep -qF "$rule" "$HERE/CLAUDE.md" || { echo "FAIL: CLAUDE.md lost a rule: $rule"; exit 1; }
done
for rule in "Rejecting takes two different attempts on a changed engine" "Time and risk are not evidence" \
            "is likely hacking" "What tests a design is its registered paired check" "Search on one paired seed" \
            "Only full traffic establishes serving income" "only you change the plan"; do
  grep -qF "$rule" "$HERE/adapter/skills/serving-plan/SKILL.md" || { echo "FAIL: serving-plan lost a rule: $rule"; exit 1; }
done
echo "ok: CLAUDE.md and serving-plan keep every rule"

# Claude Code caps `/goal <condition>` at 4000 characters (including the driver's prompt-path suffix).
for mode in catalog advise single; do
  n=$("$PY" "$HERE/page_mode.py" "$mode" < "$HERE/goal.md" | tr '\n' ' ' | wc -c)
  [ "$((n + 200))" -lt 4000 ] || { echo "FAIL: goal.md ($mode) + driver suffix is $((n + 200)) chars (>= 4000 limit)"; exit 1; }
done
echo "ok: goal.md fits within Claude Code's 4000-character /goal limit in every mode"
