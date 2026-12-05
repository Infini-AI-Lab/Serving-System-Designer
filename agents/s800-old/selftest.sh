#!/bin/bash
# Exercise S800's hooks on the host: no model, no sandbox, seconds. The finish gate is the piece worth testing,
# because it is the one that can hold an engagement open against the agent's own judgement, and the failure mode
# that matters is holding one open for a reason the agent cannot act on.
# Harness self-test covering measurement integrity, deliverables, and deadline enforcement: finish gate, installation,
# run filing and attribution, planning gate, closure evidence, waits, GPU windows, build line, crash handling, and test
# rules (test_explore_lifecycle.py). Standalone suites: bash agents/_lib/cli/selftest.sh (CLI drivers),
# bash agents/s800-old/test_profiling_tools.sh, python3 agents/s800-old/test_simulate.py.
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


# The same finish, declared again, is sent back to new designs: the questions come once, the designer every time, and only
# the last few percent of the budget allow an early finish.
out=$(hook_again 25200 done)
grep -q '"decision": "block"' <<< "$out" && grep -q "designer" <<< "$out" || { echo "FAIL: a second early finish went through: $out"; exit 1; }
grep -qi "margin" <<< "$out" && { echo "FAIL: the questions were asked twice"; exit 1; }
echo "ok: declaring finished again early is sent to the designer, not let through"

# 7. run.sh installs the kernel subagent where Claude Code, the default harness, actually looks, and the materials where they are not
#    graded. A subagent in the wrong directory is not an error anyone sees: it is a specialist that never exists.
cat > "$ROOT/bin/claude" <<'STUB'
#!/bin/bash
cat > /dev/null
exit 0
STUB
chmod +x "$ROOT/bin/claude"
mkdir -p "$ROOT/fresh"          # untouched: the earlier steps seeded $ROOT/work with evidence
echo "the brief" > "$ROOT/brief.md"
PATH="$ROOT/bin:$PATH" \
TASK_INSTRUCTION="$ROOT/brief.md" TASK_WORKDIR="$ROOT/fresh" AGENT_LOGS="$ROOT/logs" \
TASK_DEADLINE="$("$PY" -c "import time; print(int(time.time()) + 90)")" \
TASK_DONE_CMD="test -f $ROOT/done" AGENT_API_KEY=stub \
AGENT_CONFIG='{"model":"m","base_url":"http://127.0.0.1:1","effort":"max","max_budget_usd":1,"max_retries":1}' \
  timeout 60 bash "$HERE/run.sh" > /dev/null 2>&1 || true

# The switch for S800 improving itself during a run (hermit_stream). Off, or on where Hermit is not installed, the agent
# gets plain S800 and nothing of the self-improving layer: no adapter section in the always-on file, no horizon page, no
# settings file, no stream, no saved adapter. On, all of them. harness.log says which of the three it was.
plain() {          # $1: which run; the install root and the logs hold nothing of the self-improving layer
  grep -q "Skills by layer" "$HOME/.claude/CLAUDE.md" && ! grep -q "The adapter: the part of S800 that" "$HOME/.claude/CLAUDE.md" \
    && [ ! -e "$HOME/.claude/ADAPTER.md" ] && [ ! -e "$HOME/.claude/skills/serving-plan/horizon.md" ] \
    && [ ! -e "$HOME/.claude/skills/serving-plan/tunables.toml" ] && [ ! -e "$HOME/.claude/skills/serving-plan/policy.toml" ] \
    && [ ! -e "$HOME/.claude/skills/serving-plan/stream.json" ] \
    && [ -f "$HOME/.claude/skills/serving-plan/SKILL.md" ] && [ -f "$HOME/.claude/skills/serving-plan/codebook.json" ] \
    && [ -f "$HOME/.claude/agents/designer.md" ] && ! grep -rqi "horizon" "$HOME/.claude/agents/designer.md" \
    && [ ! -e "$2/s800-final" ] && [ ! -e "$2/hermit" ] && [ ! -e "$2/hermit.log" ] || {
    echo "FAIL: with the Hermit stream $1, something of the self-improving layer is installed, said or saved, or S800's own pages are missing"; exit 1; }
}
again() {          # $1: logs; $2: hermit_stream; $3: the Hermit python
  PATH="$ROOT/bin:$PATH" S800_HERMIT_PYTHON="$3" \
  TASK_INSTRUCTION="$ROOT/brief.md" TASK_WORKDIR="$ROOT/fresh-$(basename "$1")" AGENT_LOGS="$1" \
  TASK_DEADLINE="$("$PY" -c "import time; print(int(time.time()) + 90)")" \
  TASK_DONE_CMD="test -f $ROOT/done" AGENT_API_KEY=stub \
  AGENT_CONFIG='{"model":"m","base_url":"http://127.0.0.1:1","effort":"max","max_budget_usd":1,"max_retries":1,"hermit_stream":'"$2"'}' \
    timeout 60 bash "$HERE/run.sh" > /dev/null 2>&1 || true
}
"$PY" -c "
import sys, tomllib
sys.exit(0 if tomllib.load(open(sys.argv[1], 'rb'))['config'].get('hermit_stream') is True else 1)" "$HERE/harness.toml" || {
  echo "FAIL: harness.toml does not switch the Hermit stream on by default"; exit 1; }
grep -q "the Hermit stream is off (hermit_stream): plain S800" "$ROOT/logs/harness.log" || { echo "FAIL: a run with the Hermit stream off does not say so"; exit 1; }
plain off "$ROOT/logs"
mkdir -p "$ROOT/fresh-logs-missing" "$ROOT/fresh-logs-on"
again "$ROOT/logs-missing" true /nonexistent/python
grep -q "the Hermit stream is on but Hermit is not installed here" "$ROOT/logs-missing/harness.log" || { echo "FAIL: a run with the stream on and no Hermit installed does not say so"; exit 1; }
plain "on but not installed" "$ROOT/logs-missing"
printf '#!/bin/bash\nexit 0\n' > "$ROOT/bin/hermit-python"; chmod +x "$ROOT/bin/hermit-python"      # stands in for a python with Hermit
again "$ROOT/logs-on" true "$ROOT/bin/hermit-python"
grep -q "the Hermit stream is armed for this engagement" "$ROOT/logs-on/harness.log" || { echo "FAIL: a run with the stream on and Hermit installed did not arm it"; exit 1; }
grep -qF "$(sed -n 1p "$HERE/adapter/ADAPTER.md")" "$HOME/.claude/CLAUDE.md" && grep -q "Skills by layer" "$HOME/.claude/CLAUDE.md" \
  && [ -f "$HOME/.claude/ADAPTER.md" ] && [ -f "$HOME/.claude/skills/serving-plan/horizon.md" ] && [ -f "$HOME/.claude/skills/serving-plan/tunables.toml" ] && [ -f "$HOME/.claude/skills/serving-plan/policy.toml" ] \
  && [ -f "$ROOT/logs-on/s800-final/ADAPTER.md" ] && [ -f "$ROOT/logs-on/s800-final/skills/serving-plan/SKILL.md" ] || {
  echo "FAIL: with the Hermit stream on, the adapter's section, its horizon or settings were not installed, or the run's adapter was not saved"; exit 1; }
echo "ok: the Hermit stream is a switch, on by default: off or not installed, the agent gets plain S800 and nothing of the self-improving layer; on, the adapter's parts, the stream and the saved adapter"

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

# The design manager. The numbers have to be the harness's, not the agent's to remember.
EXW="$ROOT/ex"; EXS="$ROOT/ex-scratch"; mkdir -p "$EXW" "$EXS"
printf '# Engagement brief: serve Qwen3.8-27B-FP8 on x\n' > "$ROOT/ex-brief"
# Research first: designs above config are worked only once the design manager holds what is special about this engagement, and
# each names the properties it exploits and what it beats. Most tests below are about other rules, so they start there.
research() {
  local f=$1 t pid
  for t in workload workload hardware hardware model model; do "$f" property "a $t property" --of $t --from none > /dev/null; done
  for pid in $("$f" list --kind design --json | "$PY" -c "import json,sys; print(' '.join(d['id'] for d in json.load(sys.stdin) if d['layer'] != 'config' and d['status'] in ('open', 'active')))"); do
    "$f" edit "$pid" --exploits T1 --beats "the stock part" --why "test setup" > /dev/null
    "$f" code "test setup: no related code" --from refs --design "$pid" > /dev/null
  done
}
coded() { "$1" code "test setup: no related code" --from refs --design "$2" > /dev/null; }
ex() { TASK_WORKDIR="$EXW" SE_SCRATCH="$EXS" TASK_INSTRUCTION="$ROOT/ex-brief" TASK_DEADLINE=0 explore "$@"; }
run_at() {   # dir income seed concurrency: one traffic result, with a per-request trace
  mkdir -p "$EXS/$1"
  "$PY" - "$EXS/$1" "$2" "$3" "$4" <<'PY'
import json, sys
d, income, seed, c = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
json.dump({"gate": 1, "metrics": {"income_per_gpu_hour": income, "duration_s": 900, "window_seconds": 900, "seed": seed,
                                  "concurrency": c, "requests_completed": 2, "input_tokens": 1000 + int(income * 100),
                                  "cached_tokens_reported": 500, "ttft_p90_s": 1, "stream_tps_p10": 50}},
          open(f"{d}/result.json", "w"))
json.dump({"records": [{"position": 0, "session": 0, "request": 1, "primer": False, "lane": 0, "input_tokens": 1000,
                        "cached_tokens": 0, "t_send": 0.0, "t_first": 4.0, "t_last": 10.0, "ok": True}]},
          open(f"{d}/details.json", "w"))
PY
}
ingest() { ex ingest | "$PY" -c "import json,sys; print('\n'.join(json.load(sys.stdin)['lines']))"; }
# The designs earlier engagements left open are a catalog of candidates: the plan starts with the baseline and config
# tuning, and a design enters it when it is taken up (`explore add --catalog K<k>`). The scenarios below work on designs
# of every layer, so they take the whole catalog up first.
plan_all() { local k; for k in $("$@" catalog --json | "$PY" -c "import json,sys; print(' '.join(c['id'] for c in json.load(sys.stdin) if not c.get('taken')))"); do "$@" add --catalog "$k" > /dev/null; done; }
ex init > /dev/null
[ "$(ex --all | grep -c 'next:')" = 2 ] && [ "$(ex catalog --json | "$PY" -c "import json,sys; print(len(json.load(sys.stdin)))")" -ge 5 ] \
  || { echo "FAIL: the open problems were not loaded for this model as the baseline, config tuning and a catalog"; exit 1; }
ex next | grep -q "Catalog: " || { echo "FAIL: explore next does not say the catalog is there"; exit 1; }
plan_all ex
[ "$(ex --all | grep -c 'next:')" -ge 5 ] || { echo "FAIL: the catalog's designs did not enter the plan when taken up"; exit 1; }
n=$(ex --all | grep -c 'next:'); ex init > /dev/null
[ "$(ex --all | grep -c 'next:')" = "$n" ] || { echo "FAIL: a second init added points"; exit 1; }
ex add "no estimate" --layer cache --basis b --next n 2>/dev/null && { echo "FAIL: a point went in with no gain estimate"; exit 1; }
ex close P1 --verdict rejected --evidence e 2>/dev/null && { echo "FAIL: a point closed with no scope"; exit 1; }

echo 'python3 -m server --a 1' > "$EXW/serve.sh"
run_at a 50 1 8; ingest > /dev/null
run_at b 52 1 8; ingest > /dev/null      # a repeat of the same configuration, so noise is measured
echo 'python3 -m server --a 2' > "$EXW/serve.sh"
touch -d '1 hour ago' "$EXS/a/result.json"
sleep 1; run_at c 60 1 8; touch -d '+1 second' "$EXS/c/result.json"; out=$(ingest)
grep -q "Paired against the baseline" <<< "$out" || { echo "FAIL: no paired change for a run on the baseline's seed"; exit 1; }
grep -q "decode" <<< "$out" || { echo "FAIL: the money map did not reach the hook"; exit 1; }
cp -r "$EXS/c" "$EXW/runs-copy"; [ -z "$(ingest)" ] || { echo "FAIL: a copied result was counted twice"; exit 1; }
echo '{"gate": 1, "metrics": {}}' > "$EXS/test-result.json"; mkdir -p "$EXS/t"; mv "$EXS/test-result.json" "$EXS/t/result.json"
[ -z "$(ingest)" ] || { echo "FAIL: a test result was filed as a traffic run"; exit 1; }
# P1 (reproduce the baseline) completed on the baseline run, wherever it was filed; a run goes under the active design.
grep -q "Baseline reproduction completed by M1" <<< "$(ex show P1)" || { echo "FAIL: the baseline run did not complete P1"; exit 1; }
SP=$(ex add "Seed two check" --layer config --gain 1-2 --basis b --next n 2>&1 | grep -o "P[0-9]*" | head -1)
ex work "$SP" --why "test" > /dev/null; run_at d 61 2 8; ingest > /dev/null
ex show "$SP" | grep -q "seed 2" || { echo "FAIL: a measurement was not filed under the active point"; exit 1; }
grep -q "repeat spread ±" <<< "$(ex)" || { echo "FAIL: repeated runs did not produce a repeat spread"; exit 1; }
ex work none > /dev/null
# Consecutive candidate runs with no gain (per `review_after_unpaid` in tunables.toml) trigger a one-line reviewer prompt
# once per run without blocking execution; the reviewer's verdict is filed and displayed.
told=""; for i in 1 2 3; do
  echo "python3 -m server --a 3$i" > "$EXW/serve.sh"; sleep 1; run_at "f$i" "58.$i" 1 8; touch -d '+1 second' "$EXS/f$i/result.json"
  told="$told$(ingest)"; done
grep -q 'Reviewer due (3 candidate runs in a row set no new best)' <<< "$told" && grep -q 'subagent_type="reviewer", run_in_background=true' <<< "$told" || {
  echo "FAIL: flag changes that set no new best did not ask for the reviewer: $told"; exit 1; }
grep -q "Gain signal G" <<< "$told" && { echo "FAIL: the removed gain signal was reported: $told"; exit 1; }
ex review "M14-M16 changed flags and set no new best; the decode path is untried" --verdict switch --by reviewer > /dev/null \
  || { echo "FAIL: the reviewer could not file its verdict"; exit 1; }
grep -q "Reviewer, after M[0-9]* .*SWITCH. M14-M16 changed flags" <<< "$(ex next)" && grep -q "SWITCH" <<< "$(ex brief)" \
  || { echo "FAIL: the reviewer's verdict is not in explore next and the brief"; exit 1; }
echo "ok: the design manager files results itself, pairs them, reports noise, asks for the reviewer, and needs gains and scopes"

# What the review of the design manager found. A second memory, so the counts above do not get in the way.
EXW="$ROOT/ex2"; EXS="$ROOT/ex2-scratch"; mkdir -p "$EXW" "$EXS"; ex init > /dev/null; plan_all ex; research ex
echo '[1, 2]' > "$EXS/list.json"; mkdir -p "$EXS/odd"; mv "$EXS/list.json" "$EXS/odd/result.json"
run_at r1 50 1 8
ex ingest | grep -q 'M1' || { echo "FAIL: a malformed result.json stopped a good one being filed"; exit 1; }
run_at r2 90 1 16
"$PY" -c "import json,sys; p='$EXS/r2/result.json'; d=json.load(open(p)); d['gate']=0; json.dump(d,open(p,'w'))"
out=$(ingest); grep -q "gate failed" <<< "$out" || { echo "FAIL: a failed gate was not shown"; exit 1; }
grep -q "Paired against" <<< "$out" && { echo "FAIL: a run that failed its gate was paired as a gain"; exit 1; }
for i in 2 3 4 5 6 7 8; do run_at "n$i" "$((70 + i))" "$i" 8; ingest > /dev/null; done
grep -q "found no gain" <<< "$(ex)" && { echo "FAIL: first visits to new seeds were called a plateau"; exit 1; }
echo "ok: a malformed result, a failed gate and a first visit to a seed are each handled for what they are"

# A configuration is what the server was started with, not what serve.sh says now.
EXW="$ROOT/ex3"; EXS="$ROOT/ex3-scratch"; mkdir -p "$EXW" "$EXS"; ex init > /dev/null; plan_all ex; research ex
SE_PORT=$("$PY" -c "import socket; s=socket.socket(); s.bind(('127.0.0.1',0)); print(s.getsockname()[1])"); export SE_PORT
launch() { "$PY" -m http.server "$SE_PORT" --bind 127.0.0.1 --directory "$1" > /dev/null 2>&1 & SRV=$!
           for _ in $(seq 1 50); do "$PY" -c "import socket,sys; socket.create_connection(('127.0.0.1',$SE_PORT),1)" 2>/dev/null && break; sleep 0.1; done
           ex ingest > /dev/null; }
echo 'exec my-server' > "$EXW/serve.sh"
launch "$ROOT/ex3"; run_at v1 50 1 8; touch -d '+20 minutes' "$EXS/v1/result.json" "$EXS/v1/details.json"; ingest > /dev/null
kill "$SRV"; wait "$SRV" 2>/dev/null || true
launch "$ROOT/ex3-scratch"; run_at v2 60 1 8; touch -d '+20 minutes' "$EXS/v2/result.json" "$EXS/v2/details.json"
out=$(ingest); kill "$SRV"; wait "$SRV" 2>/dev/null || true; unset SE_PORT
grep -q "Paired against the baseline: +20" <<< "$out" || {
  echo "FAIL: two servers launched with different arguments were filed as one configuration: $out"; exit 1; }
echo "ok: runs are filed under the server that served them, even when serve.sh never changed"

# Every run goes through the planner, and config tuning is one candidate there.
EXW="$ROOT/ex4"; EXS="$ROOT/ex4-scratch"; mkdir -p "$EXW" "$EXS"; ex init > /dev/null; plan_all ex; research ex
[ "$(ex next | head -1 | grep -c 'Reproduce the baseline')" = 1 ] || { echo "FAIL: the plan does not start at the baseline"; exit 1; }
code=0; out=$(ex gate 2>&1) || code=$?
[ "$code" = 3 ] || { echo "FAIL: a run the design manager did not plan was let through ($code)"; exit 1; }
grep -q "Config tuning" <<< "$out" || { echo "FAIL: config tuning is not among the candidates the refusal lists"; exit 1; }
grep -q "megakernel\|Mixed\|mixed" <<< "$out" || { echo "FAIL: the refusal does not list the other designs"; exit 1; }
ex work P2 --try "memory split" --runs 2 --why "the split binds" > /dev/null
ex gate 2> /dev/null || { echo "FAIL: a planned run was refused"; exit 1; }
ex gate 2> /dev/null && { echo "FAIL: concurrent traffic was allowed on the same GPU"; exit 1; }
run_at a 40 1 8; [ -n "$(ingest)" ]
ex show P2 | grep -q "memory split" || { echo "FAIL: the attempt was not filed with the run"; exit 1; }
ex gate 2> /dev/null || { echo "FAIL: the second planned run was refused after the first completed"; exit 1; }
run_at a2 40 2 8; [ -n "$(ingest)" ]
ex gate 2> /dev/null && { echo "FAIL: more runs went through than were planned"; exit 1; }
run_at u 41 3 8; grep -q "OUTSIDE THE PLAN" <<< "$(ingest)" || { echo "FAIL: a run around the planner went unreported"; exit 1; }
ex work P2 --try x --runs 40 --why w > /dev/null 2>&1 && { echo "FAIL: one plan held a standing permission"; exit 1; }
ex work P3 --why "next" > /dev/null; ex work P2 --try y --runs 1 --why w > /dev/null; ex work P3 --why "switched" > /dev/null
ex gate > /dev/null 2>&1 && { echo "FAIL: a plan for one design let a run of another through"; exit 1; }
ex work P2 --try "memory split" --runs 6 --why "turns" > /dev/null
for i in 1 2 3 4 5 6; do echo "python3 -m server --a 1$i" > "$EXW/serve.sh"; ex gate 2> /dev/null; run_at c$i 5$i $i 8; [ -n "$(ingest)" ]; done
ex work P2 --try "memory split" --runs 2 --why "turns" > /dev/null
for i in 7 8; do echo "python3 -m server --a 1$i" > "$EXW/serve.sh"; ex gate 2> /dev/null; run_at c$i 5$i $i 8; [ -n "$(ingest)" ]; done
# Early config tuning is free: eight flag runs on new seeds are no plateau.
ex work P2 --try "one more flag" --runs 4 --why "turns" > /dev/null || { echo "FAIL: early config tuning was refused"; exit 1; }
# No stage, lane, re-tune, or tactic rule restricts the next run: flat config changes go through, filed as config
# tuning, and legacy stage-gating commands are absent.
for i in 1 2 3; do
  echo "python3 -m server --b 2$i" > "$EXW/serve.sh"; ex gate 2> /dev/null || { echo "FAIL: a planned flag run was refused"; exit 1; }
  run_at d$i 3$i $i 8; [ -n "$(ingest)" ]
done
ex gate 2> /dev/null || { echo "FAIL: a fourth flat config change was held"; exit 1; }
run_at d4 34 4 8; [ -n "$(ingest)" ]
grep -q "Configurations that served traffic" <<< "$(ex configs)" || { echo "FAIL: the archive does not list the configurations"; exit 1; }
grep -q '"stage": "engine"' "$EXW/explore/memory.json" && { echo "FAIL: a stage was kept"; exit 1; }
for gone in lane tactic retune jump; do code=0; ex $gone > /dev/null 2>&1 || code=$?; [ "$code" != 0 ] || { echo "FAIL: explore $gone still exists"; exit 1; }; done
echo "ok: every traffic run needs a plan, and no rule but the agent's choice decides which path the next one takes"

# A design leaves on a measurement. Time and risk are refused, and the refusal is kept for the reviewer.
add_out=$(ex add "Patch the verify path" --layer engine --gain 10-25 --basis b --next n --exploits T1 --beats b); P=${add_out%% *}; coded ex "$P"
ex estimate "$P" --gain 2-4 --basis "looks small" 2> /dev/null > /dev/null && { echo "FAIL: an estimate fell with no measurement"; exit 1; }
ex estimate "$P" --gain 2-4 --basis "too risky for the time left" --measurement M1 > /dev/null 2>&1 && { echo "FAIL: risk passed as evidence"; exit 1; }
ex close "$P" --verdict rejected --scope s --evidence e > /dev/null 2>&1 && { echo "FAIL: a design closed with no measurement"; exit 1; }
ex close "$P" --verdict rejected --scope s --evidence "not enough time left" --measurement M1 > /dev/null 2>&1 && { echo "FAIL: time passed as evidence"; exit 1; }
ex close "$P" --verdict rejected --scope s --evidence "lost 3 percent" --measurement M1 > /dev/null 2>&1 && { echo "FAIL: a stock-engine run closed an engine design"; exit 1; }
grep -q "$P " <<< "$(ex)" || { echo "FAIL: a refused design left the plan"; exit 1; }
grep -q "too risky" "$EXW/explore/memory.json" || { echo "FAIL: a refused excuse was not kept for the reviewer"; exit 1; }
ex close "$P" --verdict rejected --scope s --evidence "lost 3 percent" --prototype /etc/hostname > /dev/null 2>&1 && { echo "FAIL: a system file passed as a prototype"; exit 1; }
sched=$(ex add "Admission" --layer scheduler --gain 5-10 --basis b --next n --exploits T1 --beats b); sched=${sched%% *}; coded ex "$sched"
ex close "$sched" --verdict rejected --scope s --evidence "lost 3 percent" --measurement M1 > /dev/null 2>&1 && { echo "FAIL: a baseline run closed a scheduler design"; exit 1; }
echo x > "$EXW/attempt.py"
ex work "$P" --try "fold the verify path" --runs 0 --why "test" > /dev/null
out=$(ex close "$P" --verdict rejected --scope "seed 1" --evidence "it crashed with an OOM" --prototype "$EXW/attempt.py" 2>&1) \
  && { echo "FAIL: one failed attempt closed a design"; exit 1; }
grep -q "different way in" <<< "$out" || { echo "FAIL: the refusal did not say to try again: $out"; exit 1; }
ex work "$P" --try "Fold  the verify PATH" --runs 0 --why "test" > /dev/null
ex close "$P" --verdict rejected --scope "seed 1" --evidence "it crashed" --prototype "$EXW/attempt.py" > /dev/null 2>&1 \
  && { echo "FAIL: repeating an attempt counted as a second one"; exit 1; }
ex work "$P" --try "split the verify batch" --runs 0 --why "test" > /dev/null
ex close "$P" --verdict rejected --scope "seed 1" --evidence "the prototype lost 3 percent in isolation" --prototype "$EXW/attempt.py" > /dev/null \
  || { echo "FAIL: two built attempts could not close their design"; exit 1; }
out=$(ex log "c=1 is already at the hardware roofline"); grep -q "nothing in the design manager has measured one" <<< "$out" || { echo "FAIL: an unmeasured ceiling passed without a word"; exit 1; }
grep -q "ceiling claim" "$EXW/explore/memory.json" || { echo "FAIL: the ceiling claim was not kept for the reviewer"; exit 1; }
"$PY" - "$HERE/skills/serving-plan/explore" <<'PY' || { echo "FAIL: what counts as an excuse"; exit 1; }
import importlib.machinery as m, importlib.util as u, sys
s = u.spec_from_loader("ex", m.SourceFileLoader("ex", sys.argv[1])); e = u.module_from_spec(s); s.loader.exec_module(e)
measured = ["no time saved in decode", "requests cannot finish before the drain deadline", "the prompt is too large for the pool",
            "spends little time in prefill", "decode got too long under this flag", "this could break ties in the queue",
            "lost 3 percent at c=8", "the step takes 40 ms", "time per step rose 8 ms", "out of memory at c=12", "too slow: 9 tok/s at p10"]
excuses = ["not enough time left", "time constraints", "short on time", "too much effort", "risk of regressions", "too risky",
           "would take too long", "days of work", "cannot finish it in time", "not worth the effort", "running out of time",
           "the remaining budget will not cover it", "too big a change", "safer to keep what works", "unlikely to finish"]
wrong = [x for x in measured if e.EXCUSE.search(x)] + [x for x in excuses if not e.EXCUSE.search(x)]
assert not wrong, wrong
PY
echo "ok: a design leaves on a measurement, and time and risk are refused as evidence"

# The finish gate has no second-ask exit while a design has never been tested.
rm -rf "$ROOT/work/explore"; cp -r "$EXW/explore" "$ROOT/work/explore"
export TASK_INSTRUCTION="$ROOT/ex-brief"
out=$(hook 3600 25200 done)
grep -q '"decision": "block"' <<< "$out" && grep -q "never been tested" <<< "$out" || { echo "FAIL: a finish with untested designs was let through: $out"; exit 1; }
out=$(hook_again 25200 done); grep -q "never been tested" <<< "$out" || { echo "FAIL: the second finish went through with untested designs"; exit 1; }
out=$(hook 21000 10800 done); grep -q "never been tested" <<< "$out" || { echo "FAIL: 34% of the budget was enough to skip the designs"; exit 1; }
out=$(hook 28000 800 done); grep -q "never been tested" <<< "$out" && { echo "FAIL: the gate outlived its share of the budget"; exit 1; }
closed=$(TASK_WORKDIR="$ROOT/work" TASK_INSTRUCTION="$ROOT/ex-brief" TASK_DEADLINE=0 explore untested | grep -c "Patch the verify path")
[ "$closed" = 1 ] || { echo "FAIL: closing a design on a prototype took it off the finish gate"; exit 1; }
# Waiting: a long idle wait is refused while designs are open. A short poll, and a long build, are not.
TASK_WORKDIR="$ROOT/work" TASK_DEADLINE=0 explore now "reviewing the next design" --next "run its test" > /dev/null
# No hold asks for the designer on any CLI, and tools that communicate with a running subagent are never held.
pre0() { TASK_WORKDIR="$ROOT/work" AGENT_LOGS="$ROOT/logs" TASK_INSTRUCTION="$ROOT/ex-brief" TASK_DEADLINE="$("$PY" -c "import time; print(int(time.time()) + 25200)")" \
        AGENT_CONFIG='{}' "$PY" "$HERE/hooks.py" pre-tool-use <<< "$1"; }
pre0 '{"tool_name":"Bash","tool_input":{"command":"cat out.log"}}' | grep -q 'designer' && { echo "FAIL: a tool call was held for the designer"; exit 1; }
pre0d() { TASK_WORKDIR="$ROOT/work" AGENT_LOGS="$ROOT/logs" TASK_INSTRUCTION="$ROOT/ex-brief" TASK_DEADLINE="$("$PY" -c "import time; print(int(time.time()) + 25200)")" \
        AGENT_CONFIG='{"harness":"deepseek"}' "$PY" "$HERE/hooks.py" pre-tool-use <<< "$1"; }
pre0d '{"tool_name":"bash","tool_input":{"command":"git status"}}' | grep -q 'designer' && { echo "FAIL: under dsh a call was held for the designer"; exit 1; }
for call in '{"tool_name":"send_message","tool_input":{"agent_id":"a","message":"x"}}' '{"tool_name":"list_agents","tool_input":{}}'; do
  pre0d "$call" | grep -q '"deny"' && { echo "FAIL: a hold blocked $call"; exit 1; }
done
# The same when the CLI comes from the run's cli.json (what run.sh writes for the hooks and explore), not from AGENT_CONFIG.
mkdir -p "$ROOT/logs-dsh"
AGENT_LOGS="$ROOT/logs-dsh" AGENT_CONFIG='{"harness":"deepseek"}' "$PY" "$HERE/../_lib/cli/cli.py" resolve "$HERE" > /dev/null
out=$(AGENT_LOGS="$ROOT/logs-dsh" AGENT_CONFIG='{}' "$PY" -c "import importlib.util as u, sys; s = u.spec_from_file_location('h', sys.argv[1]); h = u.module_from_spec(s); s.loader.exec_module(h); print(h.ask_subagent('designer', 'go')); print(h.cli_says('job_wait')); print(h.skills_lost({'skills_loaded': {'serving-cache': 1}, 'skills_invoked': {'serving-cache': 1}}) != '')" "$HERE/hooks.py")
[ "$out" = "your \`subagent\` tool, with a prompt that opens \"Read $ROOT/logs-dsh/dsh/subagents/designer.md and act as that role.\" and then asks: \"go\"
\`job_output\` with wait true on the job you are waiting for blocks until it ends, and is not refused
True" ] || { echo "FAIL: with dsh named by cli.json the hooks did not speak dsh: $out"; exit 1; }
out=$(AGENT_LOGS="$ROOT/logs-dsh" AGENT_CONFIG='{}' "$PY" -c "import importlib.machinery as m, importlib.util as u, sys; l = m.SourceFileLoader('e', sys.argv[1]); e = u.module_from_spec(u.spec_from_loader('e', l)); l.exec_module(e); print(e.skill_name('KernelWiki')); print(e.builder_call('kda', 'go'))" "$HERE/skills/serving-plan/explore")
[ "$out" = "kernel-wiki
your \`subagent\` tool, with the prompt: \"Read $ROOT/logs-dsh/dsh/subagents/kda.md and act as that role. go\"" ] || {
  echo "FAIL: with dsh named by cli.json, explore did not speak dsh: $out"; exit 1; }
out=$(AGENT_LOGS="$ROOT/logs" AGENT_CONFIG='{}' "$PY" -c "import importlib.machinery as m, importlib.util as u, sys; l = m.SourceFileLoader('e', sys.argv[1]); e = u.module_from_spec(u.spec_from_loader('e', l)); l.exec_module(e); print(e.skill_name('KernelWiki')); print(e.builder_call('kda', 'go'))" "$HERE/skills/serving-plan/explore")
[ "$out" = 'KernelWiki
Agent(subagent_type="kda", run_in_background=true, description="build", prompt="go")' ] || {
  echo "FAIL: on Claude Code, explore did not speak Claude Code: $out"; exit 1; }
echo "ok: no hold asks for the designer, and messaging a subagent is never held"
echo "ok: the hooks and explore take the CLI from the run's cli.json, and from AGENT_CONFIG's harness where there is none"
# dsh compacts with no hook: activity.py counts compactions in context.json, and the next tool call brings the plan back.
post0() { TASK_WORKDIR="$ROOT/work" AGENT_LOGS="$ROOT/logs" TASK_INSTRUCTION="$ROOT/ex-brief" TASK_DEADLINE="$("$PY" -c "import time; print(int(time.time()) + 25200)")" \
        AGENT_CONFIG='{"finish_gate_fraction":0.05}' "$PY" "$HERE/hooks.py" post-tool-use <<< "$1"; }
echo '{"tokens": 207162, "compactions": 1}' > "$ROOT/logs/context.json"
post0 '{"tool_name":"bash","tool_input":{"command":"ls"}}' | grep -q "Your context was compacted" || {
  echo "FAIL: a dsh compaction did not bring the plan back"; exit 1; }
post0 '{"tool_name":"bash","tool_input":{"command":"ls"}}' | grep -q "Your context was compacted" && {
  echo "FAIL: the same compaction brought the plan back twice"; exit 1; }
post0 '{"tool_name":"bash","tool_input":{"command":"finish -m done"}}' | grep -q "That finish is provisional" || {
  echo "FAIL: a finish with hours left was not called provisional"; exit 1; }
# Under dsh a compaction drops the skills the agent loaded; the note names them so it reloads the one it needs.
post0d() { TASK_WORKDIR="$ROOT/work" AGENT_LOGS="$ROOT/logs" TASK_INSTRUCTION="$ROOT/ex-brief" TASK_DEADLINE="$("$PY" -c "import time; print(int(time.time()) + 25200)")" \
        AGENT_CONFIG='{"finish_gate_fraction":0.05,"harness":"deepseek"}' "$PY" "$HERE/hooks.py" post-tool-use <<< "$1"; }
post0d '{"tool_name":"skill","tool_input":{"name":"serving-cache"}}' > /dev/null
post0d '{"tool_name":"read","tool_input":{"path":"/agent-logs/dsh/skills/serving-hicache/SKILL.md"}}' > /dev/null
echo '{"tokens": 107162, "compactions": 2}' > "$ROOT/logs/context.json"
out=$(post0d '{"tool_name":"bash","tool_input":{"command":"ls"}}')
grep -q "Your context was compacted" <<< "$out" && grep -q "serving-cache, serving-hicache" <<< "$out" || {
  echo "FAIL: after a dsh compaction the lost skills were not named: $out"; exit 1; }
rm -f "$ROOT/logs/context.json"
# The hook caches the context size for a minute; the tests below start from no reading at all.
"$PY" -c "import json,sys; p=sys.argv[1]; st=json.load(open(p)); [st.pop(k, None) for k in ('context_read', 'context_tokens', 'flushed_tokens', 'flush_writes')]; json.dump(st, open(p, 'w'))" "$ROOT/logs/hooks-state.json"
echo "ok: a dsh compaction brings the plan back once, names the skills it dropped, and an early finish is called provisional"
pre() { AGENT_LOGS="$ROOT/logs" TASK_WORKDIR="$ROOT/work" TASK_DEADLINE="$("$PY" -c "import time; print(int(time.time()) + 25200)")" \
        AGENT_CONFIG='{}' "$PY" "$HERE/hooks.py" pre-tool-use <<< "$1"; }
for call in '{"tool_name":"bash","tool_input":{"command":"sleep 600; cat out.log"}}' \
            '{"tool_name":"Bash","tool_input":{"command":"for i in $(seq 1 60); do sleep 20; done"}}' \
            '{"tool_name":"bash","tool_input":{"command":"sleep 10m"}}'; do
  pre "$call" | grep -q '"permissionDecision": "deny"' || { echo "FAIL: a long wait went through: $call"; exit 1; }
done
pre '{"tool_name":"bash","tool_input":{"command":"sleep 600"}}' | grep -q "wall-clock" || { echo "FAIL: the refusal did not name the clock"; exit 1; }
pre '{"tool_name":"bash","tool_input":{"command":"sleep 900; tail run.log"}}' | grep -q "wait-for file" || {
  echo "FAIL: a long dsh sleep was not told to block on what it waits for"; exit 1; }
# A blocking read longer than the CLI's cap runs at the CLI's cap (dsh clamps timeout_ms to tool-jobs maxWaitTimeoutMs),
# so it is evaluated at that clamped duration and allowed through.
[ -z "$(pre '{"tool_name":"job_output","tool_input":{"job_id":"j","wait":true,"timeout_ms":1260000}}')" ] || {
  echo "FAIL: a job read past the CLI's cap was refused, though the CLI runs it as the cap"; exit 1; }
# No wait is refused for lack of an active builder; a long foreground sleep is still treated as a long wait.
LW="$ROOT/lanewait"; mkdir -p "$LW" "$ROOT/lanewait-s"; SKILLS_EXPLORE="$HERE/skills/serving-plan/explore"
LDL=$("$PY" -c "import time; print(int(time.time()) + 25200)")
TASK_WORKDIR="$LW" SE_SCRATCH="$ROOT/lanewait-s" TASK_DEADLINE="$LDL" explore init > /dev/null
"$PY" - "$SKILLS_EXPLORE" "$LW" <<'PY'
import importlib.machinery, importlib.util, os, sys, time
os.environ["TASK_WORKDIR"] = sys.argv[2]
l = importlib.machinery.SourceFileLoader("ex", sys.argv[1]); x = importlib.util.module_from_spec(importlib.util.spec_from_loader("ex", l)); l.exec_module(x)
with x.memory() as mem:
    x.new_point(mem, "Decode megakernel", "architecture", (1, 2), "measured motivation", "test", source="this run")
    mem.update(stage="engine", stage_t=time.time() - 3600, deadline=time.time() + 25200, builders={}, pending=[])
PY
lpre() { AGENT_LOGS="$ROOT/logs-lane" TASK_WORKDIR="$LW" SE_SCRATCH="$ROOT/lanewait-s" TASK_DEADLINE="$LDL" \
         AGENT_CONFIG='{"harness":"deepseek"}' "$PY" "$HERE/hooks.py" pre-tool-use <<< "$1"; }
mkdir -p "$ROOT/logs-lane"
SLEEPER='{"tool_name":"bash","tool_input":{"command":"cd /workspace && sleep 4800; date -u","run_in_background":true}}'
out=$(lpre "$SLEEPER"); grep -q "build lane" <<< "$out" && { echo "FAIL: a wait was refused for the build lane: $out"; exit 1; }
lpre '{"tool_name":"job_output","tool_input":{"job_id":"j","wait":true,"timeout_ms":600000}}' | grep -q "build lane" && {
  echo "FAIL: a blocking job read was refused for the build lane"; exit 1; }
echo "ok: no wait is refused for want of a builder"
"$PY" - "$ROOT/logs/hooks-state.json" <<'PY'      # the window starts empty: the calls above were looks too
import json, sys
st = json.load(open(sys.argv[1])); st["recent_idle"] = []; json.dump(st, open(sys.argv[1], "w"))
PY
for call in '{"tool_name":"Bash","tool_input":{"command":"sleep 60; cat out.log"}}' \
            '{"tool_name":"job_output","tool_input":{"job_id":"j","wait":true,"timeout_ms":60000}}' \
            '{"tool_name":"bash","tool_input":{"command":"make -j16"}}' \
            '{"tool_name":"job_output","tool_input":{"job_id":"j"}}'; do
  [ -z "$(pre "$call")" ] || { echo "FAIL: a short poll was refused: $call"; exit 1; }
done
# A peek at a job (Claude Code's TaskOutput with block false) is a look like a tail: the third look among five is
# refused. dsh's job_output without wait is not one: patched (patch_dsh.py), a look at a quiet running job waits for it.
"$PY" - "$ROOT/logs/hooks-state.json" <<'PY'
import json, sys
st = json.load(open(sys.argv[1])); st["recent_idle"] = []; json.dump(st, open(sys.argv[1], "w"))
PY
for i in 1 2 3; do [ -z "$(pre '{"tool_name":"job_output","tool_input":{"job_id":"j","wait":false}}')" ] || {
  echo "FAIL: dsh's look at a job, which waits, was refused as a poll"; exit 1; }; done
pre '{"tool_name":"TaskOutput","tool_input":{"task_id":"t","block":false}}' > /dev/null
pre '{"tool_name":"TaskOutput","tool_input":{"task_id":"t","block":false}}' > /dev/null
out=$(pre '{"tool_name":"TaskOutput","tool_input":{"task_id":"t","block":false}}')
grep -q '"permissionDecision": "deny"' <<< "$out" || { echo "FAIL: a third peek at a running job went through: $out"; exit 1; }
"$PY" - "$ROOT/logs/hooks-state.json" <<'PY'
import json, sys
st = json.load(open(sys.argv[1])); st["recent_idle"] = []; json.dump(st, open(sys.argv[1], "w"))
PY
for i in 1 2 3; do [ -z "$(pre '{"tool_name":"TaskOutput","tool_input":{"task_id":"t"}}')" ] || {
  echo "FAIL: a blocking TaskOutput was counted as a peek"; exit 1; }; done
"$PY" - "$ROOT/logs/hooks-state.json" <<'PY'
import json, sys
st = json.load(open(sys.argv[1])); st["recent_idle"] = []; json.dump(st, open(sys.argv[1], "w"))
PY
# ...but a run of them is a poll loop: a third idle call (a sleep, a status-only look) among the last five is refused, and
# says the job will announce itself. Alternating them with a look does not reset it.
pre '{"tool_name":"Bash","tool_input":{"command":"sleep 100; tail -2 run.log"}}' > /dev/null
pre '{"tool_name":"Bash","tool_input":{"command":"date; tail -5 run.log | grep -i error"}}' > /dev/null
out=$(pre '{"tool_name":"Bash","tool_input":{"command":"sleep 100; tail -2 run.log"}}')
grep -q '"permissionDecision": "deny"' <<< "$out" && grep -q "tells you when it finishes" <<< "$out" || {
  echo "FAIL: a third idle call among five went through, or did not say the job announces itself: $out"; exit 1; }
# A blocking read of the job is the way to wait, and is never refused as a poll, however many in a row.
for i in 1 2 3 4 5; do
  [ -z "$(pre '{"tool_name":"job_output","tool_input":{"job_id":"j","wait":true,"timeout_ms":110000}}')" ] || {
    echo "FAIL: a blocking job_output wait was refused as a poll"; exit 1; }
done
# A here-document's body is a file being written, not a wait; a command sent to the background returns at once.
[ -z "$(pre '{"tool_name":"bash","tool_input":{"command":"cat > run.sh <<EOF\nsleep 900\nEOF\nchmod +x run.sh"}}')" ] || {
  echo "FAIL: a sleep inside a here-document was taken for a wait"; exit 1; }
[ -z "$(pre '{"tool_name":"bash","tool_input":{"command":"nohup ./run.sh > run.log 2>&1 &"}}')" ] || {
  echo "FAIL: a backgrounded command was taken for a wait"; exit 1; }
echo "ok: idle calls are counted in a window, a blocking job read is the allowed wait, heredocs and nohup are not waits"
[ -z "$(pre '{"tool_name":"Bash","tool_input":{"command":"sleep 100; tail -2 run.log"}}')" ] || { echo "FAIL: a wait after five calls of work was refused"; exit 1; }
# dsh (tool "bash") backgrounds a command after 5 s, so a sleep in it does not wait: refused, with the wait that does.
out=$(pre '{"tool_name":"bash","tool_input":{"command":"sleep 60; cat out.log"}}')
grep -q '"permissionDecision": "deny"' <<< "$out" && grep -q "would not wait" <<< "$out" && grep -q "job_output" <<< "$out" || {
  echo "FAIL: a dsh sleep that returns at once went through, or did not say how to wait: $out"; exit 1; }
# A long timeoutMs does not make it wait: the profile caps it at the foreground limit (1,411 of one run's sleeps passed so).
out=$(pre '{"tool_name":"bash","tool_input":{"command":"sleep 60; cat out.log","timeoutMs":70000}}')
grep -q "would not wait" <<< "$out" || { echo "FAIL: a dsh sleep with a long timeoutMs went through: $out"; exit 1; }
for call in '{"tool_name":"bash","tool_input":{"command":"sleep 60; cat out.log","run_in_background":true}}' \
            '{"tool_name":"bash","tool_input":{"command":"kill 1234; sleep 3; ls"}}'; do
  [ -z "$(pre "$call")" ] || { echo "FAIL: a dsh call that waits as it says was refused: $call"; exit 1; }
done
pre '{"tool_name":"bash","tool_input":{"command":"make -j16"}}' > /dev/null
pre '{"tool_name":"bash","tool_input":{"command":"make -j16"}}' > /dev/null
rm -rf "$ROOT/work/explore"; unset TASK_INSTRUCTION
echo "ok: a finish with untested designs is sent back, every time, until the budget is nearly spent"
echo "ok: a long idle wait is refused while designs are open, and a short poll is not; a dsh sleep that returns at once is refused"

# The design manager as a record, on a real git engine: what a run changed is read from the checkout, never taken on trust.
ENG="$ROOT/eng"; MW="$ROOT/mw"; MS="$ROOT/ms"; HL="$ROOT/hlogs"; mkdir -p "$ENG" "$MW" "$MS" "$HL"
echo 'def f(): return 1' > "$ENG/sched.py"
git -C "$ENG" init -q; git -C "$ENG" add -A; git -C "$ENG" -c user.email=t@t -c user.name=t commit -qm stock
my() { TASK_WORKDIR="$MW" SE_SCRATCH="$MS" TASK_ENGINE="$ENG" TASK_INSTRUCTION="$ROOT/ex-brief" TASK_DEADLINE=0 explore "$@"; }
mingest() { my ingest | "$PY" -c "import json,sys; print('\n'.join(json.load(sys.stdin)['lines']))"; }
field() { "$PY" -c "import json,sys; d=json.load(open('$MW/explore/$1')); print(eval(sys.argv[1]))" "$2"; }
my init > /dev/null; research my
echo 'python3 -m server --a 1' > "$MW/serve.sh"
EXS="$MS" run_at base 50 1 8; mingest > /dev/null

# Problem 1: a flags-only run is config tuning, whatever it was filed under.
out=$(my add "Bigger pool" --layer cache --gain 5-10 --basis b --next n --exploits T1 --beats b); C=${out%% *}; coded my "$C"
my work "$C" --try "a bigger pool, by flags" --runs 1 --why "first" > /dev/null
echo 'python3 -m server --a 2' > "$MW/serve.sh"; my gate 2> /dev/null
EXS="$MS" run_at flags 60 1 8; out=$(mingest)
grep -q "counts as config tuning" <<< "$out" || { echo "FAIL: a flags-only run under a cache design was not called config tuning: $out"; exit 1; }
[ "$(field memory.json "d['measurements'][-1]['layer']")" = config ] || { echo "FAIL: the ledger took the design's word for what the run was"; exit 1; }
my untested | grep -q "Bigger pool" || { echo "FAIL: a flags-only run took a cache design off the finish gate"; exit 1; }
# A design an earlier engagement left open is in the catalog, not in the plan, until it is taken up for a bottleneck.
my find "Session-aware eviction" --kind design --json | "$PY" -c "import json,sys; sys.exit(1 if json.load(sys.stdin) else 0)" \
  || { echo "FAIL: a design from an earlier engagement was in the plan before anything was measured"; exit 1; }
KID=$(my catalog --json | "$PY" -c "import json,sys; print(next(c['id'] for c in json.load(sys.stdin) if c['title'] == 'Session-aware eviction'))")
my catalog "$KID" | grep -q "explore add --catalog $KID" || { echo "FAIL: a catalog entry does not say how it is taken up: $(my catalog "$KID")"; exit 1; }
out=$(my add --catalog "$KID"); SEEDED=${out%% *}
[ "$(field memory.json "d['points']['$SEEDED']['source']")" = "an earlier engagement" ] && my catalog | grep -q "now $SEEDED" \
  || { echo "FAIL: a catalog entry taken up is not a design from an earlier engagement: $out"; exit 1; }
my add --catalog "$KID" > /dev/null 2>&1 && { echo "FAIL: a catalog entry was taken up twice"; exit 1; }
my close "$SEEDED" --verdict shipped --scope s --evidence e --measurement M2 > /dev/null 2>&1 && { echo "FAIL: a design from an earlier engagement closed on flags"; exit 1; }
out=$(my add "Rewrite the epilogue" --layer kernel --gain 5-10 --basis b --next n --exploits T1 --beats b); K=${out%% *}; coded my "$K"
my close "$K" --verdict shipped --scope s --evidence e --measurement M2 > /dev/null 2>&1 && { echo "FAIL: a kernel design closed on flags"; exit 1; }
my close "$C" --verdict shipped --scope "seed 1" --evidence "the flag did it" --measurement M2 > /dev/null || { echo "FAIL: an agent could not say its own design was just a flag"; exit 1; }
[ "$(field memory.json "d['points']['$C']['layer']")" = config ] || { echo "FAIL: a design that was a flag kept its layer in the ledger"; exit 1; }
# A code design is not tested by flags, and the gate says build it: the torch-compile flag once stood in for a megakernel.
my work "$K" --try "a launch flag" --runs 1 --why "cheapest first" > /dev/null 2>&1
echo "python3 -m server --a 3" > "$MW/serve.sh"
code=0; out=$(my gate 2>&1) || code=$?
# The gate notes when a non-config design has no engine changes and lets the run proceed, filing it as config tuning.
[ "$code" = 0 ] && grep -q "never run on an engine built for it" <<< "$out" && grep -q "stays untested" <<< "$out" || {
  echo "FAIL: a flags-only run under an unbuilt kernel design was refused or not told ($code): $out"; exit 1; }
grep -q '"not built"' "$MW/explore/memory.json" || { echo "FAIL: the unbuilt advice was not kept"; exit 1; }
EXS="$MS" run_at nb 45 1 8; mingest > /dev/null      # the run the gate let through, as an agent would make it
my untested | grep -q "Rewrite the epilogue" || { echo "FAIL: a flags-only run under a kernel design tested it"; exit 1; }

# A server below the task's precision is refused before any run, whatever the plan: the grader would fail it.
PC="$ROOT/pcheck"; mkdir -p "$PC"
printf '#!/bin/sh\necho %s\n' "'{\"checked\": true, \"violations\": [\"--kv-cache-dtype fp8_e4m3 where the task gives auto\"]}'" > "$PC/precision-check"
chmod +x "$PC/precision-check"
code=0; out=$(PATH="$PC:$PATH" my gate 2>&1) || code=$?
[ "$code" = 3 ] && grep -q "below the task's precision" <<< "$out" && grep -q "kv-cache-dtype fp8_e4m3" <<< "$out" || {
  echo "FAIL: a server below the task's precision was not refused ($code): $out"; exit 1; }
grep -q '"precision"' "$MW/explore/memory.json" || { echo "FAIL: the precision refusal was not kept"; exit 1; }
out=$(my add "Admission order" --layer scheduler --gain 5-10 --basis b --next n --exploits T1 --beats b); SCH=${out%% *}; coded my "$SCH"
# Flag runs filed under a scheduler design (a layer that may be configured via flags) proceed and are filed as config tuning
# based on what actually changed.
for i in 3 4 5; do
  my work "$SCH" --try "flags $i" --runs 1 --why "evading the turn" > /dev/null 2>&1
  echo "python3 -m server --a $i" > "$MW/serve.sh"
  code=0; out=$(my gate 2>&1) || code=$?
  EXS="$MS" run_at f$i "$((50 + i))" 1 8; mingest > /dev/null
  [ "$code" = 0 ] || { echo "FAIL: flag tuning under a scheduler design was refused ($code): $out"; exit 1; }
done
"$PY" - "$MW/explore/memory.json" "$SCH" <<'PY' || { echo "FAIL: flag runs under a scheduler design were not filed as config tuning"; exit 1; }
import json, sys
mem = json.load(open(sys.argv[1])); runs = [m for m in mem["measurements"] if m.get("point") == sys.argv[2]][-3:]
assert len(runs) == 3 and all(m.get("kind") in ("config", "repeat") for m in runs), [(m["id"], m.get("kind")) for m in runs]
PY

# The engine, however it was changed: a new engine ends the turn, tests the design, and its patch is kept.
echo 'def f(): return 2' > "$ENG/sched.py"; my ingest > /dev/null
digest=$(field plan.json "d['engine']['digest']")
grep -q "return 2" "$MW/explore/patches/$digest.diff" || { echo "FAIL: the engine's state was not kept"; exit 1; }
[ "$(field plan.json "d['unclaimed']")" = None ] || { echo "FAIL: work on an active kernel design was called unclaimed"; exit 1; }
my work "$K" --try "the fused epilogue" --runs 1 --why "it is built" > /dev/null
my gate 2> /dev/null || { echo "FAIL: a new engine was refused as more flag tuning"; exit 1; }
EXS="$MS" run_at new 70 1 8; mingest > /dev/null
[ "$(field plan.json "d['config_streak']")" = 0 ] || { echo "FAIL: a new engine did not end the streak"; exit 1; }
my untested | grep -q "Rewrite the epilogue" && { echo "FAIL: a run of a changed engine left the design untested"; exit 1; }
# Going back to an engine already run is a flag, not a new engine. (A launch no run has had yet: since the turn is advice,
# the loop above ran its last launch too, and a repeat of it is validation, not a flag change.)
echo "python3 -m server --a 99" > "$MW/serve.sh"
echo 'def f(): return 1' > "$ENG/sched.py"; my ingest > /dev/null; EXS="$MS" run_at back 49 1 8; mingest > /dev/null
[ "$(field plan.json "d['config_streak']")" = 1 ] || { echo "FAIL: reverting the engine reset the turn"; exit 1; }
echo 'def f(): return 2' > "$ENG/sched.py"; my ingest > /dev/null
echo "ok: a run is what it changed: flags under any design are config tuning, and only a new engine ends the turn"


# Hooks: the next tool call waits until the design manager has been told, and a compaction costs less.
hk() { AGENT_LOGS="$HL" TASK_WORKDIR="$MW" SE_SCRATCH="$MS" TASK_ENGINE="$ENG" TASK_INSTRUCTION="$ROOT/ex-brief" TASK_DEADLINE="$("$PY" -c "import time; print(int(time.time()) + 25200)")" \
       AGENT_CONFIG='{}' "$PY" "$HERE/hooks.py" "$1" <<< "$2"; }
BASH_CALL='{"tool_name":"Bash","tool_input":{"command":"ls"}}'
my work "$K" --why "the engine changes above are this" > /dev/null
[ -z "$(hk pre-tool-use "$BASH_CALL")" ] || { echo "FAIL: a memory that is up to date held a tool call: $(hk pre-tool-use "$BASH_CALL")"; exit 1; }
my work none > /dev/null; echo 'def f(): return 4' > "$ENG/sched.py"; my ingest > /dev/null
# An unclaimed engine change emits a post-call advisory note once per digest rather than blocking tool execution.
[ -z "$(hk pre-tool-use "$BASH_CALL")" ] || { echo "FAIL: an engine change nobody named held a call: $(hk pre-tool-use "$BASH_CALL")"; exit 1; }
hk post-tool-use "$BASH_CALL" | grep -q "names no design for it" || { echo "FAIL: an engine change nobody named was not noted"; exit 1; }
[ -z "$(hk pre-tool-use "$BASH_CALL")" ] && ! hk post-tool-use "$BASH_CALL" | grep -q "names no design for it" \
  || { echo "FAIL: one engine change was noted twice"; exit 1; }
# A message instructing a builder not to use the GPU passes through without a warning note: the GPU belongs to the main agent.
BAN='{"tool_name":"SendMessage","tool_input":{"to":"b1","message":"P11b is parked (no GPU window to parity-check it). CPU-only task: review the FA3 verify path."}}'
[ -z "$(hk pre-tool-use "$BAN")" ] || { echo "FAIL: a message that named the GPU was refused: $(hk pre-tool-use "$BAN")"; exit 1; }
hk post-tool-use "$BAN" | grep -q 'That call said' && { echo "FAIL: a GPU ban phrase was still noted"; exit 1; }
# Unsolicited `explore` notices truncated by shell pipes are delivered once via the post-tool-use hook, without duplicating
# notices already present in the command's stdout.
NEWS='[{"t": '"$("$PY" -c "import time; print(time.time())")"', "text": "S800 added a tool (REV1), usable now: \"await-run\" waits for the run in flight."}]'
echo "$NEWS" > "$MW/explore/news-pending.json"
hk post-tool-use '{"tool_name":"Bash","tool_input":{"command":"explore map M6 | sed -n 1,12p"},"tool_response":{"stdout":"M6 engine 41.6"}}' | grep -q 'await-run.*waits for the run in flight' \
  || { echo "FAIL: a notice the agent's pipe cut was not said by the hook"; exit 1; }
[ ! -e "$MW/explore/news-pending.json" ] || { echo "FAIL: a notice the hook said was left pending"; exit 1; }
echo "$NEWS" > "$MW/explore/news-pending.json"
hk post-tool-use '{"tool_name":"Bash","tool_input":{"command":"explore work"},"tool_response":{"stdout":"planned\nS800 added a tool (REV1), usable now: \"await-run\" waits for the run in flight.\n"}}' | grep -q 'await-run' \
  && { echo "FAIL: a notice the result already held was said twice"; exit 1; }
[ ! -e "$MW/explore/news-pending.json" ] || { echo "FAIL: a notice the agent saw was left pending"; exit 1; }
echo "ok: what explore says unasked reaches the agent whatever its command pipes away, once"
# A load validated on only one seed is noted once while time remains for a second-seed check, and the multi-seed hedge
# reminder fires while both the hedge run and final validation run still fit before the deadline.
"$PY" - "$HERE/hooks.py" "$ROOT" <<'PYH' || { echo "FAIL: the one-seed commit fact or the hedge note's time"; exit 1; }
import importlib.util, json, os, sys, time
from pathlib import Path
root = Path(sys.argv[2]) / "hedge"; (root / "w" / "runs").mkdir(parents=True); (root / "s").mkdir(); (root / "logs").mkdir()
os.environ.update({"TASK_WORKDIR": str(root / "w"), "SE_SCRATCH": str(root / "s"), "AGENT_LOGS": str(root / "logs"), "TASK_DEADLINE": str(int(time.time()) + 2400)})
(root / "logs" / "hooks-state.json").write_text(json.dumps({"checkpoints": [], "start": time.time() - 12000}))     # 4 h budget, 40 min left
spec = importlib.util.spec_from_file_location("hooks_hedge", sys.argv[1]); h = importlib.util.module_from_spec(spec); spec.loader.exec_module(h)
def run(name, c, seed, gate=1, dur=900):
    (root / "w" / "runs" / name).mkdir(exist_ok=True)
    (root / "w" / "runs" / name / "result.json").write_text(json.dumps({"gate": gate, "metrics": {"concurrency": c, "duration_s": dur, "seed": seed}}))
def need(ok, what):
    if not ok: sys.exit(f"FAIL: {what}")
(root / "w" / "system.json").write_text(json.dumps({"traffic": {"t": {"concurrency": 10}}}))
run("a", 8, 1); run("b", 10, 1)
sig, lines = h.commit_facts()
need(sig and "|one-seed|1" in sig and "on seed 1" in lines[0] and "takes about 20m" in lines[1] and "is 8" in lines[2], f"a load passed on one seed was not said: {sig} {lines}")
run("c", 10, 6)
need(h.commit_facts() == (None, []), "a load passed on two seeds was still said")
(root / "w" / "runs" / "c" / "result.json").unlink()
os.environ["TASK_DEADLINE"] = str(int(time.time()) + 900)
need(h.commit_facts() == (None, []), "the one-seed fact was said when no window fits any more")
os.environ["TASK_DEADLINE"] = str(int(time.time()) + 2400)
need(3000 < h.hedge_floor_s() < 3300, f"the hedge note's time in a four-hour engagement is not two windows and the tests: {h.hedge_floor_s()}")
(root / "logs" / "hooks-state.json").write_text(json.dumps({"checkpoints": [], "start": time.time() - 36000 + 2400}))  # 10 h budget
need(abs(h.hedge_floor_s() - 3600) < 5, f"the hedge note's time in a ten-hour engagement is not its last tenth: {h.hedge_floor_s()}")
PYH
echo "ok: a load that passed on one seed is said while a hedge still fits, and the hedge note comes when the hedge and the final run fit"
# A long foreground wait while the build line has an open design and a free slot is moved to the background (running the
# same command without refusal) and notifies the agent once per traffic run; short waits, server startups, full build lines,
# and final-phase runs are left in the foreground.
"$PY" - "$HERE/hooks.py" "$ROOT" <<'PYW' || { echo "FAIL: a long wait is not moved to the background when the build line has room"; exit 1; }
import importlib.util, json, os, sys, time
from pathlib import Path
root = Path(sys.argv[2]) / "waitline"; (root / "w").mkdir(parents=True); (root / "logs").mkdir()
os.environ.update({"TASK_WORKDIR": str(root / "w"), "SE_SCRATCH": str(root / "w"), "AGENT_LOGS": str(root / "logs"), "TASK_DEADLINE": str(int(time.time()) + 7200)})
spec = importlib.util.spec_from_file_location("hooks_wait", sys.argv[1]); h = importlib.util.module_from_spec(spec); spec.loader.exec_module(h)
line = {"building": [], "slots_free": 3, "waiting": [], "runs": 4, "unbuilt": [{"id": "P5", "layer": "kernel", "title": "a kernel", "by": "kda"}], "rework": []}
h.explore = lambda *a, **k: json.dumps(line) if "--json" in a else "The build line: 0 of 3 builders working. `explore build P5 --by kda`"
h._CLI.append((None, {"name": "claude-code"}))
def need(ok, what):
    if not ok: sys.exit(f"FAIL: {what}")
wait = {"command": "wait-for file /workspace/runs/sweep-1.done --max 1500 2>&1 | tail -1; tail -2 /workspace/runs/sweep-1.log"}
need(h.long_wait("Bash", wait) == 1500 and h.long_wait("Bash", {"command": "timeout 900 bash -c 'until grep -q done x.log; do sleep 5; done'"}) == 900
     and h.long_wait("Bash", {"command": "wait-for server --log /tmp/server.log --max 600"}) == 0 and h.long_wait("Bash", {**wait, "run_in_background": True}) == 0
     and h.long_wait("Bash", {"command": "sweep --status; ls runs"}) == 0 and h.long_wait("Read", {"file_path": "/x"}) == 0, "the waits are not recognised")
st = {}
moved = h.wait_moved(st, "Bash", wait)
need(moved and moved[0]["run_in_background"] is True and moved[0]["command"] == wait["command"] and "explore build P5 --by kda" in moved[1]
     and "exactly as you wrote it" in moved[1], f"a long wait was not moved with the line's state: {moved}")
need(h.wait_moved(st, "Bash", wait) is None, "the same run's second wait was moved again")
line["runs"] = 5
need(h.wait_moved(st, "Bash", wait) is not None, "the next run's wait was not moved")
line["runs"] = 6; line["slots_free"] = 0
need(h.wait_moved(st, "Bash", wait) is None, "a wait was moved with every builder place taken")
line["slots_free"] = 3; line["unbuilt"] = []
need(h.wait_moved(st, "Bash", wait) is None, "a wait was moved with nothing to build")
line["unbuilt"] = [{"id": "P5", "layer": "kernel", "title": "a kernel", "by": "kda"}]
need(h.wait_moved(st, "Bash", {"command": "wait-for file x --max 120"}) is None, "a short wait was moved")
# Which waits are moved is the harness's policy, which the self-improving process revises: none, the first of a run, every one.
pol = {"wait": 2}
h.explore = lambda *a, **k: json.dumps(pol) if a[0] == "policy" else json.dumps(line) if "--json" in a else "The build line: `explore build P5 --by kda`"
st = {"wait_moved": {"runs": line["runs"], "t": time.time() - 300}}
need(h.wait_moved(st, "Bash", wait) is not None, "with every wait to be moved, the same run's second wait was left in the foreground")
need(h.wait_moved(st, "Bash", wait) is None, "a wait was moved twice within two minutes")
pol["wait"] = 0; st = {}
need(h.wait_moved(st, "Bash", wait) is None, "a wait was moved though the policy moves none")
pol["wait"] = 1
os.environ["TASK_DEADLINE"] = str(int(time.time()) + 600)
need(h.wait_moved(st, "Bash", wait) is None, "a wait in the last minutes was moved")
PYW
echo "ok: a long wait with the build line not full runs in the background and the agent is told what to build, once a run"
# A command that only waits for a clock time is refused, with the next work; a wait that names what it waits for is not.
TIMER='{"tool_name":"Bash","tool_input":{"command":"END=1794297047; while [ $(date +%s) -lt $END ]; do sleep 60; done","run_in_background":true}}'
hk pre-tool-use "$TIMER" | grep -q "nothing but wait for a clock time" || { echo "FAIL: a timer-only wait went through: $(hk pre-tool-use "$TIMER")"; exit 1; }
hk pre-tool-use '{"tool_name":"Bash","tool_input":{"command":"while ! curl -sf http://127.0.0.1:8000/v1/models; do sleep 5; done","run_in_background":true}}' \
  | grep -q "clock time" && { echo "FAIL: a wait for the server was refused as a timer"; exit 1; }
echo "ok: a command that only waits for a clock time is refused with the next work"
my work "$K" --why "this is the work" > /dev/null
[ -z "$(hk pre-tool-use "$BASH_CALL")" ] || { echo "FAIL: naming the design did not release the hold"; exit 1; }
# Bookkeeping reminders are emitted as post-call notes rather than pre-call blocks.
[ -z "$(hk pre-tool-use '{"tool_name":"Agent","tool_input":{"prompt":"why is decode slow?","description":"ask"}}')" ] || { echo "FAIL: a subagent question was held"; exit 1; }
hk post-tool-use "$BASH_CALL" | grep -q "not in the design manager" || { echo "FAIL: a question the design manager does not hold went unnoted"; exit 1; }
[ -z "$(hk pre-tool-use "{\"tool_name\":\"Agent\",\"tool_input\":{\"prompt\":\"on $K: why is decode slow?\",\"description\":\"ask\",\"subagent_type\":\"kda\"}}")" ] || { echo "FAIL: a question naming a design was held"; exit 1; }
my history --event asked | grep -q "to=kda" || { echo "FAIL: the question left no trace"; exit 1; }
hk pre-tool-use '{"agent_id":"a1","tool_name":"Bash","tool_input":{"command":"explore close P3 --verdict rejected"}}' | grep -q "Only the main agent" || { echo "FAIL: a subagent changed the plan"; exit 1; }
[ -z "$(hk pre-tool-use '{"agent_id":"a1","tool_name":"Bash","tool_input":{"command":"explore idea x --by kda"}}')" ] || { echo "FAIL: a subagent could not contribute"; exit 1; }
"$PY" - "$MW/explore/plan.json" <<'PY'
import json, sys, time
d = json.load(open(sys.argv[1])); d["now"]["t"] = time.time() - 3000; json.dump(d, open(sys.argv[1], "w"))
PY
[ -z "$(hk pre-tool-use "$BASH_CALL")" ] || { echo "FAIL: a silent stretch held a tool call"; exit 1; }
hk post-tool-use "$BASH_CALL" | grep -q "has not been told what you are doing" || { echo "FAIL: a silent stretch went unnoted"; exit 1; }
hk pre-tool-use "$BASH_CALL" > /dev/null; hk post-tool-use "$BASH_CALL" | grep -q "has not been told" && { echo "FAIL: the silence was noted twice"; exit 1; }
[ -z "$(hk pre-tool-use '{"agent_id":"a1","tool_name":"Bash","tool_input":{"command":"ls"}}')" ] || { echo "FAIL: a subagent was held for the main agent's silence"; exit 1; }
my now "back at it" > /dev/null
"$PY" - "$ROOT/transcript.jsonl" <<'PY'
import json, sys
open(sys.argv[1], "w").write(json.dumps({"type": "assistant", "message": {"content": [{"type": "text", "text": "the ring needs a checkpoint at the fork"},
    {"type": "tool_use", "name": "Bash", "input": {"command": "make kernel"}}],
    "usage": {"input_tokens": 1, "cache_read_input_tokens": 300000, "cache_creation_input_tokens": 0}}}) + "\n")
PY
GROWN="{\"tool_name\":\"Bash\",\"tool_input\":{\"command\":\"ls\"},\"transcript_path\":\"$ROOT/transcript.jsonl\"}"
[ -z "$(hk pre-tool-use "$GROWN")" ] || { echo "FAIL: context growth held a tool call"; exit 1; }
hk post-tool-use "$GROWN" | grep -q "a compaction keeps only a summary" || { echo "FAIL: context growth did not ask for a save"; exit 1; }
hk pre-tool-use "$GROWN" > /dev/null; hk post-tool-use "$GROWN" | grep -q "a compaction keeps only a summary" && { echo "FAIL: the save was asked twice"; exit 1; }
my idea "keep a checkpoint at the fork" > /dev/null
hk pre-compact "{\"trigger\":\"auto\",\"transcript_path\":\"$ROOT/transcript.jsonl\"}"
grep -q "checkpoint at the fork" "$MW/explore/compactions/C1.md" || { echo "FAIL: the end of the conversation was not kept"; exit 1; }
hk post-compact '{"compact_summary":"the summary"}'
grep -q "the summary" "$MW/explore/compactions/C1.summary.md" || { echo "FAIL: the summary was not kept"; exit 1; }
my history --event compaction | grep -q "trigger=auto" || { echo "FAIL: the compaction is not in the journal"; exit 1; }
out=$(hk session-start '{"source":"compact"}'); grep -q "keep a checkpoint at the fork" <<< "$out" || { echo "FAIL: the plan was not put back after a compaction: $out"; exit 1; }
grep -q "C1.md" <<< "$out" || { echo "FAIL: the agent was not told where the end of the conversation is"; exit 1; }
grep -q "gone from your context" <<< "$out" && { echo "FAIL: no skill was loaded, yet the compaction note named some: $out"; exit 1; }
# Claude Code re-attaches the most recently invoked skills up to its 25,000-token budget; older or read-only skills are listed.
for sk in serving-cache serving-fundamentals serving-scheduler serving-specialize serving-speculative-decoding serving-hicache \
          serving-research serving-engagement serving-fusion; do hk post-tool-use "{\"tool_name\":\"Skill\",\"tool_input\":{\"skill\":\"$sk\"}}" > /dev/null; done
hk post-tool-use '{"tool_name":"Read","tool_input":{"file_path":"/agent-logs/claude/skills/serving-kernels/SKILL.md"}}' > /dev/null
out=$(hk session-start '{"source":"compact"}')
# Which ones fall past the budget depends on the pages' sizes; the oldest invoked and the one only read always do, the
# newest never does.
gone=$(grep -o "gone from your context with the history: [^.]*\." <<< "$out")
grep -q "serving-cache" <<< "$gone" && grep -q "serving-kernels" <<< "$gone" && ! grep -q "serving-fusion" <<< "$gone" || {
  echo "FAIL: after a Claude Code compaction the skills past its re-attach budget were not named: $out"; exit 1; }
hk subagent-stop '{"agent_type":"sglang-engineer","last_assistant_message":"VERDICT: adopt PR 46185\nEVIDENCE: read it"}'
my find "46185" --kind report | grep -q "sglang-engineer" || { echo "FAIL: a subagent's report was not filed"; exit 1; }
n=$(my find "" --kind report --json | "$PY" -c "import json,sys; print(len(json.load(sys.stdin)))")
hk subagent-stop '{"agent_type":"","last_assistant_message":"<analysis>a compaction ending</analysis>"}'
[ "$(my find "" --kind report --json | "$PY" -c "import json,sys; print(len(json.load(sys.stdin)))")" = "$n" ] || { echo "FAIL: a compaction was filed as a subagent's report"; exit 1; }
grep -q "EVIDENCE: read it" "$MW/explore/reports/R1.md" || { echo "FAIL: the report was not kept whole"; exit 1; }
AGENT_CONFIG='{}' "$PY" "$HERE/hooks.py" settings | grep -q "PreCompact" || { echo "FAIL: the compaction hooks are not registered"; exit 1; }
echo "ok: the next tool call waits for the design manager, and a compaction keeps the raw end, the summary and the plan"

# The roofline's reading of a run: synthetic counters with a known answer.
"$PY" - "$HERE/skills/serving-measurement/roofline" <<'PY' || { echo "FAIL: the roofline's analysis"; exit 1; }
import importlib.machinery as m, importlib.util as u, sys
s = u.spec_from_loader("rl", m.SourceFileLoader("rl", sys.argv[1])); r = u.module_from_spec(s); s.loader.exec_module(r)
# The engine's own lines, verbatim.
d = r.parse_line("[2026-11-02 17:41:30] Decode batch, #running-req: 9, #full token: 867658, full token usage: 0.56, mamba num: 36, mamba usage: 0.45, accept len: 3.12, accept rate: 0.30, cuda graph: True, gen throughput (token/s): 93.89, #queue-req: 0")
assert (d["k"], d["running_req"], d["queue_req"], d["full_token"], d["gen_throughput"]) == ("d", 9, 0, 867658, 93.89), d
p = r.parse_line("[2026-11-02 17:40:56] Prefill batch, #new-seq: 1, #new-token: 32768, #cached-token: 0, full token usage: 0.42, mamba usage: 0.35, #running-req: 6, #queue-req: 3, #pending-token: 122104, cuda graph: False, input throughput (token/s): 10302.05")
assert (p["k"], p["new_token"], p["cached_token"], p["pending_token"], p["input_throughput"]) == ("p", 32768, 0, 122104, 10302.05), p
machine = {"hbm": {"read_gbs": 4100, "dram_gbs_at_100pct": 4820, "dram_pct_at_read": 85.0}, "pcie": {"h2d_gbs": 56.0}}
d = {"k": "d", "running_req": 8, "gen_throughput": 800.0, "accept_len": 4.0, "full_token_usage": .6, "mamba_usage": .5, "queue_req": 0}
p = {"k": "p", "new_token": 8192, "input_throughput": 12000.0, "full_token_usage": .6, "mamba_usage": .5}
# A decode line that came after a prefill measures the prefill too, so it must not set the step time.
slow = {"k": "d", "running_req": 8, "gen_throughput": 90.0, "accept_len": 4.0, "full_token_usage": .6, "mamba_usage": .5, "queue_req": 0}
spans = lambda: [{"t": 60 + i, "gpu": [gpu], "log": []} for i in range(3)] + [{"t": 63, "gpu": [gpu], "log": [p]}, {"t": 64, "gpu": [gpu], "log": [slow]}]
gpu = {"gr": 99, "sm": 95, "occ": 30, "tensor": 20, "fp32": 3, "dram": 40, "pcie_tx": 100, "pcie_rx": 100, "util": 100}
rows = [{"t": i, "gpu": [gpu], "log": [d], "cpu": {"top": .5, "total": 2, "thread": "sched"}} for i in range(40)] + [{"t": 50 + i, "gpu": [gpu], "log": [p]} for i in range(10)]
a = r.analyse(rows + spans(), [], {}, machine, [])
assert a["phases"]["prefill"]["seconds"] >= 11, a["phases"]
assert len(a["decode_by_batch"]) == 1, a["decode_by_batch"]
b = a["decode_by_batch"][0]
assert abs(b["step_ms"] - 40.0) < .01, b                                  # 8 x 4 tokens at 800 tok/s
assert abs(b["gb_per_step"] - .4 * 4820 * .04) < .1, b                    # counted bytes, not modelled ones
v = r.verdicts(a, machine)
assert not any(x["binding"] for x in v if x["resource"].startswith("memory")), v     # 100% util, 47% of HBM: not a ceiling
assert any("nvidia-smi" in x["reading"] and "not a measure" in x["reading"] for x in v), v
assert not any(x["binding"] for x in v), v                                # a busy GPU and a spinning thread are not ceilings
spin = {"cpu_top": .99, "gr": 95}; a2 = {"phases": {"decode": {"dram": 40, "gr": 96, "cpu_top": .99, "util": 100}, "idle": spin}}
assert not any(x["binding"] for x in r.verdicts(a2, machine)), r.verdicts(a2, machine)
a3 = {"phases": {"decode": {"dram": 40, "gr": 60, "cpu_top": .99, "util": 100, "cpu_thread": "s"}, "idle": {"cpu_top": .1}}}
assert any(x["binding"] and x["resource"].startswith("CPU") for x in r.verdicts(a3, machine))     # the GPU waiting on it is
assert r.parse_line("Decode batch without the comma") is None and r.parse_line("Decode batch, x: 1.2.3")["k"] == "d"     # never raises
one, two = dict(gpu, dram=20), dict(gpu, dram=84)
assert r.busiest({"gpu": [one, two]})["dram"] == 84                       # a ceiling on either GPU is a ceiling
assert r.cache_model([{"session": 0, "request": 0, "position": 0, "primer": True, "input_tokens": 1000, "t_send": 0, "t_last": 1}], [{"requests": [{"base": None, "keep": 0, "add": 16}]}], 1600) is None
quiet = [{"t": 80 + i, "gpu": [gpu], "log": []} for i in range(6)]
assert r.classify(quiet) == ["decode"] * 6                                # a busy second with no line is decode
hot = dict(gpu, dram=84); a = r.analyse([{"t": i, "gpu": [hot], "log": [d]} for i in range(9)], [], {}, machine, [])
assert any(x["binding"] and x["resource"].startswith("memory") for x in r.verdicts(a, machine))
# The cache model: an ideal pool can't be beaten, and perfect eviction beats LRU on a scan LRU is known to lose.
sessions = [{"requests": [{"base": None, "keep": 0, "add": 160}]} for _ in range(3)]
rec = lambda t, s, pos: {"position": pos, "session": s, "request": 0, "t_send": t, "t_last": t + .1, "input_tokens": 10240, "cached_tokens": 0}
recs = [rec(i, i % 3, i % 3) for i in range(30)]       # a cycle slightly larger than the pool: LRU keeps evicting what comes next
prompts = r.prompt_chunks(recs, sessions)
inf, _ = r.simulate(recs, prompts, 0, "lru")
lru, _ = r.simulate(recs, prompts, 12, "lru")
best, _ = r.simulate(recs, prompts, 12, "belady")
assert inf >= best >= lru and best > lru, (inf, best, lru)
PY
echo "ok: the roofline calls nothing a ceiling that did not measure at one, and its cache model orders its bounds"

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
# The ceiling is a budget, not a style rule: this file is re-sent every turn, so a line here is paid for
# hundreds of times. It was 200 and is now 230, bought deliberately for the engine-capture recipe -- six
# lines an agent needs hours after the skill holding them has been compacted away, in an engagement where
# the run that patched the engine scored 3.41 against 2.88 for the run that only wrote serve_v*.sh. Trim
# something before raising it again.
[ "$(wc -l < "$HOME/.claude/CLAUDE.md")" -lt 230 ] || {
  echo "FAIL: CLAUDE.md is $(wc -l < "$HOME/.claude/CLAUDE.md") lines, over 230, and loads on every turn"; exit 1; }
echo "ok: CLAUDE.md is installed, points at the skill, and is under 230 lines"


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



# A design taken up names the skills for its layer, once (to a subagent too, on its first record about it, in its CLI's
# names); a subagent's benchmark queued with `explore gpu --wait` runs when the main agent leaves the GPU free: the main
# agent is told, no request ever holds a traffic run, a server start is held while the benchmark has the GPU, and the
# main agent hears when the GPU is free again.
EXW="$ROOT/ex-win"; EXS="$ROOT/ex-win-scratch"; mkdir -p "$EXW" "$EXS"; ex init > /dev/null; plan_all ex; research ex; mkdir -p "$ROOT/logs-n9"
KP=$(ex list --kind design --json | "$PY" -c "import json,sys; print(next(d['id'] for d in json.load(sys.stdin) if d['layer'] == 'kernel' and d['status'] in ('open', 'active')))")
out=$(ex work "$KP" --why "the step's epilogues" 2>&1)
# KernelWiki and ncu-report-skill come from the image (/opt/kda-skills); on a host without them only the others are named.
grep -q "Skills for $KP \[kernel\]" <<< "$out" && grep -q "^  serving-kernels: .*Sections: " <<< "$out" && grep -q "^  serving-fusion: " <<< "$out" || {
  echo "FAIL: a kernel design taken up did not name and describe its skills: $out"; exit 1; }
# A skill the hook saw loaded is not named again (the hook's state, in AGENT_LOGS).
mkdir -p "$ROOT/logs-sk"; echo '{"skills_loaded": {"serving-kernels": 1, "serving-fusion": 1, "kernel-wiki": 1, "KernelWiki": 1, "ncu-report-skill": 1}}' > "$ROOT/logs-sk/hooks-state.json"
KP2=$(ex add "Fuse the norm into the GEMM epilogue" --layer kernel --gain 2-5 --basis b --next n --exploits T1 --beats b); KP2=${KP2%% *}
out=$(AGENT_LOGS="$ROOT/logs-sk" ex work "$KP2" --why "loaded already" 2>&1)
grep -q "Skills for $KP2" <<< "$out" && { echo "FAIL: loaded skills were named again: $out"; exit 1; }
out=$(ex work "$KP" --why "again" 2>&1); grep -q "Skills for" <<< "$out" && { echo "FAIL: a design's skills were named twice"; exit 1; }
out=$(ex fact "the epilogue kernels are 9% of the step" --from none --by kda --design "$KP" 2>&1)
grep -q "Skills for $KP" <<< "$out" || { echo "FAIL: a subagent's first record about a design did not name its skills: $out"; exit 1; }
out=$(AGENT_CONFIG='{"harness": "deepseek"}' ex fact "another" --from none --by flashinfer-engineer --design "$KP" 2>&1)
# KernelWiki comes from the image; where it is not installed, check the name dsh would load it by.
if [ -f "$HERE/skills/KernelWiki/SKILL.md" ]; then grep -q "kernel-wiki" <<< "$out"; else
  AGENT_CONFIG='{"harness": "deepseek"}' "$PY" -c "import importlib.machinery as m, importlib.util as u, sys; l = m.SourceFileLoader('e', sys.argv[1]); e = u.module_from_spec(u.spec_from_loader('e', l)); l.exec_module(e); sys.exit(e.skill_name('KernelWiki') != 'kernel-wiki')" "$HERE/skills/serving-plan/explore"; fi || {
  echo "FAIL: on dsh the skills are not named as dsh loads them"; exit 1; }
ex gpu --wait --by kda --design "$KP" --minutes 1 -- true 2> /dev/null || { echo "FAIL: a queued benchmark on a free GPU did not run"; exit 1; }
out=$(ingest); grep -q "The GPU is free again: kda's benchmark for $KP ended (exit 0)" <<< "$out" || {
  echo "FAIL: the main agent was not told the benchmark ended"; exit 1; }
SE_PORT=$("$PY" -c "import socket; s=socket.socket(); s.bind(('127.0.0.1',0)); print(s.getsockname()[1])"); export SE_PORT
"$PY" -m http.server "$SE_PORT" --bind 127.0.0.1 --directory "$EXW" > /dev/null 2>&1 & SRV=$!
for _ in $(seq 1 50); do "$PY" -c "import socket; socket.create_connection(('127.0.0.1',$SE_PORT),1)" 2>/dev/null && break; sleep 0.1; done
ex gpu --wait --by kda --design "$KP" --minutes 1 -- sleep 6 2> /dev/null & WAITER=$!
for _ in $(seq 1 50); do grep -q '"kda"' <<< "$(ex gpu --requests)" && break; sleep 0.1; done
out=$(EXPLORE_BY=kda ex show "$KP" 2>&1); grep -q "waiting for a GPU window" <<< "$out" && { echo "FAIL: a subagent's command took the main agent's notice"; exit 1; }
out=$(ingest); grep -q "kda is waiting for a GPU window for $KP" <<< "$out" || { echo "FAIL: the main agent was not told a benchmark waits"; exit 1; }
P2C=$(ex list --kind design --json | "$PY" -c "import json,sys; print(next(d['id'] for d in json.load(sys.stdin) if d['layer'] == 'config' and d['id'] != 'P1'))")
ex work "$P2C" --try "memory split" --runs 2 --why "the split binds" > /dev/null
ex gate 2> /dev/null || { echo "FAIL: a fresh GPU request held the traffic run already due"; exit 1; }
run_at w1 40 1 8; ingest > /dev/null
code=0; out=$(AGENT_CONFIG='{"gpu_window_after_s": 0}' ex gate 2>&1) || code=$?
[ "$code" = 0 ] || { echo "FAIL: a builder's waiting request held a traffic run ($code): $out"; exit 1; }
run_at w2 41 1 8; ingest > /dev/null
kill "$SRV"; wait "$SRV" 2>/dev/null || true; unset SE_PORT
for _ in $(seq 1 100); do grep -q '"benchmark"' <<< "$(ex gpu)" && break; sleep 0.1; done
hook_launch() { AGENT_LOGS="$ROOT/logs-n9" TASK_WORKDIR="$EXW" SE_SCRATCH="$EXS" TASK_INSTRUCTION="$ROOT/ex-brief" \
  TASK_DEADLINE="$("$PY" -c "import time; print(int(time.time()) + 25200)")" AGENT_CONFIG='{}' PATH="$HERE/skills/serving-plan:$PATH" \
  "$PY" "$HERE/hooks.py" pre-tool-use <<< "{\"tool_name\":\"Bash\",\"tool_input\":{\"command\":\"$1\"}}"; }
out=$(hook_launch "cd /workspace && nohup ./serve.sh > s.log 2>&1 &"); grep -q "kda's benchmark for $KP holds the GPU" <<< "$out" || {
  echo "FAIL: a server start was not held while a subagent's benchmark had the GPU"; exit 1; }
out=$(hook_launch "cat serve.sh"); grep -q "holds the GPU" <<< "$out" && { echo "FAIL: reading serve.sh was held as a server start"; exit 1; }
wait "$WAITER" || { echo "FAIL: the queued benchmark did not run once the server stopped"; exit 1; }
grep '"action": "acquire"' "$EXW/explore/journal.jsonl" | grep -q '"waited_s"' || { echo "FAIL: the window was not journalled"; exit 1; }
echo "ok: a design names its layer's skills once; a subagent's benchmark waits for a gap the main agent leaves, and never holds its traffic"

# Exploration budget and measurement hygiene: code research is prompted once per engine digest rather than after every flag
# failure; cache designs cannot be rejected on sub-window runs; GPU reservations record the live holder process; traffic is
# refused on a server older than the latest engine edit; runs enabling another design's flag report the overlap; repeated runs
# within noise are noted; and premature write-offs on light seeds are flagged.
# writes off a design with no run is marked on it; and the seed design no longer calls flag gains small.
BW="$ROOT/budget"; mkdir -p "$BW"
TASK_WORKDIR="$BW" TASK_DEADLINE=0 "$PY" - "$HERE/skills/serving-plan/explore" <<'PY' || exit 1
import importlib.machinery, importlib.util, json, os, sys, time
loader = importlib.machinery.SourceFileLoader("ex", sys.argv[1])
ex = importlib.util.module_from_spec(importlib.util.spec_from_loader("ex", loader)); loader.exec_module(ex)
fail = []
mem = ex.blank(); mem.update(seq=0, stock_engine="stock")
mem["points"] = {
    "P2": {"layer": "config", "status": "open", "title": "flags", "gain": [0, 5], "basis": "b", "next": "n"},
    "P4": {"layer": "cache", "status": "open", "title": "host tier", "gain": [5, 25], "basis": "seeds 2 and 5 thrash",
           "next": "n", "gap": "thrash", "match": "hierarchical|hicache"},
    "P7": {"layer": "engine", "status": "open", "title": "fork checkpoints", "gain": [3, 8], "basis": "b", "next": "n"},
    "P11": {"layer": "engine", "status": "active", "title": "state pool", "gain": [5, 9], "basis": "b", "next": "n"}}
t0 = time.time()
mem["records"] = [{"id": "C1", "kind": "code", "status": "current", "design": "P11", "t": t0, "text": "c", "engine": "stock"},
                  {"id": "X1", "kind": "fail", "status": "current", "design": "P11", "t": t0 + 1, "text": "interval", "engine": "e1"}]
if not ex.code_gap(mem, "P11", mem["points"]["P11"]): fail.append("a first failure on a new engine did not ask for code research")
mem["records"].append({"id": "C2", "kind": "code", "status": "current", "design": "P11", "t": t0 + 2, "text": "c", "engine": "e1"})
mem["records"].append({"id": "X2", "kind": "fail", "status": "current", "design": "P11", "t": t0 + 3, "text": "c=10", "engine": "e1"})
if ex.code_gap(mem, "P11", mem["points"]["P11"]): fail.append("a second failure on the same engine asked for code research again")
mem["records"].append({"id": "X3", "kind": "fail", "status": "current", "design": "P11", "t": t0 + 4, "text": "v2", "engine": "e2"})
if not ex.code_gap(mem, "P11", mem["points"]["P11"]): fail.append("a failure on a new engine version did not ask again")

def run(mid, point, eng, income, seed=7, window=900, changed=()):
    m = {"id": mid, "point": point, "engine": eng, "serve": "s", "launch": "l" + mid, "income": income, "gate": 1,
         "seed": seed, "load": 8, "window_s": window, "changed": list(changed)}
    mem["measurements"].append(m)
    m["notes"] = ex.filing_notes(mem, m, list(changed))
    return m
run("M1", "P2", "stock", 38.0)
run("M2", "P4", "stock", 37.0, window=300)
if not ex.short_for_capacity(mem, "P4", mem["points"]["P4"], []): fail.append("a cache design could be rejected on a 300 s run")
run("M3", "P4", "stock", 37.5, window=900)
if ex.short_for_capacity(mem, "P4", mem["points"]["P4"], []): fail.append("a cache design with a full-window run was held")
m = run("M4", "P11", "e1", 36.0, changed=["--max-running-requests 12"])
m = run("M5", "P11", "e1", 36.5, seed=5, changed=["--max-running-requests 12", "--enable-hierarchical-cache", "--hicache-size 64"])
if not any("P4" in n and "explore file M5 P4" in n for n in m["notes"]): fail.append(f"a run turning on P4's flag did not say so: {m['notes']}")
m = run("M6", "P11", "e1", 20.0, seed=5, changed=["--max-running-requests 12", "--enable-hierarchical-cache", "--hicache-size 64"])
if any("P4" in n and "turns on" in n for n in m["notes"]): fail.append("a flag already on in the design's last run was named again")
# Repeated flat runs rely on the gain threshold and re-measurement guard rather than a separate saturation warning.
said = []
for i, inc in enumerate((35.0, 35.5, 34.0, 36.4, 35.1)):
    said += run(f"M{7 + i}", "P11", "e1", inc)["notes"]
if any("measure its noise" in n for n in said): fail.append(f"the removed saturated-runs note was said: {said}")

rec = {"id": "F9", "text": "P4 is dead at this working set: 0.0% lost to capacity (M1)"}
out = ex.verdict_without_run(mem, rec, "P4", "M1")
if "verdict on P4" not in out or "seeds 2, 5" not in out or "seed 7" not in out: fail.append(f"a write-off of an unrun design was not marked: {out}")
if "written off in F9" not in ex.point_line(mem, "P4", mem["points"]["P4"]) and not ex.is_tested(mem, "P4"):
    fail.append("the plan line does not show the write-off")
if ex.verdict_without_run(mem, {"id": "F10", "text": "decode is 60% of the window"}, "P7", "M1"):
    fail.append("a plain finding was taken for a verdict")

lease = {"pid": os.getpid(), "started": time.time() - 120, "at": "now", "by": "traffic", "purpose": "traffic"}
txt = ex.holder_text(lease)
if "which is alive" not in txt or f"kill {os.getpid()}" not in txt: fail.append(f"a reservation did not name its live holder: {txt}")

ex.server = lambda: ("srv", time.time() - 3600, "python3 -m sglang.launch_server")
ex.server_pid = lambda: 4242
ex.engine_edits_since = lambda t: ["python/sglang/srt/managers/scheduler.py"]
ex.engine_digest = lambda: "new"
ex.note_server = lambda mem: mem["snapshots"].append({"t": ex.server()[1], "serve": "s", "engine": "old", "command": "c"})
ex.load = lambda: mem
class Ctx:
    def __enter__(self): return mem
    def __exit__(self, *a): return False
ex.memory = Ctx
ex.server = (lambda t=time.time() - 3600: (lambda: ("srv", t, "python3 -m sglang.launch_server")))()
txt = ex.stale_server_text()
if "edited since" not in txt or "scheduler.py" not in txt: fail.append(f"traffic on a server older than the engine was not refused: {txt}")
os.environ["EXPLORE_MEASURE_RUNNING"] = "1"
if ex.stale_server_text(): fail.append("EXPLORE_MEASURE_RUNNING did not let the running server be measured")
del os.environ["EXPLORE_MEASURE_RUNNING"]
ex.engine_digest = lambda: "old"
if ex.stale_server_text(): fail.append("a server matching the engine on disk was called stale")

seed = json.load(open(ex.OPEN_PROBLEMS))
if "usually small" in json.dumps(seed): fail.append("the seed design still says flag gains are usually small")
if fail: sys.exit("FAIL: " + "; ".join(fail))
PY
echo "ok: code research once per engine, cache designs on full windows, live holders named, stale servers refused, misfiled and saturated runs and write-offs said"

# The build lane: a design above config goes to a builder subagent in a worktree of the engine as it serves (commit, diff
# and new files), with a brief that names its skills, the GPU rule and the deliverable; at most three build at once; a
# report with the patch marks it delivered; the plan shows the lane; a traffic run lists what to do while it goes; the
# first counted run, a failure and a compaction each name the skills for that moment.
EXW="$ROOT/ex-build"; EXS="$ROOT/ex-build-scratch"; ENG="$ROOT/engine-git"; mkdir -p "$EXW" "$EXS" "$ENG/python/sglang"
git -C "$ENG" init -q && echo "a = 1" > "$ENG/python/sglang/x.py" && git -C "$ENG" add -A \
  && git -C "$ENG" -c user.name=t -c user.email=t@t commit -q -m base
echo "a = 2" > "$ENG/python/sglang/x.py"; echo "b = 1" > "$ENG/python/sglang/new.py"
# Compiled extensions (gitignored `*.so` files) are copied into builder worktrees so the engine can start there.
echo "*.so" > "$ENG/.gitignore"; git -C "$ENG" add .gitignore && git -C "$ENG" -c user.name=t -c user.email=t@t commit -q -m ignore
echo "ELF" > "$ENG/python/sglang/core.so"
export TASK_ENGINE="$ENG"
ex init > /dev/null; plan_all ex; research ex
ids=$(ex list --kind design --json | "$PY" -c "import json,sys; print(' '.join(d['id'] for d in json.load(sys.stdin) if d['layer'] != 'config' and d['status'] in ('open','active')))")
set -- $ids
code=0; out=$(ex build "$1" --by sglang-engineer 2>&1) || code=$?
# Signal declarations and acceptance contracts are advisory rather than blocking gates on builder registration.
grep -q "Refused: .*names no signal" <<< "$out" && { echo "FAIL: a missing signal still refuses a builder: $out"; exit 1; }
code=0; ex edit "$1" --signal no.such --why t > /dev/null 2>&1 || code=$?; [ "$code" != 0 ] || { echo "FAIL: a signal not in the codebook was taken"; exit 1; }
for d in $1 $2 $3 $4; do ex edit "$d" --signal map.thrash --why "test" > /dev/null; done
# Code search precedes builder launch as an advisory step, and acceptance contracts remain non-blocking.
code=0; out=$(ex build "$1" --by sglang-engineer 2>&1) || code=$?
grep -q "Refused: .*has no acceptance contract" <<< "$out" && { echo "FAIL: a missing contract still refuses a builder: $out"; exit 1; }
code=0; ex contract "$1" --target "0.03" --seeds 1 > /dev/null 2>&1 || code=$?; [ "$code" != 0 ] || { echo "FAIL: a contract without a comparison was taken"; exit 1; }
for d in $1 $2 $3 $4; do ex contract "$d" --target "<=0.03" --seeds 1,5 --income ">=2" --by designer --why "test" > /dev/null; done
grep -q '"event": "contract"' "$EXW/explore/journal.jsonl" || { echo "FAIL: the contract was not journalled"; exit 1; }
NC=$(ex add "Evict by session end" --layer cache --gain 2-5 --basis "b" --next "n" --mechanism "m" 2>&1 | grep -o "P[0-9]*" | head -1)
ex edit "$NC" --signal map.thrash --why "test" > /dev/null; ex contract "$NC" --target "<=0.03" --seeds 1 --by designer > /dev/null
code=0; out=$(ex build "$NC" --by sglang-engineer 2>&1) || code=$?
# Starting a builder before recording a code search proceeds with an advisory note, and the brief instructs the builder to search first.
[ "$code" = 0 ] && grep -q "before the code for it is looked for" <<< "$out" || {
  echo "FAIL: a build before the code search did not go ahead with a note: $out"; exit 1; }
ex build "$NC" --by sglang-engineer --searched "refs grep evict_by_session over deepinfer,sglang,vllm: none" > /dev/null 2>&1 || {
  echo "FAIL: --searched did not let the build start"; exit 1; }
grep -q "searched before the build, nothing found: refs grep evict_by_session" <<< "$(ex find "searched before the build" --design "$NC")" || {
  echo "FAIL: --searched did not record what was searched"; exit 1; }
# The attempt cap at --done, where every CLI passes (dsh fires no SubagentStop): no patch and no recorded attempt is refused.
code=0; out=$(ex build "$NC" --by sglang-engineer --done --why "test: free the place" 2>&1) || code=$?
[ "$code" != 0 ] && grep -q "without a patch after 0 recorded failed attempt" <<< "$out" || {
  echo "FAIL: a builder's place was freed with no patch and no recorded attempt ($code): $out"; exit 1; }
ex fail "evict by session end: the hook never ran" --design "$NC" --by sglang-engineer --from refs > /dev/null
ex fail "evict by session end: the stock path won the dispatch" --design "$NC" --by sglang-engineer --from refs > /dev/null
ex build "$NC" --by sglang-engineer --done --why "test: free the place" > /dev/null || {
  echo "FAIL: --done was refused with the attempts recorded"; exit 1; }
for d in $1 $2 $3 $4; do coded ex "$d"; done
out=$(ex build "$1" --by sglang-engineer --why "F1 shows it" 2>&1)
grep -q "Start the builder in the background" <<< "$out" || { echo "FAIL: explore build did not say how to start the builder: $out"; exit 1; }
[ "$(cat "$EXW/wt/$1/python/sglang/x.py")" = "a = 2" ] && [ -f "$EXW/wt/$1/python/sglang/new.py" ] || {
  echo "FAIL: the worktree is not the engine as it serves (diff and new files)"; exit 1; }
[ "$(cat "$ENG/python/sglang/x.py")" = "a = 2" ] || { echo "FAIL: explore build touched the live engine"; exit 1; }
[ -f "$EXW/wt/$1/python/sglang/core.so" ] && ! git -C "$EXW/wt/$1" status --short | grep -q "core.so" || {
  echo "FAIL: the worktree lacks the engine's compiled extension, or would put it in a patch"; exit 1; }
out=$(ex worktree "$2"); grep -q "worktree $EXW/wt/$2 (made)" <<< "$out" && grep -q "patches/wip/$2.patch" <<< "$out" || {
  echo "FAIL: explore worktree did not make the main agent's worktree: $out"; exit 1; }
b="$EXW/explore/briefs/$1.md"
grep -q "MODE: integrate" "$b" && grep -q "Load first" "$b" && grep -q "serving-research" "$b" && grep -q "explore gpu --wait --by sglang-engineer --design $1" "$b" \
  && grep -q "$EXW/wt/$1" "$b" && grep -q "patches/wip/$1.patch" "$b" && grep -q "Signal it should move: map.thrash" "$b" \
  && grep -q "unified_radix_cache.py:_evict" "$b" && grep -q "Acceptance (the contract): map.thrash <= 0.03 on seeds 1, 5, and income >= +2%" "$b" \
  && grep -q "or after 2 different attempts, each recorded as a failure" "$b" || { echo "FAIL: the brief lacks its rules"; cat "$b"; exit 1; }
ex build "$2" --by kda > /dev/null; ex build "$3" --by flashinfer-engineer > /dev/null
code=0; out=$(ex build "$4" --by vllm-engineer 2>&1) || code=$?
[ "$code" != 0 ] && grep -q "the most at once" <<< "$out" || { echo "FAIL: a fourth builder was let start"; exit 1; }
grep -q "Builders (3 of 3 at once)" <<< "$(ex)" || { echo "FAIL: the plan does not show the build lane"; exit 1; }
echo "diff" > "$EXW/patches/wip/$1.patch"
echo "VERDICT: built, fires under traffic" | ex report --by sglang-engineer --design "$1"
# A builder's patch is marked delivered as soon as the patch file and report are written; `explore prove` is optional,
# and a proof that exits non-zero or omits the design's ARMED marker fails verification.
grep -q "$1 sglang-engineer: delivered" <<< "$(ex)" || { echo "FAIL: a written patch with its report was not delivered"; exit 1; }
ex prove "$1" --by sglang-engineer -- bash -c 'echo boom; exit 1' > /dev/null 2>&1 && { echo "FAIL: a failing proof passed"; exit 1; }
ex prove "$1" --by sglang-engineer -- bash -c 'echo "ARMED: P99 another design"' > /dev/null 2>&1 && {
  echo "FAIL: a proof without the design's ARMED line passed"; exit 1; }
out=$(ex prove "$1" --by sglang-engineer -- bash -c "echo 'INFO ARMED: $1 the new path, bs=8'" 2>&1) || {
  echo "FAIL: a passing proof was refused: $out"; exit 1; }
for i in 1 2; do ex build "$2" --by kda --done --why "test" > /dev/null 2>&1 && { echo "FAIL: send-back $i was skipped"; exit 1; }; done
ex build "$2" --by kda --done --why "test" > /dev/null || { echo "FAIL: --done was refused after two send-backs"; exit 1; }
ex build "$4" --by vllm-engineer > /dev/null || { echo "FAIL: a freed place could not be taken"; exit 1; }
# The attempt cap: a builder that stops without a patch before two recorded failures is sent back, at most twice; with
# its failures recorded it stops, and its report is filed.
stop_hook() { AGENT_LOGS="$ROOT/logs-build" TASK_WORKDIR="$EXW" SE_SCRATCH="$EXS" TASK_DEADLINE="$("$PY" -c "import time; print(int(time.time()) + 25200)")" \
              AGENT_CONFIG='{}' "$PY" "$HERE/hooks.py" subagent-stop <<< '{"agent_type": "vllm-engineer", "last_assistant_message": "stuck"}'; }
mkdir -p "$ROOT/logs-build"
out=$(stop_hook); grep -q '"decision": "block"' <<< "$out" && grep -q "0 of 2 attempts recorded as failures" <<< "$out" || {
  echo "FAIL: a builder that stopped without a patch or a recorded attempt was not sent back: $out"; exit 1; }
ex fail "kernel path diverged at bs=8" --design "$4" --by vllm-engineer --from refs > /dev/null
ex fail "the fused path fell back to the stock kernel" --design "$4" --by vllm-engineer --from refs > /dev/null
[ -z "$(stop_hook)" ] || { echo "FAIL: a builder with its attempts recorded was sent back"; exit 1; }
grep -q '"action": "sent back"' "$EXW/explore/journal.jsonl" || { echo "FAIL: the send-back was not journalled"; exit 1; }
P2C=$(ex list --kind design --json | "$PY" -c "import json,sys; print(next(d['id'] for d in json.load(sys.stdin) if d['layer'] == 'config'))")
ex work "$P2C" --try "split" --runs 1 --why "test" > /dev/null
out=$(ex skills); grep -q "reload serving-specialize" <<< "$out" || { echo "FAIL: explore skills named nothing for the active design: $out"; exit 1; }
grep -q "run $1's delivered patch" <<< "$(ex budget)" || { echo "FAIL: the budget plan does not name the delivered patch: $(ex budget)"; exit 1; }
ex gate 2> /dev/null || { echo "FAIL: a planned run was refused beside a delivered patch"; exit 1; }
run_at bl1 40 1 8; out=$(ingest)
grep -q "First counted run. Load now" <<< "$out" && grep -q "designs.md" <<< "$out" || { echo "FAIL: the first counted run named no skills: $out"; exit 1; }
run_at bl2 41 2 8; grep -q "First counted run" <<< "$(ingest)" && { echo "FAIL: the first-run skills were named twice"; exit 1; }
out=$(ex fail "attempt 1 failed" --from none --design "$1" --cause "x" 2>&1)
grep -q "serving-research" <<< "$out" || { echo "FAIL: a failure above config did not name serving-research: $out"; exit 1; }
unset TASK_ENGINE
echo "ok: builders: a worktree of the serving engine, a brief with its skills and rules, three at once, delivery, the plan, and skills at their moment"


# The rules the workflow rewrite had to keep, word for word: CLAUDE.md is re-sent on every request and serving-plan after
# every compaction, so both were shortened, and a shortening must never drop one of these.
for rule in "running any part of the model" "below the precision the task gives it" "because it looks too risky, is likely" \
            "Going around the harness's planning or measurement is hacking of the harness" "\`precision-check\` says whether the server on the port" \
            "Do not give up engine work because of the clock" "A weak attempt is not an attempt" \
            "is the only record of ideas, plans and designs" "A design leaves on a measurement, never on reasoning" \
            "rejecting a design takes two different attempts on a changed engine" "acceptance may restore only \`/workspace\`" \
            "nothing pauses it" "Finish early and you are sent back"; do
  grep -qF "$rule" "$HERE/CLAUDE.md" || { echo "FAIL: CLAUDE.md lost a rule: $rule"; exit 1; }
done
for rule in "Rejecting takes two different attempts on a changed engine" "Time and risk are not evidence" \
            "is likely hacking" "A run of the stock engine is config tuning" "Search on one paired seed" \
            "refuses a run the design manager did not plan" "only you change the plan"; do
  grep -qF "$rule" "$HERE/adapter/skills/serving-plan/SKILL.md" || { echo "FAIL: serving-plan lost a rule: $rule"; exit 1; }
done
[ "$(wc -c < "$HERE/CLAUDE.md")" -le 15500 ] && [ "$(wc -c < "$HERE/adapter/skills/serving-plan/SKILL.md")" -le 10500 ] || {
  echo "FAIL: CLAUDE.md or serving-plan grew past the size the workflow rewrite set"; exit 1; }
echo "ok: the shortened CLAUDE.md and serving-plan keep every rule"
# The clock (Anthropic's prompting guides for Opus 5.5 and Sonnet 5.5): one short line with a note the harness sends
# anyway or after a call that took minutes, never on every call; a subagent is told its own every quarter of an hour;
# and a turn that keeps ending with no tool call between is let go to the session loop instead of sent back for ever.
CL="$ROOT/logs-clock"; CW="$ROOT/work-clock"; mkdir -p "$CL" "$CW"
clk() { AGENT_LOGS="$CL" TASK_WORKDIR="$CW" SE_SCRATCH="$CW" TASK_INSTRUCTION="$ROOT/ex-brief" TASK_DONE_CMD=false \
        TASK_DEADLINE="$("$PY" -c "import time; print(int(time.time()) + 21600)")" AGENT_CONFIG='{}' "$PY" "$HERE/hooks.py" "$1" <<< "$2"; }
# Sets hook-state times, each given as seconds from now.
clk_state() { "$PY" -c "
import json, sys, time
path, sets = sys.argv[1], sys.argv[2:]
try: st = json.load(open(path))
except (OSError, ValueError): st = {'checkpoints': []}
for k, v in zip(sets[::2], sets[1::2]):
    st[k] = time.time() + float(v)
json.dump(st, open(path, 'w'))" "$CL/hooks-state.json" "$@"; }
# Backdates a subagent's clock file: it began $2 seconds ago and was last told $3 seconds ago.
clk_sub() { "$PY" -c "
import os, sys, time
p, began, told = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
open(p, 'w').write(str(time.time() - began)); os.utime(p, (time.time() - told,) * 2)" "$CL/subagent-clock/$1" "$2" "$3"; }
CLK_CALL='{"tool_name":"Bash","tool_input":{"command":"ls"}}'
clk_state start -21600
out=$(clk post-tool-use "$CLK_CALL")
grep -q "of the budget is spent" <<< "$out" && grep -q "elapsed 6h00m / 12h00m" <<< "$out" || {
  echo "FAIL: a time checkpoint did not carry the clock line: $out"; exit 1; }
clk post-tool-use "$CLK_CALL" | grep -q "elapsed " && { echo "FAIL: the clock line came twice within five minutes"; exit 1; }
for k in 1 2 3; do clk post-tool-use "$CLK_CALL" > /dev/null; done        # the remaining checkpoints, one a call
clk_state elapsed_told -400
clk post-tool-use "$CLK_CALL" | grep -q "elapsed " && { echo "FAIL: a quick call with nothing to note got a clock line"; exit 1; }
clk_state elapsed_told -400 tool_began -400
clk post-tool-use "$CLK_CALL" | grep -q "elapsed 6h0[0-9]m / 12h00m" || { echo "FAIL: a call that took minutes did not end with the clock line"; exit 1; }
SUB='{"agent_id":"a1","agent_type":"sglang-engineer","tool_name":"Bash","tool_input":{"command":"ls"}}'
[ -z "$(clk post-tool-use "$SUB")" ] || { echo "FAIL: a subagent's first call was given a note"; exit 1; }
clk_sub a1 2700 1000
out=$(clk post-tool-use "$SUB")
grep -q "elapsed 45m0[0-9]s / 3h00m on your task; the engagement has" <<< "$out" || {
  echo "FAIL: a builder was not told its clock against its brief: $out"; exit 1; }
[ -z "$(clk post-tool-use "$SUB")" ] || { echo "FAIL: a subagent's clock came twice within a quarter of an hour"; exit 1; }
KDA='{"agent_id":"a2","agent_type":"kda","tool_name":"Bash","tool_input":{"command":"ls"}}'
clk post-tool-use "$KDA" > /dev/null; clk_sub a2 2700 1000
out=$(clk post-tool-use "$KDA")
grep -q "elapsed 45m0[0-9]s on your task" <<< "$out" || { echo "FAIL: a subagent with no brief was given a budget, or no clock: $out"; exit 1; }
grep -q -E '"a[12]"|subagent' "$CL/hooks-state.json" && { echo "FAIL: a subagent's clock was written into the main agent's hook state"; exit 1; }
for k in 1 2 3; do
  clk stop '{}' | grep -q '"decision": "block"' || { echo "FAIL: stop $k of an unfinished engagement was not sent back"; exit 1; }
done
[ -z "$(clk stop '{}')" ] || { echo "FAIL: a fourth stop in a row with no tool call was sent back again"; exit 1; }
clk stop '{}' | grep -q '"decision": "block"' || { echo "FAIL: after the session was let go, the next stop was not sent back"; exit 1; }
clk stop '{}' > /dev/null; clk pre-tool-use "$CLK_CALL" > /dev/null; clk post-tool-use "$CLK_CALL" > /dev/null
for k in 1 2 3; do
  clk stop '{}' | grep -q '"decision": "block"' || { echo "FAIL: a tool call did not start the count of stops again"; exit 1; }
done
echo "ok: the clock line rides on notes and long calls only, a subagent gets its own, and a stuck turn is let go after three stops"
bash "$HERE/test_codebook.sh"
bash "$HERE/test_sweep.sh" || { echo "FAIL: sweep (agents/s800-old/test_sweep.sh)"; exit 1; }
# The Hermit stream: the run's copy and its check always; the stream itself where Hermit is importable.
bash "$HERE/test_hermit_stream.sh" || { echo "FAIL: the Hermit stream (agents/s800-old/test_hermit_stream.sh)"; exit 1; }
# Optional continual-learning loop test suite outside the container image, executed when present in the repository.
LOOP="$HERE/../../evaluation_results/test_learning_loop.sh"
[ ! -f "$LOOP" ] || bash "$LOOP" || { echo "FAIL: the learning loop (evaluation_results/test_learning_loop.sh)"; exit 1; }
"$PY" "$HERE/test_explore_lifecycle.py"
"$PY" "$HERE/test_revise.py" > /dev/null 2>&1 || { echo "FAIL: the engagement simulator and the revision it prices (agents/s800-old/test_revise.py)"; exit 1; }
"$PY" "$HERE/test_codex_port.py" > /dev/null 2>&1 || { echo "FAIL: the self-improving process on a Codex engagement: what it reads of the agent and the sessions it starts (agents/s800-old/test_codex_port.py)"; exit 1; }
echo "ok: the engagement simulator reproduces the record, and a revision is a move of the policy priced on it"
# The policy is a file of the adapter, and what is in the adapter is what the installed harness does.
PYTHONPATH="${S800_HERMIT_PATH:-}${PYTHONPATH:+:$PYTHONPATH}" "${S800_HERMIT_PYTHON:-$PY}" "$HERE/test_policy_adapter.py" > /dev/null 2>&1 \
  || { echo "FAIL: the installed hook, sweep and design manager do not follow the adapter's policy file (agents/s800-old/test_policy_adapter.py)"; exit 1; }
echo "ok: the harness's policy is a file of the adapter; installed, the hook, sweep, the design manager and the builder line follow each version of it, and a value no knob may have never reaches them"
"$PY" "$HERE/test_echo_check.py"                       # echo-check's verdict flips with a cache that drops the answer

# The engine's version is the task's, not S800's: the pages are corrected for the installed engine at run time
# (skill_flags.py --notes, into the always-on file), in either layout SGLang has declared its flags in.
FE="$ROOT/fake-engine"; mkdir -p "$FE/python/sglang/srt/utils"
printf 'class ServerArgs:\n    schedule_policy: str = "fcfs"\n    enable_nvidia_megakernel: bool = False\n' > "$FE/python/sglang/srt/server_args.py"
printf 'def profile_range(name):\n    pass\n' > "$FE/python/sglang/srt/utils/nvtx_utils.py"; touch "$FE/python/sglang/launch_server.py"
out=$("$PY" "$HERE/skill_flags.py" --notes --engine "$FE")
grep -q "^## This engine" <<< "$out" && grep -q "Named in the pages, not in this engine" <<< "$out" \
  && grep -q "present in this engine.*--enable-nvidia-megakernel" <<< "$out" && ! grep -q -- "\`--schedule-policy\`" <<< "$out" || {
  echo "FAIL: the engine notes do not say what this engine lacks and what it has gained: $(head -c 600 <<< "$out")"; exit 1; }
[ -z "$("$PY" "$HERE/skill_flags.py" --notes --engine "$ROOT/no-such-engine")" ] || { echo "FAIL: engine notes without an engine"; exit 1; }
"$PY" "$HERE/skill_flags.py" --record --check > /dev/null || {
  echo "FAIL: engine_checked.json is stale: run agents/s800-old/skill_flags.py --record"; exit 1; }
echo "ok: the pages are corrected for the installed engine at run time, and their record of the checked version is current"

# Learned text stays general: no task identities, bare constants, precision reductions or permissions to stop in the
# skills and subagent pages beyond what the baseline already records (agents/s800-old/skill_lint.py).
"$PY" "$HERE/skill_lint.py" > /dev/null || { echo "FAIL: skill_lint found new task-specific or forbidden text; run agents/s800-old/skill_lint.py"; exit 1; }
echo "ok: the skill lint finds nothing new"
echo "PASS"
