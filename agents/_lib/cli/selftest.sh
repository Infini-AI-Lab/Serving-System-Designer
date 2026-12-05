#!/bin/bash
# Exercise the codex and deepseek drivers on the host, with agents/s800-old as the method they run, against stub CLIs: no
# model, no sandbox, seconds. claude-code is covered by agents/s800-old/selftest.sh, which runs this file. Each check here is
# something a live run showed could fail quietly.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
S800="$(cd "$HERE/../../s800-old" && pwd)"
ROOT="$(mktemp -d)"; trap 'rm -rf "$ROOT"' EXIT
export HOME="$ROOT/home" SE_SCRATCH="$ROOT/scratch"
mkdir -p "$HOME" "$SE_SCRATCH" "$ROOT/bin" "$ROOT/dsh-home/profiles/headless"
echo "[]" > "$ROOT/dsh-home/profiles/headless/cordis.patch.yml"
echo "THE-BRIEF-TEXT" > "$ROOT/brief.md"
fail() { echo "FAIL: $*"; exit 1; }

# The stub: records argv and stdin, then prints $STUB_EVENTS. The second session finishes the task.
cat > "$ROOT/bin/stub" <<'STUB'
#!/bin/bash
printf '%s\n' "$*" >> "$STUB_DIR/argv"
cat >> "$STUB_DIR/stdin"
cat "$STUB_EVENTS"
if [ -f "$STUB_DIR/ran" ]; then touch "$STUB_DIR/done"; fi
touch "$STUB_DIR/ran"
exit "${STUB_EXIT:-0}"
STUB
chmod +x "$ROOT/bin/stub"; ln -s stub "$ROOT/bin/dsh"; ln -s stub "$ROOT/bin/codex"

cat > "$ROOT/deepseek.events" <<'J'
{"type":"session","sessionId":"session-main","cwd":"/x"}
{"type":"thinking","text":"hm"}
{"type":"text","text":"working on it"}
{"type":"tool_call","callId":"c1","tool":"bash","input":{"command":"ls /workspace"}}
{"type":"status","phase":"step_end","turn":1,"step":1,"usage":{"inputTokens":10,"outputTokens":2,"cacheReadTokens":5}}
{"type":"status","phase":"turn_end","turn":1,"reason":{"kind":"completed"}}
{"type":"final","text":"x"}
J
cat > "$ROOT/codex.events" <<'J'
{"type":"thread.started","thread_id":"thread-main"}
{"type":"item.completed","item":{"type":"error","message":"`--dangerously-bypass-hook-trust` is enabled."}}
{"type":"item.started","item":{"type":"command_execution","command":"/bin/bash -lc 'ls /workspace'"}}
{"type":"item.completed","item":{"type":"command_execution","command":"/bin/bash -lc 'ls /workspace'"}}
{"type":"item.completed","item":{"type":"agent_message","text":"working on it"}}
{"type":"turn.completed","usage":{"input_tokens":10,"cached_input_tokens":5,"output_tokens":2}}
J

run() {           # $1: harness; leaves its directory in $WORK
  WORK="$ROOT/$1"; mkdir -p "$WORK/logs" "$WORK/work"
  STUB_DIR="$WORK" STUB_EVENTS="${EVENTS:-$ROOT/$1.events}" STUB_EXIT="${EXIT_CODE:-0}" PATH="$ROOT/bin:$PATH" \
  TASK_INSTRUCTION="$ROOT/brief.md" TASK_WORKDIR="$WORK/work" AGENT_LOGS="$WORK/logs" TASK_CONTRACT=/engagement/contract.md \
  TASK_DEADLINE="$(python3 -c 'import time; print(int(time.time()) + 120)')" TASK_DONE_CMD="test -f $WORK/done" \
  AGENT_API_KEY=stub DSH_PROFILE_HOME="$ROOT/dsh-home" \
  AGENT_CONFIG='{"harness":"'"$1"'","model":"acme/deepseek-x","base_url":"http://127.0.0.1:1/inf","effort":"max","max_retries":1,"context_window":1000}' \
    timeout 60 bash "$S800/run.sh" > "$WORK/out" 2>&1 || true
}

check_common() {  # $1: harness; $2: the always-on file; $3: the root
  local name="$1" context="$2" root="$3" log="$WORK/logs"
  [ -f "$context" ] || fail "$name: no always-on file at $context"
  for phrase in serving-engagement "Never kill by name" "not a finish signal" "How this session is wired" \
                "Notes from your harness are genuine" /engagement/contract.md "skills/serving-engagement/time.md"; do
    grep -qF "$phrase" "$context" || fail "$name: the always-on file lost: $phrase"
  done
  grep -q "match \`claude\`" "$context" && fail "$name: the kill rule names the wrong CLI"
  grep -q '`claude' "$root/process_safety.md" && fail "$name: process_safety.md still describes claude"
  for src in "$S800/adapter/skills"/*/; do          # the skills' pages are in S800's adapter, their tools in skills/
    [ -f "$root/skills/$(basename "$src")/SKILL.md" ] || fail "$name: skill $(basename "$src") was not installed"
  done
  grep -q "THE-BRIEF-TEXT" "$WORK/argv" && fail "$name: the brief is on the command line (contract rule 5)"
  grep -q "THE-BRIEF-TEXT" "$WORK/stdin" || fail "$name: the brief never reached the agent"
  head -1 "$WORK/stdin" | grep -q "Before you start" || fail "$name: the orientation is not first"
  grep -q "^tool .*: ls /workspace" "$log/activity.log" || fail "$name: a tool call did not reach the activity log"
  grep -q "^agent: working on it" "$log/activity.log" || fail "$name: agent text did not reach the activity log"
  grep -q "agent session ended: completed" "$log/activity.log" || fail "$name: the session end was not logged"
  grep -q "declared finished" "$log/harness.log" || fail "$name: the loop did not stop on the finish"
  grep -q "main_only.py" "$log/../hooks.seen" || fail "$name: hooks bypass the main-session filter"
  # explore/ is the one deliberate exception: the agent's design manager has to survive with its work.
  [ -z "$(ls -A "$WORK/work" | grep -vx explore)" ] || fail "$name: the harness wrote into the deliverable"
  echo "ok: $name installs the method, logs a session, stops on a finish and leaves the workspace clean"
}

# --- deepseek
run deepseek
ROOTD="$WORK/logs/dsh"; cp "$ROOTD/hooks.json" "$WORK/hooks.seen"
check_common deepseek "$ROOTD/s800-context.md" "$ROOTD"
grep -qF "Your context window is not your budget" "$ROOTD/s800-context.md" || fail "deepseek: no note that a full context is not a reason to finish"
for src in "$S800/subagents/"[!_]*.md "$S800/adapter/agents/"*.md; do      # _*.md are shared parts, included into the pages that name them
  [ -f "$ROOTD/subagents/$(basename "$src")" ] || fail "deepseek: subagent $(basename "$src") was not installed"
done
grep -lq '{{ *include:' "$ROOTD/subagents/"*.md && fail "deepseek: a role file was installed with its include marker"
[ -e "$ROOTD/subagents/_engineer-common.md" ] && fail "deepseek: a shared part was installed as a role file"
grep -qF "$ROOTD/subagents/<name>.md" "$ROOTD/s800-context.md" || fail "deepseek: nothing says where the role files are"
sed -n 2p "$WORK/argv" | grep -q -- "--session-id session-main" || fail "deepseek: the second session did not resume by id"
sed -n 1p "$WORK/argv" | grep -q -- "--session-id" && fail "deepseek: the first session tried to resume"
grep -q "steps 1, input 10, cached 5, output 2" "$WORK/logs/activity.log" || fail "deepseek: the token tally is wrong"
tail -3 "$WORK/stdin" | grep -q "Do not repeat an operation" || fail "deepseek: the restart lost its recovery note"
python3 - "$ROOTD/profiles/headless/cordis.patch.yml" "$HERE/deepseek/profile.py" "$S800/adapter/skills" <<'PY' || exit 1
import importlib.util, json, sys
patch = json.load(open(sys.argv[1]))
spec = importlib.util.spec_from_file_location("profile_", sys.argv[2]); mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
rows = {r["id"]: r for r in patch if "id" in r}
def need(ok, why):
    if not ok: sys.exit("FAIL: deepseek: " + why)
gw = rows["llm-pi-ai"]["config"]["providers"]["gateway"]
need(gw["baseURL"] == "http://127.0.0.1:1/inf/v1", "the endpoint is wrong: " + gw["baseURL"])
need(gw["apiKeyEnv"] == "AGENT_API_KEY", "the key must come from the environment, not the file")
need(gw["models"][0]["compat"].get("thinkingFormat") == "deepseek", "DeepSeek reasoning is not carried")
need(gw["models"][0]["contextWindow"] == 1000, "context_window was ignored")
need(rows["agent-default-model"]["config"]["reasoningEffort"] == "max", "the effort was lost")
need("Never kill by name" in rows["system-prompt"]["config"]["personaSuffix"], "the method is not in the system prompt")
need("{{" not in rows["system-prompt"]["config"]["personaSuffix"], "the suffix can trip dsh's template engine")
need(rows["bash-sandbox"]["config"]["timeoutMs"] == 5000, "foreground promotion is not 5 s")
need(all(rows.get(r, {}).get("disabled") for r in mod.UNUSED), "an unused tool is still on")
need(rows["tool-web"]["config"]["search"] is False and "web-search-deepseek" not in rows,
     "web_search is on for an endpoint that is not OpenRouter, which has no search API for it")
import pathlib
prune = rows["tool-result-pruner"]["config"]
skills = pathlib.Path(sys.argv[3])
need(len(list(skills.glob("*/SKILL.md"))) >= 10, f"S800's skill pages were not found under {skills}")
biggest = max((len(p.read_text()), p.name) for p in skills.glob("*/*.md"))   # SKILL.md and the companion pages run.sh lists
need(prune["thresholdChars"] >= biggest[0], f"a {biggest[0]}-character {biggest[1]} would be pruned at {prune['thresholdChars']}")
import re
cap = rows["tool-skill"]["config"]["catalogDescriptionMaxLength"]
for page in skills.glob("*/SKILL.md"):
    desc = re.search(r"^description:\s*(.*?)\n(?=[a-z_-]+:|---)", page.read_text(), re.S | re.M).group(1).strip().strip('"')
    desc = re.sub(r"\s+", " ", desc)
    need(len(desc) <= min(cap, 1536), f"{page.parent.name}'s {len(desc)}-character description is cut in the catalog "
                                      f"(dsh keeps {cap}, Claude Code 1536)")
need(prune["headChars"] + prune["tailChars"] + 100 <= prune["thresholdChars"], "dsh refuses a pruner whose head and tail overflow")
need(any(r.get("insert", [{}])[0].get("name") == "@deepseek-ai/dsh-hooks-claude-code" for r in patch), "no hook plugin")
PY
grep -qF "there is no search here" "$ROOTD/s800-context.md" || fail "deepseek: a run without web_search is not told so"
echo "ok: deepseek resumes by session id, and its profile carries the endpoint, effort, method, settings and hooks"

# web_search on OpenRouter: the patched provider is pinned, speaks OpenRouter's chat completions with the run's model,
# and takes the key by its variable's name only. Any other endpoint, or a harness with no web_search_max, has none.
printf 'x' > "$WORK/ao.md"; echo '{}' > "$WORK/hk.json"
for case in "https://openrouter.ai/api 400 on" "https://openrouter.ai/api/v1 400 on" "https://api.fireworks.ai/inference 400 off" \
            "https://openrouter.ai/api 0 off" "https://openrouter.ai/api none off"; do
  set -- $case
  max=$([ "$2" = none ] || echo ', "web_search_max": '"$2")
  AGENT_API_KEY=sk-or-secret-value AGENT_CONFIG='{"model":"deepseek/deepseek-v4.1-flash-1017","base_url":"'"$1"'","effort":"max"'"$max"'}' \
    python3 "$HERE/deepseek/profile.py" "$WORK/ao.md" "$WORK/hk.json" > "$WORK/search.json"
  python3 - "$WORK/search.json" "$3" "$1" <<'PY' || exit 1
import json, sys
text = open(sys.argv[1]).read(); rows = {r.get("id"): r for r in json.loads(text)}; on = sys.argv[2] == "on"
def need(ok, why):
    if not ok: sys.exit(f"FAIL: deepseek: web search on {sys.argv[3]} ({sys.argv[2]}): {why}")
need("sk-or-secret-value" not in text, "the key's value is in the profile")
need(rows["tool-web"]["config"]["search"] is on and rows["tool-web"]["config"]["fetch"], f"tool-web: {rows['tool-web']}")
if on:
    need(rows["web"]["config"]["searchProvider"] == "deepseek-official", "the patched provider is not pinned")
    row = rows["web-search-deepseek"]["config"]
    need(row == {"api": "openrouter-chat", "apiKeyEnv": "AGENT_API_KEY", "baseURL": "https://openrouter.ai/api/v1",
                 "model": "deepseek/deepseek-v4.1-flash-1017", "maxTokens": row.get("maxTokens")} and row["maxTokens"] > 0,
         f"the provider row: {row}")
    need(row["baseURL"] == rows["llm-pi-ai"]["config"]["providers"]["gateway"]["baseURL"], "search and chat endpoints differ")
else:
    need("web-search-deepseek" not in rows and "web" not in rows, "a provider row is written with search off")
PY
done
got=$(AGENT_LOGS="$WORK/preface" AGENT_CONFIG='{"harness":"deepseek","base_url":"https://openrouter.ai/api","web_search_max":400}' \
      bash -c 'source "$1/cli.sh"; cli_load "$2"; cli_preface "$CLI_HOME"' _ "$HERE" "$S800" | grep -F '`WebSearch`')
grep -qF 'your `web_search` tool (at most 400 searches' <<< "$got" || fail "deepseek: the preface does not offer web_search: $got"
python3 - "$S800/../../runner" <<'PY' || exit 1
import sys
sys.path.insert(0, sys.argv[1])
import run                        # the runner's own merge: the driver's defaults, the harness's [config] over them
# Every arm of the comparison has the same web_search as s800-old (agents/check_parity.py): no arm overrides its driver.
for agent in ("s800-old", "s800-ssd", "s800-minimal", "vanilla"):
    _, _, cfg = run.harness_config(agent, ["harness=deepseek"])
    if not int(cfg.get("web_search_max") or 0) > 0:
        sys.exit(f"FAIL: {agent} sets no web_search budget, so DeepSeek on OpenRouter would have no web_search")
PY
echo "ok: deepseek on OpenRouter searches through the pinned, patched provider with the key by name; elsewhere it has none"

# dsh compacts below min(0.8 x window, window - output reservation - headroom), and with its 65536 defaults a 131072
# window left nothing: it never compacted. Every window must leave dsh a threshold of at least half of it.
for w in 131072 262144 1048576; do
  printf 'x' > "$WORK/ao.md"; echo '{}' > "$WORK/hk.json"
  AGENT_CONFIG='{"model":"m","base_url":"http://x","effort":"max","context_window":'$w'}' \
    python3 "$HERE/deepseek/profile.py" "$WORK/ao.md" "$WORK/hk.json" | python3 -c '
import json, sys
w = int(sys.argv[1]); rows = {r.get("id"): r for r in json.load(sys.stdin)}
out = rows["llm-pi-ai"]["config"]["providers"]["gateway"]["models"][0]["maxTokens"]
head = rows["compaction-basic"]["config"]["headroomTokens"]
cfg = rows["compaction-basic"]["config"]
at = min(cfg["thresholdRatio"] * w, w - out - head)
fail = lambda why: sys.exit(f"FAIL: deepseek: a {w}-token window: {why} (output {out}, headroom {head}, {cfg})")  # noqa: E731
if at < w / 2: fail(f"compacts at {at:.0f} tokens")
keep = cfg.get("retainTokens") or cfg.get("retainRatio", 0) * (w - out)
if not 0 < keep < at: fail("dsh refuses a retained tail at or above the trigger")
if (at - keep) + cfg["maxTokens"] > w: fail("the summary request would not fit the window")
if w == 1048576 and not (cfg["thresholdRatio"] == 0.8 and cfg.get("retainRatio") == 0.16 and 838_000 <= at <= 839_000):
    fail(f"compacts at {at:.0f} keeping {keep:.0f}, not at dsh\x27s default (80% of the window, 838,860; the newest 16%)")' $w || exit 1
done
echo "ok: deepseek compacts at dsh's own default (838,860 of 1M, the newest 16% kept), at a usable threshold on every window"
# OpenRouter routing (patch_dsh.py offers the field): set on an OpenRouter endpoint, never elsewhere.
for base in https://openrouter.ai/api/v1 http://127.0.0.1:9000; do
  AGENT_CONFIG='{"model":"deepseek/m","base_url":"'$base'","effort":"max","context_window":1048576,"openrouter_routing":{"order":["deepseek"]}}' \
    python3 "$HERE/deepseek/profile.py" "$WORK/ao.md" "$WORK/hk.json" | python3 -c '
import json, sys
rows = {r.get("id"): r for r in json.load(sys.stdin)}
compat = rows["llm-pi-ai"]["config"]["providers"]["gateway"]["models"][0]["compat"]
want, got = "openrouter.ai" in sys.argv[1], compat.get("openRouterRouting")
if (got is not None) != want:
    sys.exit(f"FAIL: deepseek on {sys.argv[1]}: openRouterRouting {got}")' $base || exit 1
done
grep -q '"openrouter_routing"' "$HERE/deepseek/driver.json" || { echo "FAIL: driver.json sets no OpenRouter routing"; exit 1; }
echo "ok: deepseek on OpenRouter routes to the providers driver.json names, and nowhere else sends the field"

# dsh's own defects: patch_dsh.py turns the silent 5 s kill at the job limit into a refusal, and keeps the skill catalog
# when the skill roots cannot be watched; once each, and a dsh whose code moved fails the image build. End to end against
# the real dsh, in the image: agents/_lib/cli/deepseek/jobs-limit-test.sh and skills-test.sh.
PD="$HERE/deepseek/patch_dsh.py"
python3 - "$WORK/pb" "$PD" <<'PY' || exit 1
import importlib.util, pathlib, sys
spec = importlib.util.spec_from_file_location("pd", sys.argv[2]); mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
files = {}                        # one fake file per patched file, holding all of its anchors
for p in mod.PATCHES:
    files.setdefault(p["file"], []).append(p["anchor"])
for name, anchors in files.items():
    f = pathlib.Path(sys.argv[1]) / "@deepseek-ai" / name; f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text("before\n" + "\nbetween\n".join(anchors) + "\nafter\n")
print(len(mod.PATCHES), file=open(pathlib.Path(sys.argv[1]) / "count", "w"))
PY
NPATCH=$(cat "$WORK/pb/count"); SEARCHJS="$WORK/pb/@deepseek-ai/dsh-web-search-deepseek/lib/index.js"
python3 "$PD" "$WORK/pb" > /dev/null && grep -q "job limit" "$WORK/pb/@deepseek-ai/dsh-tool-bash/lib/index.js" \
  && grep -q "not watched" "$WORK/pb/@deepseek-ai/dsh-skill-filesystem/lib/index.js" \
  && ! grep -q "complete = false" "$WORK/pb/@deepseek-ai/dsh-skill-filesystem/lib/index.js" \
  && grep -q 'options.api === "openrouter-chat"' "$SEARCHJS" && grep -q 'api: config.api.get()' "$SEARCHJS" \
  && grep -q "async function ssdOpenRouterSearch" "$SEARCHJS" || {
  echo "FAIL: deepseek: patch_dsh did not patch both defects and the search provider"; exit 1; }
[ "$(python3 "$PD" "$WORK/pb" | grep -c "already patched")" = "$NPATCH" ] \
  && [ "$(cat "$WORK"/pb/@deepseek-ai/*/lib/index.js | grep -c "ssd patch_dsh.py")" = "$NPATCH" ] || {
  echo "FAIL: deepseek: patch_dsh is not idempotent"; exit 1; }
echo "moved" > "$WORK/pb/@deepseek-ai/dsh-skill-filesystem/lib/index.js"
python3 "$PD" "$WORK/pb" > /dev/null 2>&1 && {
  echo "FAIL: deepseek: patch_dsh passed a dsh without its anchor"; exit 1; }
echo "ok: deepseek's bash tool refuses at the job limit, its skill catalog survives a failed watcher, its search provider speaks OpenRouter, and a moved anchor fails the build"

# The patched provider itself, in node against a fake OpenRouter, when a dsh package is at hand: the installed one in the
# image, or DSH_PACKAGE (an unpacked @deepseek-ai/dsh) on a host. It patches a copy, never the package.
DSHPKG="${DSH_PACKAGE:-$(npm root -g 2>/dev/null || true)/@deepseek-ai/dsh}"
if command -v node > /dev/null && [ -d "$DSHPKG" ]; then
  bash "$HERE/deepseek/web-search-test.sh" "$DSHPKG" | tail -1 | grep "^ok:" || fail "deepseek: the patched web search provider"
else
  echo "skip: the patched web search provider (no node or no dsh package here; set DSH_PACKAGE, or run it in the image)"
fi

# A failed turn is named, so the loop can stop on a dead key instead of retrying it.
cat > "$ROOT/err.events" <<'J'
{"type":"session","sessionId":"session-x","cwd":"/x"}
{"type":"status","phase":"turn_end","turn":1,"reason":{"kind":"error","error":{"message":"401 invalid api key"}}}
J
rm -rf "$ROOT/deepseek"; EVENTS="$ROOT/err.events" EXIT_CODE=1 run deepseek
grep -q "unrecoverable: 401" "$WORK/logs/harness.log" || fail "deepseek: a dead key was not recognised"
echo "ok: deepseek stops on a dead key rather than retrying it"

# A session that overflowed its context is followed by a new conversation, not a resume of the same one.
cat > "$ROOT/overflow.events" <<'J'
{"type":"session","sessionId":"session-x","cwd":"/x"}
{"type":"status","phase":"turn_end","turn":1,"reason":{"kind":"error","error":{"message":"pi-ai detected context overflow for model \"m\""}}}
J
rm -rf "$ROOT/deepseek"; EVENTS="$ROOT/overflow.events" EXIT_CODE=1 run deepseek
grep -q "overflowed its context window" "$WORK/logs/harness.log" || fail "deepseek: a context overflow was not recognised"
[ "$(wc -l < "$WORK/argv")" -ge 2 ] && ! sed -n 2p "$WORK/argv" | grep -q -- "--session-id" || \
  fail "deepseek: the session after an overflow resumed the full conversation: $(sed -n 2p "$WORK/argv")"
grep -rq "filled the model's context window" "$WORK/logs/prompts" || fail "deepseek: the new conversation was not told why"
echo "ok: after a context overflow the next session is a new conversation, told why"

# --- codex
run codex
ROOTC="$WORK/logs/codex"; cp "$ROOTC/hooks.json" "$WORK/hooks.seen"
check_common codex "$ROOTC/AGENTS.md" "$ROOTC"
sed -n 2p "$WORK/argv" | grep -q "exec resume .*thread-main -" || fail "codex: the second session did not resume by thread"
sed -n 1p "$WORK/argv" | grep -q "exec resume" && fail "codex: the first session tried to resume"
python3 - "$ROOTC" "$S800/subagents" <<'PY' || exit 1
import pathlib, sys, tomllib
root, src = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
cfg = tomllib.loads((root / "config.toml").read_text())
def need(ok, why):
    if not ok: sys.exit("FAIL: codex: " + why)
need(cfg["model_reasoning_effort"] == "max" and cfg["model_context_window"] == 1000, "the settings were lost")
need(cfg["model_providers"]["s800"]["env_key"] == "AGENT_API_KEY", "the key must come from the environment")
need(cfg["model_providers"]["s800"]["base_url"] == "http://127.0.0.1:1/inf/v1", "the endpoint is wrong")
need(cfg["features"]["hooks"], "hooks are off")
for role in src.glob("*.md"):
    if role.name.startswith("_"):      # a shared part, included into the pages that name it
        need(not (root / "agents" / (role.stem + ".toml")).exists(), f"the shared part {role.name} became an agent")
        continue
    agent = tomllib.loads((root / "agents" / (role.stem + ".toml")).read_text())
    need(agent["name"] == role.stem and agent["description"] and len(agent["developer_instructions"]) > 200,
         f"subagent {role.stem} did not convert")
    need("{{include" not in agent["developer_instructions"].replace(" ", ""), f"subagent {role.stem} kept its include marker")
PY
echo "ok: codex resumes by thread, and its config and custom agents parse"

# --- the shared pieces
state="$ROOT/filter"; mkdir -p "$state/work"; echo session-main > "$state/main-session-id"
filtered() {      # $1: the session the event comes from. Echoes what the hook answers.
  AGENT_LOGS="$state" TASK_WORKDIR="$state/work" TASK_DONE_CMD=false AGENT_CONFIG='{}' \
  TASK_DEADLINE="$(python3 -c 'import time; print(int(time.time()) + 3600)')" \
    python3 "$HERE/main_only.py" --subagent-tool-use "$S800/hooks.py" stop <<< "{\"session_id\": \"$1\"}"
}
[ -z "$(filtered subagent-1)" ] || fail "a subagent's Stop reached the gate, which would hold it until the deadline"
filtered session-main | grep -q '"decision": "block"' || fail "the main session's Stop no longer reaches the gate"
echo "ok: the finish gate answers the main session and leaves subagents alone"

rm -rf "$ROOT/nope"; mkdir -p "$ROOT/nope"
if TASK_INSTRUCTION="$ROOT/brief.md" TASK_WORKDIR="$ROOT/nope" AGENT_LOGS="$ROOT/nope" AGENT_API_KEY=x \
   TASK_DEADLINE=9999999999 AGENT_CONFIG='{"harness":"nope"}' bash "$S800/run.sh" > /dev/null 2>&1; then
  fail "an unknown harness started"
fi
grep -q "could not start" "$ROOT/nope/activity.log" || fail "an unknown harness failed silently"
echo "ok: an unknown harness is refused, and says so"

# A Claude subscription token takes its own variable and endpoint, and only then does the driver run its own preflight.
got=$(cd "$ROOT" && env -u ANTHROPIC_API_KEY -u ANTHROPIC_BASE_URL -u CLAUDE_CODE_OAUTH_TOKEN AGENT_CONFIG='{}' AGENT_LOGS="$ROOT" bash -c '
  source "$1/../harness.sh"; source "$1/claude-code/driver.sh"; BASE_URL=https://example.test MODEL=m EFFORT=max
  AGENT_API_KEY=plain; driver_configure; driver_preflight; echo "plain $? ${ANTHROPIC_API_KEY:-none} ${CLAUDE_CODE_OAUTH_TOKEN:-none}"
  AGENT_API_KEY=sk-ant-oat-x; driver_configure; echo "token ${ANTHROPIC_API_KEY:-none} ${ANTHROPIC_BASE_URL:-none} ${CLAUDE_CODE_OAUTH_TOKEN:-none}"
' _ "$HERE" 2>&1)
[ "$got" = "plain 2 plain none
token none none sk-ant-oat-x" ] || fail "subscription token routing: $got"
echo "ok: a subscription token reaches the CLI as itself, and a plain key is untouched"

# A model the CLI does not know gets its real price through the managed settings; with none set, nothing is written.
got=$(cd "$ROOT" && AGENT_LOGS="$ROOT" CLAUDE_MANAGED_SETTINGS="$ROOT/managed.json" bash -c '
  source "$1/../harness.sh"; source "$1/claude-code/driver.sh"; BASE_URL=https://example.test EFFORT=max
  AGENT_API_KEY=plain MODEL=vendor/m AGENT_CONFIG="{\"price_usd_per_mtok\": []}" driver_configure; [ -f "$CLAUDE_MANAGED_SETTINGS" ] && echo written
  AGENT_API_KEY=plain MODEL=vendor/m AGENT_CONFIG="{\"price_usd_per_mtok\": [0.15, 0.6, 0.003, 0.15]}" driver_configure
  python3 -c "import json,sys; print(json.load(open(sys.argv[1]))[\"modelPricing\"][\"overrides\"][\"vendor/m\"])" "$CLAUDE_MANAGED_SETTINGS"
' _ "$HERE" 2>&1)
[ "$got" = "{'input': 0.15, 'output': 0.6, 'cacheRead': 0.003, 'cacheWrite': 0.15}" ] || fail "model pricing: $got"
echo "ok: a model's price reaches Claude Code's managed settings, and an empty one writes nothing"

# A subscription out of its usage limit says so on stdout, and the preflight reports it at once instead of retrying.
mkdir -p "$ROOT/limitbin"; printf '#!/bin/bash\necho "You'"'"'ve hit your weekly limit · resets Nov 9, 6am"; exit 1\n' > "$ROOT/limitbin/claude"
chmod +x "$ROOT/limitbin/claude"
start=$(date +%s)
got=$(cd "$ROOT" && AGENT_LOGS="$ROOT" PATH="$ROOT/limitbin:$PATH" bash -c '
  source "$1/../harness.sh"; source "$1/claude-code/driver.sh"
  CLAUDE_CODE_OAUTH_TOKEN=sk-ant-oat-x MODEL=m driver_preflight; echo "code $?"' _ "$HERE" 2>&1)
grep -q "weekly limit" <<< "$got" && grep -q "code 3" <<< "$got" && [ $(( $(date +%s) - start )) -lt 20 ] || \
  fail "a subscription's usage limit was not reported at once: $got"
echo "ok: a subscription at its usage limit is reported at once, with the CLI's reason"

# A lent login with the runner's credentials file: the preflight's CLI reads it through a link, with no token variable.
mkdir -p "$ROOT/linkbin" "$ROOT/lent"; printf '#!/bin/bash\n[ -L "$CLAUDE_CONFIG_DIR/.credentials.json" ] && [ -z "${CLAUDE_CODE_OAUTH_TOKEN:-}" ] && echo ok && exit 0\necho "no link"; exit 1\n' > "$ROOT/linkbin/claude"
chmod +x "$ROOT/linkbin/claude"; printf sk-ant-oat01-x > "$ROOT/lent/token"; printf '{}' > "$ROOT/lent/credentials.json"
got=$(cd "$ROOT" && AGENT_LOGS="$ROOT" PATH="$ROOT/linkbin:$PATH" CLAUDE_CONFIG_DIR="$ROOT/lent-config" AGENT_LOGIN_FILE="$ROOT/lent/token" bash -c '
  source "$1/../harness.sh"; source "$1/claude-code/driver.sh"
  AGENT_API_KEY=sk-ant-oat01-x BASE_URL=https://example.test MODEL=m EFFORT=max; driver_configure; driver_preflight; echo "code $?"' _ "$HERE" 2>&1)
grep -q "endpoint ok" <<< "$got" && grep -q "code 0" <<< "$got" || fail "a lent login's preflight: $got"
echo "ok: a lent login reaches the CLI as a link to the runner's credentials file, not a variable"

# dsh emits no explicit compaction event: activity.py detects compaction when context drops by at least half from a
# window-scaled floor (min(100k, 0.4 * context_window)) so compactions on smaller windows are still counted.
for case in "131072 1" "1048576 0"; do
  set -- $case; d="$ROOT/act-$1"; mkdir -p "$d"
  printf '%s\n' '{"type":"status","phase":"step_end","usage":{"inputTokens":1000,"cacheReadTokens":96000}}' \
                '{"type":"status","phase":"step_end","usage":{"inputTokens":1000,"cacheReadTokens":37000}}' \
    | AGENT_LOGS="$d" AGENT_CONFIG='{"context_window":'$1'}' python3 "$HERE/deepseek/activity.py" > /dev/null
  got=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1])).get('compactions'))" "$d/context.json")
  [ "$got" = "$2" ] || fail "deepseek: a 97k-to-38k fall on a $1-token window counted $got compactions, not $2"
done
echo "ok: deepseek's compaction count scales with the window: 97k to 38k is one on 131k and none on 1M"

# Every S800 harness configures the full context window on each CLI rather than falling back to smaller CLI defaults
# (262,144 on dsh, 200,000 for unknown models on Claude Code, and 500k on Codex): 1M by default, 872k on Codex.
python3 - "$S800/../../runner" <<'PY' || exit 1
import sys
sys.path.insert(0, sys.argv[1])
import run                        # the runner's merge: the driver's defaults, then the harness's own keys over them
for agent in ("s800-old", "s800-minimal", "s800-ssd"):
    for cli in ("claude-code", "codex", "deepseek"):
        window = run.harness_config(agent, [f"harness={cli}"])[2].get("context_window")
        want = 872000 if cli == "codex" else 1048576
        if window != want:
            sys.exit(f"FAIL: {agent} on {cli} defaults to a {window}-token context window, not {want}")
PY
echo "ok: s800-old, s800-minimal and s800-ssd default to the whole window on every CLI (1M; terra's 872k max on codex)"

# The renderer: a page's placeholder resolves from the method's clauses (gated on a capability of the driver) or the
# driver's words; an unknown one is left in place and reported; and every key a method's pages use resolves on every CLI
# the method runs on, so no page reaches a CLI with a marker in it.
python3 - "$HERE" "$S800/.." <<'PY' || exit 1
import sys
from pathlib import Path
lib, agents = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, str(lib))
import cli as C
import render as R
for method in ("s800-old", "s800-minimal"):
    d = agents / method
    m = C.method(d)
    pages = [d / m["context"]] + [p for s in m.get("skills", []) for p in sorted((d / s).rglob("*.md"))]
    pages += sorted((d / m["agents"]["dir"]).glob("*.md")) if m.get("agents") else []
    pages += [p for extra in (m.get("agents") or {}).get("more", []) for p in sorted((d / extra).glob("*.md"))]
    pages += [d / m["adapter"]["dir"] / "ADAPTER.md"] if m.get("adapter") else []
    pages += [d / n["file"] for n in m.get("preface", {}).get("notes", [])]
    for name in m["clis"]:
        cli = C.resolve(name, {}, {"AGENT_LOGS": "/agent-logs", "HOME": "/root"}, d)
        for page in pages:
            missing = []
            out = R.render_page(page.read_text(), R.Context(cli, m, root="/r"), missing)
            if missing or "{{cli:" in out:
                sys.exit(f"FAIL: {method}/{page.relative_to(d)} on {name}: {missing or 'a placeholder was left'}")
m = {"vocab": {"x": {"unless": "subagent_events", "text": " on {{cli:process}}: {by}"}}}
dsh = C.resolve("deepseek", {}, {"AGENT_LOGS": "/l", "HOME": "/h"})
missing = []
got = R.render_page('a{{cli:x by="b\nc"}}. {{cli:nope}} `{{cli:skill KernelWiki}}` {{cli:skills_dir}}', R.Context(dsh, m, root="/r"), missing)
if got != 'a on dsh: b\nc. {{cli:nope}} `kernel-wiki` /r/skills/' or missing != ["cli:nope"]:
    sys.exit(f"FAIL: render on dsh: {got!r} {missing}")
cc = C.resolve("claude-code", {}, {"AGENT_LOGS": "/l", "HOME": "/h"})
got = R.render_page('a{{cli:x by="b"}}. `{{cli:skill KernelWiki}}` {{cli:skills_dir}}', R.Context(cc, m, root="~/.claude"), [])
if got != "a. `KernelWiki` ~/.claude/skills/":
    sys.exit(f"FAIL: render on Claude Code: {got!r}")
PY
echo "ok: every page's placeholders resolve on every CLI its method runs on; a clause drops out where its capability says so"
