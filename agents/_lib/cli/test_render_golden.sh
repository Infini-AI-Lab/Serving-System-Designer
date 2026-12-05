#!/bin/bash
# What the drivers write, per CLI and per method, against golden/: s800-old on claude-code, codex and deepseek (and both
# claude-code and deepseek on OpenRouter as the DeepSeek arms run them: the routing, and dsh's search row), s800-minimal
# on claude-code and deepseek, s800-ssd on all three. Stub CLIs:
# no model, no network, no GPU, about two minutes.
#
#   bash agents/_lib/cli/test_render_golden.sh            # compare; prints the diff and exits 1 on any change
#   bash agents/_lib/cli/test_render_golden.sh --update   # after an intended change: rewrite golden/, then read its diff
#
# Each golden/<case>.txt holds what the install adds to or changes in the method's own files (a 0-context diff of each
# installed page against its source: the placeholders filled, the paths, the skill names), the driver's own outputs in
# full (preface, process_safety.md, hook file, CLI config, profile patch, launch argv, the CLI's environment, the prompts'
# own text), and the list of files in each root. A page's own prose can change without touching it; a change in what any
# CLI is told, or in how a page is rendered, cannot.
set -euo pipefail
unset OLDPWD   # set by whichever shell ran the cd before this one: not part of what a driver writes
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../../.." && pwd)"
GOLDEN="$HERE/golden"
ROOT="$(mktemp -d)"; trap 'rm -rf "$ROOT"' EXIT
mkdir -p "$ROOT/bin" "$ROOT/dsh-home/profiles/headless" "$ROOT/out"
echo "[]" > "$ROOT/dsh-home/profiles/headless/cordis.patch.yml"
echo "THE-BRIEF-TEXT" > "$ROOT/brief.md"; echo "THE-ENVIRONMENT-CONTEXT" > "$ROOT/context.md"
python3 -c 'import json, os; print(json.dumps(sorted(os.environ)))' > "$ROOT/env-before.json"

cat > "$ROOT/bin/stub" <<'STUB'
#!/bin/bash
printf '%s\n' "$*" >> "$STUB_DIR/argv"
{ echo "=== session"; cat; } >> "$STUB_DIR/stdin"
python3 -c 'import json, os, sys; json.dump(dict(os.environ), open(sys.argv[1], "w"))' "$STUB_DIR/env.json"
cat "$STUB_EVENTS"
if [ -f "$STUB_DIR/ran" ]; then touch "$STUB_DIR/done"; fi
touch "$STUB_DIR/ran"
STUB
chmod +x "$ROOT/bin/stub"; for c in claude codex dsh; do ln -s stub "$ROOT/bin/$c"; done
cat > "$ROOT/claude-code.events" <<'J'
{"type":"system","subtype":"init","session_id":"s-main"}
{"type":"assistant","message":{"content":[{"type":"text","text":"working on it"},{"type":"tool_use","name":"Bash","input":{"command":"ls /workspace"}}]}}
{"type":"result","subtype":"success","num_turns":1,"total_cost_usd":0.01,"is_error":false}
J
cat > "$ROOT/deepseek.events" <<'J'
{"type":"session","sessionId":"session-main","cwd":"/x"}
{"type":"tool_call","callId":"c1","tool":"bash","input":{"command":"ls /workspace"}}
{"type":"status","phase":"turn_end","turn":1,"reason":{"kind":"completed"}}
J
cat > "$ROOT/codex.events" <<'J'
{"type":"thread.started","thread_id":"thread-main"}
{"type":"item.started","item":{"type":"command_execution","command":"/bin/bash -lc 'ls /workspace'"}}
{"type":"turn.completed","usage":{"input_tokens":10,"cached_input_tokens":5,"output_tokens":2}}
J
# s800-ssd as the runner's image has it: the agent (a full one, no base), with _lib beside it.
cp -r "$REPO/agents/s800-ssd" "$ROOT/cont"
mkdir -p "$ROOT/cont-lib" && cp -r "$REPO/agents/_lib" "$ROOT/cont-lib/_lib" && mv "$ROOT/cont" "$ROOT/cont-lib/agent"

run_case() {      # $1 case, $2 cli, $3 agent (for the runner's config), $4 its run.sh, $5 base_url, $6 more settings (JSON)
  local W="$ROOT/w/$1"; mkdir -p "$W/logs" "$W/work" "$W/home"
  local cfg; cfg="$(python3 - "$REPO/runner" "$3" "$2" "$5" "${6:-{\}}" <<'PY'
import json, sys
sys.path.insert(0, sys.argv[1])
import run                         # the runner's AGENT_CONFIG: the driver's defaults, the harness's [config], --set
sets = {"harness": sys.argv[3], "model": "acme/deepseek-x", "base_url": sys.argv[4], "max_retries": 1, **json.loads(sys.argv[5])}
print(json.dumps(run.harness_config(sys.argv[2], [f"{k}={json.dumps(v)}" for k, v in sets.items()])[2]))
PY
)"
  HOME="$W/home" SE_SCRATCH="$ROOT/scratch" STUB_DIR="$W" STUB_EVENTS="$ROOT/$2.events" PATH="$ROOT/bin:$PATH" \
  TASK_INSTRUCTION="$ROOT/brief.md" TASK_WORKDIR="$W/work" AGENT_LOGS="$W/logs" TASK_CONTRACT=/engagement/contract.md \
  TASK_CONTEXT="$ROOT/context.md" TASK_DEADLINE="$(python3 -c 'import time; print(int(time.time()) + 900)')" \
  TASK_DONE_CMD="test -f $W/done" AGENT_API_KEY=stub DSH_PROFILE_HOME="$ROOT/dsh-home" KDA_SKILLS_DIR="$ROOT/no-kda" \
  https_proxy=http://127.0.0.1:9 HTTPS_PROXY=http://127.0.0.1:9 AGENT_CONFIG="$cfg" \
    timeout 120 bash "$4" > "$W/out" 2>&1 || true
  echo "$cfg" > "$W/agent-config.json"
  python3 - "$1" "$W" "$(dirname "$4")" "$ROOT" "$REPO" "$HERE" > "$ROOT/out/$1.txt" <<'PY'
import difflib, json, re, subprocess, sys
from pathlib import Path
case, W, method, ROOT, REPO, LIB = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4], sys.argv[5], Path(sys.argv[6])
sys.path.insert(0, str(LIB))
import render
norm = lambda t: t.replace(ROOT, "<ROOT>").replace(REPO, "<REPO>")  # noqa: E731
out = []
def section(title, text):
    out.append(f"##### {title}\n{norm(text).rstrip()}\n")
SEEN = {}
def delta(title, have, source, root=None, shown=None):
    if root:                                    # the same change in another root, but for the root's own path: once
        key = (title.split("/", 2)[-1], have.replace(root, "<R>").replace(shown or root, "<R>"))
        if key in SEEN:
            out.append(f"##### {title}: as {SEEN[key]}, with this root's path\n")
            return
        SEEN[key] = title
    if title.endswith(".toml"):                 # a Codex agent is one TOML line per field: diff the fields' text
        import tomllib
        have, source = (json.dumps(tomllib.loads(t) if t else {}, indent=0).replace("\\n", "\n") for t in (have, source))
    d = list(difflib.unified_diff(source.splitlines(), have.splitlines(), lineterm="", n=0))[2:]
    out.append(f"##### {title} (against its source)\n" + ("\n".join(norm(l) for l in d) if d else "(identical)") + "\n")
cfg = json.loads((W / "agent-config.json").read_text())
section("AGENT_CONFIG", json.dumps(cfg, indent=1, sort_keys=True))
section("argv", (W / "argv").read_text() if (W / "argv").is_file() else "(the CLI never ran)")
before = set(json.loads(Path(ROOT, "env-before.json").read_text()))
env = json.loads((W / "env.json").read_text()) if (W / "env.json").is_file() else {}
SHOW = {"CLAUDE_CONFIG_DIR", "CODEX_HOME", "DSH_HOME", "DSH_PERMISSION_MODE", "ANTHROPIC_BASE_URL", "ANTHROPIC_MODEL",
        "CLAUDE_CODE_EFFORT_LEVEL", "CLAUDE_CODE_MAX_OUTPUT_TOKENS", "SLASH_COMMAND_TOOL_CHAR_BUDGET", "CLAUDE_CODE_MAX_CONTEXT_TOKENS", "IS_SANDBOX",
        "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC", "CLAUDE_CODE_DISABLE_AUTO_MEMORY", "CLAUDE_CODE_SUBAGENT_MODEL",
        "CLAUDE_CODE_EXTRA_BODY"}
section("the CLI's environment, beyond the test's (values only where they are settings)",
        "\n".join(k + (f"={env[k]}" if k in SHOW else "") for k in sorted(env) if k not in before and not k.startswith("STUB_")))
logs = W / "logs"
for name in ("settings.json", "codex/hooks.json", "dsh/hooks.json", "codex/config.toml"):
    if (logs / name).is_file():
        section(name, (logs / name).read_text())
patch = logs / "dsh/profiles/headless/cordis.patch.yml"
if patch.is_file():
    rows = json.loads(patch.read_text())
    ctx = (logs / "dsh" / "s800-context.md").read_text()
    for r in rows:
        if r.get("id") == "system-prompt":
            s = r["config"]["personaSuffix"]
            r["config"]["personaSuffix"] = "<the always-on file, {{ escaped>" if s == ctx.replace("{{", "{ {") else s
    section("cordis.patch.yml", json.dumps(rows, indent=1))
manifest = json.loads((method / "method.json").read_text())
srcs = [method / s for s in manifest.get("skills", [])]
overlay = method / manifest["overlay"] if manifest.get("overlay") else None
roles_src = method / manifest["agents"]["dir"] if manifest.get("agents") else None
roles_all = ([roles_src] + [method / d for d in manifest["agents"].get("more", [])]) if roles_src else []
def source_of(rel):
    """The method's own file an installed one came from, as the agent would see it with nothing rendered."""
    parts = rel.split("/", 1)
    if parts[0] == "skills" and len(parts) == 2:
        for base in ([overlay / "skills"] if overlay else []) + srcs:
            if (base / parts[1]).is_file():
                return (base / parts[1]).read_bytes()
    if parts[0] in ("agents", "subagents") and roles_src and len(parts) == 2:
        page = next((d / (Path(parts[1]).stem + ".md") for d in roles_all if (d / (Path(parts[1]).stem + ".md")).is_file()), None)
        if page:
            text = render.expand(page.read_text(), roles_src, [])
            if parts[1].endswith(".toml"):
                tmp = W / "role.md"; tmp.write_text(text)
                subprocess.run([sys.executable, str(LIB / "codex/subagent.py"), str(tmp), str(W / "role.toml")], check=True)
                return (W / "role.toml").read_bytes()
            return text.encode()
    if rel == "process_safety.md":
        return (LIB / "process_safety.md").read_bytes()
    if rel == "ADAPTER.md" and manifest.get("adapter"):
        return (method / manifest["adapter"]["dir"] / "ADAPTER.md").read_bytes()
    if rel in ("CLAUDE.md", "AGENTS.md", "s800-context.md"):
        return (method / manifest["context"]).read_bytes()
    return None
for label in ("home/.claude", "logs/claude", "logs/codex", "logs/dsh"):
    root = W / label
    if not (root / "skills").is_dir():
        continue
    listing, changed = [], []
    for f in sorted(p for p in root.rglob("*") if p.is_file() and "__pycache__" not in p.parts):
        rel = f.relative_to(root).as_posix()
        if rel.split("/")[0] not in ("skills", "agents", "subagents") and rel not in (
                "process_safety.md", "CLAUDE.md", "AGENTS.md", "s800-context.md", "ADAPTER.md"):
            continue
        src, have = source_of(rel), f.read_bytes()
        mark = "?" if src is None else "=" if src == have else "~"
        listing.append(f"{mark} {rel}")
        if mark == "~":
            changed.append((rel, have.decode(errors="replace"), src.decode(errors="replace")))
        elif mark == "?" and rel.split("/")[0] in ("agents", "subagents"):
            changed.append((rel, have.decode(errors="replace"), ""))
    section(f"{label}: files (= as the method has it, ~ changed by the install, ? not the method's)", "\n".join(listing))
    for rel, have, src in changed:
        delta(f"{label}/{rel}", have, src, root=str(root), shown="~/.claude" if label == "home/.claude" else str(root))
for name in ("stdin",):
    if (W / name).is_file():
        plan = next((b / "serving-plan/SKILL.md" for b in srcs if (b / "serving-plan/SKILL.md").is_file()), None)
        delta(name, (W / name).read_text(), plan.read_text() if plan else "")
print("\n".join(out))
PY
}

run_case s800-old-claude-code    claude-code s800-old "$REPO/agents/s800-old/run.sh" http://127.0.0.1:1/inf
run_case s800-old-codex          codex       s800-old "$REPO/agents/s800-old/run.sh" http://127.0.0.1:1/inf
run_case s800-old-deepseek       deepseek    s800-old "$REPO/agents/s800-old/run.sh" http://127.0.0.1:1/inf
run_case s800-old-deepseek-or    deepseek    s800-old "$REPO/agents/s800-old/run.sh" https://openrouter.ai/api
ROUTE='{"openrouter_routing": {"order": ["deepseek", "deepinfra/fp8"], "allow_fallbacks": false}}'
run_case s800-old-claude-code-or claude-code s800-old "$REPO/agents/s800-old/run.sh" https://openrouter.ai/api "$ROUTE"
run_case minimal-claude-code claude-code s800-minimal "$REPO/agents/s800-minimal/run.sh" http://127.0.0.1:1/inf
run_case minimal-deepseek    deepseek    s800-minimal "$REPO/agents/s800-minimal/run.sh" http://127.0.0.1:1/inf
run_case ssd-claude-code     claude-code s800-ssd "$ROOT/cont-lib/agent/run.sh" http://127.0.0.1:1/inf
run_case ssd-codex           codex       s800-ssd "$ROOT/cont-lib/agent/run.sh" http://127.0.0.1:1/inf
run_case ssd-deepseek        deepseek    s800-ssd "$ROOT/cont-lib/agent/run.sh" http://127.0.0.1:1/inf
sed -i "s#$ROOT/cont-lib/agent#<CONT>#g; s#<ROOT>/cont-lib/agent#<CONT>#g" "$ROOT/out/"ssd-*.txt

# No placeholder may survive into anything a CLI reads, and no install may name another CLI's skill root.
# ($AGENT_LOGS/s800 is the method's source kept as the run's record, which no CLI reads.)
left=$(grep -rlE '\{\{(cli:|method:|if |end\}\})' "$ROOT"/w/*/logs/{claude,codex,dsh} "$ROOT"/w/*/home/.claude "$ROOT"/w/*/stdin \
       2>/dev/null || true)
[ -z "$left" ] || { echo "FAIL: a placeholder survived into: $left"; exit 1; }
foreign=$(grep -rl '~/.claude/skills/' "$ROOT"/w/*/logs/{codex,dsh} 2>/dev/null || true)
[ -z "$foreign" ] || { echo "FAIL: a non-Claude install names Claude Code's skill root: $foreign"; exit 1; }
missing=$(grep -h "render: \|unknown or missing" "$ROOT"/w/*/logs/harness.log 2>/dev/null || true)
[ -z "$missing" ] || { echo "FAIL: the install could not fill: $missing"; exit 1; }

if [ "${1:-}" = "--update" ]; then
  rm -rf "$GOLDEN"; mkdir -p "$GOLDEN"; cp "$ROOT/out/"*.txt "$GOLDEN/"
  echo "golden updated: $(du -sh "$GOLDEN" | cut -f1) in $(ls "$GOLDEN" | wc -l) files; read \`git diff $GOLDEN\` before committing it"
  exit 0
fi
if ! diff -ru "$GOLDEN" "$ROOT/out" > "$ROOT/diff"; then
  head -200 "$ROOT/diff"
  echo "FAIL: the drivers wrote something other than golden/ (above). If that is intended: $0 --update, and read the diff"
  exit 1
fi
echo "ok: every CLI renders s800-old, s800-minimal and s800-ssd as golden/ has them, and no placeholder is left"
