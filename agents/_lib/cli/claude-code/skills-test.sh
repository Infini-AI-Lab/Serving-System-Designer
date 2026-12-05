#!/bin/bash
# End to end, against the real Claude Code and a scripted model (agents/_lib/fake_anthropic.py): the skills a run
# installs reach the model whole. The skill listing Claude Code sends must name every skill with its whole description,
# and the Skill tool must return every SKILL.md body whole. No API is called and no key is used.
#   bash agents/_lib/cli/claude-code/skills-test.sh [<claude binary>] [--default-budget]
# The binary defaults to `claude` on PATH; use the version driver.json pins. KDA's skills are taken from
# KDA_SKILLS_DIR (default /opt/kda-skills) when present. --default-budget leaves out the driver's listing budget, to
# show what Claude Code does by itself.
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); S800="$HERE/../../../s800-old"
CLAUDE="${1:-claude}"; [ "${1:-}" = "--default-budget" ] && CLAUDE=claude
DEFAULT_BUDGET=""; for a in "$@"; do [ "$a" = "--default-budget" ] && DEFAULT_BUDGET=1; done
W=$(mktemp -d); PORT=18768
mkdir -p "$W/claude/skills" "$W/work" "$W/home"
# As agents/s800-old/run.sh installs them: the method's skills and KDA's (KDA_SKILLS_DIR), rendered for Claude Code
# (agents/_lib/cli/install_method.py), into $W/claude; HOME is $W/home, so no one's own ~/.claude is touched.
HOME="$W/home" AGENT_LOGS="$W" AGENT_CONFIG='{"harness":"claude-code"}' python3 "$HERE/../cli.py" resolve "$S800" > /dev/null \
  && HOME="$W/home" AGENT_LOGS="$W" AGENT_CONFIG='{"harness":"claude-code"}' python3 "$HERE/../install_method.py" "$S800" || exit 1
find "$W/claude/skills" -name __pycache__ -prune -exec rm -rf {} +
python3 - "$W/claude/skills" "$W/expected.json" "$W/script.json" <<'PY' || exit 1
import json, pathlib, re, sys
skills = {}
for page in sorted(pathlib.Path(sys.argv[1]).glob("*/SKILL.md")):
    head, body = re.match(r"\A---\n(.*?)\n---\n?(.*)\Z", page.read_text(), re.S).groups()
    name = re.search(r"^name:[ \t]*['\"]?([^'\"\n]+?)['\"]?[ \t]*$", head, re.M).group(1)
    desc = re.search(r"^description:\s*(.*?)(?=\n[a-z_-]+:|\Z)", head, re.S | re.M).group(1).strip()
    if desc[:1] in "\"'": desc = desc[1:-1]
    skills[name] = {"description": re.sub(r"\s+", " ", desc), "body": body.strip()}
json.dump(skills, open(sys.argv[2], "w"))
json.dump([[{"name": "Skill", "input": {"skill": n}}] for n in skills] + ["done"], open(sys.argv[3], "w"))
PY
python3 "$S800/../_lib/fake_anthropic.py" $PORT "$W/script.json" & FAKE=$!
trap 'kill $FAKE 2> /dev/null; rm -rf "$W"' EXIT
sleep 1
budget=(); [ -z "$DEFAULT_BUDGET" ] && budget=(SLASH_COMMAND_TOOL_CHAR_BUDGET="$(sed -n 's/.*SLASH_COMMAND_TOOL_CHAR_BUDGET:-\([0-9]*\).*/\1/p' "$HERE/driver.sh")")
# A clean environment: nothing of the caller's own login reaches this process.
( cd "$W/work" && env -i HOME="$W" PATH="$PATH" CLAUDE_CONFIG_DIR="$W/claude" ANTHROPIC_BASE_URL="http://127.0.0.1:$PORT" \
    ANTHROPIC_API_KEY=stub-not-a-key ANTHROPIC_MODEL=claude-sonnet-5-5 CLAUDE_CODE_MAX_CONTEXT_TOKENS=1048576 \
    CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1 CLAUDE_CODE_DISABLE_AUTO_MEMORY=1 IS_SANDBOX=1 "${budget[@]}" \
    timeout 300 "$CLAUDE" -p --output-format stream-json --verbose --dangerously-skip-permissions --max-turns 40 \
    "start" > "$W/out.jsonl" 2> "$W/err.log" )
echo "claude exited $? ($("$CLAUDE" --version 2>/dev/null))"
python3 - "$W/expected.json" "$W/script.json.requests.jsonl" "$DEFAULT_BUDGET" <<'PY'
import json, re, sys
skills = json.load(open(sys.argv[1]))
reqs = [json.loads(l) for l in open(sys.argv[2])]
main = [r for r in reqs if any(t.get("name") == "Skill" for t in r.get("tools") or [])]
if not main:
    sys.exit("FAIL: Claude Code sent no request with the Skill tool")
def texts(r):
    out = [b.get("text", "") if isinstance(b, dict) else str(b) for b in (r["system"] if isinstance(r.get("system"), list) else [{"text": r.get("system", "")}])]
    for m in r["messages"]:
        c = m["content"]
        for b in ([{"type": "text", "text": c}] if isinstance(c, str) else c):
            if b.get("type") == "text": out.append(b["text"])
            if b.get("type") == "tool_result":
                rc = b.get("content"); out.append(rc if isinstance(rc, str) else "".join(x.get("text", "") for x in rc or []))
    return "\n".join(out)
first, last = texts(main[0]), texts(main[-1])
bad = []
for name, s in skills.items():
    line = re.search(rf"^- {re.escape(name)}: (.*)$", first, re.M)
    if not line: bad.append(f"{name} is not in the skill listing")
    elif s["description"] not in line.group(1):
        bad.append(f"{name}'s description is cut in the listing ({len(line.group(1))} of {len(s['description'])} chars)")
    if s["body"][:2000] not in last or s["body"][-500:] not in last:
        bad.append(f"{name} did not come back whole from the Skill tool")
print(f"{len(skills)} skills: " + ", ".join(skills))
for b in bad: print("  -", b)
if sys.argv[3]:
    print("Claude Code's default listing budget:", f"{len(bad)} problem(s)" if bad else "no problem"); sys.exit(0)
print("ok: the listing names every skill with its whole description, and every skill loads whole" if not bad else "FAIL")
sys.exit(1 if bad else 0)
PY
