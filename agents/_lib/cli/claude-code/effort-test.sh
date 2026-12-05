#!/bin/bash
# End to end, against the real Claude Code and a scripted model (agents/_lib/fake_anthropic.py): what each agent of an
# S800 run is asked for, on a Claude model and on a model Claude Code does not know. The driver's own driver_configure
# sets the CLI up, and S800's own role pages are the subagents; then
#   - the main agent and a subagent whose page names no effort run at the configured effort (--effort);
#   - the reviewer runs at its page's own effort, and starts without the always-on file (omitClaudeMd): it is the
#     light role. CLAUDE_CODE_EFFORT_LEVEL would override the page, so the driver must leave it unset;
#   - every other subagent still gets the always-on file;
#   - a model Claude Code does not know is asked for max_output_tokens a request; a Claude model keeps the CLI's own limit.
# No API is called and no key is used. Run it in an image that has the pinned Claude Code, as root, never on a host:
#   docker run --rm --network none --add-host openrouter.ai.test:127.0.0.1 -v $PWD/agents:/agents:ro \
#     --entrypoint bash <image> /agents/_lib/cli/claude-code/effort-test.sh
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); LIB="$HERE/../.."; ROLES="$LIB/../s800-old/subagents"
PORT=18773; fail=0
for MODEL in claude-opus-5-5 deepseek/fake-model; do
  W=$(mktemp -d)
  mkdir -p "$W/logs" "$W/work" "$W/claude/agents" "$W/claude/skills/probe"
  printf -- '---\nname: probe\ndescription: A probe skill.\n---\nNothing.\n' > "$W/claude/skills/probe/SKILL.md"
  echo "ALWAYS-ON-MARKER: the always-on page." > "$W/claude/CLAUDE.md"
  # The role pages as S800 ships them, each with a marker line at its end: a page's wording may change, the marker not.
  for role in reviewer designer; do          # the designer's page is in S800's adapter
    src="$ROLES/$role.md"; [ -f "$src" ] || src="$ROLES/../adapter/agents/$role.md"
    { cat "$src"; echo; echo "ROLE-MARKER-$role"; } > "$W/claude/agents/$role.md"
  done
  echo '[[{"name": "Agent", "input": {"subagent_type": "reviewer", "description": "review", "prompt": "say ok"}},
          {"name": "Agent", "input": {"subagent_type": "designer", "description": "design", "prompt": "say ok"}}], "done"]' > "$W/script.json"
  python3 "$LIB/fake_anthropic.py" $PORT "$W/script.json" & FAKE=$!
  trap 'kill $FAKE 2> /dev/null; rm -rf "$W"' EXIT
  sleep 1
  (
    source "$LIB/harness.sh"; source "$HERE/driver.sh"
    export AGENT_LOGS="$W/logs" AGENT_API_KEY=stub-not-a-key BASE_URL="http://openrouter.ai.test:$PORT" MODEL EFFORT=max \
      AGENT_CONFIG='{"model": "'$MODEL'", "base_url": "http://openrouter.ai.test:'$PORT'", "context_window": 1048576, "max_output_tokens": 65536}'
    export CLAUDE_CONFIG_DIR="$W/claude" HOME="$W" CLAUDE_CODE_EFFORT_LEVEL=low    # an inherited one: the driver unsets it
    driver_configure
    cd "$W/work" && timeout 300 claude -p --output-format stream-json --verbose --permission-mode bypassPermissions \
      --effort "$EFFORT" --max-budget-usd 1000000 --max-turns 10 "start" < /dev/null > "$W/out.jsonl" 2> "$W/err.log"
    echo "$MODEL: claude exited $? ($(claude --version 2> /dev/null))"
  )
  python3 - "$W/script.json.requests.jsonl" "$MODEL" "$ROLES/reviewer.md" <<'PY' || fail=1
import json, os, re, sys
reqs_f, model, page = sys.argv[1:4]
want_review = re.search(r"^effort:\s*(\w+)", open(page).read(), re.M).group(1)
reqs = [json.loads(l) for l in open(reqs_f)] if os.path.exists(reqs_f) else []
seen, bad = {}, []
for r in reqs:
    system = json.dumps(r.get("system"))
    who = ("reviewer" if "ROLE-MARKER-reviewer" in system else "designer" if "ROLE-MARKER-designer" in system
           else "main" if any(t.get("name") == "Skill" for t in r.get("tools") or []) else None)
    if who:
        seen.setdefault(who, []).append({"effort": (r.get("output_config") or {}).get("effort"), "max_tokens": r.get("max_tokens"),
                                         "always_on": "ALWAYS-ON-MARKER" in system + json.dumps(r.get("messages"))})
for who, effort, always_on in (("main", "max", True), ("designer", "max", True), ("reviewer", want_review, False)):
    rows = seen.get(who) or []
    if not rows:
        bad.append(f"no request from the {who}")
    for row in rows:
        if row["effort"] != effort:
            bad.append(f"the {who} ran at effort {row['effort']}, not {effort}")
        if row["always_on"] != always_on:
            bad.append(f"the {who} {'lacks' if always_on else 'was given'} the always-on file")
# A Claude model keeps whatever limit this version of the CLI gives it (128,000 on 2.1.322, 32,000 on 2.1.271): the
# harness sets none for it, so none is asserted. A model the CLI does not know gets the configured one.
got = sorted({row["max_tokens"] for rows in seen.values() for row in rows})
if not model.startswith("claude-") and got != [65536]:
    bad.append(f"max_tokens {got}, not the configured 65536")
print(f"  {model}: " + "; ".join(f"{w} effort {rows[0]['effort']}, always-on {rows[0]['always_on']}" for w, rows in seen.items())
      + f"; max_tokens {got}")
for b in bad:
    print("  -", b)
sys.exit(1 if bad else 0)
PY
  kill $FAKE 2> /dev/null; wait $FAKE 2> /dev/null; rm -rf "$W"
done
[ "$fail" = 0 ] && echo "ok: each agent runs at its own effort, the reviewer starts light, and an unknown model has room to answer" || echo FAIL
exit "$fail"
