#!/bin/bash
# End to end, against the real Claude Code and a scripted model (agents/_lib/fake_anthropic.py): a model Claude Code does
# not know runs as the DeepSeek arms run it. The driver's own driver_configure sets the CLI up; then
#   - every request Claude Code sends names the configured model (no Claude model is asked for, or billed);
#   - on an OpenRouter endpoint every request carries the arm's `provider` routing (CLAUDE_CODE_EXTRA_BODY);
#   - Claude Code prices the tokens at price_usd_per_mtok (modelPricing), not at its default rate;
#   - its context window is context_window (CLAUDE_CODE_MAX_CONTEXT_TOKENS), not its 200k guess.
# No API is called and no key is used. It writes /etc/claude-code/managed-settings.json, so run it in an image that has
# the pinned Claude Code, as root, never on a host:
#   docker run --rm --network none --add-host openrouter.ai.test:127.0.0.1 -v $PWD/agents:/agents:ro \
#     --entrypoint bash <image> /agents/_lib/cli/claude-code/model-test.sh
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); LIB="$HERE/../.."
W=$(mktemp -d); PORT=18772
mkdir -p "$W/logs" "$W/work" "$W/claude/skills/probe"
printf -- '---\nname: probe\ndescription: A probe skill.\n---\nNothing.\n' > "$W/claude/skills/probe/SKILL.md"
echo '[[{"name": "Bash", "input": {"command": "echo hello", "description": "Print"}}], "done"]' > "$W/script.json"
python3 "$LIB/fake_anthropic.py" $PORT "$W/script.json" & FAKE=$!
trap 'kill $FAKE 2> /dev/null; rm -rf "$W"' EXIT
sleep 1

ROUTE='{"order": ["deepseek", "deepinfra/fp8"], "allow_fallbacks": false}'
PRICE='[5000, 10000, 2500, 5000]'     # 1,000x the default rate, inside the CLI's 0-10,000 $/Mtok range: unmistakable
MODEL=deepseek/fake-model
(
  source "$LIB/harness.sh"; source "$HERE/driver.sh"
  export AGENT_LOGS="$W/logs" AGENT_API_KEY=stub-not-a-key BASE_URL="http://openrouter.ai.test:$PORT" MODEL EFFORT=max \
    AGENT_CONFIG='{"model": "'$MODEL'", "base_url": "http://openrouter.ai.test:'$PORT'", "context_window": 1048576, "price_usd_per_mtok": '"$PRICE"', "openrouter_routing": '"$ROUTE"'}'
  export CLAUDE_CONFIG_DIR="$W/claude" HOME="$W"
  driver_configure
  cd "$W/work" && timeout 300 claude -p --output-format stream-json --verbose --permission-mode bypassPermissions \
    --effort max --max-budget-usd 1000000 --max-turns 10 "start" < /dev/null > "$W/out.jsonl" 2> "$W/err.log"
  echo "claude exited $? ($(claude --version 2> /dev/null))"
)
python3 - "$W/script.json.requests.jsonl" "$W/out.jsonl" "$MODEL" "$ROUTE" "$PRICE" "$W/logs/harness.log" <<'PY'
import json, os, sys
reqs_f, out_f, model, route, price, hlog = sys.argv[1:7]
route, price = json.loads(route), json.loads(price)
reqs = [json.loads(l) for l in open(reqs_f)] if os.path.exists(reqs_f) else []
events = [json.loads(l) for l in open(out_f) if l.strip().startswith("{")]
result = next((e for e in reversed(events) if e.get("type") == "result"), {})
bad = []
if not reqs:
    bad.append("Claude Code sent no request to the endpoint")
models = sorted({r.get("model") for r in reqs})
if models != [model]:
    bad.append(f"requests named {models}, not only {model}")
routes = [r.get("provider") for r in reqs]
if any(x != route for x in routes):
    bad.append(f"{sum(x != route for x in routes)} of {len(reqs)} requests lack the routing: {routes[:3]}")
use = (result.get("modelUsage") or {}).get(model) or {}
tokens = [use.get(k, 0) for k in ("inputTokens", "outputTokens", "cacheReadInputTokens", "cacheCreationInputTokens")]
want = sum(t * p for t, p in zip(tokens, price)) / 1e6
got = result.get("total_cost_usd")
if not tokens[0] or got is None or abs(got - want) > 1e-6 * max(1.0, want):
    bad.append(f"cost {got}, not {want} from {tokens} at {price}")
if use.get("contextWindow") != 1048576:
    bad.append(f"context window {use.get('contextWindow')}, not 1048576")
if result.get("is_error"):
    bad.append(f"the session failed: {str(result.get('result'))[:200]}")
print(f"{len(reqs)} requests, models {models}; cost {got} for {tokens}; window {use.get('contextWindow')}")
print(open(hlog).read().strip() if os.path.exists(hlog) else "(no harness log)")
for b in bad:
    print("  -", b)
print("ok: one model, the routing on every request, its price and its window" if not bad else "FAIL")
sys.exit(1 if bad else 0)
PY
