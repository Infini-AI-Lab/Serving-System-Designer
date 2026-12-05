#!/bin/bash
# End to end, in an image that has dsh (install.sh): with patch_dsh.py's routing patch and the profile profile.py writes
# for an OpenRouter endpoint, every model request dsh sends carries OpenRouter's `provider` routing. The fake model
# answers under a name containing openrouter.ai, which profile.py keys on. Run inside the image:
#   docker run --rm --network none --add-host openrouter.ai.test:127.0.0.1 -v $PWD/agents/_lib/cli:/cli:ro \
#     --entrypoint bash <image> /cli/deepseek/routing-test.sh
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
W=$(mktemp -d); PORT=18771
python3 "$HERE/patch_dsh.py" "$(npm root -g)/@deepseek-ai/dsh" > /dev/null || exit 1
export DSH_HOME=$W/dsh AGENT_API_KEY=stub
mkdir -p "$DSH_HOME/profiles"; cp -r /opt/dsh-home/profiles/headless "$DSH_HOME/profiles/"
echo "Test agent." > "$W/always-on.md"; echo '{"hooks": {}}' > "$W/hooks.json"
ROUTE='{"order": ["deepseek", "deepinfra/fp8"], "allow_fallbacks": false}'
AGENT_CONFIG='{"model": "deepseek/fake", "base_url": "http://openrouter.ai.test:'$PORT'", "effort": "low", "context_window": 131072, "openrouter_routing": '"$ROUTE"'}' \
  python3 "$HERE/profile.py" "$W/always-on.md" "$W/hooks.json" > "$DSH_HOME/profiles/headless/cordis.patch.yml" || exit 1
echo '[[{"name": "bash", "arguments": {"description": "Print", "command": "echo hi"}}], "done"]' > "$W/script.json"
python3 "$HERE/fake_model.py" $PORT "$W/script.json" & FAKE=$!
trap 'kill $FAKE 2> /dev/null; rm -rf "$W"' EXIT
sleep 1; mkdir -p /workspace; cd /workspace
echo "start" | timeout 120 dsh --profile headless --json - > "$W/out.jsonl" 2> "$W/err.log"
echo "dsh exited $?"
python3 - "$W/script.json.requests.jsonl" "$ROUTE" <<'PY'
import json, sys
reqs = [json.loads(l) for l in open(sys.argv[1])] if __import__("os").path.exists(sys.argv[1]) else []
want = json.loads(sys.argv[2])
got = [r.get("provider") for r in reqs]
print(f"requests: {len(reqs)}; provider fields: {got[:3]}")
ok = reqs and all(g == want for g in got)
print("ok: every request dsh sent carries the OpenRouter routing" if ok else "FAIL")
sys.exit(0 if ok else 1)
PY
