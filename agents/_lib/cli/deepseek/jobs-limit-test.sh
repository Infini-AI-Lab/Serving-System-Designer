#!/bin/bash
# End to end, in an image that has dsh (install.sh): ten backgrounded commands fill the agent's job places, and the
# next command must come back refused, not killed at the foreground timeout. Run inside the image, with this folder
# mounted:   docker run --rm -v $PWD/agents/_lib/cli:/cli:ro --entrypoint bash <image> /cli/deepseek/jobs-limit-test.sh [--unpatched]
# --unpatched expects dsh's own behaviour (the kill), to show the test sees the defect.
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
W=$(mktemp -d); PORT=18765
export DSH_HOME=$W/dsh AGENT_API_KEY=stub
mkdir -p "$DSH_HOME/profiles"; cp -r /opt/dsh-home/profiles/headless "$DSH_HOME/profiles/"
echo "Test agent." > "$W/always-on.md"; echo '{"hooks": {}}' > "$W/hooks.json"
AGENT_CONFIG='{"model": "fake", "base_url": "http://127.0.0.1:'$PORT'", "effort": "low", "dsh_foreground_s": 2}' \
  python3 "$HERE/profile.py" "$W/always-on.md" "$W/hooks.json" > "$DSH_HOME/profiles/headless/cordis.patch.yml" || exit 1
if [ "${1:-}" != "--unpatched" ]; then python3 "$HERE/patch_dsh.py" "$(npm root -g)/@deepseek-ai/dsh" || exit 1; fi
python3 - "$W/script.json" <<'PY'
import json, sys
fill = [{"name": "bash", "arguments": {"description": "Hold a job place", "command": f"sleep 300; echo hold{i}"}}
        for i in range(10)]
probe = [{"name": "bash", "arguments": {"description": "Run a short command", "command": "sleep 3; echo probe-finished"}}]
json.dump([fill, probe, "done"], open(sys.argv[1], "w"))
PY
python3 "$HERE/fake_model.py" $PORT "$W/script.json" & FAKE=$!
trap 'kill $FAKE 2> /dev/null; rm -rf "$W"' EXIT
sleep 1
echo "start" | timeout 180 dsh --profile headless --json - > "$W/out.jsonl" 2> "$W/err.log"
echo "dsh exited $?"
python3 - "$W/out.jsonl" "${1:-}" <<'PY'
import json, sys
results = {}
for line in open(sys.argv[1]):
    try: o = json.loads(line)
    except ValueError: continue
    if o.get("type") == "tool_result": results[o["callId"]] = o
probe = results.get("call_10")
if not probe:
    sys.exit(f"FAIL: no result for the probe call; saw {sorted(results)}")
text = str(probe.get("result"))
print("probe:", text.replace("\n", " | ")[:400])
moved = sum("moved to background job" in str(r.get("result")) for k, r in results.items() if k != "call_10")
if moved != 10:
    sys.exit(f"FAIL: {moved} of the 10 fill commands moved to the background")
if sys.argv[2] == "--unpatched":
    ok = "timed out after 2000ms" in text
    print("ok: unpatched dsh kills the command at its timeout" if ok else "FAIL: unpatched dsh did not kill it")
else:
    ok = "job limit" in text and "not run" in text and "SIGTERM" not in text and "probe-finished" not in text
    print("ok: at the job limit the command is refused and not run" if ok else "FAIL: the command was not refused")
sys.exit(0 if ok else 1)
PY
