#!/bin/bash
# End to end, in an image that has dsh (install.sh): `job_output` without `wait` on a running job that has printed
# nothing new waits for it (patch_dsh.py), and one that has new output returns at once. dsh's own look returns at once
# with "(no new output)" (install.sh applies the patch, so the image cannot show that). Run inside the image:
#   docker run --rm --network none -v $PWD/agents/_lib/cli:/cli:ro --entrypoint bash <image> /cli/deepseek/peek-test.sh
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
W=$(mktemp -d); PORT=18772
python3 "$HERE/patch_dsh.py" "$(npm root -g)/@deepseek-ai/dsh" > /dev/null || exit 1
export DSH_HOME=$W/dsh AGENT_API_KEY=stub
mkdir -p "$DSH_HOME/profiles"; cp -r /opt/dsh-home/profiles/headless "$DSH_HOME/profiles/"
echo "Test agent." > "$W/always-on.md"; echo '{"hooks": {}}' > "$W/hooks.json"
AGENT_CONFIG='{"model": "fake", "base_url": "http://127.0.0.1:'$PORT'", "effort": "low", "dsh_foreground_s": 3}' \
  python3 "$HERE/profile.py" "$W/always-on.md" "$W/hooks.json" > "$DSH_HOME/profiles/headless/cordis.patch.yml" || exit 1
python3 - "$W/script.json" <<'PY'
import json, sys
bash = lambda cmd: [{"name": "bash", "arguments": {"description": "Run", "command": cmd}}]   # noqa: E731
look = [{"name": "job_output", "arguments": {"job_id": "{last_job}"}}]
# The first job prints after it moves to the background, and a foreground second passes before the look.
json.dump([bash("sleep 3.5; echo hello-now; sleep 60"), bash("sleep 1"), look, bash("sleep 25; echo slow-done"), look, "done"],
          open(sys.argv[1], "w"))
PY
python3 "$HERE/fake_model.py" $PORT "$W/script.json" & FAKE=$!
trap 'kill $FAKE 2> /dev/null; rm -rf "$W"' EXIT
sleep 1; mkdir -p /workspace; cd /workspace
echo "start" | timeout 240 dsh --profile headless --json - > "$W/out.jsonl" 2> "$W/err.log"
echo "dsh exited $?"
python3 - "$W/out.jsonl" "$W/script.json.requests.jsonl" <<'PY'
import json, sys
res = {}
for line in open(sys.argv[1]):
    try: o = json.loads(line)
    except ValueError: continue
    if o.get("type") == "tool_result": res[o["callId"]] = str(o.get("result"))
t = [json.loads(l)["_t"] for l in open(sys.argv[2])]
quick, slow = res.get("call_2", ""), res.get("call_4", "")
took = lambda i: t[i + 1] - t[i] if len(t) > i + 1 else -1   # noqa: E731  request i is answered by the call it asked for
print(f"look with new output ({took(2):.0f} s): {quick[:80]!r}\nlook at a quiet running job ({took(4):.0f} s): {slow[:80]!r}")
ok = "hello-now" in quick and took(2) < 10 and "slow-done" in slow and 15 <= took(4) < 100
print("ok: a look that finds nothing new waits for the job; one with new output returns at once" if ok else "FAIL")
sys.exit(0 if ok else 1)
PY
