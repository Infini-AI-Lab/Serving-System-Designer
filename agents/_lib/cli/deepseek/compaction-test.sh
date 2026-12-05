#!/bin/bash
# End to end, in an image that has dsh (install.sh): with the profile profile.py writes, dsh compacts when the context
# fills even on small windows where its unscaled defaults (65,536 output reservation plus 65,536 headroom) would leave
# zero compaction margin and cause a context overflow. Run inside the image:
#   docker run --rm --network none -v $PWD/agents/_lib/cli:/cli:ro --entrypoint bash <image> /cli/deepseek/compaction-test.sh
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
W=$(mktemp -d); PORT=18770
export DSH_HOME=$W/dsh AGENT_API_KEY=stub
mkdir -p "$DSH_HOME/profiles"; cp -r /opt/dsh-home/profiles/headless "$DSH_HOME/profiles/"
echo "Test agent." > "$W/always-on.md"; echo '{"hooks": {}}' > "$W/hooks.json"
AGENT_CONFIG='{"model": "fake", "base_url": "http://127.0.0.1:'$PORT'", "effort": "low", "context_window": 16384}' \
  python3 "$HERE/profile.py" "$W/always-on.md" "$W/hooks.json" > "$DSH_HOME/profiles/headless/cordis.patch.yml" || exit 1
python3 - "$W/script.json" <<'PY'
import json, sys
big = lambda i: [{"name": "bash", "arguments": {"description": "Print a page", "command": f"python3 -c \"print('{i}' * 9000)\""}}]
json.dump([big(i) for i in range(8)] + ["done"], open(sys.argv[1], "w"))
PY
python3 "$HERE/fake_model.py" $PORT "$W/script.json" & FAKE=$!
trap 'kill $FAKE 2> /dev/null; rm -rf "$W"' EXIT
sleep 1; mkdir -p /workspace; cd /workspace
echo "start" | timeout 240 dsh --profile headless --json - > "$W/out.jsonl" 2> "$W/err.log"
echo "dsh exited $?"
[ -n "${KEEP:-}" ] && cp "$W/out.jsonl" "$W/err.log" "$W/script.json.requests.jsonl" "$KEEP/"   # KEEP=<dir>: what dsh sent and said
python3 - "$W/out.jsonl" "$W/script.json.requests.jsonl" <<'PY'
import json, sys
events = [json.loads(l) for l in open(sys.argv[1]) if l.startswith("{")]
reqs = [json.loads(l) for l in open(sys.argv[2])]
size = lambda r: len(json.dumps(r.get("messages", []))) // 4   # noqa: E731
summaries = [i for i, r in enumerate(reqs) if "acting as a compaction engine" in json.dumps(r["messages"][-1])]
after = [size(r) for r in reqs[summaries[-1] + 1:]] if summaries else []
overflow = [e for e in events if "overflow" in json.dumps(e).lower()]
finished = any(e.get("type") == "final" for e in events)
# dsh's --json stream carries no compaction event: the summary request, and the smaller context after it, show one.
print(f"summary requests: {len(summaries)}; largest context after the last: {max(after or [0])} tokens; "
      f"overflow errors: {len(overflow)}; finished: {finished}")
ok = summaries and not overflow and finished and max(after or [0]) < 12288
print("ok: dsh compacts on a small window with this profile, and the session goes on" if ok else "FAIL")
sys.exit(0 if ok else 1)
PY
