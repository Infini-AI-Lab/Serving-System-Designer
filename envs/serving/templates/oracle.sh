#!/bin/bash
# The reference deliverable: stock {{engine}} at the traffic's default load.
# Produced by the environment, not by the agent; `agents/oracle` runs it to check the pipeline end to end.
# Everything rendered into this script goes inside quoted heredocs: rendered text may contain $ (prices, flags).
set -euo pipefail
cp /ref/launch.sh /workspace/serve.sh
cat > /workspace/system.json <<'JSON'
{{system_json_example}}
JSON
cat > /workspace/REPORT.md <<'MD'
# Reference deliverable

Stock {{engine}} (`/ref/launch.sh`) at the traffic's default load, unchanged. The measured baseline
is `/ref/baseline.jsonl`; this deliverable exists to exercise the pipeline, not to be a good answer.
MD
echo "oracle: wrote /workspace/serve.sh, /workspace/system.json and /workspace/REPORT.md"
cat /workspace/system.json
