#!/bin/bash
# Image layer on top of the environment image: install the agent CLI. Root, network available, $AGENT_CONFIG set.
set -euo pipefail
VERSION="$(python3 -c "import json,os; print(json.loads(os.environ['AGENT_CONFIG'])['version'])")"
echo "TODO: install the agent at version $VERSION (npm/pip/curl ...)"
exit 1
