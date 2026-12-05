#!/bin/bash
# Image layer: the opencode CLI at a pinned version, from the official installer (a self-contained binary: no node).
set -euo pipefail
VERSION="$(python3 -c "import json,os; print(json.loads(os.environ['AGENT_CONFIG'])['version'])")"
curl -fsSL https://opencode.ai/install | VERSION="$VERSION" bash -s -- --no-modify-path
install -m 755 "$HOME/.opencode/bin/opencode" /usr/local/bin/opencode
opencode --version
