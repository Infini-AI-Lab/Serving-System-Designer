#!/bin/bash
# Image layer: the OpenHands CLI at a pinned version, in its own venv (it wants python >= 3.12 and pulls a large
# dependency tree; keeping it isolated leaves the task image's python untouched).
set -euo pipefail
VERSION="$(python3 -c "import json,os; print(json.loads(os.environ['AGENT_CONFIG'])['version'])")"
pip install -q uv
uv venv -q --python 3.12 /opt/openhands-venv
uv pip install -q --python /opt/openhands-venv/bin/python "openhands==${VERSION}"
ln -sf /opt/openhands-venv/bin/openhands /usr/local/bin/openhands
OPENHANDS_SUPPRESS_BANNER=1 openhands --version
