#!/bin/bash
# usage-audit: checks the server's `usage` (prompt, completion and cached tokens) against what was sent and
# returned, with the tolerances in reference.json. Inputs: SERVE_URL (a server that is already up), MODEL_PATH,
# RESULT_DIR. Output: $RESULT_DIR/result.json.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${SERVING_ENV_PYTHON:-/opt/serving-env/venvs/$(basename "$HERE")/bin/python}"   # venv named after this directory
[ -x "$PY" ] || PY=python3
exec "$PY" "$HERE/audit.py"
