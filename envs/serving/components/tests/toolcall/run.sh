#!/bin/bash
# toolcall: BFCL v3 function calling (simple, multiple, parallel, parallel_multiple) through the chat template and
# /v1/completions, checked with BFCL AST rules. Inputs: SERVE_URL (a server that is already up), MODEL_PATH, RESULT_DIR.
# Output: $RESULT_DIR/result.json.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${SERVING_ENV_PYTHON:-/opt/serving-env/venvs/$(basename "$HERE")/bin/python}"   # venv named after this directory
[ -x "$PY" ] || PY=python3
exec "$PY" "$HERE/toolcall.py"
