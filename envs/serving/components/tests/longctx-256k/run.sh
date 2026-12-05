#!/bin/bash
# longctx-256k: multi-needle retrieval at 128k-240k tokens, and prefix-cache isolation between prompts that
# differ only near their end. Inputs: SERVE_URL (a server that is already up), MODEL_PATH, RESULT_DIR.
# Output: $RESULT_DIR/result.json.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${SERVING_ENV_PYTHON:-/opt/serving-env/venvs/$(basename "$HERE")/bin/python}"   # venv named after this directory
[ -x "$PY" ] || PY=python3
exec "$PY" "$HERE/longctx.py"
