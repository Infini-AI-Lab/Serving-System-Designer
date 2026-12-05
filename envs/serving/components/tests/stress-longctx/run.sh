#!/bin/bash
# stress-longctx: many long-context requests within a short window, gated on the accuracy of a dedicated
# retrieval set inside the burst and on every request completing.
# Inputs: SERVE_URL (a server that is already up), MODEL_PATH, RESULT_DIR. Output: $RESULT_DIR/result.json.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${SERVING_ENV_PYTHON:-/opt/serving-env/venvs/$(basename "$HERE")/bin/python}"   # venv named after this directory
[ -x "$PY" ] || PY=python3
exec "$PY" "$HERE/stress.py"
