#!/bin/bash
# math500: MATH-500, non-thinking, the model card's recommended sampling; gated on accuracy, output length,
# hard-set accuracy and completion (thresholds in reference.json).
# Inputs: SERVE_URL (a server that is already up), MODEL_PATH, RESULT_DIR. Output: $RESULT_DIR/result.json.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${SERVING_ENV_PYTHON:-/opt/serving-env/venvs/$(basename "$HERE")/bin/python}"   # venv named after this directory
[ -x "$PY" ] || PY=python3
cd "$HERE"
exec "$PY" "$HERE/math500.py"
