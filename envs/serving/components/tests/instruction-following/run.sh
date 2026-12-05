#!/bin/bash
# Inputs: SERVE_URL, MODEL_PATH, RESULT_DIR; REFERENCE_RUN=1 for calibration.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${SERVING_ENV_PYTHON:-/opt/serving-env/venvs/$(basename "$HERE")/bin/python}"
[ -x "$PY" ] || PY=python3
exec "$PY" "$HERE/instruction_following.py"
