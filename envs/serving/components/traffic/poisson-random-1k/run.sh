#!/bin/bash
# poisson-random-1k: open-loop ShareGPT-prompt load with Poisson arrivals at $REQUEST_RATE (default in reference.json)
# against a server that is already up; scored on income per GPU-hour, gated on SLO, completion and faithfulness.
# Inputs: SERVE_URL, MODEL_PATH, RESULT_DIR; optional REQUEST_RATE, CONCURRENCY, GPU_COUNT, SLO.
# Output: $RESULT_DIR/result.json.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${SERVING_ENV_PYTHON:-/opt/serving-env/venvs/$(basename "$HERE")/bin/python}"   # venv named after this directory
[ -x "$PY" ] || PY=python3
exec "$PY" "$HERE/poisson.py"
