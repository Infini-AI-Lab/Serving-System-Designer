#!/bin/bash
# poisson-step-1k: open-loop ShareGPT load with baseline, peak and recovery Poisson phases.
# Against an already running server; income per GPU-hour over the fixed arrival window.
# Inputs: SERVE_URL, MODEL_PATH, RESULT_DIR; optional REQUEST_RATE, CONCURRENCY, DURATION_S, GPU_COUNT, SLO.
# Output: $RESULT_DIR/result.json.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${SERVING_ENV_PYTHON:-/opt/serving-env/venvs/$(basename "$HERE")/bin/python}"   # venv named after this directory
[ -x "$PY" ] || PY=python3
exec "$PY" "$HERE/poisson.py"
