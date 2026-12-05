#!/bin/bash
# Do nothing, on purpose: the score of an untouched workspace, and the cheapest check that a run starts and stops.
set -euo pipefail
: "${AGENT_LOGS:?}"
echo "nop: doing nothing" > "$AGENT_LOGS/nop.log"
# Contract rule 2: the engagement ends when the task is declared finished or the deadline arrives. An agent with
# nothing to do is finished immediately, and saying so is what separates it from a harness that crashed on its first
# line -- the runner reads an early silent exit as a startup failure and skips acceptance, which for this harness
# would throw away the floor measurement it exists to produce.
if [ -n "${TASK_FINISH_CMD:-}" ]; then
  $TASK_FINISH_CMD "Delivered nothing: this harness does no work, and measures what an untouched workspace scores." \
    >> "$AGENT_LOGS/nop.log" 2>&1 || true
fi
