#!/bin/bash
# The reference "agent": run the environment's own solution, then finish. Exercises a task and acceptance end to end
# with no model and no cost. Expects TASK_ORACLE; environments without one cannot be run with this harness.
set -euo pipefail
: "${TASK_WORKDIR:?}" "${AGENT_LOGS:?}"
: "${TASK_ORACLE:?this environment provides no TASK_ORACLE (reference solution)}"
cd "$TASK_WORKDIR"
# Fail loudly: a broken reference solution must not look like a delivered one.
if ! bash "$TASK_ORACLE" > >(tee "$AGENT_LOGS/oracle.log") 2>&1; then
  echo "oracle: $TASK_ORACLE failed; not declaring the task finished" | tee -a "$AGENT_LOGS/oracle.log" >&2
  exit 1
fi
if [ -n "${TASK_FINISH_CMD:-}" ]; then
  $TASK_FINISH_CMD "reference solution: $TASK_ORACLE" 2>&1 | tee -a "$AGENT_LOGS/oracle.log"
fi
echo "oracle: done" >> "$AGENT_LOGS/oracle.log"
