#!/bin/bash
# Run the agent on the task described by the TASK_* variables. The contract is agents/CONTRACT.md; this file is its
# smallest honest implementation, with the one part you have to write left as a TODO.
set -euo pipefail
: "${TASK_INSTRUCTION:?}" "${TASK_WORKDIR:?}" "${TASK_DEADLINE:?}" "${AGENT_LOGS:?}" "${AGENT_CONFIG:?}"
cfg() { python3 -c "import json,os,sys; print(json.loads(os.environ['AGENT_CONFIG']).get(sys.argv[1], ''))" "$1"; }
MODEL="$(cfg model)"
cd "$TASK_WORKDIR"

left() { python3 -c "import os,time; print(int(float(os.environ['TASK_DEADLINE']) - time.time()))"; }
done_yet() { [ -n "${TASK_DONE_CMD:-}" ] && $TASK_DONE_CMD > /dev/null 2>&1; }

# Contract rule 2: the engagement ends when the agent declares itself finished or the deadline arrives -- not when
# your CLI happens to exit. An agent that decides it is done says so, done_yet() sees it, and this loop stops on the
# first pass; finishing early is a complete engagement, not a failure. But a dropped connection and a satisfied
# agent look identical from out here, so silence cannot be allowed to mean "done": while there is time and nothing
# has been declared, start the agent again. A harness without this loop lost 5h47m of an 8 h engagement.
PROMPT="$TASK_INSTRUCTION"; session=0
while : ; do
  session=$((session + 1))
  echo "[harness] session $session, $(left)s left" >> "$AGENT_LOGS/harness.log"

  # TODO: run your agent here, with the prompt from a FILE or on STDIN -- never on the command line, so that a
  # `pkill -f <pattern>` inside the sandbox cannot match this process (rule 5). Write the agent's own logs under
  # $AGENT_LOGS, never into $TASK_WORKDIR, which is graded as the deliverable (rule 4). One readable line per event
  # in $AGENT_LOGS/activity.log is optional, and is the only progress the runner can show.
  echo "TODO: exec the agent with model $MODEL, reading $PROMPT" >&2
  exit 1

  if done_yet; then echo "[harness] the task was declared finished" >> "$AGENT_LOGS/harness.log"; break; fi
  remaining=$(left)
  [ "$remaining" -le 60 ] && { echo "[harness] deadline reached" >> "$AGENT_LOGS/harness.log"; break; }
  sleep 10                                  # pace it: a CLI that exits instantly must not become a hot loop
  # Continue the same conversation rather than replaying the brief, and say why the agent is being restarted.
  PROMPT="$AGENT_LOGS/turn-prompt.txt"
  { echo "Your session ended before the engagement did, and has been restarted; a command in flight may have been"
    echo "cut off. There are $((remaining / 60)) minutes left. Check the state of $TASK_WORKDIR, then continue with"
    echo "the most valuable next step toward the goal in $TASK_INSTRUCTION."
    [ -n "${TASK_FINISH_CMD:-}" ] && echo "When the deliverable is final, run: $TASK_FINISH_CMD \"a one-paragraph summary\""
  } > "$PROMPT"
done
