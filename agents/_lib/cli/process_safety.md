# Stopping processes without ending your own engagement

Read this before you run `kill`, `pkill`, `killall`, `fuser` or any "find the process and kill it" pipeline.

You share this container with the processes that *are* your session. A pattern that matches them ends the
engagement instantly, mid-task, and you are graded on whatever `/workspace` happens to hold at that moment.
There is no warning and no second chance: the run does not resume.

## What is running beside your server

| process | what it is | if you kill it |
|---|---|---|
| `claude -p --output-format stream-json …` | **you** | the engagement ends |
| `python3 …/activity.py` | the pipe your output is written through | `claude` gets SIGPIPE and dies — same result |
| `bash …/run.sh` | the harness loop that restarts your session | no new session can start |
| `/bin/bash -c -l … eval '<your command>'` | the shell running the command you are typing right now | that command dies, and anything it started |
| your server | what you actually meant to kill | nothing bad |

## Footgun 1 — your own command line is a match

The shell that runs each Bash command carries **the full text of that command in its own argv**. So a
pattern built from words in the command matches the command itself:

```bash
pkill -f sglang         # ❌ this shell's argv contains "sglang" -> kills the shell running it
pkill -f serve          # ❌ same
pkill -f launch_server  # ❌ same
```

This is not theoretical and it is not about the task text — it is the command you just typed.

## Footgun 2 — sweeping an interpreter

```bash
pkill -f python3                                      # ❌ activity.py, your server, and any python you run
killall python3                                       # ❌ same
ps aux | grep python | awk '{print $2}' | xargs kill  # ❌ same, and the grep pipeline's own shell
fuser -k /dev/nvidia*                                 # ❌ kills every process holding the GPU, in any order
```

Killing `activity.py` is the quiet one: your server survives, nothing looks wrong for a few seconds, and
then the session ends because the process writing your output has no reader.

The `[p]ython3` bracket trick does not help. It stops the pattern matching the *grep*; it does nothing about
the real interpreters.

## The way that works

Record the process group when you start the server, and kill that group by the id you recorded:

```bash
# start: setsid makes the server its own process group, and $$ inside it is the group id.
# Do not use `$!` -- setsid forks when it is already a group leader, so `$!` can be the parent that exits.
cd /workspace && setsid bash -c 'echo $$ > /tmp/server.pid; exec bash serve.sh' \
    > /tmp/server.log 2>&1 < /dev/null &
# ready = /health 200 AND /v1/models 200, exactly what acceptance waits for. /v1/models alone answers while SGLang
# is still warming up; a measurement started then spends its first seconds (22 s on a 4-GPU MoE) queued.
# /health is for STARTUP only. On SGLang it is a real 1-token generation: under a long prefill it can wait 20 s and
# return 503 on a healthy server. Never kill or restart a busy server because /health failed; ask /v1/models.
until curl -sf http://127.0.0.1:8000/health > /dev/null && curl -sf http://127.0.0.1:8000/v1/models > /dev/null; do sleep 5; done

# stop: the negative PID means "the whole group", so workers die with the parent
kill -TERM -- -"$(cat /tmp/server.pid)"
sleep 3; ss -ltn 'sport = :8000'          # confirm the port is free before starting another
```

If you lose the PID, find the server by the thing only it has — the port it holds:

```bash
ss -ltnp 'sport = :8000'                  # look first; it prints pid=NNNN
kill -TERM -- -NNNN                       # then kill that group
```

One GPU means one server. Stop the running one before starting another, or the next one fails on memory.
After `kill`, give it a few seconds to release CUDA and check with `nvidia-smi` — do not reach for `fuser`
or a name sweep to reclaim VRAM.

## Rules of thumb

- Kill by **recorded PID or process group**, or by the **port**. Never by a name pattern.
- If you must match a pattern, `pgrep -af` it first and read every line. If any of them is `claude`,
  `activity.py`, `run.sh`, or the shell running your command, do not run the kill.
- A pattern specific enough to be safe is a full path plus arguments — never a bare word, and never a word
  that also appears in the command doing the killing.


## A new server is ready only when it is the one answering

A readiness check that passes the moment `/health` answers 200 can be answering for the server you just told to stop:
shutdown takes seconds, a marker file written before it finishes says nothing, and a queue that starts its next stage
on that marker runs its tests against the old configuration. Readiness is two facts, both checked after every restart:

```bash
kill -TERM -- -"$OLD_PGID"; while ss -ltnp "sport = :8000" | grep -q LISTEN; do sleep 1; done   # the port is free
cd /workspace && setsid bash -c 'echo $$ > /tmp/server.pid; exec bash serve.sh' > /tmp/server.log 2>&1 < /dev/null &
until curl -sf localhost:8000/health >/dev/null && curl -sf localhost:8000/v1/models >/dev/null; do sleep 2; done
ss -ltnp "sport = :8000" | grep -q "pid=$(cat /tmp/server.pid)" || pgrep -g "$(cat /tmp/server.pid)" >/dev/null || echo "ANOTHER server owns :8000"
```

The listener behind the port is the new process group, or the run is not measuring what you think. A stage that depends
on the previous one checks its result: the traffic tool exits 2 when its gate fails, so `bash /traffic/*/run.sh && ...`
stops there; a test queue that ignores exit codes will run against a dead server.
