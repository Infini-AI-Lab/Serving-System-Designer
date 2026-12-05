# Architecture: environments, agents, and the runner

Four parts with three small interfaces between them. An **environment** knows nothing about agents. An **agent
harness** knows nothing about tasks. An **execution backend** knows nothing about either: it only provides a
machine. The **runner** is the only piece that knows all three, and it only uses the interfaces.

```
 ┌──────────────── environment ────────────────┐            ┌─────────────── agent harness ───────────────┐
 │ envs/serving/            the template       │            │ agents/<name>/       one per agent          │
 │   env.py  ── Environment interface ──┐      │            │   harness.toml   config defaults, secrets   │
 │   render.py templates/ runtime/      │      │            │   install.sh     image layer: the agent CLI │
 │ envs/serving/components/ the library │      │            │   run.sh         runs the agent on the task │
 │   traffic/ tests/ models/ hardware/  │      │            │ s800-ssd · s800-old · claude-code · oracle · …  │
 │ envs/serving/tasks/<task>/task.toml  │      │            └──────────────────▲──────────────────────────┘
 │   one model + one hardware +         │      │                               │ Task interface (TASK_* env)
 │   one traffic + N tests + SLO        │      │                               │
 └──────────────────────────────────────┼──────┘                               │
                                        ▼                                      │
                          ┌──────────────────────── runner/ ──────────────────┴──────┐
                          │ image = env image + harness layer → sandbox → write task │
                          │ files → start run.sh → follow & collect → stop at the    │
                          │ deadline → acceptance (env) → artifacts → runs/<run_id>/ │
                          └────────────────────────────┬─────────────────────────────┘
                                                       │ Backend interface (§7)
                          ┌──────────────── backends/ ─▼─────────────────────────────┐
                          │ local    Docker containers on this host, local GPUs      │
                          │ modal    GPU sandboxes in Modal's cloud                  │
                          │ daytona  GPU sandboxes in Daytona's cloud                │
                          └──────────────────────────────────────────────────────────┘
```

```bash
.venv/bin/python runner/run.py --backend local --env serving --task qwen3.8-27b-fp8-h200nvl0522-agentx-v2 --agent s800-ssd
.venv/bin/python runner/run.py --backend local --env serving --task qwen3.8-27b-fp8-h200nvl0522-agentx-v2 --agent oracle   # no model
.venv/bin/python runner/run.py resume <run_id>       # continue an interrupted run
.venv/bin/python runner/run.py accept <run_id>       # re-run acceptance in a fresh sandbox
```

**Surviving preemption.** A GPU sandbox can be preempted (one without a GPU cannot). Recovery has three parts,
each doing what the others cannot:

| mechanism | what it recovers | when |
|---|---|---|
| **filesystem snapshot** (`sb.snapshot()`: a Modal filesystem snapshot, or `docker commit`) | the machine exactly as it was at T — every file, every package, every build | every 2 min, while the agent keeps working |
| **preemption trap** (the sandbox's main process) | `/workspace`, `/engagement`, `$AGENT_LOGS` copied to `/checkpoint`, storage that outlives the machine (a Modal NetworkFileSystem, or a host directory) | on SIGTERM — Modal's interrupt, `docker stop`, or the sandbox timeout — small enough to finish in the grace window |
| **trajectory replay** (`runner/replay.py`) | everything else the agent changed after T — a package installed, a library built, a file written outside those directories | on resume, before the agent restarts |

Replay is sound because of where it starts: the snapshot restores the machine to the state it was in when the agent
ran its **next** command, so re-running that command applies it to the state it was originally applied to. Two kinds
are skipped, neither for safety: measurements (minutes of GPU time whose result files are already restored) and
server starts (they would be orphaned; the agent is told to restart). On three real engagements this replays 7–20
commands and skips 14–41.

Memory and GPU snapshots do not apply: Modal refuses them for GPU sandboxes (*"Memory snapshots do not support GPU
sandboxes"*). GPU memory snapshotting exists, but for Functions, to cut cold starts.

**Without a snapshot.** When periodic snapshots are disabled (`SERVING_ENV_SNAPSHOT_EVERY_S=0`: a commit costs the
run's whole writable layer on a shared disk), a local run rests on two other things. A container stopped by a host
reboot keeps its filesystem: `backend.salvage()` commits it as the run's snapshot, copies the run's directories out of
it, and removes it, so the resume is exact and replays nothing. When nothing survives, the rebuild starts from the task
image with the host's last sync, and replay starts at the end of the **synced** transcript, because the synced files
already hold the effect of every command in it. (Replaying from byte 0, as resume once did, applied 1,191 commands on top
of their own effects, `explore` writes included, with each wait loop allowed 15 minutes, while the run's clock ran.)
The engine tree lies outside the synced paths, so the periodic sync carries `save_engine` every 10 minutes and the
rebuild re-applies it; packages installed elsewhere are lost, and the resume note says so.

A local snapshot copies the container's whole writable layer, so it is refused (`SnapshotWontFit`) when it would leave
the Docker disk under 8 GB: a full disk there takes down every container on the host. A pause that cannot snapshot
stops the container instead (`stop_keeping_filesystem`), which frees the GPU and keeps the machine. Resume first starts
that container again in place (`restart_stopped`), which costs no disk, when the GPUs it was created with are free;
otherwise `salvage` commits it, and resume refuses, rather than rebuild from the task image, until there is room.

A snapshot can also be older than the host's sync: with snapshots off, the one a run has may be hours old. The run's
directories then come from the sync, and the engine from the last engine save when that is newer than the snapshot: the
tree goes back to the save's commit, the save goes on, and if it will not apply the snapshot's own diff goes back. A
shutdown flush (`PREEMPTED`) is used once and set aside, so a later resume cannot put that older copy over newer work.
Pausing a container (`suspend`) stops it cleanly while preserving its filesystem rather than sending SIGTERM to its runner,
which would mark the run interrupted and remove its container.

`resume` reattaches if the sandbox is somehow still alive; otherwise it rebuilds one from the last snapshot, restores
the trap's flush, replays the commands since the snapshot, grants the **budget that was left**, and restarts the
harness with `TASK_RESUMED=1`. The agent gets `/engagement/resume-note.md`: what was replayed, what failed, what was
deliberately skipped, and that nothing is running any more. Each harness continues the agent's own session —
`claude --continue`, `opencode --continue`, `openhands --resume <conversation id>`. `--auto-resume N` (default 2)
does this without a human.

Continuing a session across machines is the part that lies. `openhands --resume --last` looks right and exits 0 on
a rebuilt machine, having found nothing to resume — three turns of an engagement went by before anyone noticed the
agent was answering a prompt it had never been given. Resuming the id on disk works. A harness should therefore
check that a resumed turn actually produced events and fall back to the brief if it did not, rather than trusting
the flag.

## 1. Environment interface (`envs/<env>/env.py`)

An environment is a Python module the runner imports; its tasks live in `envs/<env>/tasks/`.

```python
class Environment:
    def __init__(self, task: str, **overrides): ...     # e.g. task="qwen3.8-27b-fp8-h200nvl0522-agentx-v2", overrides={"minutes": 5}
    sandbox: dict            # {"gpu_type": "L4", "gpus": 1, "cpu": 8, "memory_mb": 32768}  -> backends.Resources
    budget_s: int            # how long the agent works on the task
    def image(self) -> dict: ...                        # the task machine, with no agent in it, AS DATA:
                                                        # {"base": image, "steps": [{"run"|"copy"|"env": ...}]}
                                                        # (backends.ImageSpec). The env imports no backend.
    def task_files(self, run_id: str, start: float) -> dict[str, str]:
        """Files to write into the sandbox before the agent starts (the brief, per-run state, docs)."""
    def task_interface(self) -> dict[str, str]:
        """The TASK_* values the harness receives (paths and commands inside the sandbox)."""
    def acceptance(self) -> dict:
        """{"upload": {remote: local}, "overrides": {remote: local}, "command": [...], "result": path,
        "progress": path (optional), "outputs": dir (optional), "timeout_s": int}: run after the agent is stopped."""
    def acceptance_inputs(self, files_dir) -> dict[str, "Path"]:
        """For acceptance in a fresh sandbox: collected artifacts (laid out like the sandbox under files_dir) to restore first."""
    artifacts: list[str]     # sandbox paths the runner collects
```

The environment owns everything about the task: the machine, the brief, what the agent may use, and how the result is
judged. It never names an agent, and its brief contains nothing agent-specific.

**Template vs task.** `env.py`, `render.py`, `templates/` and `runtime/` are the reusable template — for
`envs/serving`, everything about serving a model and judging it. What varies per task lives in `components/`
(traffic, tests, models, hardware) and is composed by `tasks/<task>/task.toml`: exactly **one traffic** (it defines
the score), **one or more tests** (they gate behaviour), one model, one hardware, an SLO and parameter presets.
Adding a task is a TOML file; adding a component is a directory. See
[envs/serving/ENGAGEMENT.md](../envs/serving/ENGAGEMENT.md) and [envs/serving/DESIGN.md](../envs/serving/DESIGN.md).

## 2. Task interface (what any agent harness receives)

The runner starts the harness's `run.sh` with these environment variables. They are the **only** things a harness may
rely on.

| variable | meaning |
|---|---|
| `TASK_INSTRUCTION` | a file with the brief; the harness gives it to the agent as the initial prompt |
| `TASK_WORKDIR` | directory the agent starts in |
| `TASK_DEADLINE` | unix time at which the runner stops the harness |
| `TASK_CONTEXT` | optional: a short file worth keeping in the agent's persistent context (goal, deadline, commands) |
| `TASK_FINISH_CMD` | optional: the command that declares the task finished; it takes a one-line summary as its last argument (`$TASK_FINISH_CMD "what I delivered"`) |
| `TASK_DONE_CMD` | optional: a command that exits 0 once the task has been declared finished |
| `TASK_ORACLE` | optional: a script producing the environment's reference solution (used by `agents/oracle`) |
| `TASK_RESUMED` | set to `1` when the run was interrupted and rebuilt: the harness should continue the agent's restored session rather than start the brief again |
| `TASK_NOTES_CMD` | optional: a command printing new messages for the agent and marking them read (`envs/serving` does not provide one: the agent works in its native terminal) |
| `AGENT_LOGS` | directory for the harness's transcripts and logs; the runner collects it, and tails `$AGENT_LOGS/activity.log` (one readable line per event, written by the harness) to show progress |
| `AGENT_CONFIG` | JSON: the harness's configuration (defaults from `harness.toml`, overridden on the runner's command line) |
| secrets | as declared in `harness.toml` (e.g. `OPENROUTER_API_KEY`) |

The interface covers the start (instruction, workdir), the end (deadline, finish, done), and a little in between
(context, oracle, notes), and nothing more. A harness can ignore every optional part: the minimal harness is one
command that reads `$TASK_INSTRUCTION`.

## 3. Agent harness (`agents/<name>/`)

One directory per agent, selected by name: `--agent claude-code`. The contract a harness must satisfy is
[agents/CONTRACT.md](../agents/CONTRACT.md); [agents/README.md](../agents/README.md) has the harnesses that
ship and what makes one work well (codex, kimi-code, opencode, openhands, ...).

| file | contract |
|---|---|
| `harness.toml` | `name`, `description`; `[config]` defaults (model, effort, budget...); `[secrets]`: variable → where the runner reads it on the host (a file or a host environment variable) |
| `install.sh` | optional: runs at image build as a layer on top of the environment image (root, network on); installs the agent |
| `run.sh` | runs the agent on the task and exits when the agent is done. It must tolerate being killed (the runner stops its process group at `TASK_DEADLINE`) and write logs under `$AGENT_LOGS` |
| anything else | hooks, prompts, helper scripts: private to the harness |

How an agent is kept working, reminded of time, or recovered from compaction is the harness's business, using that
agent's own mechanisms.

| harness | what it is |
|---|---|
| `s800-ssd` | **SSD** (Serving System Designer): inner-loop domain skills, `explore` design manager, paired quick checks, and asynchronous Hermit outer loop |
| `s800-old` | inner-loop serving skills, subagents, and finish gate without the outer loop |
| `s800-minimal` | guidance ablation: reference skills and engagement rules on the facts brief |
| `vanilla` | unguided baseline on the facts brief in the same CLI (`claude-code` or `deepseek`) |
| `claude-code` | Claude Code CLI, one print-mode session kept alive by a `Stop` hook (below) |
| `opencode` | opencode CLI, driven as a turn loop: brief on stdin, then `--continue` until finished or out of time |
| `openhands` | OpenHands CLI headless, a turn loop over `--resume <id>`; its native FinishAction is relayed to `TASK_FINISH_CMD`; `selftest.sh` checks the fresh and resumed first turns without a sandbox |
| `oracle` | runs `TASK_ORACLE`, the environment's reference solution, then `TASK_FINISH_CMD`. No model: the end-to-end check of a task and of acceptance |
| `nop` | does nothing: the floor an environment scores with an untouched workspace |
| `_template` | skeleton to copy |

### `agents/claude-code/`

- **Launch:** `run.sh` runs one `claude -p --output-format stream-json --verbose --permission-mode bypassPermissions
  --effort <effort>` (plus `--max-budget-usd <budget>` when positive). The prompt comes from `$TASK_INSTRUCTION` on **stdin**, never on a
  command line. The transcript is teed to `$AGENT_LOGS/transcript.jsonl`.
- **Model routing:** `ANTHROPIC_BASE_URL` (default `https://api.fireworks.ai/inference` with `accounts/fireworks/models/glm-5p3`, or `https://api.anthropic.com` / `https://openrouter.ai/api` via `--set`), the resolved API key as `ANTHROPIC_API_KEY`, and
  every model alias set to the configured model.
- **Persistent context:** `$TASK_CONTEXT` is installed as `$CLAUDE_CONFIG_DIR/CLAUDE.md` (user memory, which survives
  compaction). `CLAUDE_CONFIG_DIR` lives under `$AGENT_LOGS`.
- **Hooks** (`hooks.py`, written into `--settings`):
  - `Stop`: if `TASK_DONE_CMD` succeeds or the deadline has passed, allow the stop. Otherwise **block the stop**,
    with the time left (and `TASK_NOTES_CMD` output where an environment provides one) as the reason. The agent
    keeps working in the same session (verified with GLM-5.3 in print mode).
  - `PostToolUse`: relay time checkpoints (every hour; 60, 30, 15 and 5 minutes left), and any notes, as
    `additionalContext` (verified visible to the model).
  - `SessionStart` (matcher `compact`): re-orient: time left, re-read `$TASK_INSTRUCTION` and your own notes.

## 4. Runner (`runner/run.py`)

```bash
.venv/bin/python runner/run.py --env serving --task qwen3.8-27b-fp8-h200nvl0522-agentx-v2 --agent s800-ssd \
    [--backend local|modal|daytona] [--minutes 600] [--accept none|full] [--set model=claude-sonnet-5-5 --set effort=max]
.venv/bin/python runner/run.py accept <run_id>        # acceptance of a finished run, in a fresh sandbox (--backend to move it)
.venv/bin/python runner/run.py resume <run_id>        # continue an interrupted or preempted run with remaining budget
```

1. **Resolve:** import the environment, read `harness.toml`, merge `--set` overrides, and read the secrets on the host.
2. **Image:** `env.image()` + `install.sh` + the harness folder at `/opt/agent`, still as a description; the backend
   builds it (Modal caches layers; `local` tags the build by the description's content hash and reuses it).
3. **Sandbox:** `backend.create(image, resources=env.sandbox, secrets=...)`, timeout = budget + acceptance + margin.
   The backend's name and where it ran (host, GPUs) go into `run.json`; `resume` and `accept` reuse that backend.
4. **Start:** write `env.task_files()`, then start `run.sh` detached (own session; pid recorded) with the task interface
   variables. The agent keeps running if the host disconnects.
5. **Follow:** every 30–60 s:
   - print new agent activity (tool calls, text) from `$AGENT_LOGS`;
   - sync `$AGENT_LOGS` and `env.artifacts` to `runs/<run_id>/`;
   - check whether `run.sh` is alive.
6. **Stop:** at `TASK_DEADLINE`, or as soon as `run.sh` exits, stop its process group (SIGTERM, grace, SIGKILL).
7. **Acceptance** (unless `--accept none`): upload `env.acceptance()["upload"]` and its overrides, run its command
   detached, poll its progress file, and fetch the result. `run.py accept <run_id>` does the same later in a fresh
   sandbox, after writing `env.task_files()` and restoring `env.acceptance_inputs()` from the run's collected files.
8. **Finish:** a final sync writes `runs/<run_id>/run.json` (env, task, agent config without secrets, times, exit
   reason, acceptance result), then the sandbox is terminated.

A run id is `<task>_<model>_<YYYYmmdd-HHMMSS>` (`runner/run_names.py`; the model without its provider path). What kind
of run it is goes in run.json's `tag` (empty for a graded evolve; smoke, continuous, gate, hermit, ...), not in the name.
Finished runs are moved to `runs/archive/<run_id>/` under the same id; the tools that read records look in both.

```
runs/<run_id>/
  run.json                 what ran, when, why it ended, liveness summary, and acceptance result
  files/agent-logs/        $AGENT_LOGS (transcript.jsonl, activity.log, hermit/, session files)
  files/workspace/         /workspace (serve.sh, setup.sh, system.json, explore/, patches/)
  files/engagement/        /engagement (instruction.md, finish snapshot, acceptance/result.json)
  checkpoints/             periodic engine diffs and shutdown flushes
  outcome/                 links to the delivered workspace and evolved adapter
  acceptance-<timestamp>/  standalone re-grading outputs from `run.py accept`
```

## 5. The serving environment behind the interface

**A task is its dataset entry.** `Environment(task)` pulls the task's directory from the dataset
(`envs/serving/task_store.py`) and resolves everything from it: recipe, engine pin (model revision, launch command,
hardware, image digest), traffic, tests, grader, notes. The repo's `tasks/` and `components/` are build-time inputs
to `tools/task_build.py` only, so two tasks share no live configuration. The entry's revision is recorded in
`run.json` (`task_source`); a local build or an offline copy runs only when explicitly allowed, and says so.

| interface item | `envs/serving` implementation |
|---|---|
| `image()` | engine base image + the task's model + a venv per plugin + `/traffic`, `/tests` (the task's components, dev seed) + `/ref` + the `finish` command |
| `task_files()` | `/engagement/instruction.md` (the FDE brief), `/engagement/context.md`, `/engagement/engagement.json` (task, start, deadline), `/engagement/oracle.sh`, `/ref/README.md`, `/ref/CONTRACT.md`, `/ref/launch.sh` |
| `TASK_WORKDIR` | `/workspace` |
| `TASK_FINISH_CMD` | `finish -m` |
| `TASK_DONE_CMD` | `finish --check` (exit 0 after the agent ran `finish -m "..."`) |
| `TASK_ORACLE` | `/engagement/oracle.sh`: stock engine at the baseline load |
| `TASK_NOTES_CMD` | not provided: the agent works in its native terminal, so there are no background tools to report on |
| `acceptance()` | upload pristine `traffic/`, `tests/`, the task entry's `grader/` overrides and the grader runtime to `/grader`; run `/grader/runtime/accept.py` (stop leftovers, restore the `finish` snapshot, run the pipeline with the evaluation seed) |
| `artifacts` | `/engagement` (brief, `finish` snapshot and summary, acceptance output), `/workspace` |

Environment-side design (the FDE stance, the brief, `finish`, acceptance) is in
[envs/serving/ENGAGEMENT.md](../envs/serving/ENGAGEMENT.md); the plugin formats and scoring are in
[envs/serving/DESIGN.md](../envs/serving/DESIGN.md).

### Design principle: native tools

The agent works through its own native tools, such as a terminal and file editing, which give it the most room to
perform. The environment adds exactly one command, `finish`, and the infrastructure behind it:
- the snapshot of the deliverable;
- `TASK_DONE_CMD`;
- acceptance.

Everything an engineer needs to measure its work is ordinary: the traffic and tests are shell scripts, and the brief
gives the exact commands.

## 6. Rules that keep the separation

- **The environment never mentions an agent.** The brief says "you", tools are shell commands, and notes are plain
  text behind `TASK_NOTES_CMD`.
- **The harness never reads task files except through the `TASK_*` variables.** There are no serving concepts in
  `agents/`.
- **The runner knows only the two interfaces.** It never parses a brief or an agent transcript beyond showing
  progress.
- **Acceptance does not involve the harness.** The runner stops the agent first, and the environment judges the result.
- **The runner knows no platform.** Every sandbox operation goes through `backends/`; "the machine is gone" is one
  exception whatever the platform.
- **Swapping is a flag:** `--agent <other>`, `--task <other>`, `--env <other>`, or `--backend <other>`.

## 7. Execution backend interface (`backends/`)

Where the task machine runs. The runner, `envs/serving/tools/reference_run.py` and `ui/reference.py` all get sandboxes
here and nowhere else.

```python
class Backend:
    name: str
    def create(self, image, *, resources, timeout_s, entrypoint, env=None, secrets=None, run_id, purpose) -> Sandbox
    def attach(self, sandbox_id) -> Sandbox | None        # for resume: the sandbox if it still exists
    def build(self, image) -> None                        # optional: build once before parallel sandboxes
    def release_snapshots(self, run_id) -> None           # optional: a finished run's resume snapshots

class Sandbox:
    id: str
    meta: dict                                            # recorded in run.json: backend, host, GPUs
    def exec(self, cmd, *, timeout=600, stdin=None, stream=None) -> ExecResult   # (returncode, stdout, stderr)
    def alive(self) -> bool
    def terminate(self) -> None
    def snapshot(self) -> str                             # an image reference create() accepts
```

`image` is an `ImageSpec` description (or a snapshot reference). "The machine went away" — Modal's preemption
messages, a container that exited — is folded into **one** exception, `SandboxGone`, raised from `exec` and
`snapshot`; the runner's whole recovery path keys on it. Secrets reach the process environment without passing
through a command line or a log.

| | `modal` (default) | `local` | `daytona` |
|---|---|---|---|
| image | `modal.Image` from the description | generated Dockerfile, `docker build`, tagged by content digest | single-layer squashed image built on first sandbox creation and cached 24 h |
| GPU | Modal's `gpu=` string | free local GPUs chosen by **UUID** / index (CDI); refused unless they match the task's GPU | Daytona GPU sandbox (`H200`, `H100`, `B300`, `RTX-PRO-6000`, ...) |
| `/checkpoint` | NetworkFileSystem | a host directory (`~/.cache/serving-env/checkpoints`) | Daytona volume scoped to the run |
| secrets | `modal.Secret` | a mode-600 `--env-file`, deleted once the container starts | sandbox environment variables |
| timeout | Modal's | `timeout` around the main process; `tini` as PID 1 | Daytona sandbox timeout + process `timeout` |
| snapshot | filesystem snapshot | `docker commit` (newest two kept per run; all released when the run is done) | workspace/engine checkpoint sync + volume |
| attach | `Sandbox.from_id` | `docker inspect` | `daytona.get` |

**The GPU refusal is deliberate.** Every reference number a task grades against was measured on the task's GPU, so
a reward earned on another card is not comparable with any of them. `SERVING_ENV_ALLOW_GPU_MISMATCH=1` overrides it
for developing a harness or the backend, and the mismatch is written into `run.json` beside the reward. Other knobs:
`SERVING_ENV_SNAPSHOT_EVERY_S` (seconds between filesystem snapshots, default 120; 0 turns them off where the disk
cannot hold them, and `resume` then rebuilds from the task image), `SERVING_ENV_BACKEND` (default backend), `SERVING_ENV_LOCAL_GPUS` (restrict to these GPUs),
`SERVING_ENV_CONTAINER_CLI` (a docker-compatible CLI). `python3 backends/selftest.py [--live]` checks both.

Adding a backend is one module implementing those two classes and one line in `backends/__init__.py`.
