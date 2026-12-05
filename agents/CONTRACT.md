# The agent harness contract

A harness is a directory that teaches the runner how to drive one agent. Satisfy this contract and
`runner/run.py --agent <name>` will run your agent on any environment task, collect its work, and grade it the same
way as every other agent.

**This contract is about being runnable and comparable, not about being good.** Nothing here tells you how to prompt
your agent, how to structure its loop, or how to make it perform. Those are yours. What the contract fixes is the
boundary: what the runner hands you, what it needs back, and the few obligations without which a run cannot be
scored or compared at all.

## 1. Layout

```
agents/<name>/
  harness.toml     required    what the runner needs to know to load you
  run.sh           required    runs the agent on the task
  install.sh       optional    a layer on the environment image (root, network on); skip it if nothing to install
  anything else    optional    prompts, hooks, helpers: private to you
```

`harness.toml`:

```toml
name = "my-agent"
description = "one line, shown when the runner starts"

[config]                       # defaults; callers override with --set key=value, exposed via AGENT_CONFIG
model = "..."

[secrets]                      # variable inside the sandbox = where the runner reads it on the host
AGENT_API_KEY = { file = "~/.my_api_key", env = "MY_API_KEY" }
```

Secrets never appear in the image or in a command line: the runner reads them on the host and passes them to the
sandbox as environment variables. The `env` source is tried first, then `file`.

**One variable, several providers.** Give a list instead of a table when the same variable is served by different
endpoints. The entry whose `match_base_url` appears in the run's configured `base_url` wins, so switching
provider with `--set` picks up the matching key and nothing else changes; an entry with no `match_base_url` is
the fallback.

```toml
[secrets]
AGENT_API_KEY = [
    { match_base_url = "openrouter.ai", env = "OPENROUTER_API_KEY", file = "~/.openrouter_api_key" },
    { match_base_url = "fireworks.ai",  env = "FIREWORKS_API_KEY",  file = "~/.fireworks_api_key" },
    { env = "AGENT_API_KEY" },
]
```

Selection depends on the run's config, so a **resumed** run resolves its secrets against its own recorded
config — including `--set` overrides — rather than the harness defaults. A run started against one provider
comes back on that provider.

## 2. What the runner gives `run.sh`

Always:

| variable | meaning |
|---|---|
| `TASK_INSTRUCTION` | path to a file holding the brief. This is the goal; give it to the agent as its initial prompt |
| `TASK_WORKDIR` | the directory the agent works in. What is here at the end is the deliverable |
| `TASK_DEADLINE` | unix time at which the runner stops you |
| `AGENT_LOGS` | a directory that is yours: logs, transcripts, session state. Collected with the run |
| `AGENT_CONFIG` | your `[config]` table as JSON, with `--set` overrides applied |

Sometimes, depending on the environment — use them if they help, ignore them if not:

| variable | meaning |
|---|---|
| `TASK_CONTEXT` | a short file worth keeping in the agent's persistent context (`AGENTS.md`, `CLAUDE.md`, ...) |
| `TASK_DONE_CMD` | exits 0 once the task has been declared finished |
| `TASK_FINISH_CMD` | declares the task finished; takes a one-line summary as its last argument |
| `TASK_ORACLE` | a script producing the environment's reference solution (used by `agents/oracle`) |
| `TASK_RESUMED` | set to `1` when the machine was preempted and rebuilt, and `$AGENT_LOGS` was restored |

The runner also promises: `run.sh` starts as a session leader with the network up and root in the sandbox; at
`TASK_DEADLINE` it stops your whole process group; and on preemption it may rebuild the machine and start `run.sh`
again with `TASK_RESUMED=1`.

## 3. What you must do

1. **Start the agent on `TASK_INSTRUCTION`, in `TASK_WORKDIR`.** The brief is the whole goal; the runner adds nothing
   to it.
2. **Do not mistake your CLI exiting for the task being over.** The engagement ends when the agent declares itself
   finished (`TASK_DONE_CMD` succeeds) or when `TASK_DEADLINE` passes — not when a process happens to return. While
   both are false, start the agent again.

   This is about telling two things apart, not about spending the budget. **An agent is free to finish whenever it
   judges there is nothing left worth doing**: it declares that, your harness stops, and the run is graded on what
   it delivered — finishing in one hour of eight is a complete, compliant engagement. What the rule forbids is
   *silence* standing in for that decision, because a dropped connection, a crashed CLI and a satisfied agent all
   look identical from outside. Treating process exit as task completion risks grading an incomplete workspace when a
   network error or crash terminates the CLI mid-run.

   Whether an agent *should* use its whole budget is a question for the environment's brief, which is what talks to
   the agent about what is worth its time. The contract has no opinion.
3. **Exit when you are done, and die when you are killed.** Return from `run.sh` once the task is finished or the
   deadline has passed, and leave nothing behind that survives a `SIGTERM` to your process group. If you stop early
   because there is genuinely nothing left to do, say so through `TASK_FINISH_CMD` first: that is what distinguishes
   a finished engagement from a harness that crashed on its first line, and the runner treats the two differently.
4. **Keep your own files out of `TASK_WORKDIR`.** Session stores, caches, transcripts and logs go under
   `$AGENT_LOGS`. Whatever is in the workdir is graded as the agent's deliverable.
5. **Never put the task text on a command line.** Pass the brief on stdin or by file path. An agent that runs
   `pkill -f <pattern>` inside the sandbox can otherwise match your own process and end its own engagement.

That is the whole contract. A harness that does these five things runs and grades correctly, however it works
inside.

## 4. What you may do

- **Write `$AGENT_LOGS/activity.log`**, one readable line per event (`tool bash: ...`, `agent: ...`). The runner
  tails it and shows it as progress, and uses it to tell a working session from an idle one. Without it the run is
  silent but valid — the runner never parses an agent's own format, so this file is the only progress it can show.
- **Handle `TASK_RESUMED=1`** by continuing the restored conversation instead of replaying the brief. Skip it and a
  resumed run simply starts the agent fresh with the time that is left: correct, but it loses what the agent knew.
- **Relay your agent's own "I am done" to `TASK_FINISH_CMD`.** Not every agent says it with a shell command;
  OpenHands ends a turn with a `FinishAction`, and its harness forwards that with the agent's own words.
- **Ship a `selftest.sh`** that drives `run.sh` against a stub CLI, with no model and no sandbox, so shell startup and
  resume paths are verified offline before spending GPU time.

## 5. Shared helpers (optional)

The tedious half of meeting this contract is the same for every harness, so it is written once in
[`_lib/harness.sh`](_lib/harness.sh). Sourcing it is optional and changes nothing about what you must do:

```bash
source "$HERE/../_lib/harness.sh"
harness_init                              # check the task interface, create $AGENT_LOGS/prompts
PROMPT="$(prompt_initial)"                # the brief
while :; do
  run_your_agent < "$PROMPT"
  done_yet && { hlog "declared finished"; break; }
  [ "$(left)" -le 60 ] && break
  PROMPT="$(prompt_restart)"              # or prompt_resume / prompt_nudge
done
```

It gives you `cfg`, `left`, `left_min`, `done_yet`, `tools_so_far`, `context`, `hlog`, and four prompt builders —
`prompt_initial`, `prompt_resume` (the machine was rebuilt), `prompt_restart` (your session ended, the engagement
did not), `prompt_nudge` (between turns). Each writes its text to **`$AGENT_LOGS/prompts/`** and echoes the path.

That last detail is the point of sharing them: every agent's prompts end up in the same place, in the same words,
so a finished run shows exactly what the agent was told, and two agents can be compared on how they responded rather
than on how differently their harnesses phrased the nudge. The runner ships `agents/_lib` into the image next to
your harness, so the relative path is the same in the sandbox as in the repository.

## 6. Checking your harness

```bash
runner/run.py --env serving --task qwen3.8-27b-fp8-h200nvl0522-agentx-v2 --agent <name> --minutes 20
```

The runner will tell you if you broke rule 2 in the most common way: a harness that exits within three minutes
without the agent doing anything, and without the task being declared finished, is reported as a **startup failure**
and acceptance is skipped rather than grading an empty workspace.

`agents/nop` (does nothing) and `agents/oracle` (runs the environment's reference solution, no model) are the two
ends of the range, and are the cheapest way to see what a correct harness looks like.
