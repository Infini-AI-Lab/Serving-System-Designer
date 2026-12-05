# Agent harnesses

One directory per agent, self-contained and swappable: `runner/run.py --agent <name>` runs `agents/<name>` on any
environment task. A harness knows nothing about serving, traffic or tests — only the task interface
([runner/ARCHITECTURE.md](../runner/ARCHITECTURE.md) §2).

| harness | what it is |
|---|---|
| `s800-old` | the inner-loop serving skills, a method in the always-on context, a kernel subagent, one engineer subagent per project, and a finish gate, on Claude Code by default or on Codex or DeepSeek Harness with `--set harness=<name>` ([agents/_lib/cli/](_lib/cli/README.md)) |
| `s800-ssd` | **SSD**, the Serving System Designer: self-contained harness with its inner-loop skills, design manager (`explore`), paired quick checks, adapter (`adapter/`), and Hermit outer loop ([agents/s800-ssd/README.md](s800-ssd/README.md)) |
| `s800-minimal` | the general-guides ablation: loop and drivers with two reference skills and the engagement's rules (anti-hacking, the clock, measured judgement; no method, no memory, no subagents), on the facts brief (`brief = "facts"`) |
| `vanilla` | the goal-only baseline: the model in the same CLI `s800-ssd` runs it on (Claude Code, Codex, or dsh with `--set harness=deepseek`), on the facts brief (the same goal, rules and grading, with coaching removed), and nothing else: no method, skills, subagents, tools or gates. Its hooks only state the clock. Everything that is not the method is held in parity by `check_parity.py` |
| `claude-code` | Claude Code CLI in one print-mode session, routed to any Anthropic-compatible endpoint (default: GLM-5.3 via Fireworks). Hooks keep it working until the deadline |
| `opencode` | opencode CLI (sst/opencode), driven turn by turn: the brief on stdin, then `--continue` with the time left, with backoff when a turn does no work |
| `openhands` | OpenHands CLI headless, driven turn by turn: the brief from a file, then `--resume --last`. Its native `FinishAction` is relayed to `TASK_FINISH_CMD` |
| `oracle` | runs the environment's reference solution (`TASK_ORACLE`) and finishes. No model, no cost: the end-to-end check of a task and of acceptance |
| `nop` | does nothing. The floor: whatever the empty workspace scores |
| `_template` | skeleton to copy when adding a harness (codex, kimi-code, opencode, openhands, ...) |

## The contract

[CONTRACT.md](CONTRACT.md) is the whole of it: a `harness.toml`, a `run.sh`, five obligations. It is deliberately
small, and it says nothing about how your agent should work — it exists so that any agent can be run and graded the
same way, not so that it performs well.

Everything below covers practical patterns that make a harness reliable, none of them required.

## Adding one

1. `cp -r agents/_template agents/<name>` and fill in `harness.toml`. Read
   [CONTRACT.md](CONTRACT.md) first; the rest of this list is advice built on top of it.
2. `install.sh`: install the CLI at a pinned version.
3. `run.sh`: start the agent with the brief as its initial prompt. Prefer **stdin or a file** over the command line,
   so that `pkill -f <pattern>` inside the sandbox cannot match the agent's own process.
4. Decide how the agent keeps working until the deadline and how it declares itself done. Two shapes are shipped:
   - **one long session, blocked from stopping** (`claude-code`): a `Stop` hook checks `TASK_DONE_CMD` and refuses
     until the task is finished or the deadline passes;
   - **a turn loop** (`opencode`): the CLI ends each turn, so `run.sh` re-invokes it with `--continue` plus the time
     left, checks `TASK_DONE_CMD` between turns, and backs off when a turn does no work.

   Pace the loop. A tight loop without backoff wastes tokens on empty turns when the agent has nothing left to do.
5. Check how the agent says "I am done". It may not be a shell command: OpenHands ends a turn with its own
   `FinishAction` carrying a summary, so its harness relays that to `TASK_FINISH_CMD` with the agent's own words.
   Without that translation the loop would nudge a finished agent until the deadline.
6. Check the shell before the GPU. A harness runs under `set -euo pipefail`, and its two riskiest paths are initial
   startup on a fresh sandbox and session restoration on a rebuilt one. `agents/openhands/selftest.sh` drives `run.sh`
   against a stub CLI on the host — no model, no sandbox — and exercises both paths. Copy it when adding a new harness
   so unguarded commands on missing directories cannot exit early under `set -e` and trigger grading on an empty
   workspace.
7. Check it for real: `.venv/bin/python runner/run.py --backend local --env serving --task qwen3.8-27b-fp8-h200nvl0522-agentx-v2 --agent <name> --minutes 20`.
   The runner calls a harness that exits within three minutes with no agent activity a **startup failure**: it logs
   the harness log and skips acceptance instead of grading nothing.
