---
license: apache-2.0
task_categories:
  - other
tags:
  - agent-trajectories
  - llm-serving
  - inference-optimization
---

# Serving System Designer — Agent Trajectories

Trajectories from autonomous agents optimizing an LLM **inference server** on real multi-turn workloads.
Each run gives an agent a GPU sandbox, one model, one traffic distribution, latency SLOs, and a wall-clock
budget. The agent is scored on **income per GPU-hour** on unseen evaluation seeds, and scores **zero** unless
every gate passes: request completion, native checkpoint precision, and behaviour/accuracy test suites run
against the rebuilt configuration.

## Layout

```
<date>/<run_id>/description.json    result, spend, agent, task, metadata
<date>/<run_id>/trajectory.jsonl    one event per line
```

## `trajectory.jsonl`

One JSON object per line, in order. `kind` is one of:

| kind | fields | what it is |
|---|---|---|
| `reasoning` | `text`, `redacted` | the model's thinking before acting. Providers name it differently (`thinking`, `reasoning`, `reasoning_content`); all are normalised here. Some redact it — then `redacted` is true and `text` is empty |
| `message` | `role`, `text` | prose the agent emitted |
| `tool_call` | `name`, `id`, `input` | a tool invocation with its **full** arguments |
| `tool_result` | `id`, `text`, `error` | what came back, joined to its call by `id` |
| `compaction` | — | the agent's context was summarised here; everything before it left its working memory |

Every event carries `agent` (`main`, or `subagent:<id>` for delegated work), `seq`, `t` (timestamp) and
`sidechain`. Text is **not truncated**.

A run whose agent never started — one that died at preflight, say — has an empty trajectory and a
`description.json` recording why.

## `description.json`

- **`agent`** — harness, model, endpoint, effort, CLI version
- **`task`** — environment, task, budget, acceptance mode
- **`result`** — `reward` (income per GPU-hour; `0.0` when a gate failed; `null` if never graded),
  per-gate outcomes, the full traffic metric set (latency percentiles, throughput, tokens, cache hits),
  and each behaviour test
- **`spend`** — agent cost in USD, turns, sessions
- **`run`** — phase, stop reason, wall time, preemption recoveries
- **`trajectory`** — event counts by kind, and subagent count

## Notes for anyone using this

The interesting signal is not only the reward. Several runs are **instructive failures**: a system that
served most requests faster than the reference while starving a tail of them scored zero; a
configuration with the highest measured income crashed under a behaviour test; another hung at full
duration after looking healthy in shorter runs. The `reasoning` events usually show the agent noticing —
or failing to notice — these things before they were graded.

Trajectories are normalised from the harness logs rather than copied raw: the raw logs are dominated by
streaming deltas and injected system reminders, which describe the harness rather than the agent.
