---
name: serving-system-evolution
description: Reference material for implementing or debugging an LLM serving system when protocol correctness, workload-specific performance, scheduling, KV state, or GPU execution is relevant. Use this skill when the question is about the server itself, and not about the task's own rules, which the brief states.
---

# Serving-system evolution

Use this skill as a reference, not as a required workflow. The brief, the contract and the delivered traffic and tests
define the engagement. They take precedence over generic serving advice.

How you organise the work is your call. Nothing in this skill requires a particular architecture, file layout,
implementation language, testing order, measurement cadence, or note-taking system.

## Read the engagement from its sources

- `/engagement/instruction.md` states the objective, the SLO, the time budget and the exact acceptance commands.
- `/ref/CONTRACT.md` is the interface `serve.sh` must implement.
- `/ref/README.md` and `/ref/baseline.jsonl` hold the reference engine's measurements.
- `/traffic/<name>/` and `/tests/<name>/` are the runnable development copies of what acceptance runs.

A shorter traffic run (`DURATION_S`) can be useful as a diagnostic, but it is not evidence about the full window. Use
the duration, seeds and SLO from the engagement, and the load your `system.json` declares; do not substitute generic
values from this skill.

## Questions that may help

These are diagnostic prompts, not a checklist or an order of work:

- Does the server implement the exact request, response, streaming, usage, and stop contracts exercised by the task?
- Is a discrepancy caused by the candidate, its input, the evaluator setup, or an artifact from a different attempt?
- Which part of the representative workload is on the critical path: prefill, decode, host scheduling, memory
  management, communication, or admission?
- Is state ownership clear enough to prevent one request, batch, or cache slot from corrupting another?
- Does an optimization preserve the task-declared correctness rule and the work represented by each request?
- What small experiment would distinguish the competing explanations for the observed result?

Choose whichever questions fit the evidence. A task may be served correctly by many different architectures.

## Correctness

The tests name the shipping gate. Exact token or logit parity can be a useful local diagnostic for a supposedly
semantics-preserving change, but it becomes a shipping gate only when the task says so.

Check the externally visible behaviour the task actually consumes: output text, streaming text, finish reasons, token
accounting, request isolation, and failures. Do not replace the task's correctness rule with a stricter generic rule
from this skill.

## Measurement and profiling

Use the delivered traffic and tests for claims about the task. Short requests, component benchmarks, and profilers can
help explain a result or reject an idea cheaply; they do not replace the full workload.

`nsys` is useful for locating time across kernels and host activity; `ncu` is useful for examining one kernel. These
are options rather than a required implementation path. Select them only when they answer a question raised by the
workload or a profile, and check that they exist on this machine.

When comparing artifacts, confirm that they belong to the current candidate and completed successfully before
interpreting missing or partial metrics.
