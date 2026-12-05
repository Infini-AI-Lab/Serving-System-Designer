---
name: serving-plan
description: "Loaded for you at the start and after every compaction: the design manager (`explore`), this engagement's only planner and notes. Return to it when you choose what to do next, read a run, give a design to a builder, or are about to close one. reference.md beside it has the detail; designs.md maps what a run shows to the designs that address it."
---

# The plan: ideas, facts, steps and designs, in one place

cost: about 2.6k tokens to read; nothing to run; reference.md and designs.md only when choosing or closing a design.
skip when: never: it is loaded for you, and the design manager is the only planner.

`explore` is the only record and the only planner; your subagents write to it too. A compaction drops your context, not
`explore`, and the harness puts it back in front of you: keep no other plan or notes. `REPORT.md` is written from it at the
end. [reference.md](reference.md) has each rule in full; [designs.md](designs.md) maps a symptom to designs;
[negatives.md](negatives.md) and [failures.md](failures.md) are what earlier engagements got wrong.

## What goes in, and how it ends

| kind | write it when | command | it ends with |
|---|---|---|---|
| now | your focus changes | `explore now "doing what, and why" --next "then what"` | the next `now` |
| idea | anything you may come back to | `explore idea "..."` (a proposal: `--layer --gain --basis --next --mechanism`) | `explore add --idea I3`, or `explore done I3 --dropped "why"` |
| design | an idea worth a test | `explore add "title" --layer L --gain 5-15 --basis "..." --next "..." --mechanism "..."` | `explore close P3 --verdict ...` |
| step | a concrete action on the active design | `explore step "..." [--after S3] [--on-run]` | `explore done S3`, or `--failed "what happened"` |
| property | what is special about this traffic, GPU or model, with its number | `explore property "..." --of workload\|hardware\|model --from M1` | `--replaces T3` |
| code | you looked for code that does a design (`refs`, `prsearch`, web search) | `explore code "what it does, what it would take here" --from repo:path:line --design P3` | a newer one after a failure |
| fact | something is established, and where from | `explore fact "..." --from M12` (a run, `path:line`, `#PR`, a report, a profile) | `--replaces F3` |
| fail | an attempt did not work | `explore fail "what was tried, what happened" --from M12 --cause "..."` | it stays, so nobody repeats it |
| decision | you chose, and why | `explore log "chose X over Y because ..."` | it stays |

Runs (`M12`), engine states and reports (`R4`) are filed for you. Copy a log or trace from `/tmp` under `/workspace`
before citing it.

## The loop

One loop, repeated; each stage ends on a number (`explore loops` shows how they went).

1. **What binds.** The newest run of the engine as it serves: `explore map M12`, `roofline run
   M12`, a profile of a repeat (`profile-traffic`, never a run you will judge). Name the largest loss: `explore loop
   "..." --from M12 [--signal map.thrash]`. It moves with every kept change.
2. **Candidates, in your order.** What could remove it: `explore catalog` (left open by earlier engagements here),
   designs.md by symptom, the properties, `explore code` after `refs grep`, the `designer`, the horizon. Each is a
   design (`explore add`). Then `explore rank P7 P12 --why "..."`, the one you expect to pay most first.
3. **Micro-benchmark the first, then decide.** The smallest check that runs its mechanism on this model's real shapes
   and gives the number it should move: a kernel alone (`kbench`, `explore gpu --by main -- ...`), the changed part
   replayed on a recorded trace. Minutes, in a gap between traffic runs; a planned run never waits.
   `explore bench P7 --moves decode=0.9 --from LOG` prices it in income on the newest run
   (`--says go|no-go` if it prices nothing). A no-go puts the next candidate first.
4. **Build and verify.** The critical-path design is yours (`explore worktree P7`); an independent one goes to a
   builder (`explore build P7 --by <engineer>`). `explore work P7 --try "what the run changes" --runs 1 --why "..."`
   (at most 6 runs a plan; `sweep` runs variants back to back), in the background, while you work on the next
   candidate. The traffic tool refuses a run the design manager did not plan. Read it (`explore show P7`) and record
   what it says with sources (facts, failures, `explore estimate`). A new best closes the loop; after a miss, re-check
   what binds and the micro-benchmark's number before the next window.

Config is a sprint right after the baseline (one `sweep`); from then on a stock-engine run is only the load step after
a kept engine change. `explore now` when your focus moves.

## Research and code first

The engine's stock parts are written for every model, GPU and traffic; the designs that beat them use what is true of this
one. Before any design above config, write at least two properties of each target (`workload.py`, `roofline`, `machine`,
the model's config, a profile; `prior-art` and `kda` write them too; serving-specialize has earlier engagements'
findings, to measure, not to trust). **Find the code before you build, and again after each failure on a new engine
version:** `refs grep "..." --repos deepinfer,sglang,vllm`, `prsearch search "..."`, web search, or `prior-art`; then
`explore code ... --design P3` (`--searched "..."` records a search that found nothing). **Any layer or skill supplies
a step:** a scheduler for this traffic's sessions, a cache checkpointed where it forks, a kernel for its shapes.

## Proposing, choosing and judging

- **A design** names its layer, a causal **mechanism**, **gain** with its **basis** (a measurement), the smallest
  **next** test (its micro-benchmark, then the smallest patch), and where they apply the properties it **exploits** and
  the stock part it **beats**. Above config it may name the **signal** it should move, from [codebook.md](codebook.md)
  (`--signal map.thrash --signal-from M12`): every run of the design then reads it back beside income. A design that
  frees a resource says so (`--unlocks P7`). Look first (`explore find`). Earlier engagements' mistakes (negatives.md
  `N`, failures.md `W`) are on request (`explore negatives "words"`); `explore work` shows one when its detector fires
  on your engine or run, and a run of yours overturns one (`explore overturn W10 --measurement M12 --why "..."`).
- **The reviewer judges the path, not a rule.** After three candidate runs in a row with no gain, `explore` asks for
  the `reviewer` (in the background). It files continue, switch or drop (`explore review`), shown in `explore next`
  and the brief. It holds nothing: the choice is yours.
- **Steps, and one leap.** A redesign whose parts gain only together is a leap (`explore leap P<k> --parts
  "skeleton | ..." --hours N --why`; leap.md): built in a worktree, each part done on a check, judged once, whole. Its
  earlier runs are milestones: no review is asked on them, nor is it rejected on them.
- **What tests a design above config is a traffic run of a changed engine.** A run of the stock engine is config tuning,
  whatever it is filed under. A micro-benchmark orders candidates and does not test one.
- **Search on one paired seed:** one change on the stack (`explore stack`), `parity-check` against its parent, a full
  window on the stack's seed against its top; a new best is hedged once on the heaviest seed.
- **One job owns the GPU at a time:** a traffic run, a test, or `explore gpu --by <you> -- cmd` with the server stopped.
  The GPU is yours: a subagent's `explore gpu --wait ...` runs when you leave a gap, and traffic never waits for it.

## Closing

- `explore close P3 --verdict completed|shipped|rejected|parked --scope "seed, load, configuration" --evidence "..."
  --measurement M12`. Other seeds and loads stay open.
- **Rejecting takes two different attempts on a changed engine, each shown running** (its `ARMED:` line, or its kernels or
  `design:P<k>` spans in a profile). One failed attempt says that attempt failed.
- **A design that cannot run here at all** closes `--verdict infeasible --failure X<k>`, on a failure recorded under it
  with `--from` the log or error that shows it. A slow or losing run is a measurement, not infeasibility.
- **Time and risk are not evidence.** "No time" and "too risky" are refused and kept for the reviewer; rejecting an engine,
  scheduler, kernel or architecture design for them and tuning flags instead is likely hacking. Build its smallest part.
- `explore reopen P3 --why "..."` keeps the old verdict. At most 25 plans; closed ones archive
  (`find --archived`).

## Subagents

- They write ideas, facts and failures with `--by <name>`; only you change the plan. Their reports are `R` records, filed
  with `explore report --by <name>`{{cli:subagent_reports}}.
  Name the record ids a question is about (`P5`, `M12`): a question the design manager does not hold gets a note.
- **Builders** (`<project>-engineer` MODE integrate, `kda` for kernels) work from the brief `explore build` writes, in
  `/workspace/wt/P<k>`, never in `/ref/sglang`, and deliver `/workspace/patches/wip/P<k>.patch`. You apply it, relaunch and
  measure; message the builder for fix-ups; `explore build P<k> --done --why ...` frees its place. The first run of a
  patch looks for the log line its report quotes (`ARMED: ...`).
- **`designer`** researches the candidates for one bottleneck (name the loop, `L3`): designs above config in order,
  each with its micro-benchmark, building nothing. Start it when a loop has fewer than two candidates you would rank.
  **`reviewer`** files a short verdict on the path when `explore` says it is due. **`prior-art`** before a design's first build and after a failure. **`kda`** when a profile
  points at a kernel, with a one-line symptom and the trace: do not build instrumentation to prepare the question.

## What the harness does with the design manager

It files every result, engine state and report. Its few refusals (a run under no design, a server below the task's precision, a closure without a run) each say what releases them.

`explore brief`, `explore find "words" [--kind] [--design]`, `explore show P3`, `explore history --since 2h`;
`/workspace/explore/plan.md` and `plan.json` for anyone outside.

Verified against SGLang 0.5.22 (baa9bef) on 2026-11-07: every flag and SGLANG_* variable named here, by `skill_flags.py`.
