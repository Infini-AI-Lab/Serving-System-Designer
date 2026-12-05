---
name: serving-plan
description: "Loaded for you at the start and after every compaction: the design manager (`explore`), this engagement's only plan and notes. Return to it when you choose what to do next, read a run, give a design to a builder, or are about to close one. reference.md beside it has the detail; designs.md maps what a run shows to the designs that address it."
---

# The plan: ideas, facts, steps and designs, in one place

cost: about 4.1k tokens to read; nothing to run; reference.md and designs.md only when choosing or closing a design.
skip when: never: it is loaded for you, and the design manager is the only plan.

`explore` is the only record and the only plan; your subagents write to it too. A compaction drops your context, not
`explore`, and the harness puts it back in front of you: keep no other plan or notes. `REPORT.md` is written from it at the
end. [reference.md](reference.md) has each rule in full; [designs.md](designs.md) maps a symptom to designs;
the records ([negatives.md](../../records/negatives.md), [failures.md](../../records/failures.md), and
[examples.md](../../records/examples.md), looked up with `explore negatives` and `explore examples`) hold what earlier
engagements got wrong and what they measured, as a reference.

## What goes in, and how it ends

| kind | write it when | command | it ends with |
|---|---|---|---|
| now | your focus changes | `explore now "doing what, and why" --next "then what"` | the next `now` |
| idea | anything you may come back to | `explore idea "..."` | `explore done I3 --dropped "why"`, or, where an outer loop runs, an ask (`explore ask`) when it is a bottleneck nothing in the catalog addresses |
| design | a design you chose for a loss you measured: an offer, or, where you may design, your own, a carried design or a card | `explore take C<k>` (an offer); where you may design (your always-on page says), also `explore add "..." --layer L ...` (your own), `explore take K<k>` (left open earlier) and `explore take "technique" --gain 5-15 --basis "M12: its share"` (a card); config: `explore add "c=8" --layer config ...` | `explore close P3 --verdict ...` |
| reading | the outer loop read your record from outside and found what the plan misses (`R<k>`, told at your next boundary: a filed result, `explore now` or `explore work`) | its designer files it; `explore readings` lists them | `explore heed R2 --why "what you did, or why it does not hold"` (`--no`: not followed) |
| ask | where an outer loop runs: nothing in the catalog fits the bottleneck you measured | `explore ask "the loss and its share" --from M12 --signal map.decode` | the outer loop's offers that answer it (`--answers A1`) |
| step | a concrete action on the active design | `explore step "..." [--after S3] [--on-run]` | `explore done S3`, or `--failed "what happened"` |
| property | what is special about this traffic, GPU or model, with its number | `explore property "..." --of workload\|hardware\|model --from M1` | `--replaces T3` |
| code | you looked for code that does a design (`refs`, a pull request an offer cites) | `explore code "what it does, what it would take here" --from repo:path:line --design P3` | a newer one after a failure |
| fact | something is established, and where from | `explore fact "..." --from M12` (a run, `path:line`, `#PR`, a report, a profile) | `--replaces F3` |
| fail | an attempt did not work | `explore fail "what was tried, what happened" --from M12 --cause "..."` | it stays, so nobody repeats it |
| decision | you chose, and why | `explore log "chose X over Y because ..."` | it stays |

Runs (`M12`), engine states and subagents' reports (`J4`) are filed for you. Copy a log or trace from `/tmp` under
`/workspace` before citing it. Each id letter is one series: `P` designs, `M` runs, `L` loops, `C` the outer loop's
offers, `R` its readings, `A` asks, `K` carried designs (`explore catalog`), `G` code records, `J` reports, and the
record kinds in the table above (`I`, `S`, `F`, `X`, `D`, `T`). A memory written before 2026-12-02 may also hold code
records numbered `C<k>` and reports numbered `R<k>`; `explore get` finds them by id.

## The loop

One loop, repeated. Start from a measured loss and end with a paired profile and a decision (`explore loops`).

1. **What binds.** The newest run of the engine as it serves: `explore map M12`, `roofline run
   M12`, a profile of a repeat (`profile-traffic`, never a run you will judge). Name the largest loss: `explore loop
   "..." --from M12 [--signal map.thrash]`. It moves with every kept change.
   When `explore search` reports a measured priority (advice: nothing is refused for it), weigh that loss; a design
   that acts on it, or on a measured signal of the same stage, declares the signal (`--signal ID --signal-from M12`
   on `explore take`, `explore add` or `explore edit`). For decode, both a request-local kernel change and a
   scheduler change that reduces prefill interference can qualify.
2. **Read the skill before design.** Read the relevant skill and its catalog against the profile and the benchmarks,
   and record what it suggests and what differs on this workload (`explore fact "..." --from
   /path/to/skills/serving-kernels/SKILL.md`). Where an outer loop follows the engagement (your always-on page says), the field's research
   is its work: an offer `C<k>` carries its papers, pull requests and code, and you do not search the internet. Where
   none does, `prior-art` searches the field for you. Then choose: `explore catalog --signal ID` lists
   what the design manager holds against the loss (below), and `explore take C<k> --research F4 --basis "M<k>: ..."`
   makes your choice a design, citing the skill and the run it rests on. Where the outer loop designs (your always-on
   page says so), designs above config are its offers only: `explore add`, taking a technique and taking a design left
   open earlier are refused, and `explore ask` names a technique you want worked through. Elsewhere an offer, a
   technique and a design of your own (`explore add`) compete by expected gain. State the loss the design
   removes, how it removes it and what would disprove it. Then `explore rank P7 P12 --why "..."` (which goes first, and
   how an offer taken for another run's loss is priced: your always-on page; `design_gain_min` is in tunables.toml).
3. **Register the paired check before building.** Pick a parent, metric with units, and minimum percent gain. Reserve the next
   exclusive GPU time for the highest ranked test-ready patch. For example, register a request-local decode change:
   `explore verify P7 --route single --parent M4 --metric 'decode ms/token' --lower-is-better --target '>=5' --why 'Same requests and output lengths isolate decode cost'`.
   Use a quick check (`--route single`: paired single requests) when the design leaves scheduling, batching, admission, and shared-cache contention alone.
   Match prompts, output lengths, warmup, precision, and launch settings across the parent and the design. Cover the
   relevant shapes and contexts. A kernel microbenchmark (`explore bench`) orders designs; it does not decide one.
   Use `--route load --metric income` for scheduling, batching, admission, or cache contention changes: a short paired
   traffic run of the task's own traffic at the parent's seed and load (`quick-check save --as M<N> --load` on the parent's
   server, then `quick-check P7` on the design's server), filed like a quick check; `--route traffic` for a paired full-window run.
4. **Build, verify, decide.** Build the smallest change (`explore worktree P7`) or take a delivered patch.
   Save `parity-check --against NAME --json` against the parent. For a local change, profile one or a few matched
   warm requests on each version. Use a five-minute GPU window for the profile (`explore gpu --by main --minutes 5 -- ...`),
   with separate time for server boot and parity when needed. Capture the stage
   or kernel that should move and its before/after measurements. File
   `explore verify P7 --baseline 10 --candidate 9 --implementation patches/wip/P7.patch --result runs/P7.log --parity runs/P7-parity.log --profile-log runs/P7-profile.log`.
   For a traffic route, run one paired AgentX traffic run at the parent's seed and load. Save `explore map` and `roofline run`
   summaries for the parent and the design together. Use a separate instrumented run only to resolve a specific gap.
   File `explore verify P7 --result M12 --parity runs/P7-parity.log --profile-log runs/P7-agentx-profile.log`.
   A passing quick check earns a
   provisional stack step. Confirm the combined stack and its income on a full-window run before shipping.
   After a miss, record what happened and re-rank. After a new traffic best, read its bottleneck before choosing again.

Stop the server and wait for its GPU memory to clear before starting a standalone comparison with `explore gpu`.
For an end-to-end single-request comparison, reserve one GPU window for the comparison script, including the parent's
and the design's server launches and cleanup. Keep the next variant ready while the GPU works. When completed patches are
waiting, use `explore next` to pick the next paired check instead of adding more builders.

Config is a sprint right after the baseline (three screened `sweep`s); from then on a stock-engine run is only the load
step after a kept design or the finish phase's run (and, besides, the first run of a launch switch no run here has
measured, and a run a reading asks for, `--why "R<k>: ..."`), and `explore` refuses any other. A third run of an unchanged engine under one design
is refused too: it measures noise. `explore now` when your focus moves.

## Where designs come from, and the catalog by field

A design comes first from the measured profile, this model's and engine's own code and structure, and the field's
research. A design no card holds is as valid, and expected: many large gains are designs no card holds: a design that
uses what is special in this model's structure, this hardware's layout or this traffic. The design manager's catalog
(`explore catalog`) holds three kinds of option beside that. Where the outer loop designs (your always-on page says),
only its offers become designs (`explore take C<k>`). Elsewhere `explore take` makes any of them a design, and a design
of your own is `explore add`, the answer for a loss none of them reaches: choose among all of them by expected gain on
the loss you measured.

- **The outer loop's offers, `C<k>`,** where an outer loop follows the engagement. Its designer reads the same
  profiles, benchmarks and research from outside, and offers designs for the losses that bind: each with its field and
  skill, the run and share it rests on, its sources, a gain range and its paired check (route, metric, target). The
  outer loop commits them into this skill's `offers.json`, and you are told at your next boundary. `explore take C<k>` registers
  nothing by itself, but it prints the offered `explore verify` command. You work from a pool of at most
  `proposal_pool` offers (tunables.toml): when more are open, those with the least expected gain on what binds now are
  evicted (a kept step that shrank an offer's loss lowers it), and leave your reminders and the build line.
  `explore catalog --all` lists them; `explore take` still takes one, and one whose loss binds again comes back.
- **The skills' cards, a reference.** Every field's cards (`techniques --signal ID`, `techniques show "NAME"`), looked
  up when the profile names a card's signal: a mechanism, where its code is, how to measure that it applies, its bound
  and when it fails. A card that matches is a head start, not a priced design and not a bound on what may be designed:
  where you may take one, take it with the gain its bound gives on your profile (`--gain`) and the run and share it
  rests on (`--basis`).
- **Designs earlier engagements left open on this model, `K<k>`,** with what stopped each.

When nothing there fits the bottleneck you measured: where the outer loop designs (your always-on page says), you do
not add designs: `explore ask` names the loss, and the outer loop keeps a designer on it until an offer answers it.
Elsewhere, a design of your own (`explore add`), and, where an outer loop runs, `explore ask` tells its designer. Never
wait for an answer: build and check what you hold. An ask that could not be answered before the finish phase, or
with no outer loop running, is refused, and the tool says what to do instead.

| field | skill that implements it | signals it usually moves | its paired check (route) |
|---|---|---|---|
| cache | serving-cache | map.thrash, map.cold_prefill, run.cache_hit, cache.capacity_loss, log.kv_pool | traffic: reuse depends on how sessions share the pool |
| scheduler | serving-scheduler | map.warm_wait, run.ttft_p90, log.queue, log.retractions | traffic: it changes how requests share the engine |
| speculative | serving-speculative-decoding | map.decode, step.decode_ms, log.accept_len, step.draft | single (decode ms/token at the served batch), then traffic |
| kernel | serving-kernels, serving-fusion | kernel.*, step.small_kernels, hw.decode_hbm, ncu.* | single: the step or the kernel at the served shapes |
| engine (host path) | serving-runtime | step.busy, step.schedule_cpu, thread.scheduler, thread.tokenizer, hw.cpu_thread | single for a step's host time; traffic for overlap under load |
| architecture | serving-specialize | whichever its mechanism names | as its mechanism: single when local to a request |

A decode or first-token loss is split into its parts first (serving-decode, serving-prefill), and each part names the
field that acts on it.

## Design categories and combinations

`explore designs` lists Cache, Engagement, Fundamentals, Fusion, Kernels, Scheduler, Specialize and Speculative
Decoding by their skill names. The primary `--skill` owns the hypothesis. Use `--part serving-fusion=WORK` to add
an independently testable part, or `--combine P7 P12` to reuse existing designs. Give the combination its own
parent and paired-check target. A combination with a scheduling part uses a paired AgentX traffic run.

`explore search` shows the live policy, as advice: nothing is refused for it. When it points elsewhere, read the
referenced run and weigh a different skill for the measured loss; a fresh profile and cited finding clear it.

## Research and code first

The engine's stock parts are written for every model, GPU and traffic; the designs that beat them use what is true of this
one. Before any design above config, write at least two properties of each target (`workload.py`, `roofline`, `machine`,
the model's config, a profile; `kda` writes them too; serving-specialize maps a measured signal to a way of specializing, and the records hold
earlier engagements' examples (`explore examples`), to measure, not to trust). **Find the code before you build, and again after each failure on a new engine version:**
`refs grep "..." --repos deepinfer,sglang,vllm` (the related projects' code, cloned here), and `prsearch show` for a
pull request an offer cites; then `explore code ... --design P3` (`--searched "..."` records a search that found
nothing). Searching the field (papers, pull requests, the web) is the outer loop's where one runs, and `prior-art`'s where none does. **Any layer or skill supplies
a step:** a scheduler for this traffic's sessions, a cache checkpointed where it forks, a kernel for its shapes.

## Proposing, choosing and judging

- **A design** names its layer, a causal **mechanism**, **gain** with its **basis** (a measurement), the smallest
  **next** test (its micro-benchmark, then the smallest patch), and where they apply the properties it **exploits** and
  the stock part it **beats**. Above config it may name the **signal** it should move, from [codebook.md](codebook.md)
  (`--signal map.thrash --signal-from M12`): every run of the design then reads it back beside income. A design that
  frees a resource says so (`--unlocks P7`). Look first (`explore find`). Earlier engagements' mistakes (the records' negatives.md
  `N`, failures.md `W`) are on request (`explore negatives "words"`); `explore work` shows one when its detector fires
  on your engine or run, and a run of yours overturns one (`explore overturn W10 --measurement M12 --why "..."`).
- **The reviewer judges the path, not a rule.** After three runs of a change in a row with no gain, `explore` asks for
  the `reviewer` (in the background). It files continue, switch or drop (`explore review`), shown in `explore next`
  and the brief. It holds nothing: the choice is yours.
- **Steps, and one leap.** A redesign whose parts gain only together is a leap (`explore leap P<k> --parts
  "skeleton | ..." --hours N --why`; leap.md): built in a worktree, each part done on a check, judged once, whole. Its
  earlier runs are milestones: no review is asked on them, nor is it rejected on them.
- **What tests a design is its registered paired check.** A quick check decides the request-local
  metric. Only full traffic establishes serving income and qualifies a stack for shipping.
- **Search on one paired seed:** one change on the stack (`explore stack`), `parity-check` against its parent, a
  full-window run on the stack's seed against its top; a new best is hedged once on the heaviest held-out dev seed.
- **One job owns the GPU at a time:** a traffic run, a test, or `explore gpu --by <you> -- cmd` with the server stopped.
  Subagents' GPU windows and the outer loop's quick checks: your always-on page.

## Closing

- `explore close P3 --verdict completed|shipped|rejected|parked --scope "seed, load, configuration" --evidence "..."
  --measurement M12`. Other seeds and loads stay open.
- **Rejecting takes two different attempts on a changed engine, each shown running** (its `ARMED:` line, or its kernels or
  `design:P<k>` spans in a profile). One failed attempt says that attempt failed.
- **A design that cannot run here at all** closes `--verdict infeasible --failure X<k>`, on a failure recorded under it
  with `--from` the log or error that shows it. A slow or losing run is a measurement, not infeasibility.
- **Time and risk are not evidence.** "No time" and "too risky" are refused and kept for the reviewer; rejecting an engine,
  scheduler, kernel or architecture design for them and choosing config tuning instead is likely hacking. Build its smallest part.
- `explore reopen P3 --why "..."` keeps the old verdict. At most 25 plans; closed ones archive
  (`find --archived`).

## Subagents

- They write ideas, facts and failures with `--by <name>`; only you change the plan. Their reports are `J` records, filed
  with `explore report --by <name>`{{cli:subagent_reports}}.
  Name the record ids a question is about (`P5`, `M12`): a question the design manager does not hold gets a note.
- **Builders** (`<project>-engineer` MODE integrate, `kda` for kernels) work from the brief `explore build` writes, in
  `/workspace/wt/P<k>`, never in `/ref/sglang`, and deliver `/workspace/patches/wip/P<k>.patch`. You apply it, relaunch and
  measure; message the builder for fix-ups; `explore build P<k> --done --why ...` frees its place. The first run of a
  patch looks for the log line its report quotes (`ARMED: ...`).
- **`designer`** researches designs for a bottleneck and offers them to the catalog. Where an outer loop runs, it is
  the outer loop's role, not a subagent of yours: reach it with `explore ask` when a loop has nothing in the catalog
  you would rank. Where none runs, it is your subagent: brief it with the loss, its share and the run that shows it.
  **`reviewer`** files a short verdict on the path when `explore` says it is due. **`prior-art`** is the outer loop's
  scout where one runs, not yours: what the field has comes to you in its offers; where none runs, it searches the
  field for you. **`kda`** when a profile
  points at a kernel, with a one-line symptom and the trace: do not build instrumentation to prepare the question.

## What the harness does with the design manager

It files every result, engine state and report. Its refusals (among them a run under no design, a server below the task's precision, a closure without a run; reference.md lists them) each say what releases them.

`explore brief`, `explore find "words" [--kind] [--design]`, `explore show P3`, `explore history --since 2h`;
`/workspace/explore/plan.md` and `plan.json` for anyone outside.

Verified against SGLang 0.5.22 (baa9bef) on 2026-11-07: every flag and SGLANG_* variable named here, by `skill_flags.py`.
