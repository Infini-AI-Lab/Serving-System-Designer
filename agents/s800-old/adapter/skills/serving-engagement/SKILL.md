---
name: serving-engagement
description: "Load before your first change (the harness asks once), and again when a change lands and you need the next move: how to spend a multi-hour budget (time.md), the working contract and the REPORT.md shape (method.md), where the next design comes from (serving-plan's designs.md), the tools on your PATH, and the three rules that decided past outcomes."
---

# Running a serving engagement

cost: about 1.5k tokens to read; nothing to run; time.md and method.md beside it are read once.
skip when: you have read it in this engagement and know your next design and the measurement that tests it.

You have hours, a GPU, one model, one traffic distribution and one SLO. Income is not capped and there is no
target to reach — what you are spending is the clock.

**Read [time.md](time.md) now.** The **serving-plan** skill is already loaded: it is the only place for ideas, facts,
steps and designs, and for how to choose, test and close them; this skill does not restate it. The workflow in your
instructions (CLAUDE.md) says what each stage does, which subagent it starts and which skill it loads: load each one at
its stage, not all at the start.

**What next comes from `designs.md`**, the design catalog beside serving-plan (`{{cli:skills_dir}}serving-plan/designs.md`):
it maps what a measurement shows to the designs that address it, by layer. Open it when a profile or `roofline run` is
filed, and when a run shows no gain.

## The tools, on your PATH

Each lives with the skill that documents it: `explore` (your only planner and record) in serving-plan; `roofline` (what
this machine sustains; `roofline run` reads a run against it), `profile-traffic` (a trace of a repeat run) and `sweep`
(launch variants measured back to back, unattended) in serving-measurement; `kbench` (one kernel at the served shapes) in serving-kernels; `machine` (what the GPU, checkpoint
and engine are) and `workload.py RESULT_DIR` (demand, in-flight concurrency, which gate binds) in serving-fundamentals;
`refs` and `prsearch` (the related projects' code and pull requests) in serving-research. `precision-check` (the server
runs at the task's precision) and `setup-check` (`setup.sh` on a pristine engine) gate the finish.

## The record you owe

`explore` is your only record: what you do (`now`), might do (`idea`), establish (`fact`), see fail (`fail`) and choose
(`log`), and every traffic result. Keep no other plan or notes file. At the end, write `REPORT.md` from the design
manager; it is the deliverable's report, not a notebook. [method.md](method.md) has the contract and the shape that has
worked. Keep each note to one to three sentences (at most 85 words / 600 characters) with a measurement/finding ID or
source path; a hypothesis may say it is unmeasured. State why you chose, revised, completed or rejected a plan; do not write an essay or repeat the underlying measurements. Batch related updates in one Bash call. `explore effort` reports
tool latency and command volume; the tool-time target is 1%, and a budget notice is a reminder to shorten notes and
return to engineering, not a request for another report.

## The three things that decide the outcome

**Spend the budget, and all of it.** The engagement runs to the deadline. Choose designs from `explore next`'s options, on their evidence. Paper
estimates here have been wrong both ways: 7 of 9 too high, and the biggest lever 2–3× too low, so a price is not a
verdict, and a kernel estimate or a literature verdict is not a test of a design. Search on one paired seed (the same command, baseline and change, on the same seed): a change that beats the best by
more than the repeat spread becomes the base, hedged once on the heaviest seed you know, and the finish phase confirms
the finalists; never skip a change because it looks small. A gain that holds across seeds is worth
keeping, and several multiply. Never drop a design because you think it cannot be finished in the time left: build the
smallest part that does real work and measure it. Two engagements stopped with a third of their budget unspent, each
holding a limit measured on a configuration they had since improved.

**A config sprint, then the engine.** Config (flags, memory split, host tier, stock backends and kernel configs, load)
pays first and most, and levels off within a few runs: run it at once as one unattended `sweep` (time.md), and be done
by a fifth of the budget. From the first run on, your own attention is on the engine, where the decision that costs you
lives (`explore map`, `roofline run`): the scheduling and admission policy, the memory split, the batch-building loop,
the attention or decode path, the draft head. You are the lead engineer: build the design on the critical path yourself,
give independent ones to builders, and integrate one change at a time. A path that stopped paying is left for one that
has not been tried: the `reviewer` subagent reads the record after three candidate runs in a row with no gain, and
says so. A flag run tests no cache, scheduler or speculative design; only a run of a changed engine does. Every part of
the model stays at the precision the task gives it. **Expect the engagement to end in something built here, not in a
list of flag values.** What paid and failed in earlier engagements, and the measurement that shows when each applies,
is the first table of serving-specialize; how whole engagements won and lost their hours is one page, `patterns.md`
beside serving-plan (`{{cli:skills_dir}}serving-plan/patterns.md`): read it once now.

**Validate the way you are graded.** Three engagements scored zero for committing a load measured over two
minutes, and one for shipping a configuration whose behaviour tests it never ran. A full-length run at the
load you declare, against a freshly started server, with the tests against that same configuration — or the
number is a guess. The load to declare is the highest that meets the SLO, not the saturated point above it where
throughput looks steady because every request is late. Run the tests right after a traffic window, as acceptance does:
a server that has just been loaded can fail tests an idle one passes. Capture greedy reference outputs before the
first change to numerics, caching or speculation, and diff after each.

Verified against the s800 workflow of 2026-11-07 (284f209).
