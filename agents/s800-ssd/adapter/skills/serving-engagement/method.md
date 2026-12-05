# How to work: designs, evidence, promotion

Adapted from NVlabs' **Kernel Design Agents** (https://github.com/NVlabs/kda), whose discipline for agent-driven
kernel work transfers almost unchanged to serving work: define the contract before starting, iterate in small steps,
verify after each meaningful change, and record what was tried well enough that someone else could pick the winner
for themselves.

## The task contract, before anything runs

Put it in the design manager first, with `explore log` (see serving-plan):

- **Objective** — the one number you are moving, and its current value.
- **Constraints** — the gates that must keep passing. Do **not** pick a margin here. You have not measured the
  run-to-run spread yet, and a number invented before the first measurement becomes a rule you obey later without
  rechecking: an invented margin held back as a cushion
  gives away the income inside it, and is later cited as proof that no income is left (records: `explore examples margin`). Write down how you will
  *derive* the margin instead — repeat the committed load on a freshly started server and take the observed
  spread — and fill the number in once you have it. Spread sizes only this margin; it is never a threshold for judging a change. Recompute it whenever the configuration changes: a margin
  measured against an earlier build is not a fact about the one you ship.
- **Validation command** — the exact command that decides whether a design is better. Not a shorter version of
  it: the same command, parent and change, tried on one paired seed and, if it wins, hedged once on the heaviest held-out dev seed; the finish phase confirms what ships. If you cannot write this line,
  you are not ready to change anything.
- **Promotion criteria** — what makes a configuration become the deliverable. Decide this before you have a design
  you are fond of.

## The workspace

```
/workspace/
  serve.sh  system.json  REPORT.md  setup.sh    the deliverable
  explore/                                       the design manager: the only record of ideas, plans and designs
  profile/                                       traces and ncu reports, kept
  runs/                                          raw result.json from every measurement
  patches/                                       engine changes, as patches, re-applied by setup.sh
```

`explore/` is the important one: the design manager, your only plan. You do not write most of it: every traffic `result.json`
on the machine is filed with its seed, load, window length, income, the server that produced it, its paired change, a money map
and that run's hardware counters. What you add is the judgement, and the plan comes first (the first line below is a
design of your own; where the outer loop designs, as your always-on page says, the design comes from an offer instead,
`explore take C<k>`, and the rest is the same):

```bash
explore add "lane-aware admission" --layer scheduler --gain 5-15 \
    --basis "cold prefill 18% of request time" --next "cap cold prefills at 2 on seed 2"
explore work P9 --try "cap of 2 cold prefills" --runs 3 --why "largest untested upside" --ready "it survives a full window"
bash /traffic/<name>/run.sh                        # refused unless the design manager planned it
explore fact "cap of 2 starves warm requests: warm wait 9% to 21%" --from M13
explore fail "cap of 2 cold prefills: starves warm requests" --from M13
explore work P9 --try "cap of 4, warm requests exempt" --runs 1 --why "X2: the cap of 2 starved warm requests"
```

One failed attempt says that attempt failed, so the design stays open and the next attempt differs. Rejecting or
parking it takes two different attempts on a changed engine, each on a paired seed, with its path shown running in at
least one of them, and the closure covers only its scope; other seeds and loads stay open. See serving-plan.

Config tuning goes the same way: it is one design among the others, and each flag change is a planned attempt at it.
A sprint variant's note names the lever, the measurement that chose its value and the number that moved, e.g. "running
cap 24 to 32: queue at the cap in 17% of decode lines with KV usage 0.4 (M1, config_sprint.py); income +x%, TTFT p90
unchanged (M4)". A variant that did not move its number closes that value at that load, not the lever: the next engine
change moves the knee and the pools, and the lever is read again (`config_sprint.py` on the new run).

### Why this is required rather than encouraged

Your context is compacted repeatedly in a long engagement, and what you remember of hour two by hour nine is a
summary of a summary. The design manager is the only thing that survives intact, so it is where the work is managed, not
paperwork. The test of an entry is whether you, reading it cold after a compaction, could avoid
repeating the work.

That makes the useless entry easy to recognise. "Tried v5, worse" tells your future self nothing: worse on which
metric, by how much, and why. e.g. "v5: chunked prefill <size> — tpot p90 <before>→<after> ms at the same load, so prefill is
starving decode; failed at this attempt, on the search seed" says what happened and where, and another way in stays open. A failure
with its reason is worth more than a success without one, because it stops you spending hour eight on what failed in
hour three.

Two rules make it worth keeping:

1. **Nothing is "tried" without a measurement.** A change you did not measure is a change you did not make.
2. **Write the verdict, its scope and the reason, including for failures.** They stop you re-testing the same attempt in
   hour six, and they are what a report is made of.

## Small iterations

Change one thing. Measure. Decide. The temptation in a long engagement is to stack four changes and measure once,
which is faster right up to the moment something regresses and you cannot say which change did it.

When a change requires several edits to be testable at all — a new kernel, a new engine path — get it *correct*
first with performance ignored, record that it is correct, and only then optimize it. A fast wrong kernel and a slow
right one are not equally far from done.

## Promotion

A configuration becomes the deliverable when it has:

- a **full-window** traffic run at the load you would declare, against a **freshly started** server;
- every behaviour test run against **that same configuration**, not an earlier one;
- margin on the binding gate, written down;
- a closed design in `explore` saying why it beat the incumbent.

Promote by updating `serve.sh` and `system.json` together, and keep the previous deliverable as
`versions/serve_vN.sh` so a regression is one copy away from being undone: a copy to roll back to, never one to launch.
Measure what ships by starting `serve.sh` itself, never a copy: copies drift from it, and a comparison against
a copy measures the drift. To try a variant on exactly the shipped base, end the launch line in `serve.sh` with
`${SERVE_EXTRA_ARGS:-}` (acceptance leaves it unset) and start `SERVE_EXTRA_ARGS='--flag value' bash serve.sh`. A versioned configuration recovers from a bad
turn in minutes; one overwritten in place can take an hour to rebuild.

## What to leave behind

`REPORT.md` is for the customer's engineers, and the standard is that someone who was not here can tell **what was
tried, what passed validation, and why the final configuration was chosen**. Write it at the end from the design manager
(`explore brief`, `explore find`); if the design manager is honest, the report is mostly transcription. Keep no separate notes.
