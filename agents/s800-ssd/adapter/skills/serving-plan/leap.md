# Leaps: a larger redesign, built beside the steps

Engine work in steps takes the largest loss, builds the smallest change against it, and keeps the change when it beats the
stack's top. That climbs fast and it stops at the nearest hill: a design whose parts gain nothing until they run
together loses its first run and is dropped, or is never started. A **leap** is that kind of design: a scheduler
rebuilt around this traffic, a decode step specialised to this model, a cache with another layout, a path that
replaces a stock one instead of tuning it.

A leap does not replace the steps. The two run at once, because they need different things:

| | steps | one leap |
|---|---|---|
| what | one change against the stack's top | a redesign in named parts |
| who | you for the one on the critical path, builders for the independent ones | you: it needs the whole picture and one mind |
| where | `/ref/sglang`, a patch at a time | its worktree (`explore worktree P<k>`), behind one switch |
| the GPU | every traffic run | none until its parts run together (checks on the CPU, or in a GPU window) |
| judged | each run, against the top | once, whole, against the top; a run before that is a milestone |
| if it fails | the next step | the stack the steps built is still the deliverable |

## When to start one

Start a leap when the evidence shows the hill is the problem, not the next step on it:

- the largest loss in the newest money map is how the engine is built, and no flag or single function removes it
  (`roofline run` shows the gap between what the top does and what the machine sustains);
- or steps have stopped paying: two or three changed engines in a row set no new best, and the reviewer says so;
- or every open design is a neighbour of the stack's top.

It is a step, not a leap, when a stock flag covers it or one function changes it. Late in the engagement, build a
leap's first part and run it as a step: `explore leap` cuts a box that would run into the finish phase.

## How a leap lands

1. **Name the loss and its number.** Which loss, in which run, what share of request time, and what the leap makes it.
   That is the `--why`. A leap that cannot name the number it removes is not ready.
2. **Find how it was built elsewhere before designing it** (`refs grep`; `prior-art` where no outer loop runs): a structure another engine
   already runs lands more often than one invented here.
3. **The skeleton first.** The thinnest path through the new design that serves one request end to end and correctly
   (`parity-check`), however slowly. It is part 1, and nothing else of the leap is written before it runs. Aim to have
   it running in the first third of the box.
4. **Two to five parts (`explore leap` asks at least two), each ending on a check that needs no traffic run:** its `ARMED:` line, `parity-check` on
   fixed prompts, the project's own test, a step time at the served shapes in a GPU window. Record each with
   `explore leap P<k> --done N --evidence "..."`.
5. **One switch, off by default.** An environment variable or flag selects the new path; the old path is untouched, so
   the stack's top keeps serving and stays the deliverable. When the leap lands the switch is folded into the default
   launch; when it does not, the code leaves with it.
6. **Commit each part in the worktree.** A part that breaks the skeleton is reverted to the last commit, not debugged
   for an hour.
7. **Steps keep the GPU meanwhile:** the sweep, load steps and builders' patches. You are writing the leap during
   their traffic runs, not waiting on them.
8. **Keep to the box.** At half the box with no skeleton running, cut the skeleton smaller. When the box is spent,
   judge what runs; more time takes a reason from what the done parts showed (`explore leap P<k> --hours N --why ...`).
9. **The run that judges it.** Rebase the leap's worktree on the engine as it serves now (the stack's top), capture
   it as a patch the way CLAUDE.md says, relaunch, `parity-check
   --against <top>`, then one full-window run on the stack's seed at the top's load, and one load step after it: a faster
   engine often pays only at the next load. If it falls short, read its money map: when the loss it named fell and
   another rose, that is its next part, not a rejection.
10. **When it lands it is the new top.** Steps resume from it; rebase what builders hold.

## What goes wrong

| what | the measurement that shows it | instead |
|---|---|---|
| a leap that is a pile of steps | each part was run on traffic and judged alone | parts end on checks; one run judges the whole |
| no skeleton | several parts written, no request ever served by the new path | part 1 is the skeleton, and it runs before part 2 is begun |
| the leap took the GPU | traffic runs spent on milestones while steps waited | milestones on the CPU or in a GPU window; the steps keep the traffic runs |
| a box extended without progress | more time asked twice with no new part done | judge what runs; close it, or keep the part that paid as a step |
| judged at the old load only | one run at the top's load, inside the repeat spread | the load step after it, and its money map |
| the stack's top broken by it | the old path no longer starts with the switch off | one switch, the old path untouched until the leap lands |
