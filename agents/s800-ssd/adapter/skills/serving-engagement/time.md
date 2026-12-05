# The budget is the resource

You are given hours, and income is not capped. There is no target to reach, no list to complete, and no threshold
at which the work is done — there is only how much you got out of the time.

**The budget is end-to-end wall-clock time.** It is not agent time or GPU time, and nothing pauses it: thinking, builds, server
starts, traffic runs, subagents, waiting and a lost machine all spend it. A run needs nothing from you while it runs, so
never sit and wait for one. The failure mode here is not running out of ideas; it is **stopping while ideas remain**,
holding a load never tried past and a profile read as a verdict.

## The shape of the budget

| phase | share of the budget | the GPU | you |
|---|---|---|---|
| 1 orient | about half an hour | the reference launch at the reference load, one full-window run | the traffic generator, `machine`, the launch; then `workload.py`, `roofline run`, `explore map` on that run; a valid deliverable |
| 2 config sprint | until four full-window runs (more only while the last one paid, at most six; each variant screened first), 90 min of a 12-hour engagement, or a design above config has run | three screened `sweep`s, unattended, each from the best so far (on more than one GPU, the parallel layout first): the starting set in serving-engagement, the load among it | already on the engine: the code path of the largest loss, the first design and its first part, the first builders |
| 3 engine work | most of the budget | one change at a time on the stack's seed against its top; one load step after each kept design | profile, locate what binds at the next load step, find its code, build the smallest part that runs, integrate; one leap beside the steps when they stop paying |
| 4 finish phase (the harness starts it at the clock time `explore budget` gives, and says so in your tool results) | as long as the finish work measures here, never more than an hour: one full-window run with its restart, the behaviour tests as timed in this engagement unless they passed on what ships already, and five minutes; about half an hour | what ships, once, on a fresh `serve.sh` on a dev seed the search never used; the behaviour tests, unless they passed on it already | `setup-check`, `REPORT.md`, `finish` |

**The config sprint is short on purpose.** Config pays first and most, and then levels off within a few runs, so it is
run at once, back to back, and finished (how, and what `explore` takes after it: your always-on page).

## Running the config sprint

The sprint's input is the orient run: its server log and its filed result. Build the variant list from them, not from
values that worked elsewhere:

```bash
S=skills/serving-engagement/scripts
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits -lms 1000 > mem.csv &  # during M1
python3 $S/config_sprint.py --log "$SERVER_LOG" --result "$RESULT_DIR" --mem-csv mem.csv   # after M1 is filed
```

Its `read` section names the levers whose measurement says they bind, with a candidate value each. Each variant
restarts the server and the boot is paid per variant, so the variants go in three sweeps, those of serving-engagement's
"The sprint's starting set", each from the best so far, and within each the levers that bind first:

1. **Memory** (memory fraction, then the state pool split and size): they decide how much load fits at all. At the
   orient load.
2. **Admission and load** (running cap with the load, schedule policy, the recurrent-state cache strategy). The load
   ladder is part of it: double the load until income falls or a tail breaks, then the midpoint (`c=N` changes no
   launch, so it costs no boot). The load is part of every configuration; a lever measured only at the orient load is
   half measured.
3. **The step** (chunk size or an interleave flag, the attention backend or one that `kbench` shortlisted, prefill
   graphs, the decode graph list): read on both tails (`run.ttft_p90`, `run.decode_p10`) of the same run.

`sweep` screens three variants or more on a short window each and runs the best one whole, so the sprint costs about
an hour of GPU. Fold what paid into `serve.sh` (one launch line, no switches), and give the engine the GPU. The levers come
back once after each kept design, but only as the load step that follows it: a faster engine moves the knee,
the pool use and the batch sizes the graph list must cover, so read `config_sprint.py` on that run before choosing the
next load.

**The boot is part of the price.** The boot log times each phase (`config_sprint.py` prints them: weights, kernel
autotune, graph capture, warmup to ready). Boot minutes x variants is GPU time no variant measures; when the boot is a
large share of a full-window run, keep caches that survive a restart in the same container (the kernel autotune cache is on
by default) and capture only the graph sizes the traffic reaches.

**Steps find the nearest hill; one leap looks past it.** When the largest loss is how the engine is built, or two or
three changed engines in a row set no new best, start a leap (`explore leap`, serving-plan's leap.md): a larger
redesign you build in its worktree, in parts that each end on a check, while steps and builders keep the GPU. It is
judged once, when its parts run together. Start it while there is room for its box before the finish phase.

Validation is once
per configuration (flags, engine, load) and belongs in the finish phase: a
repeat of a counted run on the same seed measures noise and tests no design. When the list runs out, profile again (`roofline run`, and `profile-traffic` on a repeat run, once per engine and launch)
and take the step `explore next` opens with: a design for the largest loss (an offer in the catalog, or, where you may
design, one from the profile and the engine's code or a skill's card that matches it), or, where an outer loop runs,
an `explore ask`.

## Never idle while the GPU is working

A full-window traffic run takes the acceptance window the brief gives, plus the server start; the behaviour tests are longer.
That time is spent whether or not you use it. Start a traffic run with your Bash tool's background mode
(run_in_background{{cli:background_job}}), so a notice says when it ends, or queue several with `sweep`, which needs no
waiting at all. Only the server goes under setsid.

While it runs you are the engineer: read the code path of the loss that binds, write the next change (in a worktree:
`explore worktree P<k>`), read the last trace, answer a builder. A wait that lasts a whole run is a run's worth of your
work not done.

## When a lever stalls, change levers, not projects

A lever stalls when its recent changes stop moving the number (the reviewer says so when it sees it). That is information: the binding
constraint has moved, or it was never where you thought. Profile again and take `explore next`: it names what binds
now. Stalling is also the moment to read the **serving-research** skill — somebody has probably met this wall.

## A plateau is an empty build line

When the best has not moved for a while, look at `explore line` before you look for a new direction. A plateau is
often a line that ran dry, not a search that aimed wrong: `explore line` shows it as no open design behind the one
being built and nobody building (records: `explore examples plateau --layer process`). What keeps a line moving:

- **Builders working beside you.** One design is yours, on the critical path; every other open design above config can
  be someone else's (`explore build P<k> --by <engineer>`: a worktree, a brief and the background call). Minutes you
  wait with nobody building while a design waits are the loss the harness's accounts call `unbuilt`. The harness's policy (`build`) may keep places
  filled for you; a patch from either waits in `patches/wip/` until you run it.
- **Second tries.** A design that lost while one of its parts paid (`explore postmortem M<k>`: the part-by-part
  attribution of the change) lost to a defect, and the fix is usually small: the part that regressed, behind the part
  that paid. `explore line` lists such designs with the command that starts the fix. Retry once with the defect named;
  a design that loses twice with nothing paying is done.
- **The designer's refill, before the list is empty.** `designer` researches designs for one bottleneck and offers
  them; it takes most of an hour. Ask for it (`explore ask` where an outer loop runs it; the `designer` subagent where
  none does) when the line is down to its last open design, not when nothing is left, so the GPU has a design to run
  when the current one is measured.

Measure it: `explore line` (who is building, what waits for a GPU window, which open designs nobody is building, which
lost designs hold a paying part) and `explore tally` (designs and engine runs by layer, the designer's last visit).

## Keep a deliverable valid at every moment

`serve.sh` and `system.json` should describe a system that passes, from the first hour onward. Then time can end at
any point — a preemption, a deadline, a mistake — and you still have something. Improve in place; keep the previous
configuration as `versions/serve_vN.sh` so a regression costs one copy to undo, and launch only `serve.sh`
(a variant through `SERVE_EXTRA_ARGS`; method.md). With a valid deliverable behind you, trying the risky thing costs
nothing but time, and time is what you were given. An attempt that is not finished stays out of the deliverable.

## Finishing

When the finish phase opens, and what is engine work until it does: your always-on page.

**Almost every limit you will measure belongs to your configuration, not to the hardware.** A profile that names a
dominant term has not found a wall; it has told you where the next hours go. A term that dominates a step (say the
draft head's LM head in each verify round) is a target, not a verdict: shrink it (for that one, restrict the draft to
frequent tokens, exact because the target verifies the full vocabulary), then commit more load (records: `explore
examples --signal step.draft`).

So test the claim before you make it. With hours on the clock, "I am done" usually means one of:

- *I stopped measuring.* You have a load you never tried to exceed. Try it.
- *I mistook my configuration's limit for the machine's.* Take the largest term in your own profile and ask what would have to be
  true to halve it. If the answer is a change you have not tried, you are not at a limit.
- *I stopped looking.* Profile again and take `explore next`: it has an answer you have not asked for since the last
  change landed.
- *I am avoiding a risk.* The next idea is a rewrite, a kernel or an engine patch, and shipping what works feels safer.
  With a valid deliverable behind you, it is safe; an engine patch is the next rung, not a failure of the configuration.

If the clock ends with work undone, say in `REPORT.md` what you would have run next and what each run of a changed
engine showed; a price or an estimate is not a measurement of that.
