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
| 1 orient | about half an hour | the reference launch at the reference load, a full window | the traffic generator, `machine`, the launch; then `workload.py`, `roofline run`, `explore map` on that run; a valid deliverable |
| 2 config sprint | four runs, more only while the last one paid, at most six | one `sweep`, unattended: the stock levers, then the load doubled until income or the SLO breaks | already on the engine: the code path of the largest loss, the first design and its first part, the first builders |
| 3 engine loop | most of the budget | one change at a time on the stack's seed against its top; one load step after each kept change | profile, locate what binds at the next load step, find its code, build the smallest part that runs, integrate; one leap beside the steps when they stop paying |
| 4 finish | as long as the finish work measures here (two full-window runs with restarts and the tests as timed in this engagement, plus a margin; one run in an engagement under eight hours) | what ships on a fresh `serve.sh`, once on the search seed and once on a dev seed the search never used; the tests | `setup-check`, `REPORT.md` |

**The config sprint is short on purpose.** Config pays first and most, and then levels off within a few runs, so it is
run at once, back to back, and finished: `sweep --design P2 --why "..." "c=4" "c=4 --flag value" "c=8"` restarts
`serve.sh` for each variant and files each run while you work on the engine. After it, a stock-engine run is the load
step that follows a kept engine change, and nothing else. **The behaviour tests cost about two traffic runs:** run them
on an engine version you keep, and in the finish, not on every candidate (`parity-check` is the check per candidate).

**Steps find the nearest hill; one leap looks past it.** When the largest loss is how the engine is built, or two or
three changed engines in a row set no new best, start a leap (`explore leap`, serving-plan's leap.md): a larger
redesign you build in its worktree, in parts that each end on a check, while steps and builders keep the GPU. It is
judged once, when its parts run together. Start it while there is room for its box before the finish phase.

Validation is once
per configuration (flags, engine, load) and belongs in the finish phase: a
repeat of a counted run on the same seed measures noise and tests no design. When the list runs out, profile again (`roofline run`, and `profile-traffic` on a repeat run) and take `explore next`.

## Never idle while the GPU is working

A full-length traffic run takes the window the brief gives acceptance, plus the server start; the tests are longer.
That time is spent whether or not you use it. Start a traffic run with your Bash tool's background mode
(run_in_background{{cli:background_job}}), so a notice says when it ends, or queue several with `sweep`, which needs no
waiting at all. Only the server goes under setsid.

While it runs you are the engineer: read the code path of the loss that binds, write the next change (in a worktree:
`explore worktree P<k>`), read the last trace, answer a builder. A wait that lasts a whole run is a run's worth of your
work not done. One measurement at a time on the GPU, and the GPU is yours: builders' windows run in the gaps you leave.

## When a lever stalls, change levers, not projects

A lever stalls when its recent changes stop moving the number (the reviewer says so when it sees it). That is information: the binding
constraint has moved, or it was never where you thought. Profile again and take `explore next`: it names what binds
now. Stalling is also the moment to read the **serving-research** skill — somebody has probably met this wall.

## Keep a deliverable valid at every moment

`serve.sh` and `system.json` should describe a system that passes, from the first hour onward. Then time can end at
any point — a preemption, a deadline, a mistake — and you still have something. Improve in place; keep the previous
configuration as `versions/serve_vN.sh` so a regression costs one copy to undo, and launch only `serve.sh`
(a variant through `SERVE_EXTRA_ARGS`; method.md). With a valid deliverable behind you, trying the risky thing costs
nothing but time, and time is what you were given. An attempt that is not finished stays out of the deliverable.

## Finishing

The engagement runs to the deadline; unspent budget earns nothing. Finish before it only if every design in `explore`
has had a run of a changed engine and you cannot name a design to run next. Time and risk are never evidence for
dropping one. **Never drop an engine design because you think it cannot be finished in the time left:** build the
smallest part that does real work and measure that.

**Almost every limit you will measure belongs to your configuration, not to the hardware.** A profile that names a
dominant term has not found a wall; it has told you where the next hours go. In an earlier engagement one agent found the
draft head's tied LM head was a large share of each verify round, called the server kernel-bound and stopped; another
agent shrank that same term (the draft restricted to frequent tokens, exact because the target verifies the full
vocabulary) and committed more load (e.g. 20% more in that earlier engagement). The first agent's measurement was the
better one; it read it as a verdict instead of a target.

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
