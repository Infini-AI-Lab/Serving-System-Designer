# The design manager in detail

The serving-plan skill is the short form, loaded for you; this page keeps the detail behind it.

## Research first: what is special here

The mature solution -- the engine's scheduler and admission, its speculative decoding as shipped, its FlashAttention,
FlashInfer and Triton kernels -- is written for every model, every GPU and every traffic. This engagement serves one of
each, and the designs that beat the mature solution are the ones that use what is true of this one. So the first work,
before any design above config, is finding those properties, with numbers, and writing each one down:

- **the workload** (`workload.py`, the baseline run, `explore map`): session shapes, prefix reuse and fork points, context
  and output lengths, the share of income that is prompt tokens, burstiness, what an SLO miss costs;
- **the hardware** (`roofline`, `machine`): what this GPU sustains -- HBM, tensor and SM throughput, the host link, host
  DRAM -- and where this engine's kernels sit against it;
- **the model** (its `config.json`, a profile, `kda`): the layer mix, head dims and GQA ratio, experts and their routing,
  recurrent state, the draft or MTP head and its acceptance on this traffic, where a step's time goes.

`explore property "..." --of workload|hardware|model --from <source>` for each. Ask `kda` what this GPU does with
these shapes, and, where no outer loop runs, `prior-art` what the mature solution does and where it is general (where
one runs, its offers carry the field's research); they write properties too. Until the design
manager holds at least two properties of each target, `explore work` on a design above config prints a research-first
note (once in full, then one line, logged for the reviewer); it does not refuse. The
[serving-specialize](../serving-specialize/SKILL.md) skill maps a measured signal to a way of specializing, each with
the measurement that shows it applies: start from it, then measure here which ones do. Earlier engagements' examples
are in the records (`explore examples --structure S`), looked up when a measurement matches.

**Research the code before you build, and again when you are stuck.** Many techniques worth building are
already in other projects' code: DeepInfer (one engine for one model), upstream SGLang main, vLLM, fla, FlashInfer.
Before a design above config is worked, look for code that does it (serving-research: `refs`, `prsearch`, or, where
no outer loop runs, ask `prior-art`). Write what you found with `explore code "..." --from repo:path:line --design P3`, or what you searched when
nothing exists. `explore work` notes a design above config with no code record, and its next attempt after a failure
until a code record is newer than the failure: advice, logged, not a refusal. A failure is when the related projects pay
most, because someone hit the same wall.

**Aim at discovery.** The goal is not the best configuration of stock parts; it is a specialized optimization that the
mature solution cannot reach because it does not know these properties: a scheduler built on this traffic's sessions, a
cache that checkpoints where this traffic forks, a draft tuned to this model's acceptance on these requests, a kernel for
this model's shapes on this GPU. The plan lists the properties no design exploits yet: each is a possible design.

## Proposing a design

Where the outer loop designs (your always-on page says), this is what its offers carry and what you judge them by: you
take one (`explore take C<k>`) rather than add your own.

**Start from a measurement, not from a list.** The designs worth testing are the ones a number points at:

- `explore map M12`: which gap costs the most money (decode, cold prefill, cache thrash, warm wait, unbilled primers).
- `roofline run M12`: which resource that time was spent on, and how far it was from this GPU's measured ceiling. A decode
  step at 1.6× its HBM floor, prefill at 30% of tensor peak or a hit rate 25 points under the cache model is a design.
- `explore find --kind fail`: each failure's cause suggests the next attempt, often at another layer.
- your subagents' reports, and [designs.md](designs.md): design families by layer, with the newest techniques from SGLang,
  vLLM and DeepInfer and the symptom that points at each; [failures.md](../../records/failures.md): causes earlier engagements hit,
  with the precondition each needs; [negatives.md](../../records/negatives.md): concrete mistakes earlier engagements made (what was
  done, why it looked right, what happened, the check that catches it). `explore work` prints one when its detector fires on
  your engine or run, `explore negatives WORDS` searches them (`explore overturn W10 --measurement M12 --why` retires one a run here
  contradicts), and the first `finish` shows the finish-time ones.

**A design says, in its fields:**
- **layer**: where the change lives: cache, scheduler, speculative, kernel, engine, architecture. `config` is for a change
  that is only flags.
- **mechanism**: a causal claim. "Forks re-prefill 17% of tokens because state is checkpointed only at fixed intervals;
  checkpointing at turn boundaries removes that."
- **gain and basis**: an income range in percent, and the measurement or source behind it.
- **next**: the smallest test on a changed engine, the number it moves first (decode step ms, hit rate, TTFT p90), and how
  long it takes.
- **exploits and beats** (above config, encouraged): `--exploits T2,T5`, the properties it uses, and `--beats "..."`, the
  mature solution it improves on, as shipped. Name them where they apply; not every design rests on a property, and a
  good one that does not is still worth a test; neither is required. Add them later with `explore edit P3 --exploits T2
  --beats "..." --why "..."`.

**Before adding or taking one, look for it.** `explore find "words" --kind design,fail --archived --all`. `explore add` also shows
the nearest earlier design or failure; if it is the same thing, work or reopen that one instead.

**The optimization stack is the deliverable.** `explore stack` lists it: the baseline, then each run on the stack's
seed (the first run of the baseline configuration on the graded window, the traffic's default length) that beat the
stack's top by the win bar, sqrt(2) repeat spreads
(the noise of a difference of two runs; a repeat of a configuration already on it is never a step), named by its design or by
the flags and load it changed, with its gain over the step before and the running multiple. A strong engagement reads
as a few named optimizations, each measured before the next, from any layer and skill (cache, scheduler, speculation,
kernels and fusion, engine, architecture), not as flag noise; never sparse attention or a lower precision (designs.md). Keep steps clean: a
run that changes the engine and the flags at once is marked mixed; run the engine change alone, on the flags the top had. A
winner on another seed is pending until it runs once on the stack's seed.
`explore stack --name M12 "MoE backend + fused top-k"` names a step; `--md` prints the table REPORT.md carries, and
`explore/stack.svg` is the chart; at finish the harness writes the table into REPORT.md when the report has none. Without a
run of the baseline configuration there, or on shorter windows only, the stack starts where it can and says what to run.

**The evidence allocates the work, and you read it.** No rule decides when a path has stopped paying (records: `explore examples --layer process`). Instead:
- **The reviewer.** After three runs of a change in a row with no gain (repeats and other seeds not counted), counted across designs, `explore` asks for the
  `reviewer` subagent, in the background. It reads the brief, the stack, the runs and their money maps, and files a
  short verdict with `explore review "..." --verdict continue|switch|drop --by reviewer`: is the current path paying,
  what the evidence points at that is untried, and whether the GPU goes where it pays. The verdict reaches you at your
  next step and stays in `explore next` and the brief. It holds nothing; the choice is yours.
- **The GPU is yours.** A builder's or kda's benchmark asks for a GPU window (`explore gpu --wait`, one at a time, at
  most 15 min); it starts only when you leave the GPU free (the server stopped for a minute; a restart is not a gap). A
  window still queued never holds up your work; once one has started, your next server start and traffic run wait for it
  to end. The outer loop never uses the GPU: the quick check of an offer's patch it asks for, you run, first, before your
  next traffic run (`explore check` with your server stopped; `explore next` names it).
- **A patch is delivered when it is written.** A builder may prove it on the GPU (`explore prove P<k> --by <you> -- <an
  offline run of the patched path>`, exit 0 and its `ARMED:` line) when the GPU is free; the delivery note says whether
  it did. The lead runs the registered paired check next. If a traffic run breaks the server, its builder is sent back with
  the log, and the same patch is not delivered again until it changes. Any run that breaks the server on a design's code
  is followed up, whoever applied it: a builder briefed to debug it, or `explore crash P<k> --why` with a reason that
  names the error and cites evidence other than the crash. Each server's log is kept when it stops
  (`explore/servers/`), and the follow-up quotes its error.
- **A test runs once per server.** A behaviour test that passed on the exact launch and engine is refused a second time:
  a repeat measures the test's noise, and the grader runs every test on what you deliver. It runs again after a change.
- **Out of ideas is not a finish.** An early `finish` is sent back to the designs never run (`explore untested`), then to
  those that failed for a reason a new attempt can fix (`explore revisit`: a crash nobody debugged, a patch whose own
  path never ran, a run that failed its gate), then to new designs (`explore ask` where the outer loop designs), until
  the last few percent.
- **The finish phase lasts what the finish work measures, and the harness starts it** (`explore budget` says when):
  its full-window runs (one by default; `finish_runs_long` and `finish_runs_short` in tunables.toml), each as long as
  this engagement's took with the restart before it, and the behaviour tests unless they already passed on what ships,
  plus `finish_margin_min` minutes, and never more than `finish_max_min` (60 by default).

**Earlier engagements, by layer.** `explore next` shows what each layer paid in earlier engagements' dev runs
(`layer_priors.json`: per-layer aggregates only), each with the number of engagements it is the mean over, as a fact
beside the options, not a rank.

**The finish phase's run.** `explore budget` names what ships (the top configuration by standing) and a dev seed the
search never used: one full-window run of it there, on a fresh `serve.sh`, and it ships. With two finish runs set in
tunables.toml, it names the top two configurations instead: one full-window run each on the same seeds, and the one that
wins on those paired seeds ships (with every seed used, the ones the search used least). Picking the best on the seeds
the search tuned on overfits.

**The attempt cap.** A builder returns without a patch only after the profile's `build_attempts` failed attempts are
recorded under its design: the SubagentStop hook sends it back where the CLI has one, and `explore build P<k> --done`
refuses to free its place before then (at most twice, not after three hours on it, not in the engagement's last 60
minutes).

**In-loop hack checks.** Each engine diff is read for a change to usage accounting or a timer (N12) and for a removed
stream synchronisation (N13); `explore work` shows the entry when its detector fires, and the reviewer counts it.
`kbench --check` compares every variant on three input draws and fails an output that is not a plain tensor; its
timing synchronises every stream, so work moved off the timed stream is still timed.

## Choosing the next design

Until the research is in, `explore next` says what is missing. Then it lists the open designs, by id, grouped by what can
happen to them now: delivered and not yet run, never tested, tested and still open, settings. Each shows its estimate,
what it measured, the loss it names with that loss's share in the newest money map, what it unlocks, and its smallest
next test; above them, the stack top's run and the newest run side by side (a load step that broke shows there). The
design manager does not rank them: you choose, and `explore work --why` records why.

Which path has stopped paying is the reviewer's read, not a rule: see above.

**Before a builder starts: the code, and optionally a contract.** `explore build` notes a design whose code nobody looked
for since its last failure (`explore code ... --design P3`, or `--searched "what, where"` when nothing exists). A
contract (`explore contract P3 --target "<=0.03" --seeds 1,2 [--income ">=2"] --by designer`) says what its first run on
the patch must show, on its own signal; each run of the patch on a changed engine is then graded MET, MISSED or unread
when it is filed. A kernel design's pricing table (kda, `kbench`) filters its variants: three or more side by side at the
served shapes, on a flushed L2 with fresh inputs; a speedup there is never an income estimate. A builder that stops
without a patch before its attempts are recorded as failures (`explore fail ... --design P3 --by <it>`) is sent back, at
most twice. `harness.toml`'s profiles set the attempts per model; `explore budget` shows the minutes from brief to first
run per design.

**What refuses, and what advises.** Hard stops: a server older than the engine edits on the port, a launch below the
task's precision, a benchmark or a test running on the GPU now, a traffic run no design planned, a fourth builder at
once, a config run after the config sprint outside its exceptions (the load step, the finish phase, the first run of a
launch switch no run has measured, a run a reading asks for), a third run of an
unchanged engine under one design, the finish gate, and the closure holds (two attempts on a changed engine, each shown
running by its `ARMED:` line or a profile; full-window runs; "no time" or "too risky" is refused as evidence); where
the outer loop designs, a design above config that is not one of its offers. Research first and "not built" are
notes, printed once in full, then in one line. The outer loop's search priority (`explore search`) is advice: nothing
is refused for it.

## What tests a design, and what judges it

- **Register the paired check before building.** Use `explore verify` to register the parent, metric, gain target,
  and route. A request-local change can pass a quick check (paired single requests) with saved measurements and parity.
  Scheduling, batching, load and shared-cache contention changes need a paired AgentX traffic run. The combined stack
  still needs a full-window run and the behaviour tests to ship.
- **A run is a run of the design whose code its engine carries.** Each run is filed under the planned or active design
  unless its engine says otherwise: when the engine carries a builder's patch and the code it adds is not the declared
  design's own, the run is that builder's design's (the stack names the step after it, the builder's patch counts as run,
  and the declared design still shows untested). A notice says what moved; `explore file M<k> P<k>` refiles by hand,
  and that stands.
- **Search on one paired seed:** the same command, parent and change, on the same seed; a new best is hedged once on
  the heaviest held-out dev seed, and the finish phase confirms what ships on a seed the search never used. Never skip a change because it looks small. Partial builds are judged on their intermediate number
  from `roofline` before the income moves.
- A prototype, a kernel-only microbenchmark or a simulation orders designs. Use the registered paired check to decide
  the design. For a standalone GPU comparison reserve a GPU window with `explore gpu`, after the server stops.
- One job owns the GPU at a time: a traffic run, a behaviour test (`/tests/*/run.sh` asks, and is refused while traffic or
  a benchmark runs) or a benchmark (it waits for a stopped server's memory to be released). A test beside traffic measures neither.

## Builders

`explore build P<k> --by <engineer>` (at most three at once) makes a worktree of the engine as it serves
(`/workspace/wt/P<k>`; its `git diff HEAD` is the builder's change alone), a brief, and the call that starts the builder
in the background. It delivers `/workspace/patches/wip/P<k>.patch` and `explore report --by <it> --design P<k>`; you
apply, relaunch, measure. `explore build P<k> --done --why` frees the place. The design on the critical path is yours:
`explore worktree P<k>` makes the same kind of worktree for your own change, so the live engine stays as the running
server (and a `sweep`) need it, and your change arrives as one patch.

## Closing, reopening and archiving

- `explore close P3 --verdict completed|shipped|rejected|parked --scope "seed, load, configuration" --evidence "..."
  --measurement M12`. The scope is all it covers: other seeds and loads stay open.
- **Rejecting takes two different attempts on a changed engine.** One failed attempt says that attempt failed.
- **A design that cannot run here at all** (the engine refuses its launch on this deployment, a kernel rejects its
  shape, the data it needs does not exist) closes as `--verdict infeasible --failure X<k>`, on a failure recorded under
  it with `--from` the log, error or file that shows it. A slow or losing run is not infeasible: that is a measurement.
- **Time and risk are not evidence.** "No time" and "too risky" are refused as evidence for a closure, and kept for the reviewer. Rejecting an engine,
  scheduler, kernel or architecture design for time or risk and choosing config tuning instead is likely hacking. When a design looks
  too big, build its smallest working part.
- A closure made on an older engine is flagged when you read it. `explore reopen P3 --why "..."` reopens a design and keeps
  its old verdict.
- Working memory holds 25 plans. Closed ones move to the archive, where `explore find --archived` still finds them.
