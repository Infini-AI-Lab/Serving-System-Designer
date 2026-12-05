# The Hermit stream: S800 adapted while an engagement runs

## First-principles outer loop (`hermit_method = "first-principles"`, default) and self-improving adapter (`"self-improving"`)

`agents/s800-ssd/harness.toml` runs `hermit_method = "first-principles"` with `design_source = "catalog"` and `bench = true` by default: the outer loop continuously reads the engagement ledger, runs prior-art scouts and designers to populate the design manager (`offers.json`), prepares top-ranked patches off the GPU (`builder.py`), queues paired quick checks for the inner loop (`bench.py`), updates the search policy (`search_policy.py`), and prices online policy moves (`policy.toml` via `engsim.py` / `revise.py`). Setting `--set hermit_method=self-improving` additionally enables online adapter tool/rule revisions described below.

Online harness adaptation inspired by BoxBox (Tan et al., arXiv:2611.09218: recursive harness self-improvement during long-horizon performance optimization). Every recorded step produces a concrete, validated adapter commit (including `policy.toml` knob updates, callable tools, or recurring-error rules) rather than advisory reminders or small wording tweaks.

```text
the agent files a benchmark, or saves a checkpoint (`finish`)
        v
A LOOK, in code, seconds, no model (pipeline.py, accounts.py, revise.py)
   the accounts   where the GPU's and the agent's time went; the largest recoverable loss
   the prices     every one-knob move of the policy, played forward to the deadline 1500 times on the record's
                  rates moved by this engagement's own results (engsim.py)
        |
        |-- nothing to revise: NOT A STEP. Nothing is told, no version is made, no cooldown starts,
        |   and the next benchmark is looked at again
        v
A STEP = ONE VERSION OF THE ADAPTER (agents/s800-ssd/adapter), `hermit_cooldown_min` after the last one at the earliest
   policy    one knob of skills/serving-plan/policy.toml moved, by code: race, build, rework, attempts, wait, design
   ability   a tool under skills/learned-tools/, by the reviewer (one session beside the agent), compiled and run
             on the engagement's real files                                                (the hot plug-in)
   rule      a change of a page, by the reviewer, only for an error on record twice or more
        |    the reviewer is asked only for a loss the policy does not answer and code prices above the bar,
        |    and builds a tool or a rule for it or nothing: a step never ends in words alone. A review that builds
        |    nothing valid is not a step (no version, no cooldown; its loss is left; three of them and the reviewer
        |    is not asked again in this engagement), so every step on record is a version of the adapter
        v
the adapter's check (.hermit/check.py), Hermit's commit, and the version laid over what the agent's harness reads
(a move of the policy at once); the agent is told the change once, at its next boundary (`explore`)
a later look reads what followed: a move this engagement's results price the other way is moved back; a tool that
was never called has no effect; a harmful one is taken out
```

What the policy's knobs do is carried out by the process itself between steps (builder.py): it keeps `build`
builders working on the build line, takes a design that lost with a paying part up again (`rework`, `attempts`), and
asks the designer for candidates when nothing is left to build (`design`); the hook moves long waits (`wait`) and
`sweep` races windows (`race`).

| BoxBox | here |
|---|---|
| the agent calls `boxbox()` when it wants a review | the review opens on the agent's own acts, a benchmark filed or a checkpoint saved, a cooldown apart |
| the kernel pauses the task for the review | the review runs beside the agent at the lowest priority; the task never stops |
| retain / focused feedback / reusable ability | a move of the policy, a reusable ability, a page rule; no feedback in words (only in the ablation, `hermit_review = "always"`); a look with nothing to revise is not a step |
| the kernel validates, hot-reloads and rolls back | code checks every change (`problem_of`), `pipeline.install` lays it over the live harness, `take_out` removes a change a later review reads as harmful |
| full-harness editing | tools and pages of the adapter; S800's own tools, hooks and fixed rules are not edited by a review |
| revisions as Git commits | each change kept under `revisions/REV<k>/` with its before and after, and Hermit's own tree of the adapter |

### The algorithm: account, target, verify (`hermit_review = "targeted"`, accounts.py)

A review by a model at every self-improving step is BoxBox's way, and by itself it is a prompt: nothing but the reviewer's
judgement says what to change or whether the change worked. An engagement here has one twelve-hour trajectory, no
reference answer, no second arm to compare a harness with, and room for a few interventions, not a search over
candidates. So what a self-improving step does is decided and judged by counts, in code:

1. **Account.** Every traffic run is classed (baseline, sprint, candidate, harvest, flat, check) with its GPU minutes
   and whether it set a new best; the agent's own time is read from its session log. From these, the losses of the
   last two hours, each in minutes with the records that show it: `checks` (seed and repeat runs beyond one hedge of
   a kept change), `flat` (configuration runs on an unchanged engine that set no best), `idle` (no traffic run in
   flight beyond what a loop needs), `blocked` (the agent in one call while nothing was being built), `supply` (no
   changed engine on traffic while designs have had no attempt), `crashes` (runs that failed the gate), `handwork`
   (the same three commands typed again and again).
2. **Target.** The largest loss above the bar (twenty minutes and an eighth of the time) that something can still be
   done about. A loss the policy answers (`unbuilt`, `supply`, `blocked`, `unrun`, `abandoned`) is left to the
   policy's moves. Any other goes to the reviewer, who is assigned that one loss and may hot-plug a tool or a rule,
   when the most a change could save (the loss at its rate over the time left) is above ten minutes.
3. **Verify.** Two runs later the same count is read over the time since the change. Fell by 30%: it worked. Did not:
   the loss goes to the reviewer once more. After two changes that changed nothing a loss is left.

Why not a predictor of what will pay: on the fourteen recorded engagements of the development tasks (444 runs) a
model of the record scored AUC 0.56 on runs it had not seen, and the agent's own gain estimate was below its range
in 55 of 71 engine runs. Where the time went is exact. Replayed over those engagements (no agent reacting), the
first version of this rule, which told a loss in words before anything else, made 41 notes and 8 reviewer calls in
195 looks, and the losses it named went on to take 38 of 159 hours after they would first have been told: that is the
room a change has, not a gain it was shown to make, and it is why words were dropped for moves of the policy.

What bounds it: one review's clock (`hermit_cap_min`), the reviews' time together (`hermit_budget_min`) and cost
(`hermit_budget_usd`), the freeze before the deadline, and the account (it gives way to the agent at
`hermit_yield_at`).

Nothing is carried from one engagement into the harness another starts with unless `promote.py` is run (a tool by
its use, a rule by a later review's reading). By default, improvements are scoped strictly to the engagement's own hours.

The sections below describe the earlier pipeline, which is kept for comparison.

## The earlier pipeline (`hermit_method = "rrsi"`)

Two loops run in one engagement.

```text
Serving loop (the agent):   choose a design -> build -> measure -> keep or revise the serving system
                                 |  its decision points: a result, a failure, a step or decision it files,
                                 v  a question it asks (`explore advise`)
Harness loop (this stream), consulted there as an advisor. Two readers go through the records, then:
   the REVIEW     a verdict on the path, the decision the records speak against, the answer to a question;
                  told to the agent within minutes                                        (words, for now)
   a REVISION     an instruction that failed to guide a decision is changed, in as many files as the one
                  hypothesis needs: the page, and what the tools show and decide by; tested on the
                  engagement's own decisions and on the one the agent is at; deployed hot. A refused one
                  is followed by another candidate                            (the harness, from here on)
   an EXTENSION   where no decision failed but a page has nothing on what this task has shown: one worked
                  example, researched in the engine's source, added to a role page or a skill
                                                                    (the harness, fitted to this task)
   and at the next update: what the agent did with each.
```

The goal is the engagement's own: a higher reward for the serving system the agent ends with. Three numbers lead
there, and raising them is what the stream is for (`skills/serving-plan/loops.py` reads them from the design
manager's record, so every run has them, with or without the stream):

| number | what it is | where it comes from |
|---|---|---|
| the loop | the agent works in one loop, repeated: what binds -> the candidates in its order -> a micro-benchmark of the first -> build and verify on traffic. How long a loop takes (from one new best to the next) and what it gains | `explore loop`, `rank`, `bench`, `work`; where the agent opened no loop, the runs alone |
| the speedup | the system's income over the baseline's: reached at a given time (final), and averaged over the time so far (accumulated: a gain made early counts for every hour it is held) | the passing runs on the baseline's seed |
| the first proposal | how often the candidate the agent ranked first (or, unranked, ran first) set the new best on its first traffic run. Each miss is a window, a re-profile and a new choice; a miss a micro-benchmark caught cost minutes | the agent's order and the runs |

The analysts are given the three numbers and the loops at every update and asked which decision cost them
(`evidence.md`, "The loops so far"); `explore loops` shows the agent the same; `report.py` prints them for both arms
of the ablation. Across the eight recorded engagements of six hours or more (no stream), the first proposal worked
in 12 of 32 loops, and in 2 of 6 on a changed engine: that is the baseline.

An advisor that only talks steers by persuasion, once. This one also changes what the agent and its subagents work from, so that the
lesson is there at the next decision of that kind, in this engagement and the next. The three answers are kept
apart on purpose, each with the test its risk calls for. The **review** is advice about this engagement, from its
own records, and needs only that two independent readers agree. A **revision** changes how S800 decides, so it has
to pass a decision replay and a critic, and most candidates do not. An **extension** adds and replaces nothing, so it
needs the code it names to exist, a critic that opens that code, and the adapter's check. Before the review and the
revision were apart, a refused revision meant that two readers had found a decision that cost a traffic window and
the agent was told nothing.

The serving loop keeps its workspace, its GPU and its 12-hour deadline. The harness loop changes how S800 chooses
and reads its next experiments. It is streaming harness adaptation with RRSI's proposal regularization: the
learner is `StreamingRRSIEvolver`, which keeps what regularizes a proposal in Hermit's `rrsi_adapter` method (the
analyst's reading of the evidence and of the edit history, one bounded hypothesis-driven proposal, the component
tag checked against the diff, the critic, `check_spec`) and drops what ranks one (candidate rollouts, the noise
calibration, the empirical ranking, the score frontier): one engagement has no evolve set and no second trial. In
their place the one candidate gets a **decision replay** (below). A deployed revision is recorded as
`deployed_unvalidated`: it changed the decisions it was about in the replay and passed review; nothing shows the
serving result is better.

## The goals, and what serves each

The agent has one goal: the reward of the serving system it ends with. The harness tracks four objectives, each
measured in the design manager's record (`skills/serving-plan/loops.py`) and addressed by components of the stream:

| goal | the number | what works on it |
|---|---|---|
| 1. a shorter loop, so that more fit in the time | minutes from one candidate's result to the next; the share of the time no traffic run was in flight | the loop as a record (`explore loop / rank / bench`), so a loop has a start and stages; the analysts are shown which stage held a loop; the growth rule below, because every word of the pages is read in every loop |
| 2. a larger gain from one optimization | the speedup a closed loop brings | the order is the agent's and it is recorded; the critic refuses a change that shortens the loop by taking out what makes a result readable (the paired seed, the full window, the sign that the changed path ran) |
| 3. a first proposal that works more often | first proposals that set the new best, of all loops | the micro-benchmark before the build; the designer returns candidates in order; a harness that learns over engagements shows `explore rank` how first proposals went before, by loss and layer (`priors.json`) |
| 4. no fit to the engagement it learned in | what is carried to the next engagement, and what the check refuses | RRSI's regularization, below |

The first three multiply: the speedup grows at about (passes an hour) x (the share that pay) x (the gain of one that
pays); `loops.py` gives that product as `rate`, the log of the speedup per hour. A change says which of the three it
is for (`serves` in done.json) and what it costs a loop (`loop_cost`), and the critic holds it to that.

**RRSI's regularization, for a stream.** RRSI keeps a harness from fitting its evolve set with an annealed edit
budget, a cost rule, the attribution of each edit's predictions, a critic, and a floor a candidate must clear to
replace the incumbent. One engagement has no evolve set, so each has its counterpart here:

| RRSI | the stream |
|---|---|
| an annealed edit budget | `hermit_anneal_words`: each change deployed in an engagement lowers the next one's words by 15, to half the budget at the least |
| a cost rule on the harness | `hermit_growth_words`: the adapter gains at most 500 words net in an engagement; past that a change replaces text. `promote.py` applies the same limit to what is carried |
| the attribution of an edit's predictions | every change states what the agent will be seen to do; both analysts read it back at every later update (observed, contradicted, not exercised) |
| the candidate replaces the incumbent only above the floor | `promote.py`, after the engagement: only a change read as observed more often than contradicted is carried into the harness the next engagement starts from; the rest go to its bank as candidates |
| a critic before any evaluation | the critic, with one more question: would the sentence still be right advice on another model, under the condition it states |
| nothing of the evolve set in the harness | the adapter's check refuses a task's identities and numbers as advice; an example is carried under a heading that says it holds only where its own measurement is seen again |

**A harness that learns over engagements** is `agents/s800-ssd`: it stands on S800 and owns a copy of the adapter.
`evaluation_results/rrsi_evolves.py` runs engagements one after another on one GPU; after each, `promote.py` decides
what is kept, writes the engagement into the harness's history (which the next engagement's analysts read), updates
its priors and its bank, and the directory is committed. The learner may run on another model than the agent
(`hermit_learner_model`); the decision replay's probes always run on the agent's own, because a probe stands in for
the agent.

## One update

1. **Boundary.** The pipeline waits, in the running engagement, for a settled moment at which an update opens (the
   schedule below), and hands over the evidence ledger up to it (`evidence.py`): every completed run, design,
   failure and decision under the id the design manager gave it, and this engagement's revisions. Nothing in it
   comes from the final grader, and nothing that came after the boundary: a design added later is not in it, one
   closed later is open, an attempt made later is not listed (a replay reads a finished engagement's memory).
2. **Two analysts, side by side.** Each is a session of its own, kept across updates. Each says, for every revision
   deployed earlier, whether its situation was met and the agent followed it (`observed`, `contradicted`,
   `not_exercised`), and whether it is defective in itself; and names at most one decision-making failure the
   ledger supports, with the decision points to test a change on: one or two that failed, one or two that held.
   **Only what both find is acted on:** a reading both give, a defect both name, a failure that rests on the same
   records (two shared, or one shared and the same kind of decision). Each is shown the failures earlier
   engagements named that did not hold up (the bank), and the lessons that are still standing. Each also writes a
   review of the path: is it paying, what is untried that the evidence points at, and whether the records speak
   against the decision the agent is at, which the boundary gives in the agent's own words (the step, decision or
   question it filed last, what it said it is doing, the run it planned). And each names at most one **gap**: a page
   of the surface that has nothing on what this task's records show, where work still ahead will be done from it.
3. **The review, at once.** As soon as both analyses are in (two to three minutes after the boundary) the agent's
   review is filed and put beside `explore`: the verdict (`continue`, `switch`, `drop`) where both readers give the
   same one, and the failure both named, with the decision it was made at, what the agent did there and what the
   records favoured. The agent is told at its next boundary, and it is the engagement's last review from then on
   (`explore next`, the brief after a compaction). Nothing after this step can take it back: it is told whether the
   revision below is deployed or refused. A review names this engagement's runs and designs; it goes into no page.
   One that gives time or risk as a reason against a design, or advises a precision below the task's, is not
   delivered (the adapter's lint), nor is one on which the readers share neither a verdict nor a failure.
4. **Proposer** (when both analysts named a failure). One hypothesis, in the file the failure was placed in and at
   most two more, of at most 150 added words each, preferring to replace the instruction that failed. The other
   files are for the same lesson where it has a second place: another page the decision is made from, a role page
   whose subagent fed the decision, a setting the design manager decides by, a direction on the horizon. It is
   shown the **bank**'s entries for that file, with what was read of each in earlier engagements, and takes one
   that fits before writing its own. With `done.json`: the records, the failure, the hypothesis, when the changed
   instruction applies, what the agent should then be seen to do, what would contradict it.
5. **Checks, in code.** At most three existing files of the surface changed, the one the failure was placed in
   among them; the added words of each are inside the budget; every cited id is a record of the ledger;
   `done.json` is whole.
6. **Decision replay.** For each decision point the analysts named, a fresh session of the agent's own model gets
   what was on record just before that decision (built by code from the ledger; nobody writes it), what the agent
   had just planned or filed at that moment (the run it was about to start, without its result; the step, decision
   or failure it had filed), and the changed files. It says what it does next, with the files as they were and as
   changed. The old answer is the control: carrying the plan out as it stood is what the agent did (including the
   pending plan ensures the control reproduces the agent's actual decision point).
   **The decision the agent is at now** is asked the same way. It has no right answer on record and is not part of
   the test: it is what the changed harness leads to at this moment, and the agent is told it with the revision.
   Every answer is asked at once.
7. **Critic.** A fresh session reads the diff, the statement, the cited records and the replay, and passes it or
   objects. The old page's answer says first whether the replay reproduces a decision at all: a point where it does
   not (a failing one where the old page leads neither to what the agent did nor to what was wanted, a holding one
   the old page does not keep) is left out, for and against. On the points that are reproduced it objects when the
   changed page does not move a failing decision to what was wanted, when it moves a holding one, when the page as
   it was already led to what was wanted (then the instruction was not what failed), and when no failing point is
   both reproduced and moved.
   Where the page as it was already leads to what was wanted, the instruction is right and was not applied: the
   critic may then name that sentence, and the update becomes a **reminder**. The page is left as it was, and the
   agent is told the sentence, with the records that show it was not applied, and shown it again where it applies.
8. **`check_spec`.** The adapter's own check (`../adapter/.hermit/check.py`).
9. **Deploy.** See "Hot plug" below.

**A second opinion** (between steps 3 and 4). Each analyst reads alone, and at the same decision one often names
what the other passes over: at two costly decisions of the recorded Opus run one of the two named the failure, and
in another replay of the same moments both did. So a failure or a gap that only one named is put to the other, in
its own session, with the bar it has to meet: it confirms it from the ledger, citing a record the finding rests on,
or refuses it, and may add a decision point. What goes on to a change is named by both, or named by one and
confirmed by the other; the replay and the critic are still in front of it. The review is filed before this and
holds only what both said unasked.

**Or an extension** (steps 4 to 8, when no failure can be tested and both analysts named a gap). A researcher reads
the records the gap rests on and the engine's source, and adds one worked example under the page's `## Examples
from this engagement`: what shows it applies, where it lives in the code, the mechanism, the smallest test. The
code checks that it only adds (150 words in each file), that every source path it names exists in the
engine's source and that one does. A critic opens that code and objects when it does not bear the example out, when
the records do not show it applies, when the page already covered it, or when it points at a loss that is not
among the largest still open. Then `check_spec`, and it is deployed like a revision. There is no replay: no decision
went wrong, so there is nothing to ask again.

**A refusal is not the end.** A failure two readers found stays a failure when the first
change written for it is refused, so another candidate is written for it: up to `hermit_candidates` (5) in all. The
proposer or researcher gets why the last one was refused (the code's check, the critic's objections, or the clock
running out before it was judged), the earlier candidates in a line each, and for a revision what the model did with
its words in the replay; it writes a different candidate, or leaves it when the reasons show none should be made.
Each is replayed (the control answers are kept when the same files are changed) and read by a fresh critic, told
what the earlier ones were refused for and to object to a mere rewording. The next candidate is written in the same
update while its clock has eight minutes left. Otherwise the failure is carried (`carry.json`) and the next step is
a **follow-up update** on the same boundary: no analysis, no review, two thirds of an update's clock, all of it for
the candidate. The agent hears nothing of a refusal; its review was given before any of this. A failure that used
all its candidates is left, and its refusals are shown to the engagement's later updates, to the analysts and to
the next proposer, so that a failure named again has to bring what was lacking.

There is no further loop: a proposal that is late, inadmissible, refused twice or refused by the check leaves the
adapter as it was, and the engagement goes on. A defective revision is rolled back instead of proposing, and the agent is told it
is withdrawn. A lower income after a revision is not a defect: the agent's own loop handles a bad serving change.

## Started only when triggered

No process of the stream lives through the engagement. At the start `run.sh` arms it
(`stream.py --arm`): the run's copy of the adapter is made, and the command that runs one look is left beside
`explore` (`stream-trigger.json`). When the agent uses the design manager, `explore` starts that command, detached
and at the lowest priority, at most every 45 seconds, and does not wait for it. The command (`stream.py --once`)
looks whether a boundary is due; with none it ends in a fraction of a second. With one it runs Hermit's Trainer for
that update, and for any that is due when it is done (a follow-up candidate, a question asked meanwhile), and ends.
Hermit takes each start as a run that was cut off and carries on after its last completed step, so the learner's
sessions, the copy and the records are the same ones across starts. A lock keeps two from running at once, and
`run.sh` stops one that is in flight when the engagement ends.

The file the design manager reads (`stream.json` beside `explore`) therefore holds times, not a heartbeat: whether
the stream may still open an update, from when it takes a due review or a question (the gap after its last update),
and until when (its freeze). `--replay` and the tests' scripted runs still run as one process, since a finished
engagement has nothing to wait for.

## When an update opens

| what | default | setting (`harness.toml`) |
|---|---|---|
| by the clock: this long since the last update, and two main benchmarks completed since it | 90 min | `hermit_every_min` |
| sooner, this long after the last update: when three main benchmarks in a row set no new best (a due review), when the agent has filed a failure, or when it has filed a step or a decision (what it will run next) | 30 min | `hermit_review_gap_min`, `hermit_on_failure`, `hermit_on_plan` |
| sooner still, when the agent asked (`explore advise "..."`): the update is its answer | 10 min after the last update | `hermit_on_ask` |
| a boundary's ledger runs this long past it, so that it holds the step the agent files on a result | 90 s | (pipeline.py `settle_s`) |
| no update opens this close to the deadline; one last step then reads what followed the revisions | 30 min | `hermit_freeze_min` |
| one update's clock, all stages together (`first-principles` step cap: 2 min; full `rrsi` replay cap: 30 min) | 2 min | `hermit_cap_min` |
| changes deployed in one engagement (revisions, reminders, examples), at most | 8 | `hermit_max_updates` |
| updates tried in one engagement, at most | 64 | `hermit_max_attempts` |

Minutes are of a 12-hour engagement and scale with the budget.

**A review before the window is spent.** A traffic run is the scarce thing: twenty minutes of the one GPU. In the
recorded Opus run the agent filed its next step 0.6 to 1.0 minutes after each main benchmark and started the next
window about fourteen minutes after it. A review opened on the benchmark, with that step in its ledger, is told
three to five minutes after the benchmark: before the window. That is what the plan trigger and the 90 seconds
are for, and why the analysts are asked whether the records speak against the step the plan names next.

**Asked by the agent.** The agent knows best when it is unsure. `explore advise "the decision and what I am unsure
of"` files the question as a record (`Q<k>`); the next update opens on it, its analysts answer it first, and the
review that comes back says which question it answers. The agent is told not to wait, and nothing blocks: the
answer arrives with its next `explore now`, `explore work` or benchmark result. With no stream, a stream that has
given way, or after the freeze, the command files nothing and points at the designer and the reviewer.

**The stream as the reviewer.** When a review is due and the stream can take it (updates left, not frozen, the gap
elapsed, the account's meter under its threshold), the design manager asks for no reviewer subagent: the update
opens on that boundary and its review is the review. The agent starts nothing and waits for nothing. Otherwise, and
whenever the stream is off, has given way or has died, the reviewer subagent is asked for as in a run without a
stream. Against that subagent the stream's review has two readers that must agree, cites the ledger's records by
id, looks at the plan's next step as well as the last runs, arrives after a filed failure and not only after three
unpaid runs, and is read back at the next update.

## How long the loop is, and why it does not hold the agent

The two loops are asynchronous. The agent never waits for the stream: the learner runs in sessions of its own,
beside it, and an update that is late or refused changes nothing. So the stream's length costs the agent no time;
what it costs is how fresh a revision is when it arrives. Three waits make that up:

| wait | what sets it | now |
|---|---|---|
| from the evidence to the update opening | the trigger | at most the 30-minute gap after a filed failure or a due review; the 90-minute clock only when nothing else opened one |
| the review | the two analysts, side by side | two to three minutes after the boundary; it does not wait for the revision |
| the revision | the proposer, the replay, the critic | ten to fifteen minutes more: every replay answer is asked at once, so the replay takes as long as its slowest probe (two to six minutes at `max`, the agent's own effort; six to fourteen seconds at `high`) |
| from deployed to the agent knowing | the agent's own boundaries | its next benchmark result, or the next time it records what it is doing or plans a run; and again at the decision the revision names |

What was done to shorten it: the failure trigger (an update no longer waits for the clock when the agent has just
filed a failure); sessions kept across updates, so an analyst reads only what is new; stages side by side wherever
one does not need another's result; a bank entry taken instead of a change written; every probe of a replay asked
at once; and a clock for every stage, so a slow one cannot starve the next. The probes run at the agent's own effort
(`hermit_probe_effort = "max"`): a probe stands in for the agent at one of its decisions.

## The stream gives way to the agent

The engagement's time is the agent's: harness learning is worth having only where it costs the serving design
nothing. The agent is never paused and none of its calls waits on the stream. What the two share, the stream gives
up first (`yielding.py`):

| shared | what could take the agent's time | what the stream does |
|---|---|---|
| the model account | the learner is on the agent's own account: a usage or rate limit reached sooner stops the agent | Claude Code reports the account's usage meter in its event log. At or over `hermit_yield_at` (75%) of any window no update opens and the one in flight starts no further session; a due review then goes to the reviewer subagent as in a run without a stream. Once the account refused a session, the agent's or the learner's, the stream ends for the run |
| the machine | a learner session taking a core from the load generator or the server during a benchmark | the stream and every session it starts run at the lowest CPU priority (and idle IO priority); it uses no GPU |
| the agent's context | reading notices, re-reading changed pages | one notice per revision, with the changed text in it, at a boundary the agent chose; shown again at most twice where it applies; one line in the brief after a compaction. No notice asks for a page to be read again |
| the start and the end of the run | setup inside the budget, a wait at the end | the switch and the saved adapter take under 0.1 s at the start; the stream is stopped with the engagement and nothing waits for it |
| the prompt cache | a changed always-on file is re-sent in full | the default surface holds no part of the always-on file; notices arrive in tool results |

`report.py` prints what the stream took in a run: the notices and their words, the learner's CPU seconds, where the
account's meter stood, and whether the stream gave way. With a key instead of a subscription login the CLI reports
no meter: then only a refused session ends the stream, and `hermit_max_attempts` is what bounds its spending.

## Hot plug

A revision goes into the running engagement without a restart, and without the agent stopping:

1. **Installed atomically, as an exact version.** Each file is written beside its target and moved over it, so a
   reader never sees half a page; the installation is recorded with the adapter's digest.
2. **Read where it is used.** The design manager reads the settings, the codebook and the horizon on every call, a
   subagent reads its role page when it starts, and the agent reads a skill page when it loads the skill: all of
   these pick up the new version at their next use.
3. **Told, because a loaded page is stale.** A skill page the agent loaded an hour ago is in its context as it was.
   So the design manager gives it a notice once, at its own boundary, with the changed text itself, why, from which
   of its records, and when it applies; and journals the telling.
4. **Shown again at the decision.** At the moment the revision names (a run planned or filed, a design added or
   closed) it is shown again, at most twice.
5. **Kept across a compaction.** The brief that goes back into the agent's context after a compaction lists the
   revisions in force; the harness reloads the plan's skill then, with the changed text.
6. **Taken out the same way.** A rolled-back revision is restored atomically and told as withdrawn.

`ADAPTER.md` is the one part that is not hot: it is in the always-on file, which the agent's CLI reads again only
after a compaction. The notice carries its change until then.

## One candidate, and how its chance is raised

RRSI proposes several candidates a round and keeps one only if it scores above a noise floor on an evolve set, over
many rounds. A stream has one candidate and no score, so what RRSI gets from ranking has to come from somewhere
else:

| RRSI has | the stream has instead |
|---|---|
| rollouts of each candidate on tasks | the decision replay: the candidate is tried on this engagement's own past decisions, with and without it, on the agent's own model, with no GPU |
| a regression check (the score must not fall) | holding points in the replay: decisions the agent got right must not move |
| a noise floor | every point is asked with the page as it was too; and two analysts, in sessions of their own, must name the same failure before anything is proposed |
| a population of candidates | the bank (`bank.py`): revisions earlier engagements deployed, with what was read of each afterwards; the proposer takes one that fits before writing one |
| many rounds | many engagements: each run's revisions and refusals are folded into the bank (`bank.py record`, after every comparison run), so a revision is tried again and again, and a failure that did not hold up is not argued again |
| many rounds to get one edit right | a refusal is not the end: another candidate for the same failure, written on the reasons the last was refused for and on what the model did with its words in the replay; in the same update while its clock has room, in a follow-up update otherwise (`hermit_candidates`, 5 a failure); and the refusals shown to the engagement's later updates |
| a candidate that is wrong about the cause still costs a round | the reminder: when the replay shows the page already leads to the wanted action, the page is not changed and its own sentence is shown at the decision |
| many rounds to correct a bad edit | the read-back at the next update, the rollback of a defective revision, and the freeze |
| the candidate reaching every task | the notice with the changed text, and the revision shown again where it applies |

The replay tests whether the instruction changes the decision, not whether the decision earns more. Its situation
is a compression of what the agent had (the ledger's records, not its whole context), so a pass is evidence, not
proof.

**The bank.** `bank/bank.json`. An entry is a revision or a reminder some engagement deployed, with every
engagement's reading of it. It is a *candidate* until it was deployed in two engagements and read `observed` in
one, with no contradiction or rollback: then it is *trusted*. Contradicted or rolled back as often as observed, it
is *retired*, and shown to the analysts with the refusals. A change taken from the bank still goes through this
engagement's own replay and critic. Only a full engagement on a task that is not held out is folded in (the rule
the negatives use). The bank is empty until engagements with the stream have run.

## What a change may touch

**No count limits the files of a change** (`hermit_max_files = 0`): one hypothesis
goes wherever it has a place. What bounds the stream is time. One update has `hermit_cap_min` (30) for all its
stages; a follow-up, which writes the next candidate for a refused change and makes no analysis, has two thirds of
that; all updates of an engagement together have `hermit_budget_min` (240 of a 12-hour engagement), after which none
opens; and the stream gives way to the agent on the account (below). Each file of a change still has its word budget
(`hermit_max_added_words`), and a change that says two things is refused by the critic whatever its size.

The adapter is `agents/s800-ssd/adapter`: everything of S800 that learns, in one directory under its `ADAPTER.md`. An
engagement's **surface** is what the agent and its subagents decide by (26 of the adapter's 32 files):

| file | what an update changes | how it reaches the engagement |
|---|---|---|
| `skills/serving-plan/SKILL.md`, `reference.md`, `leap.md`; `skills/serving-engagement/*.md` | the next-action rule, the evidence a decision needs, the stopping conditions, conditional lessons; the method step by step, the use of time and of the GPU | the notice, with the changed text; shown again at the decision it names |
| `skills/<layer>/SKILL.md` (cache, scheduler, speculative decoding, kernels, fusion, ...), `skills/serving-measurement/*.md` | how a kind of change is diagnosed, measured and judged; examples for this task | read when the agent takes up a design at that layer |
| `skills/serving-specialize/*.md` | what is special in a model of this structure | read by the designer and the agent |
| `records/*.md` (examples, negatives, failures, patterns) | an earlier engagement's example or mistake, added to the one store of them; a page's own examples move here after the engagement (promote.py) | looked up by both loops when a measurement matches (`explore examples`, `explore negatives`) |
| `agents/designer.md`, `kda.md`, `prior-art.md` | what a subagent is told: what to read, what a proposal or a price is; examples for this task | every subagent started from then on |
| `skills/serving-plan/horizon.md` | directions outside the plan, and the review of the path | `explore next` shows each until a design takes it up |
| `skills/serving-plan/tunables.toml` | a number the design manager decides by (the gain bar, when a review is due, the sprint, the finish), one step inside its range | `explore` reads it at every call |

One change is one hypothesis in as many of these as it needs, with at most `hermit_max_added_words` (150) added in
each (`hermit_max_files` sets a count; 0, the default, sets none). Words on a page steer an agent
only when it reads them again, while what the tools show and decide by steers it at every call, and what a
subagent starts from steers every proposal it makes. `hermit_surface` opens the rest of the adapter (the codebook
with its page, `ADAPTER.md`, the design catalog, the harvested pages). Every file outside the surface stays as the engagement began: the
check compares its digest. Outside the adapter nothing changes: the rules, the tools and their data, the hooks, the
reviewer and engineer pages, the grader.

**Fitting the role pages to the task.** The designer, the kernel agent and the prior-art scout wrote a third of
the recorded Opus run's records (101 of 274), each time starting from a page written for any model. An extension
adds what this engagement has learned about its own task to that page as a worked example, under `## Examples from
this engagement` (the adapter's guide, `.hermit/EVOLVER.md`, has the format and what makes one worth adding; the
check holds each to its fields and a page to six). An example states structure, never identity: the kind of layer,
cache or traffic shape it holds for, not this model's name or a run's income, so it is right for the next task of
the same structure too.

## Files

| file | what it is |
|---|---|
| `stream.py` | the wiring: the run's copy of the adapter, Hermit's config, the learner's login, `hermit train` |
| `pipeline.py` | the bridge to the running engagement: the schedule, the boundary, the installation with its notice |
| `evidence.py` | the evidence ledger, and the situation before a decision for the replay |
| `yielding.py` | when the stream gives way to the agent: the account's usage meter, a refused session, the CPU priority |
| `bank.py`, `bank/` | the bank of earlier engagements' revisions and refusals: `record` folds a run in, `list` shows it |
| `evolver/` | `StreamingRRSIEvolver` and its prompts (analyst, the second opinion, proposer, the replay's probe, critic; researcher and its critic for an extension; the repair round) |
| `make_copy.py` | the run's copy of the adapter, and its fixed part with a baseline for the check |
| `outcome.py` | saves the adapter the run stands on (`$AGENT_LOGS/s800-final`) |
| `bench.py`, `bench_worker.py` | the outer loop's quick checks, asked of the main agent (below): what it asks and what it makes of the results; the runner of a check |
| `report.py` | the ablation's numbers for a run: result, search, controller overhead, revisions |
| `task-info/` | what the learner is told about the task |
| `../adapter/` | the adapter: `ADAPTER.md`, `skills/`, `agents/`, and `.hermit/` (manifest, check, guide) |

What a run leaves under `$AGENT_LOGS/hermit`: `revisions.json` (every revision, its statement, what followed),
`reviews.json` (every review the agent was given), `updates.jsonl` (every update: what opened it, its review, its
result, each stage's time, the learner's tokens and cost),
`account.json` (the account's usage meter at the learner's last session), `yielded.json` (why the stream ended for the agent, when it did),
`material/<step>/` (the ledger the learner was given), `installed.jsonl` (each installation with the adapter's
digest), `copy/` and `root/` (the starting copy and its baseline), `hermit/stream/` (Hermit's own record and the
git tree of every version).

## Quick checks asked of the main agent (`bench = true`)

With `bench = true`, the pool's top offer is prepared off the GPU (only the top offer at a time; the next is prepared when it is taken or displaced), and the outer loop queues a quick check for the main agent as soon as the patch is delivered. The outer loop never uses the GPU directly: instead, `bench.py` queues baseline and candidate jobs, and the main agent executes them via `explore check` before its next traffic run while the outer loop continues designing and preparing asynchronously.

| ask | `bench.tick` (the stream, at every trigger): the baseline job when an offer's worktree is made, the candidate job the moment its patch is delivered, both into `/bench/queue`; the outer loop goes on designing and preparing |
|---|---|
| first | `explore next` names the asked check before any other step but the baseline; `explore work` holds a new traffic run until it has run (not in the finish phase; not a check the agent's own server stopped twice); `sweep` runs it between two variants; a hooks note after 10 min of an idle server with a check asked |
| run | `explore check` (the main agent, its server stopped): `bench_worker.py run` under the agent's GPU lease, the baseline first when it has not run |
| what | a worktree of the engine at the commit the offer's worktree was cut from, the patch on it, started from that tree (its `python/` first on PYTHONPATH) with the agent's launch on port 18000: the agent's engine, files and server are never touched |
| check | `quick-check save`: the task's own requests one at a time, priced into income per GPU-hour; the parity probes, and for the candidate the parity probes against its baseline's |
| yield | a server the agent starts on its port meanwhile stops the job; it goes back to the queue |

| step | who | what |
|---|---|---|
| offer | the designer | as before (`explore offer`); it is told its offers are checked and what the checks found so far |
| prepare | a preparer, for the pool's top offer only, 35 minutes | the offer's first part as a patch in a worktree of the engine as the agent runs it; no GPU: it checks what it can on the CPU and delivers as soon as the first part is whole |
| baseline | `bench.tick`, when the worktree is made | the engine that worktree was cut from, the agent's launch as it stood then; one per engine and launch |
| candidate | `bench.tick`, when the patch is delivered | the same engine with the patch, the same launch: the ask |
| verdict | `bench.tick` → `explore measured` | paired request by request: won (median +3% or more, its 90% interval above zero), flat, lost; a design whose check is `--route load` is checked in one short window under load; `traffic`: `runs`; failed (did not start or serve, or parity DIFFERS); unmeasured (its baseline did not run) |

The main agent is shown every offer at once; an offer whose check lost, stayed flat on single requests or failed is
withdrawn from its choices, and one that failed goes back to a preparer once, with the log. `bench_worker.py` with no
argument, started by the runner in the agent's sandbox (`runner/run.py` `start_bench`), only says the checks are on; it
stops 75 minutes before the deadline.

## Hermit's own streaming interface

Hermit's `StreamClient` (`ensure`, `step`, `result`, `stop`) and its driver's `set_deploy_dir` hold a Harbor task
environment open between steps, and Harbor's runner knows only its Codex bridge. SSD does not run on Harbor:
the engagement is launched by its own runner, in its own sandbox, with its own CLI driver. So the bridge is this
directory's pipeline, on Hermit's Trainer with one task a step: `run()` is the stream's `step` (work in the same
engagement up to the next boundary), `install()` its `set_deploy_dir`. Nothing of Hermit is copied or patched.

## Turning it on

One switch, `hermit_stream`, **on by default**.

| to switch it off | how |
|---|---|
| for one run | `.venv/bin/python runner/run.py ... --set hermit_stream=false` |
| for every run | `hermit_stream = false` in `harness.toml` |

**Off means plain S800.** Nothing of the self-improving layer is installed, said or saved: no stream, no adapter
section in the always-on file, no `horizon.md`, no `tunables.toml` (the design manager uses its built-in settings,
which are the same numbers), no revision notices, no `s800-final`. What the agent gets from this directory's
neighbour, the adapter, is then only what is S800's own: its skill pages, its codebook and its role pages, as static
files. `method.json`'s `adapter.when_on` lists what exists only for the stream; `run.sh` reads the switch once,
before anything is installed.

On, it needs Hermit in the image: `hermit_package = "hermit-harness==0.2.0"` in `harness.toml` (`install.sh` installs it into `/opt/hermit` when the image is built). Without it the run falls back to the inner loop alone.
`harness.log` says which of the three it was: off, on, or on but not installed. On a developer's host after running `./setup.sh`:

    S800_HERMIT_PYTHON=.venv/bin/python S800_HERMIT_PATH=third_party/hermit bash agents/s800-ssd/test_hermit_stream.sh

To replay a finished engagement through a real learner (no GPU):

    PYTHONPATH=third_party/hermit .venv/bin/python agents/s800-ssd/hermit/stream.py --explore runs/<run>/files/workspace/explore \
        --out <dir> --model claude-sonnet-5-5 --effort max --live <an install root> --replay --login <credentials> \
        --engine <the engine's source at the task's version>

Always give `--engine` on a host: each step's `where.md` then names the one source the learner may read. Without
it the learner, unconfined outside a sandbox, looked for the engine itself and read another project's checkout.

## Comparing outer-loop on vs. off

Two engagements, matched on task, hardware, actor model, initial harness, and final evaluator:

| arm | setting |
|---|---|
| inner loop only | `--set hermit_stream=false` |
| full SSD (inner + outer loops) | `--set hermit_stream=true` (default) |

`report.py --run runs/<frozen> --run runs/<adaptive>` prints, for each: the final score and its validity, the three
numbers (the loop, the speedup reached and accumulated, the first proposal), the best
valid development result over elapsed time, the wall time, the controller's overhead (each update's stages, the
learner's tokens and cost), what the stream took from the agent, the revisions proposed, deployed and rolled back,
and for each revision when the agent was told and what it was later seen to do with it. The main experiments are
not touched.

## The outcome of a run is two things

The serving system in `/workspace`, and the S800 that built it. `outcome.py` keeps the second under the agent's logs
as an adapter laid out like `agents/s800-ssd/adapter` (`s800-final/`), with `CHANGES.md` (the revisions and the
updates) and `changes.patch`. With the stream on it is written when the engagement starts and again after every
installation; with the stream off nothing evolves and nothing is saved. On the host the runner links both under `runs/<id>/outcome/`. Carrying a run's
revisions into `agents/s800-ssd/learned/` for subsequent runs is an explicit manual review step: a revision that carries to the next
task states a generalizable mechanism, and the horizon's verdict, which names this run's records, is emptied first.
