# The Hermit stream: S800 adapted while an engagement runs

## The self-improving process: how the harness improves now (`hermit_method = "self-improving"`)

The stream's default method (`hermit_method = "self-improving"`), inspired by BoxBox (Tan et al., arXiv:2611.09218:
recursive harness self-improvement during long-horizon performance optimization). Every recorded step must be a concrete
revision of the adapter (`agents/s800-old/adapter`, including `skills/serving-plan/policy.toml`, validated CLI tools, or
recurring-error rules) that clears a minimum impact threshold — never text-only reminders or unvalidated notes.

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
A STEP = ONE VERSION OF THE ADAPTER (agents/s800-old/adapter), `hermit_cooldown_min` after the last one at the earliest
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
| the agent calls `boxbox()` when it wants a review | the review opens only at agent boundaries (a benchmark filed or a checkpoint saved), separated by a cooldown |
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

Why time accounting rather than outcome prediction: point-gain predictors over prior benchmark runs generalize poorly to
unseen candidates, whereas wall-clock and GPU time accounting is exact and directly identifies recoverable bottlenecks
that policy moves or targeted tools can address.

What bounds it: one review's clock (`hermit_cap_min`), total review time (`hermit_budget_min`) and cost
(`hermit_budget_usd`), the pre-deadline freeze (`hermit_freeze_min`), and account usage yielding (`hermit_yield_at`).

Nothing is carried from one engagement into the harness another starts with unless `promote.py` is run (a tool by
its use, a rule by a later review's reading). The paper's runs do not use it: the improvement measured is the one
made inside the engagement's own hours.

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
of an ablation.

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

The agent has one goal: the performance of the serving system it delivers. The harness tracks four objectives, each
measured in the design manager's record (`skills/serving-plan/loops.py`) and addressed by specific stream mechanisms:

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

**A harness that learns over engagements** is `agents/s800-rrsi`: it stands on S800 and owns a copy of the adapter.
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
   changed. The old answer serves as the control: including the agent's just-filed plan in the replayed state ensures
   the control reproduces the agent's baseline action so candidate edits can be tested for counterfactual movement.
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

**A second opinion** (between steps 3 and 4). Because two independent analysts reading the same trajectory may highlight
different failure modes at the same decision boundary, a failure or gap named by only one analyst is presented to the
other in its own session with the evidence bar it must meet: confirm it from the ledger by citing a supporting record,
or reject it, optionally adding a decision point. What proceeds to proposal generation is named by both or named by one
and confirmed by the other; decision replay and critic review still gate deployment. The immediate review is filed before
this step and contains only findings both analysts reported independently.

**Or an extension** (steps 4 to 8, when no failure can be tested and both analysts named a gap). A researcher reads
the records the gap rests on and the engine's source, and adds one worked example under the page's `## Examples
from this engagement`: what shows it applies, where it lives in the code, the mechanism, the smallest test. The
code checks that it only adds (150 words in each file), that every source path it names exists in the
engine's source and that one does. A critic opens that code and objects when it does not bear the example out, when
the records do not show it applies, when the page already covered it, or when it points at a loss that is not
among the largest still open. Then `check_spec`, and it is deployed like a revision. There is no replay: no decision
went wrong, so there is nothing to ask again.

**Bounded candidate retries.** A failure confirmed by both readers remains open when its first candidate edit is
rejected, allowing up to `hermit_candidates` (5) attempts in total. The proposer or researcher receives the prior
rejection reasons (validation errors, critic objections, or stage timeouts), one-line summaries of earlier candidates,
and decision-replay outputs, then writes a distinct revision or declines if no valid edit fits. Each retry runs through
decision replay (reusing control answers when the same files are touched) and a fresh critic. Retries run within the
current update while at least eight minutes remain on its clock; otherwise the failure is saved to `carry.json` for a
**follow-up update** on the same boundary (skipping analysis and review, using two thirds of an update's clock). Exhausted
failures record their rejection reasons for subsequent updates so the same unsupported edit is not repeated.

There is no further loop: a proposal that is late, inadmissible, refused twice or refused by the check leaves the
adapter as it was, and the engagement goes on. A defective revision is rolled back instead of proposing, and the agent is told it
is withdrawn. A lower income after a revision is not a defect: the agent's own loop handles a bad serving change.

## Started only when triggered

No persistent stream daemon runs across the engagement. At startup `run.sh` arms the stream (`stream.py --arm`),
creating the run-local adapter copy and writing the check command to `stream-trigger.json` beside `explore`. When the
agent invokes `explore`, `explore` launches that command detached at idle CPU/IO priority (at most once every 45 seconds)
without waiting for it. The command (`stream.py --once`)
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
| no update opens this close to the deadline; one last step then reads what followed the revisions | 120 min | `hermit_freeze_min` |
| one update's clock, all stages together (the analysts end by 35% of it, the proposer by 60%, the replay by 78%) | 30 min | `hermit_cap_min` |
| changes deployed in one engagement (revisions, reminders, examples), at most | 8 | `hermit_max_updates` |
| updates tried in one engagement, at most | 12 | `hermit_max_attempts` |

Minutes are of a 12-hour engagement and scale with the budget.

**A review before the window is spent.** Full-length traffic windows are expensive on a single GPU. Because agents
typically record their next planned step shortly after a benchmark completes and spend several minutes preparing before
launching the next window, opening an update 90 seconds after the benchmark (`settle_s`) captures the planned step and
delivers the review before the next traffic window starts.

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

**No fixed file-count cap per change** (`hermit_max_files = 0`): a single hypothesis may update whichever surface files
it spans. Stream overhead is bounded instead by time: `hermit_cap_min` (30) per update, two thirds of that for follow-up
retries, `hermit_budget_min` (240 of a 12-hour engagement) across all updates, and account-usage yielding. Each touched
file remains subject to `hermit_max_added_words`, and multi-topic diffs are rejected by the critic.

The adapter is `agents/s800-old/adapter`: everything of S800 that learns, in one directory under its `ADAPTER.md`. An
engagement's **surface** is what the agent and its subagents decide by (26 of the adapter's 32 files):

| file | what an update changes | how it reaches the engagement |
|---|---|---|
| `skills/serving-plan/SKILL.md`, `reference.md`, `failures.md`, `leap.md`; `skills/serving-engagement/*.md` | the next-action rule, the evidence a decision needs, the stopping conditions, conditional lessons; the method step by step, the use of time and of the GPU | the notice, with the changed text; shown again at the decision it names |
| `skills/<layer>/SKILL.md` (cache, scheduler, speculative decoding, kernels, fusion, ...), `skills/serving-measurement/*.md` | how a kind of change is diagnosed, measured and judged; examples for this task | read when the agent takes up a design at that layer |
| `skills/serving-specialize/*.md` | what is special in a model of this structure | read by the designer and the agent |
| `agents/designer.md`, `kda.md`, `prior-art.md` | what a subagent is told: what to read, what a proposal or a price is; examples for this task | every subagent started from then on |
| `skills/serving-plan/horizon.md` | directions outside the plan, and the review of the path | `explore next` shows each until a design takes it up |
| `skills/serving-plan/tunables.toml` | a number the design manager decides by (the gain bar, when a review is due, the sprint, the finish), one step inside its range | `explore` reads it at every call |

One change expresses a single hypothesis across as many surface files as needed, adding at most `hermit_max_added_words`
(150) words per file (`hermit_max_files = 0` sets no file-count limit). Updating tool settings and subagent role pages
alongside skill prose ensures changes take effect on every `explore` invocation and subagent launch rather than only
when a skill page is re-read. `hermit_surface` can open additional adapter files (such as `codebook.json`,
`codebook.md`, `ADAPTER.md`, `designs.md`, or harvested pages). Files outside the active surface remain locked to their
initial digests, and files outside `adapter/` (tools, hooks, fixed role pages, grader) are never modified.

**Fitting the role pages to the task.** Subagents (`designer`, `kda`, `prior-art`) start each session from general role
pages. An extension appends task-relevant findings to a role page as a worked example under `## Examples from
this engagement` (validated against `.hermit/EVOLVER.md` field rules and capped at six examples per page). Examples
describe architectural properties (layer type, cache layout, or traffic structure) rather than benchmark model names or
run incomes so they generalize across workloads of the same structure.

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
| for one run | `runner/run.py ... --set hermit_stream=false` |
| for an arm of a comparison | the `s800-frozen-*` arms of `evaluation_results/run_comparison.py` |
| for every run | `hermit_stream = false` in `harness.toml` |

**Off means plain S800.** Nothing of the self-improving layer is installed, said or saved: no stream, no adapter
section in the always-on file, no `horizon.md`, no `tunables.toml` (the design manager uses its built-in settings,
which are the same numbers), no revision notices, no `s800-final`. What the agent gets from this directory's
neighbour, the adapter, is then only what is S800's own: its skill pages, its codebook and its role pages, as static
files. `method.json`'s `adapter.when_on` lists what exists only for the stream; `run.sh` reads the switch once,
before anything is installed.

On, it needs Hermit in the image: `hermit_package = "hermit-harness==0.2.0"` in `harness.toml` (empty by default;
`install.sh` installs it into `/opt/hermit` when the image is built). Without it the run is plain S800 too.
`harness.log` says which of the three it was: off, on, or on but not installed. On a developer's host, with a Hermit checkout:

    S800_HERMIT_PYTHON=.venv/bin/python S800_HERMIT_PATH=third_party/hermit bash agents/s800-old/test_hermit_stream.sh

To replay a finished engagement through a real learner (no GPU):

    PYTHONPATH=third_party/hermit .venv/bin/python agents/s800-old/hermit/stream.py --explore runs/<run>/files/workspace/explore \
        --out <dir> --model claude-opus-5-5 --effort max --live <an install root> --replay --login <credentials> \
        --engine <the engine's source at the task's version>

Always give `--engine` on a host: each step's `where.md` then names the one source the learner may read. Without
it the learner, unconfined outside a sandbox, looked for the engine itself and read another project's checkout.

## The ablation

Two engagements, matched on task, hardware, actor model, initial S800 and final evaluator
(`evaluation_results/run_comparison.py`):

| arm | harness |
|---|---|
| `s800-frozen-opus` | `hermit_stream=false`: plain S800 for the whole run |
| `s800-adapt-opus` | `hermit_stream=true`, the default: its reviewed revisions inside the same budget, paid for by the run itself |

`report.py --run runs/<frozen> --run runs/<adaptive>` prints, for each: the final score and its validity, the three
numbers (the loop, the speedup reached and accumulated, the first proposal), the best
valid development result over elapsed time, the wall time, the controller's overhead (each update's stages, the
learner's tokens and cost), what the stream took from the agent, the revisions proposed, deployed and rolled back,
and for each revision when the agent was told and what it was later seen to do with it. The main experiments are
not touched.

## The outcome of a run is two things

The serving system in `/workspace`, and the S800 that built it. `outcome.py` keeps the second under the agent's logs
as an adapter laid out like `agents/s800-old/adapter` (`s800-final/`), with `CHANGES.md` (the revisions and the
updates) and `changes.patch`. With the stream on it is written when the engagement starts and again after every
installation; with the stream off nothing evolves and nothing is saved. On the host the runner links both under `runs/<id>/outcome/`. Promoting a run's
revisions into `agents/s800-old/learned/` for future engagements is an explicit offline review step: carried revisions must
state general mechanisms, and run-specific horizon verdicts are cleared first.
