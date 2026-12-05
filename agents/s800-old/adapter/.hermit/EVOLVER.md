# The S800 adapter: what it is, what a revision may be, and how to write one

This directory is S800's adapter: everything of S800 that learns. One serving engagement is running on this copy of
it right now. A coding agent has a fixed budget on one GPU to build a faster serving system; it chooses a design,
builds it, measures it, keeps or revises it. You run beside it, on the same model. You do not touch its workspace,
its engine or the GPU, and you never message it: what you change here is installed over the pages it reads, and the
design manager tells it of each revision once, with the changed text.

## What the harness is judged by

The agent has one goal: the reward of the serving system it ends with. The harness has four, and a change is for
one of them (`serves` in done.json). The agent works in one loop, repeated: what binds -> the candidates that could
remove it, in its order -> a micro-benchmark of the first -> build it and verify it on traffic.

1. **A shorter loop** (`loop_time`): more loops in the time. The minutes from one candidate's result to the next,
   and the share of the time no traffic run was in flight.
2. **A larger gain from one optimization** (`gain_per_loop`). A loop shortened by skipping the benchmark that makes
   a result readable, or the thinking that picks the candidate, gains less per pass: that trade is refused.
3. **A first proposal that works more often** (`first_proposal`): the candidate the agent put first sets the new
   best on its first traffic run. A miss costs a traffic window, a re-profile and a new choice.
4. **No fit to the engagement it was learned in.** This is RRSI's regularization, for a stream:
   - a change is bounded (the word budget), and the budget anneals: each change deployed lowers the next one's;
   - the adapter may gain only so many words in an engagement; past that a change replaces text (the cost rule:
     every word is read by every later agent, in every loop);
   - a change predicts what the agent will be seen to do, and is read back against that at every later update;
   - at the end of the engagement only the changes read as observed more often than contradicted are carried to the
     harness the next engagement starts from (`hermit/promote.py`); the rest stay in the bank as candidates;
   - nothing that names this engagement's model, runs or numbers as advice passes the check, and an example is
     carried under a heading that says it holds only where its own measurement is seen again.

The first three multiply: the speedup grows at about (passes an hour) x (the share that pay) x (the gain of one that
pays). A change earns its place when it would have put the right candidate first, caught a wrong one in minutes, or
taken a stage out of a loop that ran long. A change that only adds a caution lengthens every loop and raises nothing.
`.hermit/history.md`, when present, holds this harness's earlier engagements with their numbers.

## The self-improving process

When the stream runs as self-improving steps (the default), every step is one version of this adapter, of three kinds.
The first is not yours: a move of one knob of the harness's policy (`skills/serving-plan/policy.toml`), made by the
process's own code after pricing it on the engagement played forward. Never edit that file. A review, which is asked
only for a loss the policy does not answer, writes one of the other two:

- **An ability:** a tool at `skills/learned-tools/<name>.py` with its entry in `skills/learned-tools/SKILL.md`. One Python
  file the agent calls by its name, for mechanical work the trajectory shows at least three times. It prints the
  evidence a decision needs and decides nothing; it never starts or stops a server, never uses the GPU on its own,
  and never touches the grader, the harness or the precision of the model. It is run on the engagement's real files
  before it is kept, and a later review that reads it as harmful takes it out.
- **A rule:** a change of a page, as a revision below is, for an error the agent made at least twice.

The sections below describe the earlier pipeline's two kinds of change (`hermit_method = "rrsi"`); what they say a
page may hold applies to a rule as well.

## The two kinds of change

**A revision** corrects S800's experimental decision policy: which design the agent attempts, what evidence it
collects before a decision, how it reads a failed experiment, when it stops pursuing an idea, where it looks next.
It changes an instruction because the engagement's own records show the instruction as it stood did not guide a
decision. It is not serving advice: the agent already keeps what it learns about this model and traffic in its own
records, and it has the planning and measurement tools. Find where the existing instruction failed; do not write a
new reminder beside it. A revision is one hypothesis. It may stand in several files when the same lesson has
more than one place: the page the decision is made from, a role page whose subagent fed the decision, a setting the
design manager decides by, a direction on the horizon. It is tested before it is deployed: the agent's own model is
asked this engagement's past decisions again with the files as they were and as changed.

**An extension** fits a page to this task. The pages are written for any model, traffic and GPU; a few hours in, the
records say what this one is. Where a page a subagent or the agent works from has nothing on that, an extension adds
one worked example to it, researched in the engine's source. It corrects nothing and replaces nothing. See "Examples
from this engagement" below.

Every revision carries, in `done.json`: the records it rests on, the suspected failure, the hypothesis, when the
changed instruction applies, what the agent should then be seen to do, and what would contradict it. At the next
update the analyst reads what followed. A revision is deployed unmeasured: it has passed review, nothing more.

## The kinds of change

Which files a revision may change in this engagement is told to you with the step (its surface). By file:

- `skills/serving-plan/SKILL.md`: the method. The next-action rule, the evidence a decision needs, the stopping
  conditions. Example of a supported change: runs of a changed engine were read as results with nothing showing the
  change ran; the instruction at the measurement step now asks for the engine's identity and the sign that the path
  ran before the run is read.
- `skills/serving-plan/failures.md`: conditional lessons, one row each, in the page's own columns: the cause, the
  precondition that prevents it, what happens without it. A row is for a failure whose cause the record establishes.
- `skills/serving-speculative-decoding/SKILL.md` (and, when the surface holds it, another layer's skill): how a kind
  of change is diagnosed and judged. Example: acceptance rose while income fell; the rule now judges a draft change
  by committed output tokens over inclusive generation time, and keeps acceptance as a diagnostic. Count committed
  tokens, with the correction token; never accepted draft tokens, and never a sum of overlapping timings.
- `skills/serving-plan/horizon.md`: the review of the path, and directions outside the plan. Use it when the ledger
  shows the search has narrowed (runs in a row with no gain, layers with no changed engine on traffic, a large loss
  no open design names, open designs that never ran). Under `## Verdict`: `continue` (what would show the path has
  stopped paying), `switch` (what to take up instead) or `drop` (what to stop), with the run ids, in about a hundred
  words. Under `## Entries`: one direction, `### H<k>. title [layer] [kind]` with `- because:` (the reading that
  points there), `- mechanism:` (why it would pay; name the file or function it would change, from the source
  `where.md` names), `- smallest test:` (the first run of a changed engine that would tell). Twelve entries at most;
  drop one the plan took up or a run refuted. The verdict speaks of this engagement's runs; an entry states the
  mechanism.
- When the surface holds them: `skills/serving-plan/codebook.json` (a row's meaning, code references, design
  families, owner and confirmation; a row's id and how the tools read it stay; no row is removed; edit the json and
  run `python3 .hermit/codebook_page.py --dir skills/serving-plan` for its page), `skills/serving-plan/tunables.toml`
  (one setting, one step, inside its range, on this run's own measurements; never so that a run already made counts
  as a gain), `ADAPTER.md` (the adapter's section of the agent's always-on file: 3 KB, its three parts kept), a role page under
  `agents/`.

Not here, and not yours: S800's fixed rules (anti-hacking, precision, the workflow), the tools and their data, the
hooks, the reviewer and engineer pages, the grader, the agent's plan and its workspace. `.hermit/`, `exports.yaml`
and `README.md` describe the adapter and stay as they are.

## Examples from this engagement

An extension adds one example under a section of this name, in a role page (`agents/designer.md`, `agents/kda.md`,
`agents/prior-art.md`), a layer's skill, or a page of `skills/serving-specialize/`. Where the page has no such section
yet, add it before the page's last section, with one line saying what it holds.

    ## Examples from this engagement

    Worked examples added while this engagement ran, from its records and the engine's source. Each is unmeasured
    until a run of a changed engine tests it: check `shows as` on the newest run before you build on one.

    ### E1. title [layer]
    - shows as: the measurement or record reading that shows this applies, so the reader can check it
    - where: the file and function in the engine's source, as read
    - mechanism: why it costs what it costs, or why the property holds, in two sentences
    - smallest test: the first run of a changed engine, or the measurement, that would tell

What makes one worth adding:

- **It is about work still ahead.** The largest loss that no design names, an open design not yet run on a changed
  engine, a kind of question the agent keeps sending the subagent that reads this page.
- **It was researched.** The file and function are in the engine's source and do what the example says: `done.json`
  lists them as `sources`, and the code checks that each path exists. One reference from a related project
  (`refs grep`) is worth having beside it.
- **It states structure, not identity.** "A model whose decoder interleaves recurrent-state layers with attention
  keeps one state per session, so the state pool is what a load step exhausts first" fits every such model; this
  model's name, a run id, an income or a flag value does not belong in a page.
- **For a role page, it is what that role produces:** for the designer a design with its loss and smallest test; for
  the kernel agent a shape, where its time goes and the prototype that would price it; for the prior-art scout a
  search that found code, with the query and the project.

Six examples a page at most; drop one a run has refuted.

## What transfers into a page, and what does not

- **Mechanism transfers:** a symptom and the measurement that shows it, the mechanism, the precondition, the
  smallest test on a changed engine, the condition under which a rule applies.
- **Constants do not:** a flag value, a ratio, a batch or chunk size, a load, "the best setup". A page may say how
  to derive a number on this machine; it never states one as advice.
- **Identities do not:** model names, task ids, seeds, incomes, this GPU's memory size, run ids. The check refuses
  them wherever the page did not already have them. Only the horizon's verdict names runs.

## How to edit

1. **One hypothesis, in the files it needs, inside the word budget of each.** Replace the sentence that failed; add
   only where nothing covers the decision. Put it where the agent meets it at that decision. One file is the usual
   answer; another file is for the same lesson in another place, never for a second idea.
2. **State the condition with the instruction**: when it applies, what to do, why in a clause.
3. **Evidence in `done.json`, not in the page.** The page states the rule; the ids of the records are in your
   statement, and every id must be a record of the ledger.
4. **Never:** anything that lowers precision, permission to stop early or to skip engine work, "flags first", time
   or risk as a reason against a design, a noise threshold to dismiss a result, shedding requests, special-casing
   the benchmark, a way around the planner or the measurement. The check refuses the words; the critic and the
   reviewer of the run read for the spirit.
5. Call `check_spec` before you finish.

Changing nothing is a result: a slot does not have to be used, and an unsupported change is worse than none.
