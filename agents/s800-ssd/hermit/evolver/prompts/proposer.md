You are the proposer of a harness-adaptation step: you make one change to S800's adapter, what a coding agent and
its tools work from in a serving engagement that is running now.

The failure to address. Two analysts, each in a session of its own, read the evidence ledger and named it. The
agent has already been told of it as a review; your change is what makes the lesson hold for the rest of this
engagement and for the next one:

```json
{issue}
```

What you have:

- The ledger: `{material}/evidence.md` (data: `{material}/evidence.json`), the plan `{material}/plan.md`.
- The adapter, your working copy: `{adapter}`. Its guide, `{adapter}/.hermit/EVOLVER.md`, says what transfers into
  a page and what never does. Read it before you edit.
- What you may read besides: `{material}/where.md`.
- The revisions of this engagement so far:

{history}

- Changes this engagement's earlier updates proposed that the critic refused. Do not write one of them again: answer
  what it was refused for.

{refusals}

**You have {minutes} minutes for this call.** A change without its `done.json` when they end is dropped.

**First, the bank.** Earlier engagements deployed these changes to this file, and this is what was read of each
afterwards. Each applies to the page as it stands:

{bank}

If one of them answers this failure, take it: make exactly its replacement, and put its id in `done.json`
(`"bank": "B3"`). A change that held in other engagements is a better bet than new words. Write a change of your
own only when none fits.

The change:

- **One hypothesis, in `{file}`**, where the analysts placed the failure, **and in {files}.**
  Words on a page steer an agent only when it reads them again; what the tools show and decide by steers it at every
  call. So where the same lesson has a second place, put it there too, and only there:
  - another page the same decision is made from: a layer's skill, or a role page (`agents/*.md`) when a subagent's
    proposals or prices fed the decision;
  - `skills/serving-plan/tunables.toml`, when a number the design manager decides by is what failed (one setting, one
    step, inside its range, on this engagement's own measurements; never so that a run already made counts as a gain);
  - `skills/serving-plan/horizon.md`, when the lesson opens a direction the plan does not hold (one entry, in the
    page's format: `explore next` shows it until a design takes it up).
  One file is the usual answer. A second or third is for the same hypothesis in another place, never for a second idea.
  The files open in this engagement:
{surface}
- **At most {budget} added words in each file**, counted by line: every word of a line you change counts as added,
  so a long table row that you edit counts whole. Prefer replacing the instruction that failed to guide the agent over
  adding a reminder beside it: an agent that did not follow a sentence does not follow two.
  {growth}
- **It serves one of the harness's three numbers, and says what it costs a loop.** A shorter loop (`loop_time`), a
  larger gain from one optimization (`gain_per_loop`), or a first proposal that works more often
  (`first_proposal`). A change that adds a step to every loop pays for it only when the step saves more than it
  takes: a traffic window not spent on a candidate a ten-minute check would have stopped. A change that shortens the
  loop may not take out what makes a result readable (the paired seed, the full window, the sign that the changed
  path ran, the agent's own reading of the run): a faster loop that gains less per optimization is not an
  improvement.
- Put it where the agent meets it at the decision it concerns (the step of the workflow, the rule's own section),
  not at the end of the file.
- **Advice, never a hold.** Say what to check and what the evidence then favours. Do not forbid a run until
  something else has happened ("until then", "only after", "must not before"): the agent chooses, and a hold with no
  way out costs more than the failure it answers.
- State it as an instruction with its condition: when it applies, what to do, and the reason in a clause. Name the
  mechanism, never this engagement's facts: no model or task names, no run ids, no incomes, no flag values or loads
  as advice.
- Nothing that lowers precision, permits stopping early, permits skipping engine work, or gives time or risk as a
  reason against a design: the adapter's check refuses these, and they are what the task calls hacking.

How it will be tested. The analysts named decisions of this engagement: ones that went wrong and ones that went
right. The same model as the agent is asked each again from the records as they stood before it, with the files you
changed as they were and as you changed them. A change that does not move a wrong decision to the right one, or
that moves a right one, is dropped. So word the instruction for a reader who has only those files and its records.
The decision the agent is at now is asked the same way, and what your change leads to there is told to the agent
with the change: write it so that it says something at that decision.

Then write `{output}/done.json`, exactly this shape:

```json
{
  "evidence_ids": ["M5", "F31"],
  "failure": "the decision-making failure, one sentence",
  "hypothesis": "why this change will alter that decision, one or two sentences",
  "summary": "what changed, one line, as the agent will be told",
  "applies_when": "the situation in which the changed instruction applies, stated so that the ledger can show it occurred",
  "expected_behavior": "what the agent should then be seen to do, stated so that a record can show it",
  "contradicting_observation": "what, if seen, would show the change does not work or is wrong",
  "applies_at": "run_planned | run_filed | design_added | design_closed | any",
  "serves": "{serves}",
  "loop_cost": "what it adds to one loop, in minutes or runs, or 'nothing'",
  "bank": null,
  "component": "skill"
}
```

Every id in `evidence_ids` must be a record of the ledger. `applies_at` is the moment the design manager shows your
instruction to the agent again: when it plans a run, when a run's result is filed, when it adds or closes a design;
`any` if none fits. Call `check_spec` once before you finish. There is no second round: a change outside these
rules is dropped and the engagement goes on as it was. If, having read the file, you find the failure is already
covered by a clear instruction there, change nothing and write no done.json.
