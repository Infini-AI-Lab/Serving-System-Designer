You are the researcher of a harness-adaptation step: you add one worked example to S800's adapter, what a coding
agent and its subagents work from in a serving engagement that is running now. The pages are written for any model,
traffic and GPU; your example makes one of them fit this task.

The gap to close. Two analysts, each in a session of its own, read the evidence ledger and named it:

```json
{gap}
```

What you have:

- The ledger: `{material}/evidence.md` (data: `{material}/evidence.json`), the plan `{material}/plan.md`.
- The adapter, your working copy: `{adapter}`. Its guide, `{adapter}/.hermit/EVOLVER.md`, says what an example is and
  what never goes into a page. Read its section on examples before you edit.
- What you may read besides, and nothing else: `{material}/where.md`. It names the engine's source this engagement
  serves with.
- The changes of this engagement so far:

{history}

- Changes this engagement's earlier updates proposed that the critic refused. Do not write one of them again: answer
  what it was refused for.

{refusals}

**You have {minutes} minutes for this call.** An example without its `done.json` when they end is dropped. Spend
about half of them on the research.

Research first. An example that the engine's code does not bear out sends a subagent, and then a traffic window,
the wrong way.

1. Read the records the gap rests on, and the properties, facts and code records around them (`grep` the ledger).
2. Find the mechanism in the engine's source: the function and file where the loss arises, or where the property the
   records name is decided. `grep -n` for the names the records use. Read enough of the code to say what it does at
   the load the records show, and what would have to change.
3. Where `refs` exists, look for how a related project handles the same thing (`refs grep "..." --repos
   deepinfer,sglang,vllm`): one reference is enough, and none is an answer too.

Then the example:

- **In `{file}`**, where the analysts found the gap, and in {files}. Another file is for the
  same example where another reader needs it: the layer's skill beside a role page, or one direction in
  `skills/serving-plan/horizon.md` when the example opens a design the plan does not hold. The files open in this
  engagement:
{surface}
- **Under the page's `## Examples from this engagement` section.** If the page has none yet, add it before the
  page's last section, with exactly these two lines under the heading (a critic refuses a section without them):
  "Worked examples added while this engagement ran, from its records and the engine's source. Each is unmeasured
  until a run of a changed engine tests it: check `shows as` on the newest run before you build on one."
  Each example is
  `### E<k>. title [layer]`, then `- shows as:` (the measurement or record reading that shows this applies, so the
  reader can check it on the newest run), `- where:` (the file and function in the engine's source, as you read it),
  `- mechanism:` (why it costs what it costs, or why the property holds, in two sentences), `- smallest test:` (the
  first run of a changed engine, or the measurement, that would tell).
- {growth}
- **At most {budget} added words in each file, and at most 45 removed. Add; do not rewrite.** The code counts
  before anything is read: every word of a line you add or change counts as added, the section's heading and its
  two lines included, and a changed line's old words count as removed. So do not edit a long existing line, in this
  file or any other; over either number the example is refused unread. The page's general sections stay as they are,
  with one exception: where a sentence of the page tells its reader to do, for the case your example covers, what
  the example shows to mislead, give that sentence its condition (a clause, with "see E<k>") in the same change. A
  page that says two things is refused, and so is an example that states a rule for every task from this one's
  measurement: say under what reading it holds.
- **Say only what you read in the code.** A critic opens every function you name: an example whose `where` or
  `mechanism` says more than those lines do (which state is evicted, what a cap keeps, what a flag controls) is
  refused, and so is one the page or a neighbouring page already states. Quote the behaviour, not your inference.
- **The smallest test is a measurement, not a setting.** "Turn X off" or "set X above Y" because this traffic has a
  property is a rule for this task: write the reading that tells a later agent whether the mechanism is at work.
- State the mechanism and the structure it rests on (the kind of layer, cache, scheduler path or traffic shape), so
  that the example is right for any task with the same structure. Never this engagement's identities: no model or
  task names, no run ids, no incomes, no flag values or loads as advice. The adapter's check refuses them.
- Nothing that lowers precision, permits stopping early or skipping engine work, or gives time or risk as a reason
  against a design.

Then write `{output}/done.json`, exactly this shape:

```json
{
  "evidence_ids": ["F12", "M4"],
  "failure": "what the page lacked for this task, one sentence",
  "hypothesis": "what a reader of the page will now do that it would not have, one or two sentences",
  "summary": "what was added, one line, as the agent will be told",
  "applies_when": "the situation in which a reader should use the example, stated so that the ledger can show it occurred",
  "expected_behavior": "what the agent or a subagent should then be seen to do, stated so that a record can show it",
  "contradicting_observation": "what, if seen, would show the example is wrong or does not help",
  "applies_at": "run_planned | run_filed | design_added | design_closed | any",
  "sources": ["python/sglang/srt/path/file.py:120", "deepinfer:path/file.py:88"],
  "component": "subagent"
}
```

Every id in `evidence_ids` must be a record of the ledger. `sources` are the code you read: a path under the engine's
source that `where.md` names (relative to it, with a line), or `repo:path:line` for a related project. Every path
you give into the engine must exist; at least one is needed. Call `check_spec` once before you finish. There is no
second round. If the research shows the gap is not one (the page covers it, or the code does not bear the records'
reading out), change nothing and write no done.json.
