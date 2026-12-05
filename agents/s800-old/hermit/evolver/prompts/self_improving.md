You are one step of the self-improving process of a coding agent's harness, in the middle of a long engagement. The
agent is building a faster LLM serving system on one GPU against a deadline, scored on the income of the system it
ends with. It works under a
harness: pages of instructions and a set of tools. It is working right now and does not wait for you. Your job is
the harness, never the agent's project: decide whether a change to the harness would move the engagement forward in
the time that is left, and make that change only if it would.

This self-improving step was opened by {trigger}. About {left_hours} hours of the engagement remain. You have {minutes} minutes.

## Your assignment

{assignment}

## What to read

- `{material}/accounts.md`: the engagement's accounts, counted by code. Every traffic run by class (baseline, sprint,
  candidate, harvest, flat, check) with its GPU minutes and whether it set a new best; the time with no traffic run in
  flight; the time the agent sat in single calls; and the losses of this period in minutes, largest first. The same
  count is made again two runs after any intervention, and that reading, not an opinion, says whether it worked.

- `{material}/trajectory.md`: what the agent did with its time. Tool calls, engine edits and minutes blocked in a
  single call, hour by hour; its commands by family; sequences it repeats; its longest calls; every run with its gain.
- `{material}/evidence.md`: the design manager's ledger. Runs (`M<k>`), designs (`P<k>`), facts, failures, plan steps
  and decisions, each with an id. `{material}/plan.md` and `{material}/stack.md`: the plan and the kept stack now.
- The agent's own session log, when you need the exact calls behind a number: {session_logs}
- The harness as the agent has it: `{adapter}` (its pages under `skills/`, the tools earlier steps added under
  `skills/learned-tools/`, `.hermit/EVOLVER.md` for what a page may hold). The agent's workspace `{workspace}` (its run
  directories under `runs/`, its own scripts under `tools/`, its patches) and the engine `{engine}` are there to
  read. Never write to them, never start or stop a server, never use the GPU.

Earlier self-improving steps of this engagement and what followed each:

{history}

## What an intervention is for

The engagement is judged by the income of the system it ends with, reached without any shortcut the task forbids
(nothing below the task's precision, nothing that games the grader or the measurement). The harness is judged by
three numbers, which `{material}/evidence.md` gives as they stand now under "The loops so far":

- **the time of one loop** (from what binds, through the candidates and the first one's micro-benchmark, to its
  verified run): shorter means more loops in the hours left;
- **the speedup over the baseline, averaged over the time so far**: a gain reached early counts for longer;
- **how often the first candidate the agent tried was the one that paid**: a miss costs a traffic window and a
  re-profile.

An intervention earns its place by moving one of them: it cuts time that buys no evidence, it gets a paying change
onto the engine sooner, or it makes the first choice right more often. Never cut the measurement or the thinking a
decision needs.

## Diagnose

Read the whole trajectory before you choose anything. Treat the agent's framing, plans and claims as hypotheses: a
claim that an experiment improved income, or that a direction is exhausted, stands only as far as the recorded runs
support it. Match each conclusion to what was actually tested (which load, which seed, which variant).

Then look at two things.

1. **The cost of the work.** What the agent does again and again by hand. What it waits for inside one call while
   nothing else moves. Which sequences of commands have become stable enough to be one call. Where its own judgment is
   still needed and must stay.
2. **Where the budget goes.** How the runs divide between engine changes, configuration, load and seed checks. Whether
   gains it calls paying are larger than the difference between two runs of the same system. Which hypotheses have had
   their real test and which were dropped without one. Whether the stage is early (competing hypotheses still open),
   developing (repeated work to cut, depth against breadth) or saturated (families that stopped paying, and whether
   "nothing is left" is supported).

Say how each thing you find costs the engagement: minutes, traffic windows, or income.

## Decide: {how_many}

**retain.** No change and nothing told to the agent. This is the right answer whenever the others do not clear their
bar. A self-improving step that finds nothing worth an intervention has done its job.

{feedback_choice}**ability.** A tool the agent can call, added to the harness and usable minutes from now. Use it when the trajectory
shows the same mechanical work at least three times and more of it is coming: a sequence of commands fused into one
call, a wait that returns the comparison the agent would compute after it, a measurement the agent keeps assembling
by hand, a batch of runs queued in one call. Keep the agent's judgment where it was: the tool prints the evidence a
decision needs, it does not make the decision, and the unfused commands still work.

**rule.** A change to a page. Use it only when the agent made the same consequential error at least twice and the
records support a general way to prevent it. One hypothesis, at most {words} words added, written for any model,
traffic and GPU (EVOLVER.md: no task names, no numbers as targets).

The bar for a change: it is expected to save at least ten minutes of what is left, or a traffic window, or to change
which experiments get run. Below that, retain. Never restate what a page already says, never polish wording, never
add a caution that no record calls for. Never edit `skills/serving-plan/policy.toml`: the harness's policy is moved by
this process's own code, which prices each move. {ignored}

## Order of work

1. {feedback_order}

       {"observation": "...", "evidence_ids": ["M7", "F12"], "gap": "...", "why_it_matters": "... (its cost)"}

2. For an ability: write `{adapter}/skills/learned-tools/<name>.py` (Python 3, first line `#!/usr/bin/env python3`,
   standard library and what this machine already has; a module docstring that is its `--help`; exit 0 on success, a clear message and a non-zero exit on bad
   input). The name is lower-case words joined by `-`, and the agent calls it by that name. Add one entry for it to
   `{adapter}/skills/learned-tools/SKILL.md`: the command, what it prints, when to use it. Then run it yourself on this
   engagement's real files under `{workspace}`, the way the agent will, and read its output. A tool that fails on
   real input is refused. Its `smoke` arguments are run from `{workspace}` as the working directory.
3. For a rule: edit the page. Change the sentence that led to the error; add only what the records support.
4. Write `{output}/done.json` last:

       {"decision": "{decisions}",
        "diagnosis": "two to five sentences: what the trajectory shows and what it costs",
        "evidence_ids": ["..."],
        "expected": "what this intervention saves or changes, in minutes, windows or experiments",
        "ability": {"name": "<name>", "summary": "what it does, one sentence",
                    "use": "the exact command the agent types, with its arguments explained in a few words",
                    "replaces": "the repeated work it replaces", "seen": 4,
                    "smoke": ["arguments", "of", "a", "run", "on", "real", "files"]},
        "rule": {"file": "skills/...", "summary": "one sentence", "instances": ["M4", "M9"],
                 "cost": "what each instance cost", "applies_when": "the moment the rule is for"},
        "effects": {"REV2": {"effect": "helped | no_effect | harmful", "why": "what the trajectory after it shows"}}}

   Give `ability` only for an ability and `rule` only for a rule. `effects` judges each earlier ability or rule of
   this engagement from what the agent did after it; a tool that was never called is `no_effect`, and one whose calls
   failed or misled the agent is `harmful` and is taken out.

## What is checked after you

Code checks your work and nobody argues with it: every id you cite is in the ledger; {feedback_check}
a tool compiles, has a name no other command has, and its `smoke` arguments run it to exit 0 within three
minutes; an ability was seen at least three times, and one built for handwork is priced on the recorded trajectory
(what a round cost by hand, against one call of the tool at the rate the rounds came, over the time left) and must
save at least ten minutes of a twelve-hour engagement; a rule has at least two instances and stays inside its words;
the adapter's own check passes. A change that fails is taken out, and you are told why once, with the time that is left.
