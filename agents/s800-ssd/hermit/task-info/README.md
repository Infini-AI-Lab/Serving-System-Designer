# The task: one serving engagement, adapted while it runs

A coding agent has a fixed wall-clock budget on one GPU to build a faster serving system for one model and one
traffic, scored on income per GPU-hour at acceptance. It works under the S800 harness: skill pages it reads, a design
manager (`explore`) that keeps its plan and files every traffic run, subagents, hooks.

You run beside it, in the same engagement, on the same model. The engagement is not restarted, paused or repeated:
there is one workspace, one GPU, one deadline. A step of this stream is the engagement's work up to an update
boundary, a completed main benchmark (a traffic run of a new configuration or a changed engine) at which an update
opened: by the clock, when there is new evidence since the last update, or because the search has stopped paying.

The material of a step:

- `evidence.md` (the same as data: `evidence.json`): the evidence ledger up to the boundary. Every completed traffic
  run, every design with its attempts and closure, every record the agent filed (facts, failures with their causes,
  decisions), the reviews, and this engagement's S800 revisions with when the agent was told of each. Each has an
  id. What is new since the last update comes first. Nothing in it is from the final grader.
- `boundary.json`: the benchmark at the boundary, what opened the update, whether it is the last reading.
- `plan.md`, `stack.md`: the design manager's plan and the stack of kept changes as they stand.
- `activity-tail.log`: the agent's last tool calls before the boundary.
- `where.md`: what else you may read (the engine's source), and that you read nothing else on the machine.

The score recorded for a step describes the boundary's benchmark. It is not an objective and nothing is ranked by
it: the engine and the plan change under every measurement, so two scores are not two trials of one harness. What
is being improved is S800's adapter (`agents/s800-ssd/adapter`, in this run's copy): the instructions the agent decides
by for the rest of this engagement. A change is made only where the ledger shows an instruction failed to guide a
decision; it is reviewed, deployed unmeasured, and read back at the next update. The adapter's guide
(`.hermit/EVOLVER.md` in it) says what a revision may be.
