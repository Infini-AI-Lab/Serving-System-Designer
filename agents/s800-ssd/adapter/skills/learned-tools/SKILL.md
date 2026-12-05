---
name: learned-tools
description: "Tools this harness gained during engagements, each built from work an agent was seen repeating by hand. Read the list before you type the same sequence of commands a third time, and when a notice names a tool."
---

# Learned tools

skip when: no notice has named a tool, and you are not about to type a sequence of commands you have typed before.
cost: about 0.3k tokens to read; each tool's `--help` is a few lines.

While you work, the outer loop (the harness's self-improving process, beside you, where one runs) reads your
trajectory and may add a tool here: a sequence of
commands you kept typing, as one call; a wait that returns the comparison you compute after it; a batch of runs
queued at once. A notice from
`explore` tells you when one arrives, with its command. Each was run on an engagement's real files before it was
kept. A tool prints the evidence a decision needs and decides nothing, and the commands it fuses still work.

Call a tool by its name (`<name> --help`). When one fails or misleads you, say so in a record (`explore fact "..."
--from <log>`): the outer loop's next step reads it and repairs or removes the tool.

## Tools

No tool has been added yet.
