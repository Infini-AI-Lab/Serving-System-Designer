# The records: earlier engagements, in one store

What earlier engagements measured and got wrong, kept in one place instead of on the skill pages. The skills hold the
method: mechanisms, code paths, formulas, the measurement that shows a pattern applies, and the field's sources. The
records hold the examples: what was done, on what structure, and what the run's own record showed.

| page | what it holds | looked up with |
|---|---|---|
| [examples.md](examples.md) | one entry an example: a design, a probe or a way of working, its layer, the codebook signals and the structure it rests on, and what was measured | `explore examples [WORDS] [--signal ID] [--layer L] [--structure S]`, `explore examples show E<k>` |
| [negatives.md](negatives.md) | concrete mistakes, each with the check that catches it; a detector shows one when it fires | `explore negatives WORDS`, `explore negatives N3`, `explore work P<k>`, the finish's `ship` checklist |
| [failures.md](failures.md) | failure causes that recurred, each with the precondition it needs | `explore negatives W3`, `explore work P<k>` |
| [patterns.md](patterns.md) | how whole engagements spent their hours and the GPU | the reviewer reads it against the record |

**A reference for both loops, never a plan or a target.** The inner loop (the main agent) and the outer loop (the
designer, the readers, the reviewer) look an entry up when a measurement of this engagement matches it: the profile
names its signal, a detector fires, the structure is the same. Nothing here is a design to repeat, a list to work
through or a gain to expect, and a design no entry holds is as valid. Every number is a development measurement from the
run the entry names (`seen`), never a graded result, and never an expectation for the task in front of you. The records
may name the runs they come from, since they are records; the skill pages name no task and no run (skill_lint.py).

**How it grows.** After an engagement, `tools/harvest_negatives.py --agent s800-ssd RUN` drafts candidate
mistakes and process findings from the run's own records, an operator edits them, and `--promote` adds them to
negatives.md (a pattern seen in a second run becomes a row of patterns.md, a mistake seen twice a row of failures.md).
`evaluation_results/continuous.py` proposes deltas to these pages from training runs like any other asset. The outer
loop may add to the records during an engagement (they are on its surface, hermit/stream.py), and the examples it adds
to a page while it runs (`## Examples from this engagement`) are moved here after the engagement (hermit/promote.py),
each naming the engagement. A design no card held that paid (a discovery, `explore discoveries`) is drafted after
the engagement by `tools/harvest_discoveries.py RUN` as a generic card for the discovered store (`adapter/discovered/`,
apart from the skills' catalogs) and an entry here with its numbers; `--promote` adds both. An operator moves an
example here, not onto a page, when a review finds one: the pages keep only the pattern and the measurement that shows it, with a pointer here where useful.

**Where it is.** In S800's source, `agents/s800-ssd/adapter/records/` (a part of the Hermit adapter). Installed, the
root's `records/`, beside `skills/` (agents/_lib/cli/install_method.py, method.json's `records`); `explore` finds it
in either place. The blind ablation arm drops it whole (evaluation_results/ablation/blind.py).
