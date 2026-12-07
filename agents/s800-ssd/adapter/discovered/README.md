# Discovered cards: optimizations found in engagements, kept apart from the skills' own

Each card here is an optimization an engagement found that no skill card held: a design of the agent's own, or an
offer that named no card, kept on the optimization stack or shipped with a gain credited over its parent run on the
same seed and load. The skills' own cards (each layer skill's `techniques.md`) are curated from the field's papers,
repositories and pull requests; these come from runs, so they are a store of their own and are never mixed into a
skill's catalog.

| file | what it holds |
|---|---|
| `<skill>.md` (for example `serving-cache.md`) | the discovered cards whose layer that skill owns, in the same card format as a skill's `techniques.md` |

**A reference from one run each, never a plan or a target.** A card states the mechanism, where its code is in the
engine, the measurement that shows it applies, how to bound it and when it fails, in general terms: no task, model or
run numbers (skill_lint.py checks it). Its `- sources:` line names the run it was discovered in (`discovered in <run
key>`) and says `seen once` while it rests on one run; the numbers that run measured are its entry in the records
(`records/examples.md`), not the card. Look one up when a measurement of this engagement matches it: `techniques
--signal ID` and `explore catalog --signal ID` list the discovered cards under their own heading, after the skills'
cards. A card from one run is weaker evidence than a curated one: measure before you trust it.

**Where the cards come from.** During an engagement, `explore` records a design no card holds that paid as a discovery
and asks the agent to write it up (`explore discovery P<k> ...`). After it, `tools/harvest_discoveries.py RUN` drafts a
card and a records entry for each into `runs/_harvest/discoveries_inbox/<run>.md`; an operator makes the card generic,
fills the TODOs and deletes what is not worth keeping, and `tools/harvest_discoveries.py --promote FILE` appends each
card to the file here named after its target skill and its entry to `records/examples.md`, after the run's acceptance
gates, its review and the held-out pool rule (when a pool file exists) are checked. It writes nothing unless
`techniques --check` and skill_lint pass after it. `tools/harvest_discoveries.py --check` validates this store.

**Where it is.** In S800's source, `agents/s800-ssd/adapter/discovered/`. Installed at the root's `discovered/`,
beside `records/` and `skills/` (method.json's `discovered`), only while harness.toml's `discoveries` is on (the
default); off, it is neither installed nor read.
