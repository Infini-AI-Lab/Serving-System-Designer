# Discovered cards: optimizations found in engagements, kept apart from the skills' own

Each discovered card is an optimization an engagement found that no skill card held: a design of the agent's own, or an
offer that named no card, kept on the optimization stack or shipped with a gain credited over its parent run on the
same seed and load. The skills' own cards (each layer skill's `techniques.md`) are curated from the field's papers,
repositories and pull requests; these come from runs, so they are a file of their own beside each skill's catalog and
are never mixed into it.

| file | what it holds |
|---|---|
| `skills/<skill>/discovered.md` (for example `skills/serving-cache/discovered.md`) | the discovered cards whose layer that skill owns, beside (never inside) its `techniques.md`, in the same card format |

**A reference from the runs it names, never a plan or a target.** A card states the mechanism, where its code is in the
engine, the measurement that shows it applies, how to bound it and when it fails, in general terms: no task, model or
run numbers (skill_lint.py checks it). Its `- sources:` line names the run it was discovered in (`discovered in <run
key>`) and says `seen once` while it rests on one run; the numbers those runs measured are its entry in the records
(`records/examples.md`), not the card. Look one up when a measurement of this engagement matches it: `techniques
--signal ID` and `explore catalog --signal ID` list the discovered cards under their own heading, after the skills'
cards. A card from a run is weaker evidence than a curated one: measure before you trust it.

**Where the cards come from.** During an engagement, `explore` records a design no card holds that paid as a discovery
and asks the agent to write it up (`explore discovery P<k> ...`). After it, `tools/harvest_discoveries.py RUN` drafts a
card and a records entry for each into `runs/_harvest/discoveries_inbox/<run>.md`; an operator makes the card generic,
fills the TODOs and deletes what is not worth keeping, and `tools/harvest_discoveries.py --promote FILE` appends each
card to its target skill's `discovered.md` and its entry to `records/examples.md`, after the run's acceptance gates,
its review and the held-out pool rule (when a pool file exists) are checked. It writes nothing unless `techniques
--check` and skill_lint pass after it. `tools/harvest_discoveries.py --check` validates every skill's `discovered.md`.

**Where they are.** In S800's source, `agents/s800-ssd/adapter/skills/<skill>/discovered.md`, with this page. They
install with the skills, at the root's `skills/<skill>/`, only while harness.toml's `discoveries` is on (the default);
off, the installed skills hold no `discovered.md` and no copy of this page, and the techniques tool reads none. The
outer loop cannot change them (a fixed part of the adapter, .hermit/adapter.yaml).
