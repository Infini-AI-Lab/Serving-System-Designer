# The learned layer

What S800 learns from its own engagements through the improvement loop. Every file here lands over the page it replaces
when the agent's image is built: `skills/<skill>/<file>` over the installed skill, `agents/<name>.md` over a subagent,
and `orientation.md` appended to the first message.

Nothing is written here by hand. `evaluation_results/continuous.py promote C<k>` (or Hermit's
`agents/s800-continuous/hermit/deploy.py`) copies the S800 page in the first time, applies the gated edit, and records
it in `roadmap/learning_ledger.md`. The rules for what may enter are `agents/s800-old/skill_lint.py` and the report
`roadmap/reports/Agentic continual learning without overfitting.md`.

No page has been promoted yet: S800's own pages carry what the reviews of earlier engagements found. A promoted page
shadows its S800 page, so a later hand edit to that page must be made here too. To see what differs:
`diff -ru agents/s800-old/adapter/skills agents/s800-old/learned/skills`.
