# The learned layer

What SSD (`s800-ssd`) promotes across engagements through its continual-learning loop. Every file placed here overlays
its counterpart when the agent's image is built: `skills/<skill>/<file>` over the installed skill, `agents/<name>.md`
over a subagent, and `orientation.md` appended to the first message.

Nothing is written here by hand: promoted edits must pass `agents/s800-ssd/skill_lint.py` (which enforces zero
task-identity leakage and native-precision rules). Empirical findings from earlier engagements live in
`agents/s800-ssd/adapter/records/`. To inspect any promoted overlay diff:
`diff -ru agents/s800-ssd/adapter/skills agents/s800-ssd/learned/skills`.
