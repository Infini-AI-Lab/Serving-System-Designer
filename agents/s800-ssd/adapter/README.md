# The S800 adapter

Everything of S800 that learns, as one [Hermit](https://pypi.org/project/hermit-harness/) harness adapter. What is
in this directory may be changed by a learner; nothing outside it may.

```text
adapter/
  ADAPTER.md        the adapter's section of the agent's always-on file, with the stream on: that a stream follows the
                    engagement, the horizon, the settings, the policy, what may change
  exports.yaml      what the agent receives: ADAPTER.md as context, skills/, agents/
  skills/           the pages the agent reads, one directory a skill
    serving-plan/tunables.toml    the method's settings, each inside a fixed range
    serving-plan/policy.toml      the harness's policy: what S800 decides while the agent works (whether windows are
                                  raced, the builders the self-improving process keeps working and on what, the waits
                                  the hook moves, whether the designer is asked when the build line is empty), each knob
                                  inside a fixed range. A self-improving step moves one knob; the hook, `sweep` and the
                                  builder line read it (`explore policy`)
    learned-tools/                the tools a self-improving step adds, with their index
    serving-plan/horizon.md       the review of the path and the directions outside the plan
    serving-plan/codebook.json    the signal codebook the tools read, and codebook.md, its page
  agents/           three role pages: designer, kda, prior-art
  records/          the one store of earlier engagements' examples (examples.md), mistakes (negatives.md, failures.md)
                    and process patterns (patterns.md): a reference for both loops, installed at the root's records/,
                    beside skills/ (records/README.md)
  .hermit/
    adapter.yaml    the manifest: what is learnable, what is fixed
    check.py        what an edit may not do
    EVOLVER.md      the learner's guide
```

**What stays outside, and fixed:** S800's rules (`../CLAUDE.md`: anti-hacking, precision, the workflow), its tools and
their data (`../skills/`: `explore`, `sweep`, `roofline`, the seeds), the hooks, the reviewer and engineer pages
(`../subagents/`), the grader.

**How it reaches the agent.** `../method.json` names this directory (`adapter`). The installer puts `skills/` beside
S800's tools and `agents/` beside its other role pages, so a skill is one directory again where the agent reads it,
and, with the Hermit stream on, `run.sh` composes `ADAPTER.md` into the always-on file after the fixed rules. With
the stream off (`hermit_stream = false`) the agent gets plain S800: the skill pages, the codebook and the role pages
as static files, and none of what exists only for the stream (`ADAPTER.md`, `horizon.md`, `tunables.toml`,
`policy.toml`: without it the policy is S800's own, the file's starting values).

**How it learns.** During an engagement the Hermit stream (`../hermit/`) works on a copy of this adapter made from the
run's installed files, and lays every accepted version back over what the agent reads. Everything a self-improving
step changes is in this directory, so every step is one version of the adapter: a knob of `policy.toml` (moved by
code, priced on the engagement played forward), a tool under `learned-tools/`, or a page (the last two by the
reviewer). A step changes nothing outside it and never ends in words alone. The run's final adapter is
saved with its serving system (`s800-final/` in the run's record). Editing by hand is the same as before: change the
page here.
