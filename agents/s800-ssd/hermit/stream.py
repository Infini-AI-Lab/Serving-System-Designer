#!/usr/bin/env python3
"""The Hermit stream of one engagement: streaming harness adaptation with RRSI's proposal regularization.

    stream.py --explore DIR --out DIR --model MODEL [--effort max] [--live ROOT ...] [--activity FILE] [--deadline T]
              [--login FILE] [--engine DIR] [--surface PATH ...] [--every-min 90] [--review-gap-min 30]
              [--freeze-min 120] [--cap-min 30] [--max-updates 8] [--max-attempts 12] [--on-failure true] [--on-plan true]
              [--on-ask true] [--max-files 3] [--bank FILE] [--yield-at 0.75] [--replay] [--script FILE] [--fresh]

Two loops run in one engagement. The serving loop is the agent's: choose a design, build it, measure it, keep or
revise. The harness loop is this stream's, and it works as the engagement's advisor: at a decision point of the agent
(a completed experiment, a failure, a step or decision it filed, a question it asked) two readers go through the
evidence and the agent is given their review; where an instruction failed to guide a decision, one change is made to
S800 (in up to three files: the instruction, and what the tools show beside it), tested on the engagement's own
decisions and deployed; where a page lacks what this task's records show, a researched example is added to it; and the
next update reads what the agent did with each. The engagement keeps its workspace, its GPU and its deadline; nothing
is restarted or paused.

It is Hermit's Trainer with one task a step, in order, one pass. The task is "the engagement's work up to the next
update boundary" (pipeline.py, the bridge to the running engagement), the learner is StreamingRRSIEvolver
(evolver/streaming_rrsi.py), the adapter is the run's copy of agents/s800-ssd/adapter (make_copy.py), the check is the
adapter's own (.hermit/check.py). This file is the wiring: it builds the copy, writes the run's config, gives the
learner a login, and starts `python -m hermit train`.

  --explore   the engagement's design-manager directory ($TASK_WORKDIR/explore)
  --out       where the copy, the config, the material and Hermit's run directory go (under $AGENT_LOGS, not /workspace)
  --model     the learner's model: the agent's own (AGENT_CONFIG's `model`)
  --live      an install root the accepted adapter is installed over (it holds ADAPTER.md, `skills/` and the role
              pages); repeat for each root. The copy is made from the first one; without any, from agents/s800-ssd/adapter
  --login     a Claude Code credentials file for the learner (the run's lent login: an access token, no refresh token).
              The learner's home gets a link to it, so a renewed token is picked up at the learner's next call. Without
              it, on a key (ANTHROPIC_API_KEY and the endpoint in the environment), the variables are passed through.
  --surface   a file of the adapter a change may touch (a path or a pattern); repeat. Default: the pages the agent and
              its subagents decide by, and the method's settings (SURFACE below)
  --max-files the files one change may touch (0, the default: no count; one hypothesis wherever it has a place)
  --candidates  how many candidates one failure or gap gets (5): a refused change is followed by another, in the same
              update while its clock has room and in a follow-up update otherwise
  --budget-min  the time all updates may take together (240, of a 12-hour engagement): the stream's own clock
  --learner-model, --learner-effort   the model and effort of the learner's own sessions, when not the agent's
  --anneal-words, --growth-words      RRSI's two budgets (evolver/streaming_rrsi.py)
  --every-min, --review-gap-min, --freeze-min, --cap-min, --max-updates, --max-attempts, --min-new, --review-after
              the schedule (pipeline.py says what each is); minutes are of a 12-hour engagement and scale with the budget
  --yield-at  the share of one of the account's usage windows at which the stream gives way to the agent (yielding.py):
              at or over it no update opens. The stream and every session it starts run at the lowest CPU priority
  --arm       at the engagement's start: prepare the stream, leave its trigger beside `explore`, and end. No process
              of the stream is kept; the design manager starts `--once` at the agent's decision points
  --once      the trigger's call: look whether a boundary is due, make that update and any that follows at once, end
  --replay    --explore is a finished engagement's: the boundaries its schedule would have had are handed out in order
  --script    tests: a JSON file of canned replies in place of the model
  --fresh     a new learner session every step (default: one session, resumed, so the guide and pages are read once)

S800 arms it when `hermit_stream` is on and Hermit is importable (agents/s800-ssd/run.sh `--arm`); it then runs only
when triggered (`--once`), and an update in flight is stopped with the engagement. It never touches /workspace, the engine, the GPU or the agent's session.
"""
import argparse
import contextlib
import json
import re
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "skills" / "serving-plan"))
import search_policy  # noqa: E402  the search policy the first-principles stream moves
sys.path.insert(0, str(HERE))
import make_copy  # noqa: E402
import yielding  # noqa: E402

# Default editable adapter surface: skill SKILL.md and companion pages, engagement/measurement/specialization guides,
# `records/*.md`, subagent role pages (`agents/*.md`), `horizon.md`, `tunables.toml`, and `skills/learned-tools/*.py`.
# Other adapter files (codebook, catalog, `ADAPTER.md`) remain read-only unless explicitly listed in `hermit_surface`.
SURFACE = ("skills/*/SKILL.md", "skills/serving-engagement/*.md", "skills/serving-measurement/*.md", "records/*.md",
           "skills/serving-plan/reference.md", "skills/serving-plan/leap.md", "skills/serving-plan/horizon.md", "skills/serving-specialize/*.md",
           "agents/*.md", "skills/serving-plan/tunables.toml", "skills/learned-tools/*.py")
WINDOWS = 24                # windows of `max_attempts` the Trainer has tasks for: one each hold of an engagement (pipeline.degraded)
LOOKS = 96                  # self-improving: the looks at a benchmark or a checkpoint that may find nothing to revise in one engagement (each
                            # is a task of the Trainer's, though not a step of the process: a 24-hour engagement has about seventy benchmarks)
POLICY = "skills/serving-plan/policy.toml"       # the harness's policy (revise.py): a self-improving step's own file, open whatever the surface is
OFFERS = "skills/serving-plan/offers.json"       # the outer loop's designs (explore offer -> pipeline -> first_principles/evolver.py)
PASS_ENV = ("ANTHROPIC_BASE_URL", "ANTHROPIC_API_KEY", "ANTHROPIC_MODEL", "ANTHROPIC_DEFAULT_OPUS_MODEL",
            "ANTHROPIC_DEFAULT_SONNET_MODEL", "ANTHROPIC_DEFAULT_HAIKU_MODEL", "CLAUDE_CODE_EXTRA_BODY",
            "CLAUDE_CODE_MAX_OUTPUT_TOKENS", "CLAUDE_CODE_MAX_CONTEXT_TOKENS", "S800_DISCOVERIES")


# Restrict environment variables passed to Hermit's Evolver (`sandbox.env` / `sandbox.evolver.env`) so credential
# tokens are not exposed via environment inheritance; `first-principles` uses file I/O only, and `self-improving`
# authenticates via symlinked credential files (falling back to `ANTHROPIC_API_KEY` only when no login file is used).
EVOLVER_ENV = ("LANG", "LC_ALL", "TMPDIR", "USER", "TZ", "S800_DESIGN_SOURCE", "IS_SANDBOX",
               "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC", "CLAUDE_CODE_DISABLE_AUTO_MEMORY",
               "GIT_AUTHOR_NAME", "GIT_AUTHOR_EMAIL", "GIT_COMMITTER_NAME", "GIT_COMMITTER_EMAIL")
EVOLVER_ENV_PREFIXES = ("TASK_", "SE_")
SECRET_ENV = ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "CLAUDE_CODE_OAUTH_TOKEN", "AGENT_API_KEY")


def evolver_env(env, method, login):
    """The names of the variables the Evolver may see: the engagement's own (TASK_*, SE_*), the locale and the CLI's
    non-secret settings. A self-improving learner without a login file runs on an API key in the environment, which it
    then keeps (with its endpoint); no other secret passes."""
    names = {k for k in env if k in EVOLVER_ENV or k.startswith(EVOLVER_ENV_PREFIXES)}
    names |= {k for k in PASS_ENV if k in env and k not in SECRET_ENV}
    if method != "first-principles" and not login:
        names |= {k for k in ("ANTHROPIC_API_KEY", "ANTHROPIC_BASE_URL") if k in env}
    return sorted(names)


def sandbox_config(names):
    """Hermit's sandbox section with the Evolver's variables, in the form the installed Hermit takes: the pinned release
    (hermit-harness 0.2.0, in the sandboxes) lists them in `sandbox.env`; the newer checkout moved them to
    `sandbox.evolver.env` and refuses the old key."""
    section = {"enabled": False}         # the learner already runs inside the engagement's own sandbox
    try:
        import hermit
        defaults = (Path(hermit.__file__).parent / "defaults.yaml").read_text()
    except (ImportError, OSError, TypeError):
        defaults = ""
    sandbox = defaults.split("\nsandbox:", 1)[1].split("\nmodel:", 1)[0] if "\nsandbox:" in defaults else ""
    if re.search(r"(?m)^  evolver:", sandbox):
        section["evolver"] = {"env": names}
    else:
        section["env"] = names
    return section


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--explore", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--effort", default="")
    ap.add_argument("--live", action="append", default=[])
    ap.add_argument("--activity", default="")
    ap.add_argument("--deadline", type=float, default=0.0)
    ap.add_argument("--login")
    ap.add_argument("--engine", default="", help="the engine's source the learner may read (read-only)")
    ap.add_argument("--outcome", help="where the run's S800 is saved (default: s800-final beside --out)")
    ap.add_argument("--always-on", default="")
    ap.add_argument("--surface", action="append", default=[])
    ap.add_argument("--max-added-words", type=int, default=150)
    ap.add_argument("--every-min", type=float, default=90)
    ap.add_argument("--review-gap-min", type=float, default=30)
    ap.add_argument("--freeze-min", type=float, default=120)
    ap.add_argument("--cap-min", type=float, default=30)
    ap.add_argument("--max-updates", type=int, default=8)
    ap.add_argument("--max-files", type=int, default=0, help="the files one change may touch (0: no count; the clock and the word budget bound it)")
    ap.add_argument("--candidates", type=int, default=5, help="candidates one failure or gap gets: a refused change is followed by another")
    ap.add_argument("--budget-min", type=float, default=240, help="the time all updates may take together, of a 12-hour engagement")
    ap.add_argument("--learner-model", default="", help="the model of the analysts, proposer, researcher and critic (default: the agent's own); "
                                                        "the decision replay's probes stay on the agent's")
    ap.add_argument("--learner-effort", default="", help="their effort (default: the agent's)")
    ap.add_argument("--anneal-words", type=int, default=15, help="each change deployed lowers the next one's word budget by this")
    ap.add_argument("--growth-words", type=int, default=500, help="the net words the adapter may gain in one engagement")
    ap.add_argument("--on-ask", default="true", help="true|false: a question the agent asks (`explore advise`) opens an update")
    ap.add_argument("--ask-gap-min", type=float, default=10, help="... this long after the last update, at the least")
    ap.add_argument("--max-attempts", type=int, default=24)
    ap.add_argument("--on-failure", default="true", help="true|false: a failure the agent files opens an update after the gap")
    ap.add_argument("--on-plan", default="true", help="true|false: a plan step the agent files opens an update after the gap")
    ap.add_argument("--settle-s", type=float, default=90, help="a boundary's ledger runs this long past it: the agent's next step")
    ap.add_argument("--on-kept", default="true", help="true|false: a main benchmark that set a new best opens an update after the gap")
    ap.add_argument("--on-failed-run", default="true", help="true|false: a main benchmark that failed its gate opens an update after the gap")
    ap.add_argument("--stall-min", type=float, default=60, help="with no main benchmark completed for this long, an update opens by the clock (0: never)")
    ap.add_argument("--probe-effort", default="", help="the effort of the replay's sessions (default: the agent's own)")
    ap.add_argument("--yield-at", type=float, default=yielding.YIELD_AT, help="the share of a usage window at which the stream gives way")
    ap.add_argument("--bank", default=str(HERE / "bank" / "bank.json"), help="earlier engagements' revisions (bank.py)")
    ap.add_argument("--min-new", type=int, default=2)
    ap.add_argument("--method", default="rrsi", choices=["rrsi", "self-improving", "first-principles"],
                    help="first-principles: change the search policy from measured outcomes; self-improving: trajectory review; rrsi: the analysts, proposer, replay and critic")
    ap.add_argument("--profile-focus", default="false", type=str.lower, choices=["true", "false"],
                    help="first-principles: prioritize a loss that dominates the latest scored traffic profile")
    ap.add_argument("--review", default="targeted", choices=["targeted", "always"],
                    help="self-improving: targeted (the accounts name the largest recoverable loss; it is told first, and goes to the reviewer "
                         "only when telling did not lower it or only a tool removes it) or always (a free review at every self-improving step)")
    ap.add_argument("--cooldown-min", type=float, default=30, help="self-improving: the least time between two reviews, of a 12-hour engagement")
    ap.add_argument("--budget-usd", type=float, default=0.0, help="what all the stream's sessions may cost together (0: no bound)")
    ap.add_argument("--build", default="true", help="self-improving: true|false: when the agent goes on waiting with nobody building after it was "
                                                    "told, a step starts a builder for the first open design of the build line itself")
    ap.add_argument("--build-usd", type=float, default=0.0, help="... and what all such sessions may cost together (0: no bound)")
    ap.add_argument("--point-usd", type=float, default=None, help="the dollars of builder and designer sessions a point of income at the deadline is "
                                                                     "worth: every move of the harness is priced per dollar at this rate (default revise.POINT_USD; 0: dollars are free)")
    ap.add_argument("--scout", default=str((json.loads(os.environ.get("AGENT_CONFIG") or "{}") or {}).get("hermit_scout") or "false"),
                    help="a short search session (the prior-art role) before each designer session; its sources are the designer's first input")
    ap.add_argument("--prepare", default=str((json.loads(os.environ.get("AGENT_CONFIG") or "{}") or {}).get("hermit_prepare") or "false"),
                    help="true: while the build line is idle, a session writes the first part of an offer nobody took (builder.start_preparer). Off "
                         "by default to avoid duplicate patch work on offers already being built")
    ap.add_argument("--design-source", default=os.environ.get("S800_DESIGN_SOURCE") or "",
                    help="the engagement's design source (run.sh's S800_DESIGN_SOURCE: catalog, advise or any); a triggered start is given "
                         "it here, since explore starts the stream with a few variables only")
    ap.add_argument("--engagement", default="/engagement", help="where the agent's checkpoints are recorded (finish.json)")
    ap.add_argument("--bin", default="/usr/local/bin", help="self-improving: where a tool's command is linked, on the agent's PATH")
    ap.add_argument("--workspace", default="/workspace", help="self-improving: the agent's workspace, which a review reads and a tool is tried in "
                                                             "(a replay on a host: runs/<run>/files/workspace)")
    ap.add_argument("--review-after", type=int, default=3)
    ap.add_argument("--replay", action="store_true")
    ap.add_argument("--script")
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--arm", action="store_true", help="prepare the stream and leave: it then starts only when the design manager triggers it")
    ap.add_argument("--once", action="store_true", help="the trigger's call: make the update that is due, and any that follows at once, then end")
    ap.add_argument("--watch", action="store_true", help="the harness's watchdog (run.sh): re-arm a stream that died, or look in when none was triggered for long")
    a = ap.parse_args()
    if a.deadline and a.activity:
        # the trigger's command keeps the deadline the stream was armed with; the runner writes the one in force beside the
        # activity log when it moved a live run's deadline (runner/run.py DEADLINE_FILE)
        with contextlib.suppress(OSError, ValueError):
            a.deadline = float((Path(a.activity).resolve().parent / "task-deadline").read_text())
    if a.design_source:
        os.environ["S800_DESIGN_SOURCE"] = a.design_source        # builder.offers_flow reads it: the two-loop engagement
    nice = yielding.lower_priority()              # the machine is the agent's first: the server, the load generator, its builds
    logs = str(Path(a.activity).resolve().parent) if a.activity else ""
    surface = [x for item in a.surface for x in item.replace(",", " ").split()] or list(SURFACE)
    if a.method == "self-improving" and POLICY not in surface:
        surface.append(POLICY)
    if a.method == "first-principles":
        # POLICY: the harness's own policy, moved by a priced step; OFFERS: the outer loop's designs, the design manager's catalog
        surface = ["skills/serving-plan/search.json", search_policy.DIRECTION_FILE, POLICY, OFFERS]
    if backend_of(logs) == "codex":
        # Codex reads a role from a TOML file the install wrote from its page: a changed page could not be laid over it.
        surface = [x for x in surface if not x.startswith("agents/")]
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    first = a.live[0] if a.live and (Path(a.live[0]) / "skills").is_dir() else None
    if (out / "root" / ".hermit" / "baseline.json").is_file() and (out / "copy").is_dir():
        # A restarted harness (a preemption, a resume): the stream goes on from Hermit's own record. The copy and its
        # baseline are the ones made when the engagement began; rebuilt now, they would take the learned pages for the start.
        root, copy = out / "root", out / "copy"
        files = json.loads((root / ".hermit" / "baseline.json").read_text())["files"]
    else:
        root, copy, files = make_copy.build(first, out, a.engine or None, surface)
    steps = a.max_attempts + 1                    # every update that may be tried, and the last reading at the freeze
    if a.method == "self-improving":
        steps += LOOKS                            # ... and the looks that revise nothing, which are not among them
    # A window of attempts reopens after each hold (pipeline.degraded), so the Trainer must not run out of tasks before the
    # freeze: a run whose tasks are done is finished, and a finished run is never started again. These are ids, not work.
    steps *= WINDOWS
    if a.replay and not (Path(a.explore) / "memory.json").is_file():
        sys.exit(f"stream: no memory.json under {a.explore}")
    ids = [f"b{k:03d}" for k in range(1, steps + 1)]
    (out / "tasks.jsonl").write_text("".join(json.dumps({"id": i}) + "\n" for i in ids))
    (out / "stream.txt").write_text("\n".join(ids) + "\n")
    sys.path.insert(0, str(HERE))
    import pipeline
    if not a.replay and not a.script:
        revive(a, out, pipeline)                  # a Trainer run that ended before the freeze goes on under a new name
    name, start_from = pipeline.run_name(out), str(copy)
    if name != "stream":
        start_from = next((r["from"] for r in reversed(pipeline.read_jsonl(out / "revivals.jsonl")) if r.get("name") == name and r.get("from")), str(copy))
    env = dict(os.environ)
    evolver = {"name": str(HERE / ("first_principles" if a.method == "first-principles" else "evolver")),
               "resume": not a.fresh and not a.script}
    params = {"history": str(out), "surface": surface, "max_added_words": a.max_added_words, "cap_min": a.cap_min,
              "web_search": False, "backend": backend_of(logs), "bank": str(Path(a.bank).resolve()) if a.bank else "",
              "probe_effort": a.probe_effort, "logs": logs, "yield_at": a.yield_at, "max_files": a.max_files, "engine": a.engine, "candidates": a.candidates,
              "anneal_words": a.anneal_words, "growth_words": a.growth_words, "method": a.method, "workspace": a.workspace, "review": a.review,
              "live": [str(Path(p).resolve()) for p in a.live],
              # The build line (builder.py): whether a self-improving step may start a builder itself, what all of them may cost,
              # and what a builder needs to be started at all.
              "build": str(a.build).lower() in ("true", "1", "yes"), "build_usd": a.build_usd, "point_usd": a.point_usd, "freeze_min": a.freeze_min, "scout": str(a.scout).lower() in ("true", "1", "yes"),
              "login": a.login or "", "replay": bool(a.replay), "explore": str(Path(a.explore).resolve())}
    evolver["params"] = params
    if a.script:
        params["script"] = str(Path(a.script).resolve())
    elif a.method != "first-principles":
        params.update({"model": a.learner_model or a.model, "tools": ["check_spec"]})
        if a.learner_model and a.learner_model != a.model:
            params["probe_model"] = a.model               # a probe stands in for the agent: it is asked on the agent's model
        if a.learner_effort or a.effort:
            params["effort"] = a.learner_effort or a.effort
        if params["backend"] == "codex":
            # A Codex engagement: the learner's sessions are Codex's too, signed in through a link to the run's own
            # login file (the lent ChatGPT login, runner/codex_login.py), as below for Claude Code.
            link_login(out, codex_auth(logs), "auth.json")
            params["home"] = []
        elif a.login:
            # The learner signs in with the run's lent login (an access token, no refresh token). Its home gets a LINK to
            # that file and Hermit is told to copy nothing: Hermit's own way is a copy made when a step starts, and the
            # host renews the token every few hours, which revokes the old one at once. With a copy, the step in flight
            # at a renewal failed ("OAuth token revoked", step 5 of the first timing run); through the link the CLI reads
            # the new token at its next call, as the agent's own session does. The home is Hermit's for this run
            # (<run>/workspace/agent_home, hermit/agent/evolver/agent.py `settings`).
            link_login(out, a.login)
            params["home"] = []
            for name in ("ANTHROPIC_API_KEY", "ANTHROPIC_BASE_URL", "CLAUDE_CODE_OAUTH_TOKEN", "CLAUDE_CONFIG_DIR"):
                env.pop(name, None)                       # a subscription login runs through the CLI's own endpoint
        else:
            params["home"] = []
            params["env"] = {name: f"${name}" for name in PASS_ENV if os.environ.get(name)}
    config = {
        "data": {"tasks": str(out / "tasks.jsonl"), "train": str(out / "stream.txt"), "step_size": 1, "shuffle": False},
        "task_info": str(HERE / "task-info"),
        "agent": {"name": f"{HERE / 'pipeline.py'}:run", "concurrency": 1,
                  "params": {"explore": str(Path(a.explore).resolve()), "out": str(out), "live": [str(Path(p).resolve()) for p in a.live],
                             "activity": a.activity, "deadline": a.deadline, "replay": a.replay,
                             "outcome": a.outcome or str(out.parent / "s800-final"), "always_on": a.always_on,
                             "engine": a.engine, "logs": logs, "yield_at": a.yield_at, "once": bool(a.arm or a.once),
                             "scout": str(a.scout).lower() in ("true", "1", "yes"), "backend": backend_of(logs),
                             "engagement": a.engagement, "bin": a.bin if a.method == "self-improving" else "",
                             "schedule": {"every_min": a.every_min, "review_gap_min": a.review_gap_min, "freeze_min": a.freeze_min,
                                          "cap_min": a.cap_min, "max_updates": a.max_updates, "max_attempts": a.max_attempts, "budget_min": a.budget_min,
                                          "min_new": a.min_new, "review_after": a.review_after,
                                          "on_failure": str(a.on_failure).lower() in ("true", "1", "yes"),
                                          "on_plan": str(a.on_plan).lower() in ("true", "1", "yes"),
                                          "on_ask": str(a.on_ask).lower() in ("true", "1", "yes"), "ask_gap_min": a.ask_gap_min,
                                          "settle_s": a.settle_s, "stall_min": a.stall_min,
                                          "method": a.method, "profile_focus": a.profile_focus == "true",
                                          "cooldown_min": a.cooldown_min, "budget_usd": a.budget_usd,
                                          "on_kept": str(a.on_kept).lower() in ("true", "1", "yes"),
                                          "on_failed_run": str(a.on_failed_run).lower() in ("true", "1", "yes")}}},
        "judge": {"path": str(HERE / "pipeline.py"), "name": "score"},
        "template": str(root), "start_from": start_from, "evolver": evolver,
        "sandbox": sandbox_config(evolver_env(env, a.method, a.login)),   # the Evolver sees no token (EVOLVER_ENV)
        # The learner keeps its own clock (cap_min, all stages together); the Trainer's is a backstop behind it. The
        # stream ends itself when no boundary is left (the learner's step returns `stop`).
        "trainer": {"run_name": name, "output_dir": str(out / "hermit"), "epochs": 1, "allow_early_stop": True,
                    "call_timeout_min": int(a.cap_min) + 5},
    }
    (out / "stream.yaml").write_text(json.dumps(config, indent=1) + "\n")     # JSON is YAML
    # Populate required sandbox CLI environment defaults directly so triggered or manual invocations (`--once`) run
    # consistently even when launched outside `run.sh`'s driver environment (including `IS_SANDBOX=1` when uid is 0).
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        env.setdefault("IS_SANDBOX", "1")
    env.setdefault("CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC", "1")
    env.setdefault("CLAUDE_CODE_DISABLE_AUTO_MEMORY", "1")
    env.setdefault("GIT_AUTHOR_NAME", "s800-hermit"); env.setdefault("GIT_AUTHOR_EMAIL", "s800-hermit@localhost")
    env.setdefault("GIT_COMMITTER_NAME", "s800-hermit"); env.setdefault("GIT_COMMITTER_EMAIL", "s800-hermit@localhost")
    import fnmatch
    opened = sum(1 for f in files if any(fnmatch.fnmatch(f, pattern) for pattern in surface))
    if not a.once and not a.watch and a.method == "self-improving":
        print(f"stream: the self-improving process ({len(files)} files in the copy, {copy}): a review of the agent's trajectory after a benchmark it filed or a "
              f"checkpoint it saved, {a.cooldown_min:g} min apart at the least, each at most {a.cap_min:g} min; all of them at most {a.budget_min:g} min"
              f"{f' and ${a.budget_usd:g}' if a.budget_usd else ''}; it retains the harness, tells the agent one concern, or adds a tool or a rule; reviewer "
              f"{'scripted (no model)' if a.script else (a.learner_model or a.model) + (' at ' + (a.learner_effort or a.effort) if (a.learner_effort or a.effort) else '')}; "
              f"{'replaying ' + a.explore if a.replay else 'following ' + a.explore}; at niceness {nice}, giving way to the agent at {a.yield_at:.0%} of a usage window", flush=True)
    elif not a.once and not a.watch and a.method == "first-principles":
        print(f"stream: Hermit outer loop follows {a.explore} and updates {surface[0]} from the measurement ledger. "
              f"Up to {a.max_attempts} policy transitions before the finish phase. No model calls.", flush=True)
    elif not a.once and not a.watch:
        print(f"stream: {len(files)} files in the copy ({copy}), {opened} of them open to a change ({'at most ' + str(a.max_files) + ' files' if a.max_files else 'no limit of files'}, "
          f"{a.candidates} candidates a failure); at most {a.max_updates} changes in {a.max_attempts} updates and {a.budget_min:g} min, about every {a.every_min:g} min and at the agent's decision points; learner "
          f"{'scripted (no model)' if a.script else (a.learner_model or a.model) + (' at ' + (a.learner_effort or a.effort) if (a.learner_effort or a.effort) else '') + (' (probes on ' + a.model + ')' if a.learner_model and a.learner_model != a.model else '')}; "
          f"{'replaying ' + a.explore if a.replay else 'following ' + a.explore}; at niceness {nice}, giving way to the agent "
          f"at {a.yield_at:.0%} of a usage window", flush=True)
    agent = config["agent"]["params"]
    if a.watch:
        return watch(a, out, agent)
    if a.arm:
        return arm(a, out, agent)
    if a.once:
        return once(a, out, agent, env)
    code = subprocess.run([sys.executable, "-m", "hermit", "train", "--config", str(out / "stream.yaml")], env=env,
                          cwd=str(out)).returncode
    lay_over_last(out, a, agent)
    return code


# ------------------------------------------------------------------ started only when triggered
# Rather than running as a persistent daemon, `--arm` prepares the adapter copy at startup and writes `stream-trigger.json`
# beside `explore` in each live root. When `explore` runs (at most once every 45 s), it spawns `--once` detached to check
# whether a boundary is due, execute any due update(s), and exit immediately.

def trigger_files(live):
    return [Path(root) / "skills" / "serving-plan" / "stream-trigger.json" for root in live if (Path(root) / "skills" / "serving-plan").is_dir()]


def backend_of(logs):
    """The CLI this engagement runs on (the harness's cli.json beside the agent's logs): `codex`, `deepseek`, or `claude`. The
    learner's and the builders' own sessions run on it, as the agent does."""
    try:
        name = json.loads((Path(logs) / "cli.json").read_text()).get("name")
    except (OSError, ValueError, AttributeError, TypeError):
        name = ""
    return name if name in ("codex", "deepseek") else "claude"


def codex_auth(logs):
    """The Codex agent's login file: its home's auth.json, or what that links to (the lent login)."""
    path = Path(logs) / "codex" / "auth.json"
    return Path(os.readlink(path)) if path.is_symlink() else path


def link_login(out, login, name=".credentials.json"):
    """The learner's home holds a link to the run's lent login. A link that already points there is left as it is: a
    triggered stream comes through here at every trigger, also while an update's sessions are reading it."""
    sys.path.insert(0, str(HERE))
    import pipeline
    home = pipeline.run_dir(out) / "workspace" / "agent_home"
    home.mkdir(parents=True, exist_ok=True)
    link, target = home / name, Path(login).resolve()
    if link.is_symlink() and Path(os.readlink(link)) == target:
        return
    if link.is_symlink() or link.exists():
        link.unlink()
    link.symlink_to(target)


def arm(a, out, agent):
    sys.path.insert(0, str(HERE))
    import pipeline
    argv = [x for x in sys.argv[1:] if x != "--arm"]
    # Persist environment-derived settings explicitly into the trigger command since `explore` invokes it with a minimal env.
    for flag, value in (("--design-source", a.design_source), ("--scout", a.scout), ("--prepare", a.prepare)):
        if flag not in argv and value:
            argv += [flag, str(value)]
    log = str(Path(a.activity).resolve().parent / "hermit.log") if a.activity else str(out.parent / "hermit.log")
    spec = {"cmd": [sys.executable, str(HERE / "stream.py"), *argv, "--once"], "log": log, "pass_env": list(PASS_ENV), "gap_s": 45}
    for path in trigger_files(agent["live"]):
        tmp = path.with_name(path.name + ".new")
        tmp.write_text(json.dumps(spec, indent=1) + "\n")
        os.replace(tmp, path)
    relaid = relay_laid(out, agent["live"])
    if relaid:
        print(f"stream: the harness was installed again over this stream's versions (a resume): {len(relaid)} file(s) laid back: "
              + ", ".join(sorted({Path(x).name for x in relaid})), flush=True)
    try:
        pipeline.due(agent)
    except pipeline.StreamEnds as e:
        print(f"stream: armed, and already over: {e}", flush=True)
    linked = pipeline.link_tools(agent["live"], agent.get("bin"))      # the tools this harness carries from earlier engagements, as commands
    if linked:
        print(f"stream: {len(linked)} tool(s) of earlier self-improving steps are on the agent's PATH: {', '.join(Path(x).name for x in linked)}", flush=True)
    when = {"self-improving": "after a benchmark or checkpoint", "first-principles": "when the search policy needs to change"}.get(
        a.method, "at the agent's decision points")
    print(f"stream: armed. No process is kept: it starts {when}, from {len(trigger_files(agent['live']))} trigger(s) beside `explore`.", flush=True)
    return 0


def once(a, out, agent, env):
    import fcntl
    sys.path.insert(0, str(HERE))
    import pipeline
    lock = open(out / "stream.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        return 0                                  # an update is running: it looks for the next boundary itself when it is done
    run_dir = pipeline.run_dir(out)

    def noted(what):
        """Every trigger leaves a line (triggers.jsonl): that the design manager reached the stream, and what it found."""
        with open(out / "triggers.jsonl", "a") as f:
            f.write(json.dumps({"t": time.time(), "found": what}) + "\n")
        pipeline.beat(out, "trigger", found=what if isinstance(what, str) or what is None else str(what))

    commit_offers(out, agent, pipeline)
    keep_line(a, out, pipeline, after_step=False)
    if (run_dir / "summary.json").is_file():
        noted("over")
        return 0                                  # the stream is over for this engagement: past its freeze (revive() took any other end)
    try:
        found = pipeline.due(agent)
    except pipeline.StreamEnds:
        found = None
        if not (run_dir / "steps.jsonl").is_file():
            noted("over")
            return 0                              # over before it made a step: nothing for the Trainer to finish
        found = "end"                             # let the Trainer close its run: the last reading was made, or the freeze has passed
    noted(found if isinstance(found, str) else f"{found[1]} at {found[0].get('id')}" if found else None)
    if not found:
        return 0
    if run_dir.exists() and not (run_dir / "steps.jsonl").is_file():
        # A start that ended before its first step was complete left a run the Trainer would not take up again.
        import shutil
        shutil.rmtree(out / "hermit", ignore_errors=True)
    if a.activity and backend_of(Path(a.activity).resolve().parent) == "codex":
        link_login(out, codex_auth(Path(a.activity).resolve().parent), "auth.json")
    elif a.login:
        # Link credentials after any incomplete `hermit` run directory cleanup above, since `agent_home` lives under it.
        link_login(out, a.login)
    (out / "stream.pid").write_text(str(os.getpid()))
    print(f"stream: triggered ({found if isinstance(found, str) else str(found[1]) + ' at ' + str(found[0].get('id'))})", flush=True)
    try:
        code = subprocess.run([sys.executable, "-m", "hermit", "train", "--config", str(out / "stream.yaml")], env=env, cwd=str(out)).returncode
        lay_over_last(out, a, agent)
        if a.method == "first-principles":
            keep_line(a, out, pipeline, after_step=True)        # a step that moved the build line starts its builders now
        if a.method == "first-principles" and str(a.scout).lower() in ("true", "1", "yes") and not a.replay and not a.script:
            direction_search(a, out)
    finally:
        (out / "stream.pid").unlink(missing_ok=True)
        pipeline.beat(out, "update ended")
    return code


def commit_offers(out, agent, pipeline):
    """Publish staged designer offers directly to `offers.json` on every trigger without waiting for or consuming a
    Hermit Trainer update step. Returns the list of newly committed offer IDs."""
    try:
        sys.path.insert(0, str(HERE))
        import evidence
        memory = pipeline.read_json(Path(agent["explore"]) / "memory.json", {}) or {}
        staged = pipeline.offers_staged(memory, out)
        if not staged:
            return []
        data = pipeline.offers_in_force(out)
        data["offers"] = list(data["offers"]) + [{**o, "status": "offered"} for o in staged]
        evidence.lay(agent.get("live") or [], out, pipeline.OFFERS_FILE, json.dumps(data, indent=1) + "\n")
        ids = [o["id"] for o in staged]
        print(f"stream: {len(ids)} offer(s) committed to the design manager's catalog: {', '.join(ids)}", flush=True)
        return ids
    except Exception as e:  # noqa: BLE001  never the reason a trigger fails
        print(f"stream: the staged offers could not be committed ({type(e).__name__}: {e})", flush=True)
        return []


def review_offers(a, out, pipeline, memory, to_finish):
    """The offers in force that can no longer be what they say: marked in offers.json where the design manager reads it.
    `late`: less than builder.OFFER_BUILD_MIN before the finish phase, so it cannot be built and measured in time. `stale`:
    priced on a run whose load or launch is not the one the agent serves now (builder.serving_now), so its gain was read at
    another operating point. An offer the agent took is left as it is. Returns the ids changed."""
    try:
        import builder
        sys.path.insert(0, str(HERE))
        import evidence
        data = pipeline.offers_in_force(out)
        taken = set((memory.get("offers_taken") or {}).keys())
        now_at = builder.serving_now(memory)
        runs = {m.get("id"): m for m in memory.get("measurements") or []}
        changed = []
        for o in data.get("offers") or []:
            if o.get("id") in taken or o.get("status") in ("taken", "withdrawn"):
                continue
            before = (o.get("status"), o.get("stale"))
            if to_finish is not None and float(to_finish) < builder.OFFER_BUILD_MIN and o.get("status") != "late":
                o["status"] = "late"
                o["late"] = (f"{max(0.0, float(to_finish)):.0f} min before the finish phase, and an offer needs {builder.OFFER_BUILD_MIN:.0f} "
                             "to be built and measured: not to be taken now")
            src = runs.get(o.get("from")) or {}
            if now_at and src and (src.get("load") != now_at.get("load") or (src.get("launch") and now_at.get("launch") and src.get("launch") != now_at.get("launch"))):
                o["stale"] = (f"priced on {o.get('from')} (load {src.get('load')}); the agent serves load {now_at.get('load')} on {now_at.get('run')}'s "
                              f"launch now: price it there before taking it")
            elif o.get("stale"):
                o.pop("stale", None)
            if (o.get("status"), o.get("stale")) != before:
                changed.append(o["id"])
        if changed:
            evidence.lay(getattr(a, "live", None) or [], out, pipeline.OFFERS_FILE, json.dumps(data, indent=1) + "\n")
            print(f"stream: offers marked late or priced at another operating point: {', '.join(changed)}", flush=True)
        return changed
    except Exception as e:  # noqa: BLE001  never the reason a trigger fails
        print(f"stream: the offers could not be reviewed ({type(e).__name__}: {e})", flush=True)
        return []


def keep_line(a, out, pipeline, after_step=False):
    """Reap finished outer-loop sessions, tick quick-check jobs (`bench.py`), and launch builders, readers, scouts, or
    designers requested by the active policy (`policy.toml`) and catalog state outside the pre-deadline freeze."""
    if a.method not in ("self-improving", "first-principles"):
        return
    try:
        import builder
        import revise
        memory = pipeline.read_json(Path(a.explore) / "memory.json", {}) or {}
        began = pipeline.run_start(memory, a.deadline)
        scale = (a.deadline - began) / 43200.0 if a.deadline > began > 0 else 1.0
        left = (a.deadline - time.time()) / 60 - a.freeze_min * scale if a.deadline else 0.0
        freeze_at = a.deadline - 60 * a.freeze_min * scale if a.deadline else 0.0
        # what has ended is filed; a session whose work is shown to lose or to go unused is stopped first (builder.waste)
        ended = [] if after_step else builder.reap({"workspace": a.workspace, "engine": a.engine, "freeze_at": freeze_at}, out)
        # The outer loop's quick checks in the agent's GPU gaps (bench.py), where this engagement has them: the offers prepared
        # since get their baseline queued, the patches delivered since their check, and what was found is filed with the design manager.
        try:
            import bench
            live_offers_file = next((str(Path(root) / "skills" / "serving-plan" / "offers.json") for root in getattr(a, "live", None) or []), "")
            for said in bench.tick({"workspace": a.workspace, "engine": a.engine, "offers_file": live_offers_file}, out,
                                   explore=lambda *args: builder.explore({"workspace": a.workspace, "engine": a.engine}, *args, by="outer-loop")):
                print(f"stream: {said}", flush=True)
        except Exception as e:  # noqa: BLE001  the bench is never the reason a trigger fails
            print(f"stream: the bench could not be read ({type(e).__name__}: {e})", flush=True)
        for r in ended:
            usd, by = builder.priced(r)
            print(f"stream: the {r.get('role') or 'builder'} of {r['design']} ({r['by']}) ended: {r['status']} after {r['minutes']} min, ${usd:.2f}"
                  + (" (its minutes at the simulator's rate: the CLI reports no cost)" if by == "minutes" else "")
                  + (f" (stopped: {r['stopped']})" if r.get("stopped") else ""), flush=True)
        pol = revise.policy_of(out / "laid", out / "copy")       # the adapter's version in force: the last one laid over, else the one the engagement began with
        due = ended or a.method == "first-principles"
        # The outer loop's designer (the two-loop engagement): the main agent's open asks, and a stall with no offer left
        installed = []
        for root in getattr(a, "live", None) or []:
            try:
                installed = json.loads((Path(root) / "skills" / "serving-plan" / "offers.json").read_text()).get("offers") or []
                break
            except (OSError, ValueError, AttributeError):
                continue
        answered = {o.get("answers") for o in installed + list(memory.get("offers") or []) if o.get("answers")}
        asks = [x for x in memory.get("asks") or [] if x.get("status") == "open" and x.get("id") not in answered] if builder.offers_flow() else []
        stuck = builder.offers_flow() and a.method == "first-principles" and builder.stalled(memory, installed + list(memory.get("offers") or []),
                                                                                             time.time(), scale)
        profiled = any(m.get("gate") == 1 and isinstance(m.get("map"), dict) for m in memory.get("measurements") or [])
        low, loss = False, ""
        live, binding = (builder.live_offers({"workspace": a.workspace, "engine": a.engine})
                         if builder.offers_flow() and a.method == "first-principles" else ([], None))
        # Request a designer whenever the catalog has fewer than `OFFERS_LOW` live non-duplicate offers on the binding
        # loss (even without a new profile); `builder.held_page` lists existing designs/offers and a scout searches alongside.
        if builder.offers_flow() and a.method == "first-principles" and profiled:
            on = [o for o in live if binding and o.get("loss") == binding.get("signal")] if binding else live
            low = len(on) < builder.OFFERS_LOW
            if binding:
                loss = f"{binding['signal']}, {float(binding['share']):.0%} of request time in {binding['from']}"
        # Start the initial designer on engine boot before the first profile, and run a short reader on each new counted run.
        boot = builder.offers_flow() and a.method == "first-principles" and not profiled and builder.booted(memory, Path(a.explore), out)
        if boot:
            low = True
        read = builder.offers_flow() and a.method == "first-principles" and builder.fresh_run(memory, out)
        # Prepare the top untaken offer when enabled or when quick checks (`bench`) are active.
        read_line = builder.line({"workspace": a.workspace, "engine": a.engine})
        state = read_line or {}
        if builder.offers_flow() and a.method == "first-principles":
            # Update main-agent wait status for designer reminders (`builder.agent_waits`, `designer_hook.py`).
            waits = builder.agent_waits(out, asks, live, binding, read_line)
            if waits.get("waiting"):
                print(f"stream: the main agent {'waits' if waits.get('blocked') else 'is about to wait'} on the outer loop: {waits['why']}", flush=True)
        benched = builder.bench()
        prep = ((str(getattr(a, "prepare", "false")).lower() in ("true", "1", "yes") or benched is not None) and builder.offers_flow()
                and a.method == "first-principles" and bool(state.get("offers") or (benched and benched.retries(out))))
        # Remaining minutes before the finish phase (`explore` estimate, falling back to `left`).
        to_finish = state.get("finish_in_min")
        to_finish = left if to_finish is None else float(to_finish)
        review_offers(a, out, pipeline, memory, to_finish)
        # Designers may start until the finish phase opens (`builder.designing_open`); builders/preparers require `NEEDS_MIN`
        # before the freeze and readers require `READING_NEEDS_MIN` before the finish phase.
        to_end = (a.deadline - time.time()) / 60 if a.deadline else left
        if (due and (pol.get("build") or asks or stuck or low or prep or read) and str(a.build).lower() in ("true", "1", "yes") and not a.replay and not a.script
                and builder.designing_open(state.get("finish_in_min"), to_end) and builder.room(out, a.build_usd) > 0):
            params = {"workspace": a.workspace, "engine": a.engine, "logs": str(Path(a.activity).resolve().parent) if a.activity else "", "login": a.login or "",
                      "backend": backend_of(Path(a.activity).resolve().parent) if a.activity else "claude",
                      "model": a.learner_model or a.model, "effort": a.learner_effort or a.effort, "scout": str(a.scout).lower() in ("true", "1", "yes")}
            made, _ = builder.keep(params, out, pol["build"], f"the {a.method} process keeps the build line working",
                                   time.time() + 60 * min(builder.BUILD_MIN, max(5.0, to_end - 15)),
                                   rework=bool(pol.get("rework")), order=revise.counts(memory)["order"], attempts=int(pol.get("attempts") or 1),
                                   design=bool(pol.get("design")), most=builder.room(out, a.build_usd), asks=asks, stalled=stuck, stock=low,
                                   late=bool(pol.get("late", True)), loss=loss, prepare=prep, to_finish=to_finish if builder.offers_flow() else None,
                                   read=read, boot=boot, to_end=to_end, build_ok=left >= builder.NEEDS_MIN)
            for r in made:
                print(f"stream: started {r['by']} on {r['design']} ({r.get('why')})", flush=True)
    except Exception as e:  # noqa: BLE001  never the reason a trigger fails
        print(f"stream: the builders could not be read ({type(e).__name__}: {e})", flush=True)


def direction_search(a, out):
    """With the search priority a direction review just set: one short search of the field for the loss it found
    largest (builder.start_direction_scout), beside the agent and bounded in minutes, dollars and number. The agent
    is not waited for and waits for nothing: the report is filed when the session ends."""
    try:
        import builder
        policy = search_policy.read(out / "laid" / search_policy.FILE)
        if policy.get("action") != "focus":
            return
        logs = Path(a.activity).resolve().parent if a.activity else None
        params = {"workspace": a.workspace, "engine": a.engine, "logs": str(logs) if logs else "", "login": a.login or "",
                  "backend": backend_of(logs) if logs else "claude", "model": a.learner_model or a.model, "effort": a.learner_effort or a.effort}
        page = next((str(Path(root) / search_policy.DIRECTION_FILE) for root in a.live if (Path(root) / search_policy.DIRECTION_FILE).is_file()), "")
        row, why = builder.start_direction_scout(params, out, min(float(policy["until"]), a.deadline or float(policy["until"])), policy,
                                                 search_policy.LOSS_WORDS.get(policy["signal"], policy["signal"]), page)
        print(f"stream: {'started ' + row['design'] + ' to search the field against ' + policy['signal'] if row else 'no search: ' + str(why)}", flush=True)
    except Exception as e:  # noqa: BLE001  the priority stands without its search
        print(f"stream: the direction search could not be started ({type(e).__name__}: {e})", flush=True)


def freeze_of(a):
    """The stream's freeze as unix time (the deadline less `freeze_min`, scaled to the budget as pipeline.schedule_of
    does), or 0 when it cannot be told."""
    if not a.deadline:
        return 0.0
    try:
        began = float(json.loads((Path(a.explore) / "memory.json").read_text()).get("began") or 0)
    except (OSError, ValueError, AttributeError):
        began = 0.0
    scale = (a.deadline - began) / 43200.0 if a.deadline > began > 0 else 1.0
    return a.deadline - 60 * a.freeze_min * scale


def revive(a, out, pipeline):
    """Continue a Hermit Trainer run that exited before the pre-deadline freeze under a new run name (`stream-<n>`)
    starting from its `final_commit`, preserving `stream.json` state and `laid/` files. Returns the new name or `None`."""
    run = pipeline.run_dir(out)
    summary = run / "summary.json"
    freeze = freeze_of(a)
    if not summary.is_file() or not freeze or time.time() >= freeze:
        return None
    try:
        done = json.loads(summary.read_text())
    except (OSError, ValueError):
        done = {}
    commit = str(done.get("final_commit") or "")
    if not commit:
        return None
    taken = {p.name for p in (out / "hermit").iterdir()} if (out / "hermit").is_dir() else set()
    n = 2
    while f"stream-{n}" in taken:
        n += 1
    name = f"stream-{n}"
    row = {"t": time.time(), "name": name, "after": run.name, "from": commit, "why": str(done.get("stop_reason") or "the run finished")}
    with open(out / "revivals.jsonl", "a") as f:
        f.write(json.dumps(row) + "\n")
    (out / "run-name").write_text(name + "\n")
    print(f"stream: Hermit's run `{run.name}` ended before the freeze ({row['why']}); the stream goes on as `{name}` from {commit[:12]}, "
          f"its state kept", flush=True)
    return name


def relay_laid(out, live):
    """Re-apply `laid/` adapter overrides (policy knobs, search policy, catalog offers, and page edits) onto `live`
    install roots after `run.sh` reinstalls base pages on session resume, merging `policy.toml` values, `offers.json`
    entries, and markdown transplants (`promote.transplant`) over any updated base files. Returns written paths."""
    import revise
    import tomllib
    sys.path.insert(0, str(HERE))
    import pipeline
    from promote import transplant
    laid, began, done = out / "laid", out / "copy", []
    if not laid.is_dir():
        return done
    for src in sorted(p for p in laid.rglob("*") if p.is_file() and not p.name.endswith((".new", ".hermit-new"))):
        rel = src.relative_to(laid)
        for root in live:
            dst = Path(root) / rel
            if rel.parts[0] == "agents" and not dst.parent.is_dir():
                dst = Path(root) / "subagents" / rel.name
            if not dst.parent.is_dir():
                continue
            have = dst.read_text(errors="replace") if dst.is_file() else ""
            want = src.read_text(errors="replace")
            if rel.as_posix() == revise.POLICY_FILE and have:
                try:
                    values = {k: v for k, v in tomllib.loads(want).items() if k in revise.RANGES}
                except tomllib.TOMLDecodeError:
                    continue
                want = revise.policy_text(have, values)
            elif rel.as_posix() == pipeline.OFFERS_FILE and have:
                want = pipeline.merged_offers(want.encode(), dst).decode()
            elif rel.suffix == ".md" and have and (began / rel).is_file():
                start = (began / rel).read_text(errors="replace")
                if have != start:
                    want = transplant(have, start, want) or want
            if have == want:
                continue
            tmp = dst.with_name(dst.name + ".hermit-new")
            tmp.write_text(want)
            os.replace(tmp, dst)
            done.append(str(dst))
    if done:
        with open(out / "installed.jsonl", "a") as f:
            f.write(json.dumps({"t": time.time(), "relaid": done, "why": "the harness's install wrote its own files over this stream's versions"}) + "\n")
    return done


# ------------------------------------------------------------------ the watchdog
# Invoked periodically via `stream.py --watch` from `run.sh` to keep trigger-driven outer-loop state healthy: re-arms
# the stream (preserving state) if its trigger file is missing, an in-flight update died, or the Trainer run exited
# before the freeze, and fires a trigger check directly if no trigger has run for `STALE_S` seconds.
WATCH = "watch.json"
STALE_S = 900               # a heartbeat older than this while the stream should be live: the watchdog makes the look itself
RESTARTS_MAX = 24           # re-arms in one engagement at the most
BACKOFF_S = (60, 120, 300, 600, 1200, 1800)    # the least time before the next re-arm, after each one in a row


def pid_alive(pid):
    try:
        os.kill(int(pid), 0)
        return Path(f"/proc/{int(pid)}").exists() and Path(f"/proc/{int(pid)}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
    except (OSError, ValueError, IndexError):
        return False


def watch(a, out, agent):
    """One look of the watchdog. Prints one line when it acted (run.sh puts it in harness.log; hermit.log has it too)."""
    sys.path.insert(0, str(HERE))
    import pipeline
    now = time.time()
    freeze = freeze_of(a)
    state = pipeline.read_json(out / WATCH, {}) if (out / WATCH).is_file() else {}
    state = {"restarts": [], "ticks": 0, **(state if isinstance(state, dict) else {})}
    if freeze and now >= freeze:
        return 0                                  # past the freeze the stream has ended by design
    causes = []
    if not (out / "root" / ".hermit" / "baseline.json").is_file():
        causes.append("the stream was never armed")
    missing = [str(p) for p in trigger_files(agent["live"]) if not p.is_file()]
    if missing:
        causes.append(f"its trigger is gone ({', '.join(missing)})")
    pid = (out / "stream.pid").read_text().strip() if (out / "stream.pid").is_file() else ""
    if pid and not pid_alive(pid):
        causes.append(f"its update in flight died (pid {pid})")
        (out / "stream.pid").unlink(missing_ok=True)
    if (pipeline.run_dir(out) / "summary.json").is_file():
        causes.append("Hermit's run ended before the freeze")
    revived = [r for r in pipeline.read_jsonl(out / "revivals.jsonl") if float(r.get("t") or 0) > float(state.get("t") or 0)] \
        if (out / "revivals.jsonl").is_file() else []
    for r in revived:                             # main() revived it already, on this very call: a restart all the same
        state["restarts"].append({"t": float(r["t"]), "causes": [f"Hermit's run `{r.get('after')}` ended before the freeze ({r.get('why')})"],
                                  "revived_as": r.get("name")})
    beat = pipeline.read_json(out / pipeline.HEARTBEAT, {}) if (out / pipeline.HEARTBEAT).is_file() else {}
    age = now - float((beat or {}).get("t") or 0) if beat else None
    said = ""
    if causes:
        recent = [r for r in state["restarts"] if now - float(r.get("t") or 0) < 3 * 3600]
        wait = BACKOFF_S[min(len(recent), len(BACKOFF_S) - 1)] if recent else 0
        last = max([float(r.get("t") or 0) for r in state["restarts"]] or [0.0])
        if len(state["restarts"]) >= RESTARTS_MAX:
            said = f"the stream is down ({'; '.join(causes)}) and was re-armed {RESTARTS_MAX} times already: left down"
            if state.get("gave_up"):
                said = ""
            state["gave_up"] = True
        elif now - last < wait:
            said = ""                             # backing off
        else:
            argv = [x for x in sys.argv[1:] if x != "--watch"]
            code = subprocess.run([sys.executable, str(HERE / "stream.py"), *argv, "--arm"], cwd=str(out),
                                  stdout=open(log_of(a, out), "a"), stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL).returncode
            state["restarts"].append({"t": now, "causes": causes, "code": code})
            said = f"the stream was re-armed ({'; '.join(causes)}): restart {len(state['restarts'])} of at most {RESTARTS_MAX}, exit {code}"
    elif age is None or age >= STALE_S:
        # Nothing triggered the stream for a quarter of an hour (the agent in a long wait, or explore's trigger not firing):
        # the watchdog makes the trigger's call itself, so readings, offers and the build line are looked at.
        spec = next((pipeline.read_json(p, None) for p in trigger_files(agent["live"]) if p.is_file()), None)
        if isinstance(spec, dict) and spec.get("cmd") and not (pid and pid_alive(pid)):
            subprocess.Popen(spec["cmd"], stdout=open(log_of(a, out), "a"), stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                             start_new_session=True, cwd=str(out))
            state["ticks"] = int(state.get("ticks") or 0) + 1
            state["last_tick"] = now
            said = f"no trigger for {'ever' if age is None else f'{age / 60:.0f} min'}: the watchdog made the trigger's call ({state['ticks']} so far)"
    state["t"] = now
    state["heartbeat_age_s"] = round(age, 1) if age is not None else None
    tmp = out / (WATCH + ".new")
    tmp.write_text(json.dumps(state) + "\n")
    os.replace(tmp, out / WATCH)
    if revived and not said:
        said = "Hermit's run had ended before the freeze: it goes on as " + ", ".join(f"`{r.get('name')}`" for r in revived)
    if said:
        print(f"stream watchdog: {said}", flush=True)
        with open(log_of(a, out), "a") as f:
            f.write(f"stream watchdog: {said}\n")
    return 0


def log_of(a, out):
    return str(Path(a.activity).resolve().parent / "hermit.log") if a.activity else str(out.parent / "hermit.log")


def lay_over_last(out, a, params):
    """When the stream ends by itself (a replay, or the last reading at the freeze), its last version has been committed
    but not yet installed: the pipeline does that when it is called for the next step. Do it here, and save the outcome
    once more. In an engagement the stream is stopped with it, and a version in flight is not kept."""
    import shutil
    import tempfile
    tree = out / "hermit" / "trees" / "s800"
    if not (tree / ".git").exists() or not a.live:
        return
    tmp = Path(tempfile.mkdtemp(prefix="s800-last-", dir=str(out)))
    try:
        sys.path.insert(0, str(HERE))
        import pipeline as _pipeline
        archive = subprocess.run(["git", "-C", str(tree), "archive", _pipeline.run_name(out)], capture_output=True)
        if archive.returncode == 0:
            subprocess.run(["tar", "-x", "-C", str(tmp)], input=archive.stdout, check=False)
            sys.path.insert(0, str(HERE))
            import outcome
            import pipeline
            pipeline.install(tmp, params["live"], out)
            outcome.save(params["live"][0], params["outcome"], start=out / "copy", stream=out, always_on=params.get("always_on"))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
