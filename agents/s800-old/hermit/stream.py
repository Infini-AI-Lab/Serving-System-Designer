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
(evolver/streaming_rrsi.py), the adapter is the run's copy of agents/s800-old/adapter (make_copy.py), the check is the
adapter's own (.hermit/check.py). This file is the wiring: it builds the copy, writes the run's config, gives the
learner a login, and starts `python -m hermit train`.

  --explore   the engagement's design-manager directory ($TASK_WORKDIR/explore)
  --out       where the copy, the config, the material and Hermit's run directory go (under $AGENT_LOGS, not /workspace)
  --model     the learner's model: the agent's own (AGENT_CONFIG's `model`)
  --live      an install root the accepted adapter is installed over (it holds ADAPTER.md, `skills/` and the role
              pages); repeat for each root. The copy is made from the first one; without any, from agents/s800-old/adapter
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

S800 arms it when `hermit_stream` is on and Hermit is importable (agents/s800-old/run.sh `--arm`); it then runs only
when triggered (`--once`), and an update in flight is stopped with the engagement. It never touches /workspace, the engine, the GPU or the agent's session.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import make_copy  # noqa: E402
import yielding  # noqa: E402

# What a change may touch by default: what the agent and its subagents decide by. The method and its lessons, the
# engagement's pages (the method step by step, the use of time and of the GPU), every layer's skill (how a kind of
# change is diagnosed and judged), the measurement pages, the pages on what is special in a model, the three role pages
# (what the designer, the kernel agent and the prior-art scout are told), the horizon (directions outside the plan) and
# the method's settings (which the design manager decides by, clamped to their ranges). The rest of the adapter
# (agents/s800-old/adapter: the design catalog and the harvested pages of serving-plan, the codebook, ADAPTER.md) stays as
# the engagement began unless harness.toml's hermit_surface names it. Covering skill pages, companion workflow/measurement
# guides, role pages, horizon entries, and tunables allows a single hypothesis to update instructions alongside tool and
# subagent configuration.
SURFACE = ("skills/*/SKILL.md", "skills/serving-engagement/*.md", "skills/serving-measurement/*.md", "skills/serving-plan/failures.md",
           "skills/serving-plan/reference.md", "skills/serving-plan/leap.md", "skills/serving-plan/horizon.md", "skills/serving-specialize/*.md",
           "agents/*.md", "skills/serving-plan/tunables.toml", "skills/learned-tools/*.py")
LOOKS = 96                  # self-improving: the looks at a benchmark or a checkpoint that may find nothing to revise in one engagement (each
                            # is a task of the Trainer's, though not a step of the process: a 24-hour engagement has about seventy benchmarks)
POLICY = "skills/serving-plan/policy.toml"       # the harness's policy (revise.py): a self-improving step's own file, open whatever the surface is
PASS_ENV = ("ANTHROPIC_BASE_URL", "ANTHROPIC_API_KEY", "ANTHROPIC_MODEL", "ANTHROPIC_DEFAULT_OPUS_MODEL",
            "ANTHROPIC_DEFAULT_SONNET_MODEL", "ANTHROPIC_DEFAULT_HAIKU_MODEL", "CLAUDE_CODE_EXTRA_BODY",
            "CLAUDE_CODE_MAX_OUTPUT_TOKENS", "CLAUDE_CODE_MAX_CONTEXT_TOKENS")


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
    ap.add_argument("--method", default="rrsi", choices=["rrsi", "self-improving"],
                    help="self-improving: one review of the agent's trajectory after a benchmark it filed or a checkpoint it saved, ending in "
                         "a retention, feedback, a tool or a rule (evolver/self_improving.py, after BoxBox); rrsi: the analysts, proposer, replay and critic")
    ap.add_argument("--review", default="targeted", choices=["targeted", "always"],
                    help="self-improving: targeted (the accounts name the largest recoverable loss; it is told first, and goes to the reviewer "
                         "only when telling did not lower it or only a tool removes it) or always (a free review at every self-improving step)")
    ap.add_argument("--cooldown-min", type=float, default=30, help="self-improving: the least time between two reviews, of a 12-hour engagement")
    ap.add_argument("--budget-usd", type=float, default=0.0, help="what all the stream's sessions may cost together (0: no bound)")
    ap.add_argument("--build", default="true", help="self-improving: true|false: when the agent goes on waiting with nobody building after it was "
                                                    "told, a step starts a builder for the first open design of the build line itself")
    ap.add_argument("--build-usd", type=float, default=60.0, help="... and what all such builders may cost together")
    ap.add_argument("--scout", default=str((json.loads(os.environ.get("AGENT_CONFIG") or "{}") or {}).get("hermit_scout") or "false"),
                    help="a short search session (the prior-art role) before each designer session; its sources are the designer's first input")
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
    a = ap.parse_args()
    nice = yielding.lower_priority()              # the machine is the agent's first: the server, the load generator, its builds
    logs = str(Path(a.activity).resolve().parent) if a.activity else ""
    surface = [x for item in a.surface for x in item.replace(",", " ").split()] or list(SURFACE)
    if a.method == "self-improving" and POLICY not in surface:
        surface.append(POLICY)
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
    if a.replay and not (Path(a.explore) / "memory.json").is_file():
        sys.exit(f"stream: no memory.json under {a.explore}")
    ids = [f"b{k:03d}" for k in range(1, steps + 1)]
    (out / "tasks.jsonl").write_text("".join(json.dumps({"id": i}) + "\n" for i in ids))
    (out / "stream.txt").write_text("\n".join(ids) + "\n")
    env = dict(os.environ)
    evolver = {"name": str(HERE / "evolver"), "resume": not a.fresh and not a.script}
    params = {"history": str(out), "surface": surface, "max_added_words": a.max_added_words, "cap_min": a.cap_min,
              "web_search": False, "backend": backend_of(logs), "bank": str(Path(a.bank).resolve()) if a.bank else "",
              "probe_effort": a.probe_effort, "logs": logs, "yield_at": a.yield_at, "max_files": a.max_files, "engine": a.engine, "candidates": a.candidates,
              "anneal_words": a.anneal_words, "growth_words": a.growth_words, "method": a.method, "workspace": a.workspace, "review": a.review,
              "live": [str(Path(p).resolve()) for p in a.live],
              # The build line (builder.py): whether a self-improving step may start a builder itself, what all of them may cost,
              # and what a builder needs to be started at all.
              "build": str(a.build).lower() in ("true", "1", "yes"), "build_usd": a.build_usd, "freeze_min": a.freeze_min, "scout": str(a.scout).lower() in ("true", "1", "yes"),
              "login": a.login or "", "replay": bool(a.replay), "explore": str(Path(a.explore).resolve())}
    evolver["params"] = params
    if a.script:
        params["script"] = str(Path(a.script).resolve())
    else:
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
                             "engagement": a.engagement, "bin": a.bin if a.method == "self-improving" else "",
                             "schedule": {"every_min": a.every_min, "review_gap_min": a.review_gap_min, "freeze_min": a.freeze_min,
                                          "cap_min": a.cap_min, "max_updates": a.max_updates, "max_attempts": a.max_attempts, "budget_min": a.budget_min,
                                          "min_new": a.min_new, "review_after": a.review_after,
                                          "on_failure": str(a.on_failure).lower() in ("true", "1", "yes"),
                                          "on_plan": str(a.on_plan).lower() in ("true", "1", "yes"),
                                          "on_ask": str(a.on_ask).lower() in ("true", "1", "yes"), "ask_gap_min": a.ask_gap_min,
                                          "settle_s": a.settle_s, "stall_min": a.stall_min,
                                          "method": a.method, "cooldown_min": a.cooldown_min, "budget_usd": a.budget_usd,
                                          "on_kept": str(a.on_kept).lower() in ("true", "1", "yes"),
                                          "on_failed_run": str(a.on_failed_run).lower() in ("true", "1", "yes")}}},
        "judge": {"path": str(HERE / "pipeline.py"), "name": "score"},
        "template": str(root), "start_from": str(copy), "evolver": evolver,
        "sandbox": {"enabled": False},        # the learner already runs inside the engagement's own sandbox
        # The learner keeps its own clock (cap_min, all stages together); the Trainer's is a backstop behind it. The
        # stream ends itself when no boundary is left (the learner's step returns `stop`).
        "trainer": {"run_name": "stream", "output_dir": str(out / "hermit"), "epochs": 1, "allow_early_stop": True,
                    "call_timeout_min": int(a.cap_min) + 5},
    }
    (out / "stream.yaml").write_text(json.dumps(config, indent=1) + "\n")     # JSON is YAML
    # Populate required sandbox and CLI environment variables here so detached `--once` triggers and manual runs behave
    # identically to `run.sh` even when invoked as root inside the container.
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        env.setdefault("IS_SANDBOX", "1")
    env.setdefault("CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC", "1")
    env.setdefault("CLAUDE_CODE_DISABLE_AUTO_MEMORY", "1")
    env.setdefault("GIT_AUTHOR_NAME", "s800-hermit"); env.setdefault("GIT_AUTHOR_EMAIL", "s800-hermit@localhost")
    env.setdefault("GIT_COMMITTER_NAME", "s800-hermit"); env.setdefault("GIT_COMMITTER_EMAIL", "s800-hermit@localhost")
    import fnmatch
    opened = sum(1 for f in files if any(fnmatch.fnmatch(f, pattern) for pattern in surface))
    if not a.once and a.method == "self-improving":
        print(f"stream: the self-improving process ({len(files)} files in the copy, {copy}): a review of the agent's trajectory after a benchmark it filed or a "
              f"checkpoint it saved, {a.cooldown_min:g} min apart at the least, each at most {a.cap_min:g} min; all of them at most {a.budget_min:g} min"
              f"{f' and ${a.budget_usd:g}' if a.budget_usd else ''}; it retains the harness, tells the agent one concern, or adds a tool or a rule; reviewer "
              f"{'scripted (no model)' if a.script else (a.learner_model or a.model) + (' at ' + (a.learner_effort or a.effort) if (a.learner_effort or a.effort) else '')}; "
              f"{'replaying ' + a.explore if a.replay else 'following ' + a.explore}; at niceness {nice}, giving way to the agent at {a.yield_at:.0%} of a usage window", flush=True)
    elif not a.once:
        print(f"stream: {len(files)} files in the copy ({copy}), {opened} of them open to a change ({'at most ' + str(a.max_files) + ' files' if a.max_files else 'no limit of files'}, "
          f"{a.candidates} candidates a failure); at most {a.max_updates} changes in {a.max_attempts} updates and {a.budget_min:g} min, about every {a.every_min:g} min and at the agent's decision points; learner "
          f"{'scripted (no model)' if a.script else (a.learner_model or a.model) + (' at ' + (a.learner_effort or a.effort) if (a.learner_effort or a.effort) else '') + (' (probes on ' + a.model + ')' if a.learner_model and a.learner_model != a.model else '')}; "
          f"{'replaying ' + a.explore if a.replay else 'following ' + a.explore}; at niceness {nice}, giving way to the agent "
          f"at {a.yield_at:.0%} of a usage window", flush=True)
    agent = config["agent"]["params"]
    if a.arm:
        return arm(a, out, agent)
    if a.once:
        return once(a, out, agent, env)
    code = subprocess.run([sys.executable, "-m", "hermit", "train", "--config", str(out / "stream.yaml")], env=env,
                          cwd=str(out)).returncode
    lay_over_last(out, a, agent)
    return code


# ------------------------------------------------------------------ on-demand trigger execution
# Rather than keeping a daemon alive for the duration of the engagement, `--arm` prepares the adapter copy at startup and
# writes a trigger descriptor beside `explore` in each live root. When `explore` runs at agent decision boundaries, it
# spawns `--once` detached (at most once every 45 seconds). `--once` exits immediately if no boundary is due; otherwise it
# executes due updates via Hermit's Trainer and exits when complete.

def trigger_files(live):
    return [Path(root) / "skills" / "serving-plan" / "stream-trigger.json" for root in live if (Path(root) / "skills" / "serving-plan").is_dir()]


def backend_of(logs):
    """The CLI this engagement runs on (the harness's cli.json beside the agent's logs): `codex` or `claude`. The
    learner's and the builders' own sessions run on it, as the agent does."""
    try:
        name = json.loads((Path(logs) / "cli.json").read_text()).get("name")
    except (OSError, ValueError, AttributeError, TypeError):
        name = ""
    return "codex" if name == "codex" else "claude"


def codex_auth(logs):
    """The Codex agent's login file: its home's auth.json, or what that links to (the lent login)."""
    path = Path(logs) / "codex" / "auth.json"
    return Path(os.readlink(path)) if path.is_symlink() else path


def link_login(out, login, name=".credentials.json"):
    """The learner's home holds a link to the run's lent login. A link that already points there is left as it is: a
    triggered stream comes through here at every trigger, also while an update's sessions are reading it."""
    home = out / "hermit" / "stream" / "workspace" / "agent_home"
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
    log = str(Path(a.activity).resolve().parent / "hermit.log") if a.activity else str(out.parent / "hermit.log")
    spec = {"cmd": [sys.executable, str(HERE / "stream.py"), *argv, "--once"], "log": log, "pass_env": list(PASS_ENV), "gap_s": 45}
    for path in trigger_files(agent["live"]):
        tmp = path.with_name(path.name + ".new")
        tmp.write_text(json.dumps(spec, indent=1) + "\n")
        os.replace(tmp, path)
    try:
        pipeline.due(agent)
    except pipeline.StreamEnds as e:
        print(f"stream: armed, and already over: {e}", flush=True)
    linked = pipeline.link_tools(agent["live"], agent.get("bin"))      # the tools this harness carries from earlier engagements, as commands
    if linked:
        print(f"stream: {len(linked)} tool(s) of earlier self-improving steps are on the agent's PATH: {', '.join(Path(x).name for x in linked)}", flush=True)
    when = "after a benchmark the agent filed or a checkpoint it saved" if a.method == "self-improving" else "at the agent's decision points"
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
    run_dir = out / "hermit" / "stream"

    def noted(what):
        """Every trigger leaves a line (triggers.jsonl): that the design manager reached the stream, and what it found."""
        with open(out / "triggers.jsonl", "a") as f:
            f.write(json.dumps({"t": time.time(), "found": what}) + "\n")

    if a.method == "self-improving":
        # A builder a step started that has ended since: its report is filed and the main agent told of its patch now,
        # not at the next benchmark.
        try:
            import builder
            ended = builder.reap({"workspace": a.workspace, "engine": a.engine}, out)
            for r in ended:
                print(f"stream: the builder of {r['design']} ({r['by']}) ended: {r['status']} after {r['minutes']} min, ${r['cost_usd']:.2f}", flush=True)
            # ... and its place filled again when the policy still asks for it (revise.py's `build`), outside the freeze and the bound
            import revise
            pol = revise.policy_of(out / "laid", out / "copy")       # the adapter's version in force: the last one laid over, else the one the engagement began with
            memory = pipeline.read_json(Path(a.explore) / "memory.json", {}) or {}
            began = float(memory.get("began") or 0)
            scale = (a.deadline - began) / 43200.0 if a.deadline > began > 0 else 1.0
            left = (a.deadline - time.time()) / 60 - a.freeze_min * scale if a.deadline else 0.0
            if (ended and pol.get("build") and str(a.build).lower() in ("true", "1", "yes") and not a.replay and not a.script and left >= builder.NEEDS_MIN
                    and builder.room(out, a.build_usd) > 0):
                params = {"workspace": a.workspace, "engine": a.engine, "logs": str(Path(a.activity).resolve().parent) if a.activity else "", "login": a.login or "",
                          "backend": backend_of(Path(a.activity).resolve().parent) if a.activity else "claude",
                          "model": a.learner_model or a.model, "effort": a.learner_effort or a.effort, "scout": str(a.scout).lower() in ("true", "1", "yes")}
                made, _ = builder.keep(params, out, pol["build"], "the self-improving process keeps the build line working", time.time() + 60 * min(builder.BUILD_MIN, left - 5),
                                       rework=bool(pol.get("rework")), order=revise.counts(memory)["order"], attempts=int(pol.get("attempts") or 1),
                                       design=bool(pol.get("design")), most=builder.room(out, a.build_usd))
                for r in made:
                    print(f"stream: started {r['by']} on {r['design']} to keep {pol['build']} builder(s) working", flush=True)
        except Exception as e:  # noqa: BLE001  never the reason a trigger fails
            print(f"stream: the builders could not be read ({type(e).__name__}: {e})", flush=True)
    if (run_dir / "summary.json").is_file():
        noted("over")
        return 0                                  # the stream is over for this engagement (its freeze, its budgets, the account)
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
        # Link credentials after `--fresh` cleanup so recreating `out` does not remove the symlink inside the learner's home.
        link_login(out, a.login)
    (out / "stream.pid").write_text(str(os.getpid()))
    print(f"stream: triggered ({found if isinstance(found, str) else str(found[1]) + ' at ' + str(found[0].get('id'))})", flush=True)
    try:
        code = subprocess.run([sys.executable, "-m", "hermit", "train", "--config", str(out / "stream.yaml")], env=env, cwd=str(out)).returncode
        lay_over_last(out, a, agent)
    finally:
        (out / "stream.pid").unlink(missing_ok=True)
    return code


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
        archive = subprocess.run(["git", "-C", str(tree), "archive", "stream"], capture_output=True)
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
