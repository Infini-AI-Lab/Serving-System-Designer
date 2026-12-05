#!/usr/bin/env python3
"""A builder the self-improving process starts itself, beside the agent.

    builder.py --out DIR [--reap]        what it started in this engagement, and (with --reap) file what has ended

Because the GPU serves one traffic window at a time, candidate patches for subsequent windows should be built while
traffic is running. When foreground wait time with no active builder (`unbuilt` in `accounts.py`) persists after an
initial notice (`evolver/self_improving.py`), the self-improving process fills a free build-line slot directly:

    explore build P<k> --by <engineer> --why ...     the design manager's own call: a worktree and a brief
    claude -p --agent <engineer> "<read the brief>"  the builder, a session of its own, at low priority

The design is the first of the build line (`explore line`): the agent's own order of its open loops, then as the
designs were added; the engineer is the one the line names (kda for a kernel, else the served engine's). The builder
works in its worktree and delivers a patch file; the main agent is told of the delivery by the design manager as of
any builder's, and decides whether and when it gets a window. Nothing of the agent's is paused, edited or held.

One such builder at a time, never inside the freeze, within a dollar bound of its own and a time bound (a builder that
has not ended by then is stopped and its place freed). What it started and what came of it is in builders.json.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

BUILD_MIN = 60.0            # a builder's time, of a 12-hour engagement's scale-free minutes: the brief asks for 30-minute changes
BUILD_USD = 25.0            # what one builder may cost
NEEDS_MIN = 30.0            # a builder is not started with less than this before the freeze
SCOUT_MIN = 15.0            # a scout's time: it searches for the designer and reasons about nothing
SCOUT_USD = 8.0             # what one scout may cost
PASS_ENV = ("ANTHROPIC_BASE_URL", "ANTHROPIC_API_KEY", "ANTHROPIC_MODEL", "ANTHROPIC_DEFAULT_OPUS_MODEL", "ANTHROPIC_DEFAULT_SONNET_MODEL",
            "ANTHROPIC_DEFAULT_HAIKU_MODEL", "CLAUDE_CODE_EXTRA_BODY", "CLAUDE_CODE_MAX_OUTPUT_TOKENS", "CLAUDE_CODE_MAX_CONTEXT_TOKENS")


def read(path, default):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return default


def started(out):
    return read(Path(out) / "builders.json", [])


def save(out, rows):
    path = Path(out) / "builders.json"
    tmp = path.with_name(path.name + ".new")
    tmp.write_text(json.dumps(rows, indent=1, default=str) + "\n")
    os.replace(tmp, path)


def base_env(params):
    env = {k: v for k, v in os.environ.items() if k in ("PATH", "HOME", "LANG", "LC_ALL", "TMPDIR", "USER") or k in PASS_ENV or k.startswith(("TASK_", "SE_"))}
    env.setdefault("TASK_WORKDIR", str(params.get("workspace") or "/workspace"))
    if params.get("engine"):
        env.setdefault("TASK_ENGINE", str(params["engine"]))
    return env


def explore(params, *args, by=None, text=None, timeout=180):
    """(exit code, what it printed) of one call of the design manager, as the main agent's planner or as `by`."""
    tool = os.environ.get("S800_EXPLORE") or shutil.which("explore") or "explore"
    env = {**base_env(params), "EXPLORE_QUIET": "1"}
    if by:
        env["EXPLORE_BY"] = by
    try:
        done = subprocess.run([tool, *args], env=env, capture_output=True, text=True, timeout=timeout, input=text)
    except (OSError, subprocess.SubprocessError) as e:
        return 1, f"{type(e).__name__}: {e}"
    return done.returncode, (done.stdout or "") + (done.stderr or "")


def line(params):
    code, text = explore(params, "line", "--json", timeout=60)
    try:
        return json.loads(text) if code == 0 else None
    except ValueError:
        return None


def alive(row):
    """The builder's process is still running and still its own: the pid lives, is no zombie, and is the command that was
    started (a pid is reused)."""
    try:
        pid = int(row["pid"])
        try:
            os.waitpid(pid, os.WNOHANG)          # when this very process started it: collect it once it has ended
        except ChildProcessError:
            pass
        os.kill(pid, 0)
        if Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] == "Z":
            return False
        cmdline = Path(f"/proc/{pid}/cmdline").read_bytes()
    except (OSError, ValueError, KeyError, IndexError):
        return False
    return not cmdline or str(row["design"]).encode() in cmdline        # empty for the instant of an exec; a reused pid has another's


def spans(out, now=None):
    """When the builders this process started were working: (start, end) for trajectory.helpers."""
    now = now or time.time()
    return [(float(r["t"]), float(r.get("ended") or now)) for r in started(out) if r.get("t")]


def home_of(out, params):
    """The builder's own config directory: the run's lent login, and the main agent's subagent definitions and skills
    (links, so it reads what the main agent's builders read). No hooks: those are the main session's."""
    home = Path(out) / "builder-home"
    home.mkdir(parents=True, exist_ok=True)
    main = Path(params.get("agent_home") or Path(params.get("logs") or "/agent-logs") / "claude")
    roots = [main, Path.home() / ".claude"]                    # the CLI's two roots: its config directory, then ~/.claude
    first = lambda name: next((r / name for r in roots if (r / name).exists()), main / name)   # noqa: E731
    links = {".credentials.json": Path(params["login"]).resolve() if params.get("login") else first(".credentials.json"),
             "agents": first("agents"), "skills": first("skills")}
    for name, target in links.items():
        link = home / name
        if link.is_symlink() and Path(os.readlink(link)) == target:
            continue
        if link.is_symlink() or link.exists():
            link.unlink()
        if target.exists():
            link.symlink_to(target)
    return home


def working(out):
    return [r for r in started(out) if r.get("status") == "building" and alive(r)]


DESIGNER_MISSES = 2         # designer sessions in a row that left no design before this process stops asking; otherwise the dollar bound is the limit
PROMOTED = 2                # of a designer's candidates, how many become designs for the builders
EMPTY = "the build line has no open design that nobody is building"


def keep(params, out, target, why, until, rework=False, order=0, attempts=1, design=False, most=None):
    """Bring the builders this process has working up to `target` (the policy's `build`). With the line empty and the
    policy's `design` on, the designer is started in a builder's place: its candidates become the next designs.
    Returns the rows started and why the last place was not filled, if one was not."""
    made, why_not = [], None
    promote(params, out)                 # a working designer's candidates, as it files them: a builder may take the first while it goes on
    while len([r for r in working(out) if not r.get("role")]) < int(target):
        if most is not None and len(made) >= int(most):          # `most`: the sessions the dollar bound has room for (`room`)
            return made, "the dollar bound on this process's builders has no room for another"
        row, why_not = start(params, out, why, until, most=int(target), rework=rework and order >= 3, attempts=attempts)
        if not row:
            break
        made.append(row)
    if design and why_not != EMPTY and why_not is None:
        # Every place is taken: the designer is asked now, not when the last builder ends, if nothing is left behind them.
        state = line(params)
        if state is not None and not state.get("unbuilt") and not state.get("rework"):
            why_not = EMPTY
    if design and why_not == EMPTY and (most is None or len(made) < int(most)) and not any(r.get("role") for r in working(out)) \
            and not designer_spent(out):
        # When `scout` is enabled, run a short `prior-art` search session first so `designer` starts from retrieved
        # upstream references rather than reasoning from scratch.
        rows = started(out)
        asked = max((float(r.get("t") or 0) for r in rows if r.get("role") == "designer"), default=0.0)
        found = [r for r in rows if r.get("role") == "scout" and r.get("status") != "building" and float(r.get("t") or 0) > asked]
        if params.get("scout") and not found:
            row, why_d = start_scout(params, out, until)
        else:
            row, why_d = start_designer(params, out, until, sources=str(found[-1].get("report") or "") if found else "")
        if row:
            made.append(row)
            why_not = None
        else:
            why_not = why_d
    return made, why_not


def designer_spent(out):
    """The last designer sessions each ended with no design for the builders: asking again would buy the same."""
    ended = [r for r in started(out) if r.get("role") == "designer" and r.get("status") != "building"]
    return len(ended) >= DESIGNER_MISSES and all(not r.get("promoted") for r in ended[-DESIGNER_MISSES:])


def standing(params, most=12):
    """Summarize current engagement progress directly from `explore/memory.json` for the designer's initial prompt,
    avoiding extra tool calls and upfront state-reading turns."""
    m = read(Path(params.get("workspace") or "/workspace") / "explore" / "memory.json", {})
    ms = sorted([x for x in m.get("measurements") or [] if x.get("t") and x.get("gate") == 1 and x.get("income") and not x.get("profiled") and not x.get("screen")],
                key=lambda x: float(x["t"]))          # counted, as the design manager counts
    points = {k: p for k, p in (m.get("points") or {}).items() if isinstance(p, dict)}
    out = []
    if ms:
        last = ms[-1]
        share = (last.get("map") or {}).get("share") if isinstance(last.get("map"), dict) else None
        parts = ", ".join(f"{k} {float(v):.0%}" for k, v in sorted(share.items(), key=lambda kv: -float(kv[1]))[:6]) if isinstance(share, dict) else "no map"
        out.append(f"Newest counted run: {last.get('id')} (design {last.get('point')}, load {last.get('load')}, seed {last.get('seed')}), income {float(last['income']):.2f}; "
                   f"where its request time goes: {parts}.")
        key = lambda x: (x.get("seed"), x.get("window_s"))          # noqa: E731
        home = max({key(x) for x in ms}, key=lambda k: sum(1 for x in ms if key(x) == k))
        top = max((x for x in ms if key(x) == home), key=lambda x: float(x["income"]))
        if top.get("id") != last.get("id"):
            out.append(f"Best counted run on the seed measured most: {top.get('id')} (design {top.get('point')}, load {top.get('load')}, seed {top.get('seed')}), "
                       f"income {float(top['income']):.2f}.")
    ran = {}
    for x in m.get("measurements") or []:
        if x.get("kind") == "engine" and x.get("point"):
            ran.setdefault(x["point"], []).append(str(x.get("id")))
    title = lambda k: " ".join(str(points.get(k, {}).get("title") or "").split())[:110]      # noqa: E731
    above = [k for k, p in points.items() if (p.get("layer") or "config") != "config"]
    done = [k for k in above if k in ran]
    if done:
        out.append("Designs that have run on a changed engine: " + "; ".join(f"{k} [{points[k].get('layer')}, {points[k].get('status')}] {title(k)} ({', '.join(ran[k][:3])})" for k in done[-most:]) + ".")
    left = [k for k in above if k not in ran and points[k].get("status") in ("open", "active")]
    if left:
        out.append("Open and not run: " + "; ".join(f"{k} [{points[k].get('layer')}] {title(k)}" for k in left[:most]) + ".")
    return "\n".join(out)


def codex_home_of(out, params):
    """A builder's own Codex home: the run's lent login, the main agent's settings without its hooks (those are the main
    session's), and its role pages and skills (links, so it reads what the main agent's builders read)."""
    home = Path(out) / "builder-home-codex"
    home.mkdir(parents=True, exist_ok=True)
    main = Path(params.get("agent_home") or Path(params.get("logs") or "/agent-logs") / "codex")
    for name in ("auth.json", "agents", "skills"):
        link, target = home / name, main / name
        if name == "auth.json" and target.is_symlink():
            target = Path(os.readlink(target))                  # the lent login's own file, which the runner keeps current
        if link.is_symlink() and Path(os.readlink(link)) == target:
            continue
        if link.is_symlink() or link.exists():
            link.unlink()
        if target.exists():
            link.symlink_to(target)
    try:
        lines = (main / "config.toml").read_text().splitlines()
    except OSError:
        lines = []
    (home / "config.toml").write_text("\n".join(x for x in lines if x.strip() != "hooks = true") + "\n")
    return home


def codex_role(params, agent):
    """A role's page as the Codex install wrote it (agents/<role>.toml, its developer_instructions), or ""."""
    main = Path(params.get("agent_home") or Path(params.get("logs") or "/agent-logs") / "codex")
    try:
        import tomllib
        return str(tomllib.loads((main / "agents" / f"{agent}.toml").read_text()).get("developer_instructions") or "")
    except (OSError, ValueError, ImportError):
        return ""


def role_session(params, out, agent, usd, name, prompt):
    """(command, environment) of one session of a role on the engagement's own CLI. Claude Code: `claude -p --agent`,
    within a dollar bound. Codex has no flag for a role and reports tokens, not dollars: the role's page goes in as the
    session's developer instructions, and the session is bounded by its time alone."""
    common = {**base_env(params), "EXPLORE_BY": agent, "S800_BUILDER": name}
    if str(params.get("backend") or "") == "codex":
        cmd = [os.environ.get("S800_BUILDER_CLI") or "codex", "exec", "--json", "--skip-git-repo-check", "--dangerously-bypass-approvals-and-sandbox",
               "-C", str(params.get("workspace") or "/workspace")]
        if params.get("model"):
            cmd += ["-m", str(params["model"])]
        if params.get("effort"):
            cmd += ["-c", f'model_reasoning_effort={json.dumps(str(params["effort"]))}']
        page = codex_role(params, agent)
        if page and len(page.encode()) <= 100_000:
            cmd += ["-c", f"developer_instructions={json.dumps(page)}"]
        elif page:
            prompt = f"# YOUR ROLE ({agent})\n\n{page}\n\n# END OF YOUR ROLE\n\n{prompt}"
        return [*cmd, prompt], {**common, "CODEX_HOME": str(codex_home_of(out, params))}
    cmd = [os.environ.get("S800_BUILDER_CLI") or "claude", "-p", "--agent", agent, "--permission-mode", "bypassPermissions", "--output-format", "json",
           "--max-budget-usd", str(float(usd))]
    if params.get("model"):
        cmd += ["--model", str(params["model"])]
    if params.get("effort"):
        cmd += ["--effort", str(params["effort"])]
    env = {**common, "CLAUDE_CONFIG_DIR": str(home_of(out, params)), "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1", "CLAUDE_CODE_DISABLE_AUTO_MEMORY": "1"}
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        env["IS_SANDBOX"] = "1"                    # as root the CLI refuses to skip permissions outside a sandbox; this is one
    return [*cmd, prompt], env


def result_of(path):
    """What a session left in its output file, as Claude Code's result object: {"result", "total_cost_usd", "num_turns"}.
    Claude Code writes that object; Codex writes its events, one a line: the last message is the result."""
    try:
        text = Path(path).read_text(errors="replace")
    except OSError:
        return {}
    try:
        whole = json.loads(text)
        if isinstance(whole, dict) and whole.get("type") not in ("thread.started", "turn.started"):
            return whole
    except ValueError:
        pass
    last, turns = "", 0
    for row in text.splitlines():
        try:
            event = json.loads(row)
        except ValueError:
            continue
        if not isinstance(event, dict):
            continue
        item = event.get("item") if isinstance(event.get("item"), dict) else {}
        if event.get("type") == "item.completed" and item.get("type") == "agent_message" and str(item.get("text") or "").strip():
            last = str(item["text"])
        elif event.get("type") == "turn.completed":
            turns += 1
    return {"result": last, "total_cost_usd": 0.0, "num_turns": turns} if (last or turns) else {}


def session(params, out, name, agent, prompt, usd):
    """Start one session of a role beside the builders. Returns its process, or raises OSError."""
    logs = Path(out) / "builders"
    logs.mkdir(parents=True, exist_ok=True)
    cmd, env = role_session(params, out, agent, usd, name, f"[{name}] " + prompt)
    with open(logs / f"{name}.json", "wb") as so, open(logs / f"{name}.err", "wb") as se:
        return subprocess.Popen(["nice", "-n", "10", *cmd], stdout=so, stderr=se, stdin=subprocess.DEVNULL, start_new_session=True,
                                env=env, cwd=str(params.get("workspace") or "/workspace")), str(logs / f"{name}.json")


def start_scout(params, out, until):
    """Before the designer is asked: one short session of the prior-art role that only searches (related projects'
    code, pull requests and their reviews, the literature) for the largest losses, and returns sources. Its report is
    the designer's first input."""
    out = Path(out)
    rows = started(out)
    stands = standing(params)
    name = f"scout-{sum(1 for r in rows if r.get('role') == 'scout') + 1}"
    prompt = ("A serving engagement's build line is empty, and its designer is about to be asked for new candidates. Before it reasons, find what already "
              "exists. For the two largest parts of the newest counted run's request time that no open design addresses, search for how that loss is "
              "removed: the related projects' code (`refs grep`, `refs show`), the engines' pull requests and their reviews (`prsearch search`, `prsearch "
              "show --diff --comments`), and papers, tech reports and engine issues (WebSearch and WebFetch, or `curl` where there is no search tool). "
              "Search and read only: do not analyse this engagement's traces, and build nothing. Return at most eight sources, one line each: where it "
              "is (repo:path:line, a pull request, a URL), the mechanism in a sentence, when it fails or does not apply, and whether its code exists in "
              f"a related project. You have about {SCOUT_MIN:.0f} minutes: return what you have by then."
              + (f"\n\nWhere the engagement stands, from the design manager:\n{stands}" if stands else ""))
    try:
        proc, log = session(params, out, name, "prior-art", prompt, min(SCOUT_USD, float(params.get("build_usd_each") or BUILD_USD)))
    except OSError as e:
        return None, f"the scout's session could not be started: {type(e).__name__}: {e}"
    row = {"design": name, "by": "prior-art", "role": "scout", "pid": proc.pid, "t": time.time(), "until": min(float(until), time.time() + 60 * SCOUT_MIN),
           "status": "building", "why": "the build line was empty: a search before the designer", "out": log}
    save(out, rows + [row])
    return row, None


def start_designer(params, out, until, sources=""):
    """With nothing left on the build line, ask the designer for the next candidates: a session of its own, as a
    builder's is. Its first candidates become designs as it files them (`promote`), so a builder can take the first
    while it works on the second."""
    out = Path(out)
    rows = started(out)
    stands = standing(params)
    prompt = ("The build line of this engagement is empty: every open design above config has a patch or has run, and no design that lost is left to take "
              "up again. No loop is named: take the largest loss in the newest counted run's map that no open design addresses. The engagement's "
              "self-improving process started you while the main agent measures. Your first two candidates are added to the plan as designs, each as "
              "soon as you file it (`explore idea`), and a builder takes the first while you work on the second: file the first when it stands, in the "
              "order you would have them built. Two are enough: end when the second is filed. Search before you reason (your page's section of that name): "
              "the related projects' code, the engines' pull requests and the field, each before the candidate it bears on."
              + (f"\n\nWhere the engagement stands, from the design manager (read further only where you need to):\n{stands}" if stands else "")
              + (f"\n\nWhat a search of the field found for these losses (the scout's report). Start from these: build a candidate on a source where "
                 f"one applies, and say in its `--basis` which one it rests on:\n{sources[:6000]}" if sources.strip() else ""))
    logs = out / "builders"
    logs.mkdir(parents=True, exist_ok=True)
    name = f"designer-{sum(1 for r in rows if r.get('role') == 'designer') + 1}"
    cmd, env = role_session(params, out, "designer", float(params.get("build_usd_each") or BUILD_USD), name, f"[{name}] " + prompt)
    try:
        with open(logs / f"{name}.json", "wb") as so, open(logs / f"{name}.err", "wb") as se:
            proc = subprocess.Popen(["nice", "-n", "10", *cmd], stdout=so, stderr=se, stdin=subprocess.DEVNULL, start_new_session=True,
                                    env=env, cwd=str(params.get("workspace") or "/workspace"))
    except OSError as e:
        return None, f"the designer's session could not be started: {type(e).__name__}: {e}"
    row = {"design": name, "by": "designer", "role": "designer", "pid": proc.pid, "t": time.time(), "until": float(until), "status": "building",
           "why": "the build line was empty", "out": str(logs / f"{name}.json")}
    save(out, rows + [row])
    return row, None


def start(params, out, why, until, most=1, rework=False, attempts=1):
    """Fill the first free place of the build line. Returns (the builder's row, None) or (None, why not)."""
    out = Path(out)
    rows = started(out)
    if len([r for r in rows if r.get("status") == "building" and alive(r)]) >= most:
        return None, "a builder this process started is still working" if most == 1 else f"{most} builders this process started are working"
    state = line(params)
    if not state:
        return None, "the design manager did not give the build line"
    if not state.get("slots_free"):
        return None, "every builder place is taken"
    # New designs first, then the ones that lost with a paying part; the other way round once the policy says reworks first.
    todo = ((state.get("rework") or []) + (state.get("unbuilt") or [])) if rework else ((state.get("unbuilt") or []) + (state.get("rework") or []))
    # Allow one build pass per new design, plus `attempts` rework passes when a run lost overall while showing a positive component delta.
    goes = {}
    for r in rows:
        goes[r["design"]] = goes.get(r["design"], 0) + 1
    again = {x["id"] for x in state.get("rework") or []}
    todo = [x for x in todo if goes.get(x["id"], 0) < (1 + max(1, int(attempts)) if x["id"] in again else 1)]      # the policy's `attempts`
    if not todo:
        return None, EMPTY
    pick = todo[0]
    design, by = pick["id"], pick["by"]
    reason = (f"fix what took the {pick['part']} part's gain back on {pick['run']}" if pick.get("run") else why)
    code, said = explore(params, "build", design, "--by", by, "--why", reason)
    if code != 0:
        return None, f"`explore build {design} --by {by}` was refused: {' '.join(said.split())[-240:]}"
    b = (read(Path(params.get("workspace") or "/workspace") / "explore" / "memory.json", {}).get("builders") or {}).get(design) or {}
    brief, patch = b.get("brief"), b.get("patch")
    if not brief or not Path(brief).is_file():
        return None, f"{design} got no brief"
    prompt = (f"You build {design} for a serving engagement whose main agent is measuring on the GPU now; the engagement's self-improving process "
              f"started you because nobody was building while the GPU ran. Read {brief} and do what it says; file your report when {patch} is "
              f"delivered. Your last message is filed as your report, so end with the VERDICT and NEXT lines the brief asks for.")
    logs = out / "builders"
    logs.mkdir(parents=True, exist_ok=True)
    cmd, env = role_session(params, out, by, float(params.get("build_usd_each") or BUILD_USD), design, prompt)
    try:
        with open(logs / f"{design}.json", "wb") as so, open(logs / f"{design}.err", "wb") as se:
            proc = subprocess.Popen(["nice", "-n", "10", *cmd], stdout=so, stderr=se, stdin=subprocess.DEVNULL, start_new_session=True,
                                    env=env, cwd=str(params.get("workspace") or "/workspace"))
    except OSError as e:
        explore(params, "build", design, "--by", by, "--done", "--why", f"its builder could not be started ({type(e).__name__})")
        return None, f"the builder's session could not be started: {type(e).__name__}: {e}"
    explore(params, "build", design, "--by", by, "--started", "--pid", str(proc.pid))
    row = {"design": design, "by": by, "pid": proc.pid, "t": time.time(), "until": float(until), "status": "building", "why": reason,
           "brief": brief, "patch": patch, "out": str(logs / f"{design}.json"), "title": pick.get("title")}
    save(out, rows + [row])
    return row, None


def promote_of(params, r):
    """The designer's candidates filed since it started: the first PROMOTED of them become designs, in its order, each
    once. Returns the ideas promoted in this call; the row keeps what was promoted and how many it has filed."""
    memory = read(Path(params.get("workspace") or "/workspace") / "explore" / "memory.json", {})
    ideas = sorted((x for x in memory.get("records") or [] if x.get("kind") == "idea" and x.get("by") == "designer" and float(x.get("t") or 0) >= float(r["t"])),
                   key=lambda x: float(x.get("t") or 0))
    had = list(r.get("promoted") or [])
    new = []
    for idea in ideas:
        if len(had) + len(new) >= PROMOTED:
            break
        if idea["id"] in had or idea.get("design") or idea.get("status") != "open":
            continue
        code, _ = explore(params, "add", "--idea", idea["id"])
        if code == 0:
            new.append(idea["id"])
    r["ideas"], r["promoted"] = len(ideas), had + new
    if new and not r.get("first_design_min"):
        r["first_design_min"] = round((time.time() - float(r["t"])) / 60, 1)
    return new


def promote(params, out):
    """While a designer this process started is still working, what it has filed so far becomes designs."""
    rows, new = started(out), []
    for r in rows:
        if r.get("role") == "designer" and r.get("status") == "building":
            new += promote_of(params, r)
    if new:
        save(out, rows)
    return new


def reap(params, out):
    """File what has ended: the builder's last message as its report (the design manager marks the patch delivered when
    it is there and tells the main agent), its cost, and its place freed when it left no patch. A builder past its time
    is stopped first. Returns the rows that ended in this call."""
    out = Path(out)
    rows, ended = started(out), []
    for r in rows:
        if r.get("status") != "building":
            continue
        if alive(r):
            if time.time() < float(r.get("until") or 0):
                continue
            try:
                os.killpg(int(r["pid"]), signal.SIGTERM)
            except OSError:
                pass
            r["stopped"] = "its time was up"
        result = result_of(r.get("out") or "")
        text = str(result.get("result") or "").strip() if isinstance(result, dict) else ""
        if r.get("role") == "scout":
            if text:
                explore(params, "report", "--by", "prior-art", by="prior-art", text=text)
            r.update({"status": "ended", "ended": time.time(), "cost_usd": float((result or {}).get("total_cost_usd") or 0.0) if isinstance(result, dict) else 0.0,
                      "minutes": round((time.time() - float(r["t"])) / 60, 1), "report": text[:6000]})
            ended.append(r)
            continue
        if r.get("role") == "designer":
            # Its candidates are ideas it filed; the first of them become designs, in its order, for the builders to take.
            promote_of(params, r)
            if text:
                explore(params, "report", "--by", "designer", by="designer", text=text)
            r.update({"status": "ended", "ended": time.time(), "cost_usd": float((result or {}).get("total_cost_usd") or 0.0) if isinstance(result, dict) else 0.0,
                      "minutes": round((time.time() - float(r["t"])) / 60, 1), "promoted": list(r.get("promoted") or [])})
            ended.append(r)
            continue
        delivered = bool(r.get("patch")) and Path(r["patch"]).is_file()
        r.update({"status": "delivered" if delivered else "ended", "ended": time.time(), "cost_usd": float((result or {}).get("total_cost_usd") or 0.0) if isinstance(result, dict) else 0.0,
                  "turns": (result or {}).get("num_turns") if isinstance(result, dict) else None, "minutes": round((time.time() - float(r["t"])) / 60, 1)})
        report = text or f"VERDICT: no report. The builder of {r['design']} ended without a last message" + (f" ({r['stopped']})" if r.get("stopped") else "") + "."
        explore(params, "report", "--by", r["by"], "--design", r["design"], by=r["by"], text=report)
        if not delivered:
            explore(params, "build", r["design"], "--by", r["by"], "--done", "--why",
                    "its builder (started by the self-improving process) ended with no patch" + (f": {r['stopped']}" if r.get("stopped") else ""))
        ended.append(r)
    if ended:
        save(out, rows)
    return ended


def spent(out):
    return sum(float(r.get("cost_usd") or 0.0) for r in started(out))


def room(out, bound, each=None):
    """How many more sessions the dollar bound allows. A session that has ended counts at what it cost; one still working,
    and one not yet started, at what the ended ones cost on average, or at its own cap while none has ended. So the
    bound holds whatever the working ones turn out to cost, and opens as they end below their cap."""
    rows = started(out)
    cap = float(each or BUILD_USD)
    ended = [float(r.get("cost_usd") or 0.0) for r in rows if r.get("status") != "building"]
    est = min(cap, max(1.0, sum(ended) / len(ended))) if ended else cap
    busy = sum(1 for r in rows if r.get("status") == "building")
    return max(0, int((float(bound) - sum(ended) - busy * est) // est))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workspace", default="/workspace")
    ap.add_argument("--reap", action="store_true")
    a = ap.parse_args()
    if a.reap:
        for r in reap({"workspace": a.workspace}, a.out):
            print(f"{r['design']} ({r['by']}): {r['status']} after {r['minutes']} min, ${r['cost_usd']:.2f}")
    for r in started(a.out):
        print(json.dumps({k: r.get(k) for k in ("design", "by", "status", "minutes", "cost_usd", "why")}))


if __name__ == "__main__":
    main()
