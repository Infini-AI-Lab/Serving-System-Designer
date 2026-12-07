#!/usr/bin/env python3
"""Background session manager for outer-loop builders, preparers, designers, readers, and prior-art scouts.

    builder.py --out DIR [--reap]        list sessions started in this engagement and (with --reap) file completed ones

Because the GPU executes one traffic window at a time, patches for upcoming windows must be built concurrently while
traffic runs. When the build line has open designs and `policy.toml` (`build`) or outer-loop catalog/ask triggers call
for background work, `builder.py` launches isolated low-priority CLI sessions alongside the main agent:

    explore build P<k> --by <engineer> --why ...     creates an isolated git worktree and builder brief
    claude -p --agent <engineer> "<read the brief>"  runs the role session at low CPU priority

Builders work in dedicated worktrees and deliver patch files that `explore` surfaces to the main agent without pausing
or modifying `/workspace`. Each session is bounded by its own wall-clock timeout and per-session USD cap, stopped if
remaining time before the freeze can no longer accommodate its output (`waste`), and recorded in `builders.json`.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import re
import os
import shlex
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

BUILD_MIN = 60.0            # a builder's time, of a 12-hour engagement's scale-free minutes: the brief asks for 30-minute changes
BUILD_USD = 25.0            # what one builder may cost


def _usd_per_min():
    """The simulator's price of a session minute (engsim priors `cost.usd_per_min`), for sessions whose CLI reports none."""
    with contextlib.suppress(OSError, ValueError, KeyError, TypeError):
        return float(json.loads((Path(__file__).resolve().parent / "priors.json").read_text())["cost"]["usd_per_min"])
    return 0.22


USD_PER_MIN = _usd_per_min()
NEEDS_MIN = 45.0            # a builder is not started with less than this before the freeze: the record's median builder (14 min) and a
                            # traffic window with its restart (25); with less, its patch is delivered when no window is left to measure it
WINDOW_MIN = 25.0           # a traffic window and its restart: a builder whose patch is not delivered this long before the freeze is stopped
CLOSED = ("completed", "shipped", "rejected", "parked", "infeasible")     # explore's closed statuses
PREPARE_MIN = 20.0          # time cap for preparing the initial runnable slice of an untaken offer
BENCH_PREPARE_MIN = 35.0    # time cap when quick checks (`bench.py`) are enabled and require a complete runnable first slice
BENCH_PREPARE_USD = 12.0    # per-session USD cap for bench-backed offer preparation
OFFER_BUILD_MIN = 60.0      # minimum minutes before the finish phase required to build and validate an existing offer (`stream.review_offers`)
DESIGN_LAST_MIN = 30.0      # fallback cutoff before the deadline for starting designers/scouts when `finish_at` is unknown;
                            # when `finish_at` is known, designers and scouts may start until the finish phase opens (`designing_open`)
READING_NEEDS_MIN = 40.0    # minimum minutes before the finish phase required to start a post-run reader session
READER_MIN = 15.0           # wall-clock cap for a short reader session (`explore reading`) on each new counted run
READER_USD = 5.0            # per-session USD cap for a reader session
READER_EFFORT = "high"      # reasoning effort for reader sessions (scout effort is set in `prior-art.md` frontmatter)
DESIGNER_MIN = 45.0         # wall-clock cap for a designer session
DESIGNER_USD = 15.0
SCOUT_MIN = 15.0            # wall-clock cap for a prior-art scout session
SCOUT_USD = 8.0             # per-session USD cap for a scout session
FIRST_OFFER_MIN = 15.0      # target minutes from designer start for filing its first offer so open asks do not block the inner loop
WAITS = "agent-waits.json"  # the main agent's wait on the outer loop, as the stream last read it (agent_waits): the designers' reminders
HOOK = Path(__file__).resolve().parent / "designer_hook.py"     # run after each tool call of a designer session (role_session)
PASS_ENV = ("ANTHROPIC_BASE_URL", "ANTHROPIC_API_KEY", "ANTHROPIC_MODEL", "ANTHROPIC_DEFAULT_OPUS_MODEL", "ANTHROPIC_DEFAULT_SONNET_MODEL",
            "ANTHROPIC_DEFAULT_HAIKU_MODEL", "CLAUDE_CODE_EXTRA_BODY", "CLAUDE_CODE_MAX_OUTPUT_TOKENS", "CLAUDE_CODE_MAX_CONTEXT_TOKENS")


def read(path, default):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return default


def bench():
    """The outer loop's quick checks in the agent's GPU gaps (bench.py) when this engagement has them and its worker is alive, else None."""
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import bench as module
        return module if module.on() and module.alive() else None
    except Exception:  # noqa: BLE001  the bench is never the reason a session does not start
        return None


def started(out):
    return read(Path(out) / "builders.json", [])


def save(out, rows):
    path = Path(out) / "builders.json"
    tmp = path.with_name(path.name + ".new")
    tmp.write_text(json.dumps(rows, indent=1, default=str) + "\n")
    os.replace(tmp, path)


def base_env(params):
    env = {k: v for k, v in os.environ.items() if k in ("PATH", "HOME", "LANG", "LC_ALL", "TMPDIR", "USER", "S800_DESIGN_SOURCE",
                                                         "S800_DISCOVERIES") or k in PASS_ENV
           or k.startswith(("TASK_", "SE_"))}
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


PROMOTED = 2                # of a designer's candidates, how many become designs for the builders
EMPTY = "the build line has no open design that nobody is building"
STALL_MIN = 60.0           # minutes (of a 12-hour engagement) without a new best, with no offer left, before the designer is started for it
OFFERS_LOW = 2              # open offers on the binding loss below which the outer loop's designer researches more (from the first profile
                            # on); an offer that repeats a design already in the record does not count (explore offers)
BLOCK_WAITING = False       # if True, hold new builder launches while a delivered patch awaits verification on the GPU (`engsim.BLOCK_WAITING`)


def live_offers(params):
    """(the offers the main agent can still take that repeat no design in the record, the newest profile's binding loss
    {signal, share, from} or None), as the design manager reads them (`explore offers --json`); ([], None) unread."""
    code, text = explore(params, "offers", "--json", timeout=60)
    try:
        got = json.loads(text[text.index("{"):]) if code == 0 else {}
    except ValueError:
        got = {}
    return list(got.get("live") or []), got.get("binding")


def agent_waits(out, asks, live, binding, state, now=None):
    """Record whether the main agent in `catalog` mode is currently blocked or about to block on outer-loop offers:
    either an `explore ask` is open, or no available offer targets the binding loss and at most one queued design
    remains (`explore line`). Persists state to `WAITS` on each trigger for `designer_hook.py` reminders."""
    now = float(now or time.time())
    if os.environ.get("S800_DESIGN_SOURCE") != "catalog":
        return {}
    on = [o for o in live if o.get("loss") == binding.get("signal")] if binding else list(live)
    queue = None if state is None else list(state.get("queue") or [])
    why = [f"its ask {a['id']} (\"{str(a.get('text') or '')[:90]}\") has waited {max(0.0, now - float(a.get('t') or now)) / 60:.0f} min"
           for a in asks]
    if not on and queue is not None and len(queue) <= 1:
        where = (f" on the binding loss ({binding['signal']}, {float(binding.get('share') or 0):.0%} in {binding.get('from')})"
                 if binding else "")
        why.append(f"no offer it can take acts{where}, and it has "
                   + (f"only {queue[0]} left to test" if queue else "no design left to test"))
    path = Path(out) / WAITS
    prev = read(path, {})
    waiting = bool(why)
    rec = {"t": now, "waiting": waiting, "blocked": waiting and (bool(asks) or not queue), "why": "; ".join(why),
           "since": (float(prev.get("since") or now) if prev.get("waiting") else now) if waiting else None,
           "asks": [a["id"] for a in asks], "queue": queue, "offers_on_binding": [o.get("id") for o in on]}
    try:
        tmp = path.with_name(path.name + ".new")
        tmp.write_text(json.dumps(rec) + "\n")
        os.replace(tmp, path)
    except OSError:
        pass
    return rec


def held_page(params):
    """What the designer must not offer again: the record's designs above config and the offers not taken, one line each."""
    memory = read(Path(params.get("workspace") or "/workspace") / "explore" / "memory.json", {})
    taken = memory.get("offers_taken") or {}
    evicted = memory.get("evicted") if isinstance(memory.get("evicted"), dict) else {}

    def state(oid):
        # an offer evicted from the main agent's proposal pool (less expected gain on what binds now than the pool keeps)
        e = evicted.get(oid)
        if not e:
            return "offer, not taken"
        return ("offer, evicted from the agent's pool: it repeats " + str(e["repeats"]) if e.get("repeats") else
                f"offer, evicted from the agent's pool: expected {float(e.get('score') or 0):.1f}% on what binds now"
                + (f", the pool keeps {float(e['floor']):.1f}% and more" if isinstance(e.get("floor"), (int, float)) else ""))
    rows = [f"{pid} [{p.get('layer')}, {p.get('status')}] {p.get('title', '')[:110]}" + (f" (technique: {p['technique']})" if p.get("technique") else "")
            for pid, p in (memory.get("points") or {}).items() if isinstance(p, dict) and p.get("layer") != "config"]
    rows += [f"{o['id']} [{state(o['id'])}] {o.get('title', '')[:110]}" for o in memory.get("offers") or []
             if isinstance(o, dict) and o.get("id") and o["id"] not in taken]
    return "\n".join(rows)


def discoveries_on():
    """harness.toml's `discoveries` (run.sh's S800_DISCOVERIES, passed to the stream): on unless it is 0."""
    return os.environ.get("S800_DISCOVERIES", "1") != "0"


def discovery_prompt():
    """The designer's clause on designing past the cards, with discoveries on; "" with them off (the prompt as before)."""
    if not discoveries_on():
        return ""
    return (" A card is where to start, not the limit: when a card already covers the binding loss, also look for what it "
            "misses here, the part of the loss it does not reach or what this model or hardware allows beyond it. A design no "
            "card holds that pays is recorded as a discovery (`explore discoveries`); discoveries count among the outer "
            "loop's results, beside the three numbers, and each becomes a reference for later engagements.")


def offers_flow():
    """The two-loop engagement (run.sh's S800_DESIGN_SOURCE=catalog): the designer offers designs into the design manager's
    catalog, through Hermit, and the main agent takes them; nothing this process starts turns a candidate into a design."""
    return os.environ.get("S800_DESIGN_SOURCE") in ("catalog", "advise")


def fresh_run(memory, out):
    """A counted run (a full window that passed its gate, not a screen) ended since the last reader this process started, or
    no reader has started: there is something new to read for the agent."""
    read = max((float(r.get("t") or 0) for r in started(out) if r.get("role") == "reader" and not failed_start(r)), default=0.0)
    return any(m.get("gate") == 1 and not m.get("screen") and float(m.get("t_end") or m.get("t") or 0) > read
               for m in memory.get("measurements") or [])


BOOT_MIN = 5.0              # minutes into the engagement at which the first designer starts if no server log is on record yet


def booted(memory, explore_dir, out):
    """Return True if no designer has run yet and either a server boot log is present or `BOOT_MIN` minutes have elapsed,
    allowing the initial designer to start from boot/model facts before the first traffic profile completes."""
    if any(r.get("role") == "designer" and not failed_start(r) for r in started(out)):
        return False
    began = float(memory.get("began") or 0)
    if began and time.time() - began >= 60 * BOOT_MIN:
        return True
    logs = Path(explore_dir) / "servers"
    return logs.is_dir() and any(f.stat().st_size > 2000 for f in logs.glob("*.log"))


def keep(params, out, target, why, until, rework=False, order=0, attempts=1, design=False, most=None, asks=(), stalled=False, stock=False, late=True,
         loss="", prepare=False, to_finish=None, read=False, boot=False, to_end=None, build_ok=True):
    """Bring the builders this process has working up to `target` (the policy's `build`). The designer is started in a
    builder's place when the line is empty and the policy's `design` is on, when the main agent asked for designs (`asks`,
    the open `explore ask`s no designer took yet), when the engagement stalled with no offer left to take (`stalled`),
    or when the catalog is low (`stock`: fewer than OFFERS_LOW offers left once a run has a profile). The last keeps the
    catalog ahead of the main agent from the first profile on, so its config sprint does not end on an empty catalog.
    Returns the rows started and why the last place was not filled, if one was not."""
    made, why_not = [], None
    blocked = login_blocked(params, out)
    if blocked:
        return made, blocked
    state = line(params)
    waiting = BLOCK_WAITING and bool(state and state.get("waiting"))
    if waiting:
        why_not = "a delivered patch needs verification on the single GPU before starting more builders"
    if not offers_flow():
        promote(params, out)             # a working designer's candidates, as it files them: a builder may take the first while it goes on
    offered(params, out)
    if (offers_flow() and read and (to_finish is None or float(to_finish) >= READING_NEEDS_MIN)
            and not any(r.get("role") == "reader" for r in working(out))):
        row, _ = start_designer(params, out, until, why="a new counted run to read", loss=loss, to_finish=to_finish, reading_only=True, to_end=to_end)
        if row:
            made.append(row)
    # `build_ok`: far enough from the freeze for a builder (stream: NEEDS_MIN); designers have their own cut (DESIGN_LAST_MIN)
    while build_ok and not waiting and len([r for r in working(out) if not r.get("role")]) < int(target):
        if most is not None and len(made) >= int(most):          # `most`: the sessions the dollar bound has room for (`room`)
            return made, "the dollar bound on this process's builders has no room for another"
        row, why_not = start(params, out, why, until, most=int(target), rework=rework and order >= 3, attempts=attempts, late=late or order < 3)
        if not row:
            break
        made.append(row)
    if design and not waiting and why_not != EMPTY and why_not is None:
        # Every place is taken: the designer is asked now, not when the last builder ends, if nothing is left behind them.
        state = line(params)
        if state is not None and not state.get("unbuilt") and not state.get("rework"):
            why_not = EMPTY
    benched = bench() is not None
    if build_ok and prepare and (benched or not waiting) and (most is None or len(made) < int(most)) \
            and not [r for r in working(out) if (not r.get("role") and not benched) or r.get("role") == "preparer"]:
        # The line is idle and offers wait: the pool's top offer is prepared, so the main agent's take finds a patch (`prepare`).
        # With the quick checks it is prepared whatever the agent's own line holds: it is checked only with a patch.
        state = line(params)
        if state is not None and (benched or (not state.get("unbuilt") and not state.get("rework"))):
            row, why_p = start_preparer(params, out, until)
            if row:
                made.append(row)
    # Only actively running designers hold an ask; if a designer exits without answering it, the next session picks it up.
    taken = {x for r in working(out) if r.get("role") == "designer" for x in (r.get("asks") or [r.get("ask")])}
    pending = [a for a in asks if a.get("id") not in taken]
    ask = pending[0] if pending else None
    wanted = (design and why_not == EMPTY) or ask is not None or stalled or stock
    if wanted and not designing_open(to_finish, to_end):
        return made, ("no designer: the finish phase has begun, and designer sessions start only before it" if to_finish is not None else
                      f"no designer: the engagement ends in {max(0.0, float(to_end)):.0f} min, and none starts in its last {DESIGN_LAST_MIN:.0f}")
    # Keep the outer loop responsive: an unanswered ask starts a designer immediately (even alongside a catalog-refill
    # designer), and a low catalog starts a designer whenever none is currently running.
    busy = [r for r in working(out) if r.get("role") in ("designer", "scout")]
    on_asks = any(r.get("role") == "designer" and (r.get("asks") or r.get("ask")) for r in busy)
    if wanted and (most is None or len(made) < int(most)) and (not busy or (ask is not None and not on_asks)):
        # When `scout` is enabled, launch a prior-art field search so the designer works from external code and literature.
        rows = [r for r in started(out) if not failed_start(r)]           # a session the CLI refused did not run
        asked = max((float(r.get("t") or 0) for r in rows if r.get("role") == "designer"), default=0.0)
        found = [r for r in rows if r.get("role") == "scout" and r.get("status") != "building" and float(r.get("t") or 0) > asked]
        first = stock and not any(r.get("role") == "designer" for r in rows)
        beside = None
        if first:
            # Start the initial designer and prior-art scout concurrently so engagement reading overlaps field search.
            if params.get("scout") and (most is None or len(made) + 2 <= int(most)):
                beside, _ = start_scout(params, out, until)
            row, why_d = start_designer(params, out, until, ask=ask, asks=pending,
                                        why="the engine has booted: no run is measured yet" if boot else "the catalog is low: the first profile is in",
                                        scout_report=(beside or {}).get("report_file") or "", loss=loss, to_finish=to_finish, to_end=to_end)
        elif offers_flow() and params.get("scout") and not found and ask is None and (most is None or len(made) + 2 <= int(most)):
            # Run the scout alongside the designer rather than sequentially to avoid delaying new offers; ask-driven
            # designers start immediately using the latest completed scout report.
            beside, _ = start_scout(params, out, until)
            row, why_d = start_designer(params, out, until, why="a stall with no offer left" if stalled and not (design and why_not == EMPTY)
                                        else "the catalog is low" if stock and not (design and why_not == EMPTY) else "",
                                        scout_report=(beside or {}).get("report_file") or "", loss=loss, to_finish=to_finish, to_end=to_end)
        elif params.get("scout") and not found and ask is None:
            row, why_d = start_scout(params, out, until)         # the one-loop flow: the search comes first
        else:
            last = found or [r for r in rows if r.get("role") == "scout" and r.get("status") != "building"]
            row, why_d = start_designer(params, out, until, sources=str(last[-1].get("report") or "") if last else "", ask=ask, asks=pending,
                                        why="an ask" if ask else "a stall with no offer left" if stalled and not (design and why_not == EMPTY)
                                        else "the catalog is low" if stock and not (design and why_not == EMPTY) else "", loss=loss,
                                        to_finish=to_finish, to_end=to_end)
        if row:
            made.append(row)
            why_not = None
        else:
            why_not = why_d
        if beside:
            made.append(beside)
    mark_retries(out, made)
    return made, why_not


def priced(r):
    """A session's dollars as the outer loop prices them: what its CLI reported, else (Codex reports none) its minutes at
    the simulator's rate (engsim priors `cost.usd_per_min`). The dollar bound (`room`) still counts what was reported."""
    reported = float(r.get("cost_usd") or 0.0)
    if reported > 0 or not r.get("minutes"):
        return reported, "reported"
    return round(float(r["minutes"]) * USD_PER_MIN, 2), "minutes"


def limited(result):
    """Return True if `result` failed due to an account usage, rate, or credit limit (`api_error_status` 429/402 or CLI limit message)."""
    if not isinstance(result, dict) or not result.get("is_error"):
        return False
    if int(result.get("api_error_status") or 0) in (429, 402):
        return True
    import yielding
    return bool(yielding.limited(str(result.get("result") or "")))


def ended_at(r, result, now=None, pauses=()):
    """Compute a session's true end timestamp from `duration_ms`, output file mtime, or the start of any host pause,
    preventing paused wall-clock intervals from inflating minute-based session cost estimates."""
    now = float(now or time.time())
    t0 = float(r.get("t") or now)
    ms = result.get("duration_ms") if isinstance(result, dict) else None
    if isinstance(ms, (int, float)) and ms > 0:
        return min(now, t0 + float(ms) / 1000.0)
    if isinstance(result, dict) and result:
        marks = [Path(x).stat().st_mtime for x in (r.get("out"), str(r.get("out") or "")[:-5] + ".err" if str(r.get("out") or "").endswith(".json") else "")
                 if x and Path(x).is_file()]
        if marks and max(marks) > t0:
            return min(now, max(marks))
    import clock
    cut = clock.first_pause_after(t0, pauses)
    return min(now, cut) if cut else now


def session_failed(result):
    """Return True if the CLI terminated the session on an error (authentication, billing, quota, or crash)."""
    return isinstance(result, dict) and bool(result.get("is_error"))


def failed_start(r):
    """A session that ended on an error, as reap marked it or as its own output says (rows reaped before the mark). It is
    not a finished session: whatever it was started for (a profile, a run to read, an ask) is still to do."""
    return r.get("status") != "building" and (bool(r.get("failed")) or session_failed(result_of(r.get("out") or "")))


LOGIN_RETRY_S = 3600        # with no sign the account serves again, a session the account refused is tried again after this


def login_blocked(params, out, now=None):
    """Return a hold reason if an outer-loop session was recently refused by the account and neither credential renewal,
    resume from a runner pause, nor `LOGIN_RETRY_S` has occurred yet."""
    now = float(now or time.time())
    refused = [r for r in started(out) if r.get("limited") and r.get("status") != "building"]
    if not refused:
        return ""
    last = max(float(r.get("ended") or r.get("t") or 0) for r in refused)
    signs = []
    login = params.get("login") or ""
    for path in ([login, str(Path(login).resolve())] if login else []):
        with contextlib.suppress(OSError):
            signs.append(Path(path).stat().st_mtime)
    import clock
    signs += [b for _, b in clock.paused_intervals(params.get("logs"), out)]
    if any(t > last for t in signs) or now - last >= LOGIN_RETRY_S:
        return ""
    return (f"the account refused a session {max(0.0, (now - last) / 60):.0f} min ago and has not been seen to serve again: no session is "
            f"started until a new login, the end of a pause, or {LOGIN_RETRY_S // 60} min")


def mark_retries(out, made):
    """The sessions the account refused that a new session of the same role now takes up again (once each)."""
    if not made:
        return []
    rows, done = started(out), []
    for new in made:
        old = next((r for r in rows if r.get("limited") and not r.get("retried_by") and r.get("role") == new.get("role")
                    and r.get("design") != new.get("design")), None)
        if old:
            old["retried_by"] = new["design"]
            done.append((old["design"], new["design"]))
    if done:
        save(out, rows)
    return done


def offered(params, out):
    """How many offers each designer this process started has filed (the design manager's staged offers since it began)."""
    memory = read(Path(params.get("workspace") or "/workspace") / "explore" / "memory.json", {})
    rows, changed = started(out), False
    for r in rows:
        if r.get("role") != "designer":
            continue
        n = sum(1 for o in memory.get("offers") or [] if float(o.get("t") or 0) >= float(r["t"])
                and (r.get("status") == "building" or float(o.get("t") or 0) <= float(r.get("ended") or time.time())))
        if n != r.get("offered", 0):
            r["offered"], changed = n, True
            if n and not r.get("first_offer_min"):
                r["first_offer_min"] = round((time.time() - float(r["t"])) / 60, 1)
    if changed:
        save(out, rows)


def stalled(memory, offers, now, scale=1.0, stall_min=STALL_MIN):
    """The engagement stopped finding new bests and the catalog holds no offer left to take: the outer loop's moment to
    research designs, whatever the line's policy (the deadlock the record shows: the line runs dry, not the direction)."""
    ms = sorted([m for m in memory.get("measurements") or [] if m.get("t") and m.get("gate") == 1 and float(m.get("income") or 0) > 0
                 and not (m.get("profiled") or m.get("screen"))], key=lambda m: float(m["t"]))
    if len(ms) < 2:
        return False
    high, at = 0.0, float(ms[0]["t"])
    for m in ms:
        if float(m["income"]) > high * 1.01:
            high, at = float(m["income"]), float(m["t"])
    taken = set((memory.get("offers_taken") or {})) | set(memory.get("evicted") or {})     # an evicted offer is no offer left
    left = [o for o in offers if o.get("id") not in taken]
    return now - at >= stall_min * 60 * scale and not left


def serving_now(memory):
    """Return `{run, load, seed, launch}` from the newest counted full-window run so offers are priced at the active operating point."""
    ms = [x for x in memory.get("measurements") or [] if x.get("t") and x.get("gate") == 1 and x.get("income") and not x.get("profiled") and not x.get("screen")]
    if not ms:
        return {}
    last = max(ms, key=lambda x: float(x["t"]))
    return {"run": last.get("id"), "load": last.get("load"), "seed": last.get("seed"), "launch": last.get("launch")}


def standing(params, most=12):
    """Summarize current engagement runs and designs directly from `explore/memory.json` for a designer's initial prompt
    so the session starts with full context without spending turns querying `explore`."""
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
        out.append(f"The agent serves at load {last.get('load')} on {last.get('id')}'s launch now: price every offer at that load and on that launch "
                   "(its layout, its parallelism), and read a profile from a run at another load or launch as evidence of that run only.")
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


def runs_page(params, most=16):
    """Format recent traffic runs, request-time shares, registered verification checks, planned runs, and unverified
    engine work from `explore/memory.json` as a compact table for designer and reader sessions."""
    m = read(Path(params.get("workspace") or "/workspace") / "explore" / "memory.json", {})
    ms = [x for x in m.get("measurements") or [] if isinstance(x, dict) and x.get("id")]
    if not ms:
        return ""
    points = {k: p for k, p in (m.get("points") or {}).items() if isinstance(p, dict)}
    rows = ["| run | design | kind | seed | load | window s | $/GPU-h | request time by share | cache hit | TTFT p90 s | note |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for x in ms[-most:]:
        share = (x.get("map") or {}).get("share") if isinstance(x.get("map"), dict) else None
        parts = ", ".join(f"{k} {float(v):.0%}" for k, v in sorted(share.items(), key=lambda kv: -float(kv[1]))[:5]) if isinstance(share, dict) else "-"
        note = [w for w, on in (("screen (short window)", x.get("screen")), ("profile window", x.get("profiled")), ("gate failed", x.get("gate") != 1),
                                ("SLO missed", x.get("slo_met") is False)) if on]
        hit = x.get("cache_hit")
        rows.append(f"| {x['id']} | {x.get('point') or '-'} | {x.get('kind') or '-'} | {x.get('seed', '-')} | {x.get('load', '-')} | "
                    f"{float(x.get('window_s') or 0):.0f} | {float(x.get('income') or 0):.2f} | {parts} | "
                    + (f"{float(hit):.0%}" if isinstance(hit, (int, float)) and float(hit) <= 1 else f"{hit}" if hit is not None else "-")
                    + f" | {x.get('ttft_p90_s', '-')} | {'; '.join(note) or ''} |")
    out = ["Runs so far (the design manager's record; a screen is a short window, read it for direction only):"] + rows
    checks = [f"{k}: against {v.get('parent')}, {v.get('metric')} {v.get('op')}{v.get('target')}, route {v.get('route')}"
              + (f" ({' '.join(str(v.get('why') or '').split())[:200]})" if v.get("why") else "")
              for k, p in points.items() for v in [p.get("verification") or {}] if v and p.get("status") in ("open", "active")]
    if checks:
        out += ["", "Checks registered for open designs (is each at a load and seed where its design can show?):"] + [f"- {c}" for c in checks[:8]]
    planned = m.get("planned") or {}
    if planned.get("try"):
        out += ["", f"Planned next: {planned.get('runs')} run(s) of {planned.get('point')}: {' '.join(str(planned['try']).split())[:240]}"]
    ran = {x.get("point") for x in ms if x.get("kind") == "engine" and x.get("gate") == 1 and not x.get("screen")}
    built = [f"{k} [{p.get('layer')}, {p.get('status')}] {' '.join(str(p.get('title') or '').split())[:90]}"
             + (f" (patch delivered by {b.get('by')})" if b.get("delivered") else " (engine work started)")
             for k, p in points.items() for b in [(m.get("builders") or {}).get(k) or {}]
             if (p.get("layer") or "config") != "config" and k not in ran and (b or p.get("attempts"))]
    if built:
        out += ["", "Designs with engine work and no counted full-window run:"] + [f"- {b}" for b in built[:8]]
    closed = [f"{k} [{p.get('layer')}, {p.get('status')}] {' '.join(str(p.get('title') or '').split())[:80]}: {' '.join(str(p.get('verdict') or p.get('closed_why') or '').split())[:140]}"
              for k, p in points.items() if (p.get("layer") or "config") != "config" and p.get("status") not in ("open", "active")]
    if closed:
        out += ["", "Designs closed or set aside (on what number?):"] + [f"- {c}" for c in closed[:8]]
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


def page_effort(params, out, agent):
    """The effort a role's page sets in its front matter (`effort: high`), or "": a page of the adapter decides its own
    sessions' effort, as it does for the main agent's subagents."""
    try:
        text = (home_of(out, params) / "agents" / f"{agent}.md").read_text(errors="replace")
    except OSError:
        return ""
    head = text.split("---", 2)[1] if text.startswith("---") and text.count("---") >= 2 else ""
    m = re.search(r"^effort:\s*([a-z]+)\s*$", head, re.M)
    return m.group(1) if m else ""


def role_session(params, out, agent, usd, name, prompt, effort=None):
    """Build `(command, env)` for an outer-loop role session on the active CLI (`claude`, `codex`, or `deepseek`).
    Uses `effort` when explicitly specified (e.g., for readers), otherwise the role page's `effort:` frontmatter,
    falling back to the engagement's default effort."""
    effort = effort or page_effort(params, out, agent) or params.get("effort")
    common = {**base_env(params), "EXPLORE_BY": agent, "S800_BUILDER": name}
    designer = str(name).startswith("designer-")
    if designer:
        # A designer is told when the main agent waits on the outer loop, or is about to (designer_hook.py): after every tool
        # call through Claude Code's hook, after each `explore` command on Codex, whose sessions here take no hook.
        common.update({"S800_AGENT_WAITS": str(Path(out) / WAITS), "S800_DESIGNER_T0": f"{time.time():.0f}",
                       "S800_DESIGNER_STATE": str(Path(out) / f"{name}-reminders.json"), "S800_DESIGNER_HOOK": str(HOOK)})
    if str(params.get("backend") or "") == "codex":
        cmd = [os.environ.get("S800_BUILDER_CLI") or "codex", "exec", "--json", "--skip-git-repo-check", "--dangerously-bypass-approvals-and-sandbox",
               "-C", str(params.get("workspace") or "/workspace")]
        if params.get("model"):
            cmd += ["-m", str(params["model"])]
        if effort:
            cmd += ["-c", f'model_reasoning_effort={json.dumps(str(effort))}']
        page = codex_role(params, agent)
        if page and len(page.encode()) <= 100_000:
            cmd += ["-c", f"developer_instructions={json.dumps(page)}"]
        elif page:
            prompt = f"# YOUR ROLE ({agent})\n\n{page}\n\n# END OF YOUR ROLE\n\n{prompt}"
        return [*cmd, prompt], {**common, "CODEX_HOME": str(codex_home_of(out, params))}
    if str(params.get("backend") or "") == "deepseek":
        page = codex_role(params, agent)
        full_prompt = f"# YOUR ROLE ({agent})\n\n{page}\n\n# END OF YOUR ROLE\n\n{prompt}" if page else prompt
        dsh_home = Path(out) / "dsh-home"
        (dsh_home / "profiles").mkdir(parents=True, exist_ok=True)
        src_prof = Path(params.get("logs") or "/agent-logs") / "dsh" / "profiles" / "headless"
        if not src_prof.is_dir():
            src_prof = Path("/opt/dsh-home/profiles/headless")
        if src_prof.is_dir() and not (dsh_home / "profiles" / "headless").exists():
            shutil.copytree(src_prof, dsh_home / "profiles" / "headless")
        cli_bin = os.environ.get("S800_BUILDER_CLI") or "dsh"
        cmd = ["bash", "-c", f'exec {shlex.quote(cli_bin)} --profile headless --json - <<< "$S800_DSH_PROMPT"']
        return cmd, {**common, "DSH_HOME": str(dsh_home), "DSH_PERMISSION_MODE": "danger-full-access",
                     "S800_DSH_PROMPT": full_prompt}
    cmd = [os.environ.get("S800_BUILDER_CLI") or "claude", "-p", "--agent", agent, "--permission-mode", "bypassPermissions", "--output-format", "json",
           "--max-budget-usd", str(float(usd))]
    if params.get("model"):
        cmd += ["--model", str(params["model"])]
    if effort:
        cmd += ["--effort", str(effort)]
    env = {**common, "CLAUDE_CONFIG_DIR": str(home_of(out, params)), "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1", "CLAUDE_CODE_DISABLE_AUTO_MEMORY": "1"}
    if designer:
        settings = Path(out) / "designer-settings.json"
        settings.write_text(json.dumps({"hooks": {"PostToolUse": [{"matcher": "*", "hooks": [
            {"type": "command", "command": f"{sys.executable} {HOOK}", "timeout": 10}]}]}}, indent=1) + "\n")
        cmd += ["--settings", str(settings)]
        env["S800_DESIGNER_HOOKED"] = "1"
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


def report_file(out, name):
    """Where a scout's report is written: by the scout as its last act, else by reap from its last message."""
    return Path(out) / "builders" / f"{name}-report.md"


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
              "Search and read only: do not analyse this engagement's traces, do not map the installed engine (the engagement's engine map, "
              "/workspace/explore/engine-map.md, says what it has; open /ref/sglang only to confirm one flag or path), and build nothing. Return at most eight sources, one line each: where it "
              "is (repo:path:line, a pull request, a URL), the mechanism in a sentence, when it fails or does not apply, and whether its code exists in "
              f"a related project. You have about {SCOUT_MIN:.0f} minutes: return what you have by then."
              f" Write the report to {report_file(out, name)} as your last act (a designer waits for that file), and end with the same text."
              + (f"\n\nWhere the engagement stands, from the design manager:\n{stands}" if stands else ""))
    try:
        proc, log = session(params, out, name, "prior-art", prompt, min(SCOUT_USD, float(params.get("build_usd_each") or BUILD_USD)))
    except OSError as e:
        return None, f"the scout's session could not be started: {type(e).__name__}: {e}"
    row = {"design": name, "by": "prior-art", "role": "scout", "pid": proc.pid, "t": time.time(), "until": min(float(until), time.time() + 60 * SCOUT_MIN),
           "status": "building", "why": "the build line was empty: a search before the designer", "out": log, "report_file": str(report_file(out, name))}
    save(out, rows + [row])
    return row, None


DIRECTION_SCOUTS = 4        # searches of the field a direction review may start in one engagement


def start_direction_scout(params, out, until, policy, loss, page=""):
    """With a direction review (search_policy.brief): one short session of the prior-art role that searches for what
    exists against the loss the review found largest. It reads the review, the skills' catalogs, the related projects'
    code, pull requests and the literature, builds nothing, and its report is filed for the main agent when it ends."""
    out = Path(out)
    rows = started(out)
    mine = [r for r in rows if r.get("role") == "scout" and r.get("review") is not None]
    if any(r.get("review") == policy.get("since") for r in mine):
        return None, "this review has its search"
    if len(mine) >= DIRECTION_SCOUTS:
        return None, f"{DIRECTION_SCOUTS} searches were started for direction reviews already"
    if any(r.get("status") == "building" and r.get("role") == "scout" for r in rows):
        return None, "a search is still running"
    signal = policy.get("signal")
    if any(str(r.get("why") or "").endswith(f"against {signal}") for r in mine):
        # Deduplicate direction-review field searches to at most one per bottleneck signal.
        return None, f"{signal} was searched for an earlier direction review: its report is on file"
    name = f"scout-{sum(1 for r in rows if r.get('role') == 'scout') + 1}"
    stands = standing(params)
    prompt = (f"A serving engagement's newest counted run ({policy.get('anchor')}) spends {float(policy.get('share') or 0):.0%} of request time in "
              f"{loss}, and the experiment next in line acts on a much smaller part. The main agent is deciding what to build against that loss. "
              "Find what already exists against it, for this engine and this kind of model. In this order: the direction review"
              + (f" (`{page}`: the profile and the open designs)" if page else "") + f"; the skills' cards, as a reference (`techniques --signal {policy.get('signal')}`, "
              "then `techniques show NAME` for the ones whose `measure` line could hold here; what no card holds counts as much); the related projects' code (`refs grep`, `refs show`); "
              "the engines' pull requests and their reviews (`prsearch search`, `prsearch show --diff --comments`); papers, tech reports and engine "
              "issues (WebSearch and WebFetch, or `curl` where there is no search tool). Search and read only: run no traffic, use no GPU, build "
              "nothing, do not map the installed engine (the engagement's engine map, /workspace/explore/engine-map.md, says "
              "what it has; open /ref/sglang only to confirm one flag or path), and do not rank the engagement's designs. Return at most eight sources, one line each: where it is (repo:path:line, a "
              "pull request, a URL), the mechanism in a sentence, the measurement in this engagement's records that would show it applies, when it "
              f"fails, and whether its code exists in a related project. You have about {SCOUT_MIN:.0f} minutes: return what you have by then."
              + (f"\n\nWhere the engagement stands, from the design manager:\n{stands}" if stands else ""))
    try:
        proc, log = session(params, out, name, "prior-art", prompt, min(SCOUT_USD, float(params.get("build_usd_each") or BUILD_USD)))
    except OSError as e:
        return None, f"the search session could not be started: {type(e).__name__}: {e}"
    row = {"design": name, "by": "prior-art", "role": "scout", "pid": proc.pid, "t": time.time(), "until": min(float(until), time.time() + 60 * SCOUT_MIN),
           "status": "building", "why": f"a direction review at {policy.get('anchor')}: what exists against {policy.get('signal')}",
           "review": policy.get("since"), "out": log}
    save(out, rows + [row])
    return row, None


def trajectory_page(params, out, name):
    """The agent's trajectory as a page for an outer-loop session to read first (trajectory.py: its runs and their gains,
    its engine edits hour by hour, the commands it repeats, where its hours went), or "" when no CLI log is there."""
    logs = params.get("logs")
    if not logs:
        return ""
    try:
        import trajectory
        memory = read(Path(params.get("workspace") or "/workspace") / "explore" / "memory.json", {})
        rows = trajectory.calls(logs)
        if not rows:
            return ""
        page = Path(out) / "builders" / f"{name}-trajectory.md"
        page.parent.mkdir(parents=True, exist_ok=True)
        page.write_text(trajectory.render(trajectory.digest(rows, memory)))
        return str(page)
    except Exception:  # noqa: BLE001  the designer reads the ledger alone
        return ""


def advising():
    """The engagement's design source is `advise`: the main agent takes techniques and designs of its own beside the offers
    and waits for none of them, so the designer's offers have to be ahead of it."""
    return os.environ.get("S800_DESIGN_SOURCE") == "advise"


def designing_open(to_finish, to_end):
    """Whether a designer (or the scout beside it) may start now: until the finish phase begins, whatever is left before it
    (to_finish: minutes until the finish phase, as the design manager measures it), never after; without a known finish
    phase, until the engagement's last DESIGN_LAST_MIN minutes (to_end)."""
    if to_finish is not None:
        return float(to_finish) > 0
    return to_end is None or float(to_end) >= DESIGN_LAST_MIN


def start_designer(params, out, until, sources="", ask=None, why="", scout_report="", loss="", asks=(), to_finish=None, reading_only=False,
                   to_end=None):
    """Ask the designer for the next candidates: a session of its own, as a builder's is. In the two-loop engagement
    (offers_flow) it researches designs for an ask the main agent filed, a stalled engagement or an empty line, and
    offers them (`explore offer`); the outer loop commits them into the design manager's catalog and the main agent takes
    them. Otherwise its first candidates become designs as it files them (`promote`)."""
    out = Path(out)
    rows = started(out)
    stands = "\n\n".join(x for x in (standing(params), runs_page(params) if offers_flow() else "") if x)
    # Batch all open asks into a single designer session rather than spawning separate sessions per ask.
    asks = [a for a in ([ask] if ask else []) + list(asks or []) if a]
    asks = list({a["id"]: a for a in asks}.values())
    ask = asks[0] if asks else None
    role = "reader" if reading_only else "designer"
    name = f"{role}-{sum(1 for r in rows if r.get('role') == role) + 1}"
    until = min(float(until), time.time() + 60 * (READER_MIN if reading_only else DESIGNER_MIN))
    seen = trajectory_page(params, out, name)
    held = held_page(params) if offers_flow() else ""
    if offers_flow() and not reading_only:
        what = (("The main agent asked for designs: " + "; ".join(
                    f"{a['id']}: \"{a.get('text')}\" (signal {a.get('signal')}, from {a.get('from')}" + (f", field {a['field']}" if a.get("field") else "") + ")"
                    for a in asks) + ". Nothing in the design manager's catalog addressed them. Answer them in this one session: first check each "
                 "against the record (`explore asked`, `explore designs`): an ask a design already in the record answers needs no offer, say so "
                 "in your report; then offer for the rest, the largest share first.")
                if ask else "The engagement has stopped finding new bests and the catalog has no offer left to take: take the largest loss in the "
                "newest counted run's map that no open design or offer addresses." if why.startswith("a stall") else
                ("The design manager's catalog is low on the binding loss, " + loss + ": too few offers the main agent can still take act on "
                 "it. Take that loss, split into its parts, and design for the parts no open design or offer reaches." if loss and why.startswith("the catalog") else
                 "The design manager's catalog is low: the main agent will need designs above config when its config sprint ends. Take the "
                 "largest loss in the newest counted run's map that no open design or offer addresses.") if why.startswith("the catalog") else
                "The build line is empty: take the largest loss in the newest counted run's map that no open design or offer addresses.")
        waits = read(Path(out) / WAITS, {})
        if isinstance(waits, dict) and waits.get("waiting") and time.time() - float(waits.get("t") or 0) < 900:
            what = (f"**The main agent {'waits' if waits.get('blocked') else 'is about to wait'} on the outer loop now** ({waits.get('why')}): "
                    f"your first offer is due within about {FIRST_OFFER_MIN:.0f} minutes. " + what)
        prompt = ("You are the outer loop's designer (your page). " + what + " Before you offer anything, read, in this order, and cite what "
                  "you used: the agent's trajectory" + (f" ({seen}: its runs and gains, its engine edits, where its hours went)" if seen else "")
                  + " and the design manager's record of what was tried and failed (`explore find ... --kind design,fail`, `explore loops`); the "
                  "profile (`explore map`, `roofline run`) and the benchmarks on record; then this engine's code on the loss's path and the "
                  "research: the code that exists (`refs grep`, `prsearch`), papers and reports (arXiv, WebSearch, WebFetch), each before "
                  "the candidate it bears on. The skills' cards (`techniques --signal ID`) are a reference to look up where one matches the "
                  "loss, not the space of designs: a design no card holds is as valid, and is most of your work." + discovery_prompt()
                  + " Earlier engagements' examples "
                  "and mistakes are in the records, a reference looked up when this profile's measurement matches one (`explore examples "
                  "--signal ID`, `explore negatives WORDS`), never a design to repeat or a gain to expect. Split the loss before you choose what to answer, and cover its largest part by its share, in "
                  "whatever field it lies, not only the field the ask or the signal names: when the GPU is busy for only part of a step or the "
                  "lanes are idle part of the time, the idle part (host path, scheduling, batching, load) is a share of its own, and it can be "
                  "larger than any kernel's. At least one offer goes to the largest share. "
                  + (f"A scout is searching the field for these losses beside you (about {SCOUT_MIN:.0f} minutes). Do not hold your first "
                     "offer for its report: wait for it only while you have nothing worked through, in steps of at most five minutes "
                     f"(`wait-for file {scout_report} --max 300`, again while it has not come), never while the agent has no offer left to take, and start "
                     "your later offers from it, citing in `--source` the one an offer rests on. " if scout_report else "")
                  + ("**The main agent does not wait for you.** It builds designs of its own and the skills' cards that match its loss while you work, and "
                     "your offers compete with those by expected gain. An offer is worth this session only where it is ahead of the agent "
                     "(your page, \"Design ahead of the main agent\"): the loss that binds once the designs it holds have landed (they are "
                     "listed below: assume each works, and read in the profile what binds then), a design no card holds (your main work), "
                     "or a technique it has not taken, worked through for this engine so that it builds the first time. An offer that restates what it "
                     "holds or builds is not filed. When the engine already has a switch that does part of a design, that switch is the "
                     "offer's first part, a probe of one screen named with its command in `--next`. "
                     if advising() else
                     "**You design; the main agent chooses.** It does not design: it builds only what you offer, works out the technical "
                     "details and checks which ones work. So each design it builds is one you worked through, from the "
                     "profile, this engine's code and the research, with the skills' cards as a reference. When nothing you offered fits what binds, it asks for one (`explore ask`) and "
                     "goes on building what it holds; it never waits, so an offer filed late is taken late. So file each offer the moment it is worked through: the "
                     f"first within about {FIRST_OFFER_MIN:.0f} minutes, from the profile, the engine map, one source and the skills' cards where one matches, then "
                     "the next as your research goes on; the agent takes one while you work on the next. Cover the binding loss's best "
                     "design first, when it holds none for it, whether or not a card holds it, and then what binds once that has landed. After your tool calls you are "
                     "told when the agent has run out of offers, or is about to: file the best offer you have then, and refine it with another. ")
                  + ((f"The engagement ends in about {float(to_end):.0f} minutes" if to_end is not None else "The engagement goes on")
                     + (f" (its finish phase begins in about {max(0.0, float(to_finish)):.0f}; from then the agent validates what ships and "
                          "takes no new offer)"
                        if to_finish is not None else "")
                     + ": offer the best design for what binds, its smallest part that runs first, say in `--next` how long that part "
                     "takes to build, and file each offer as soon as it is worked through. The time left is never a reason to file "
                     "nothing or to end early: the agent decides what it takes. " if (to_end is not None or to_finish is not None) else "")
                  + ("**No run is measured yet.** Design from what exists now: the engine's boot log (the server the agent started: "
                     "`ps -eo pid,args | grep -i sglang`, its log where its output goes, `ls -l /proc/<pid>/fd/1`; `explore/servers/*.log` "
                     "once a run is filed): the pools it sized and what took the memory, the kernels and backends it chose for this model; "
                     "if no server is up yet, the reference launch and the engine's code say the same), the model's config, the task's "
                     "brief and traffic, the engine's code, and the skills' cards where one matches. The agent takes its first design within its first half "
                     "hour: file your first offer within fifteen minutes so that it is there when it does, the largest loss the boot log and "
                     "the model show first, with `--from boot` (it names the boot log; once a run is measured an offer names that run). "
                     if why.startswith("the engine has booted") else "")
                  + (("**Your offers are checked quickly, by the main agent.** The offer at the top of the pool (the highest expected gain "
                      "on what binds now) is given to a preparer, which writes its first part as a patch in about half an hour; the next "
                      "is prepared when that one is taken or falls from the top. The moment the patch is delivered, the outer loop asks the main agent to "
                      "check it, and the agent runs that check first, before its next run, on its own GPU (the outer loop never uses the "
                      "GPU): the patch started from a copy of the engine with the agent's launch, the task's own requests one at a time, "
                      "priced, against the engine it was cut from, and the parity probes. The agent sees the offer at once, marked as asked "
                      "for its check; one that loses its check or fails parity is withdrawn from its choices, and a design whose first part "
                      "cannot run on its own cannot be checked. So offer designs whose first part is small and runs by default (or by one "
                      "launch argument you name), and say in `--next` exactly what the first part is and which files it changes. Do not "
                      "wait for a check: go on with the next offer. "
                      + (bench().page(out) + " " if bench().page(out) else "")) if bench() else "")
                  + "**Designs are your work; the readings are the reader's.** A short reader session reads each new run for the agent "
                  f"(`explore readings`): read its readings and the agent's answers first, and file a reading yourself only when your "
                  f"design work turns one up. File your first offer within about {FIRST_OFFER_MIN:.0f} minutes of your start, the next as each is worked "
                  "through, and end when the last is filed. "
                  + "Take the time a design needs (about "
                  f"{max(10, (float(until) - time.time()) / 60):.0f} minutes for the set): for each design you consider, the loss and its share in the "
                  "newest profile, the bound the roofline gives it, the engine's code path it changes (file:line), its parts in the order "
                  "they would be built, what the skill says makes it fail here and how this design avoids that, and the check that shows it "
                  "worked. **Your one job is the right bottleneck and a design that works on its first build**: "
                  "read the bottleneck at the load and seed the best run serves (`explore loops`, the best's map), not at a lower load an "
                  "older profile was taken at, and say which run it is; before you offer a design, show in the code that it can be built "
                  "here: every function, kernel, flag or hardware feature it relies on exists in this engine and toolchain and is on this "
                  "model's path (its layers, its draft method, its KV dtype), each with file:line or the command that showed it; and read "
                  "why the offers taken before ended infeasible, parked or rejected (`explore get P<k>`), so that no offer rests on the "
                  "same missing piece. An offer that fails these checks is not filed. Offer one or two designs (three only when each "
                  "passed them) in the order you would have them built, the largest share first, each with `explore "
                  "offer` and every field, its paired check included (`--route`, `--metric`, `--target`)" + (f" and `--answers A<k>`, the ask it answers ({', '.join(a['id'] for a in asks)})" if ask else "")
                  + ", `--loss` the request-time loss of the map it acts on (map.decode, map.cold_prefill, map.warm_wait, map.thrash, map.stall: decode stalled by others' prefill, map.queue: queued for admission), and "
                  "`--technique NAME` when it builds on one of the skills' cards (a design no card holds names none). File each when it is worked through: the outer "
                  "loop commits it at its next step. End when the last is filed. An offer the record already holds is refused: to go past one, "
                  "`--beyond \"P5: what this adds\"`."
                  + (f"\n\nWhat the main agent holds (the record's designs above config, and the offers not taken): not to offer again"
                     + (", and what to design past" if advising() else "") + f":\n{held}" if held else "")
                  + (f"\n\nWhere the engagement stands, from the design manager (read further only where you need to):\n{stands}" if stands else "")
                  + (f"\n\nWhat a search of the field found for these losses (the scout's report). Start from these, and name the one an offer "
                     f"rests on in its `--source`:\n{sources[:6000]}" if sources.strip() else ""))
    if offers_flow() and reading_only:
        prompt = ("You are the outer loop's reader: a short session in the designer's role (your page) that only reads. The agent's "
                  "newest counted run is in"
                  + (f" and the finish phase begins in about {float(to_finish):.0f} minutes" if to_finish is not None else "")
                  + ". This visit is the reading alone (your page, \"First: the reading\"): the agent is busy running the engagement and you "
                  "read it fresh. Start from the newest run against the ones before it. You have about "
                  f"{max(5, (float(until) - time.time()) / 60):.0f} minutes. Read the runs side by side, the best run's map against the others', "
                  "the servers' logs and the plan" + (f", and the agent's trajectory ({seen})" if seen else "") + ", and file at most two "
                  "readings (`explore reading`), the most valuable first, each with the one run or command the agent can still do before the "
                  "finish phase: a number read for more than it can say, a limit the logs show that no run tested, a patch built and never "
                  "measured, a setting the record says should change. A reading never asks for the finish phase's work before the finish "
                  "phase begins (runs of the shipping launch on held-out seeds, the behaviour tests on it, REPORT.md): the harness starts "
                  "that phase, and until then the agent's time is for designs. A reading never sets the load: the load step after each "
                  "kept design does (`explore loadstep`, a screen of the load +-25% around the new best); what the record shows about the "
                  "load goes in a reading as a fact for that step. Read the answers to earlier readings first (`explore "
                  "readings`). File no offer and start no search of the field. End when they are filed."
                  + (f"\n\nWhere the engagement stands, from the design manager (read further only where you need to):\n{stands}" if stands else ""))
    elif not offers_flow():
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
    usd = min(float(params.get("build_usd_each") or BUILD_USD), READER_USD if reading_only else DESIGNER_USD)
    # State the explicit UTC wall-clock and token-budget cutoff so offers/readings are filed incrementally before termination.
    prompt += (f"\n\nYou are stopped at {time.strftime('%H:%M', time.gmtime(float(until)))} UTC (`date -u`), about "
               f"{max(1, (float(until) - time.time()) / 60):.0f} minutes from now, or at ${usd:.0f} of tokens, whichever comes first; what you have "
               "not filed by then is lost. File each " + ("reading" if reading_only else "offer") + " as soon as it is worked through"
               + ("" if reading_only else f", the first within about {FIRST_OFFER_MIN:.0f} minutes") + ".")
    cmd, env = role_session(params, out, "designer", usd, name, f"[{name}] " + prompt, effort=READER_EFFORT if reading_only else None)
    try:
        with open(logs / f"{name}.json", "wb") as so, open(logs / f"{name}.err", "wb") as se:
            proc = subprocess.Popen(["nice", "-n", "10", *cmd], stdout=so, stderr=se, stdin=subprocess.DEVNULL, start_new_session=True,
                                    env=env, cwd=str(params.get("workspace") or "/workspace"))
    except OSError as e:
        return None, f"the designer's session could not be started: {type(e).__name__}: {e}"
    row = {"design": name, "by": "designer", "role": role, "pid": proc.pid, "t": time.time(), "until": float(until), "status": "building",
           "why": (f"the main agent asked ({ask['id']})" if ask else why or "the build line was empty"), "out": str(logs / f"{name}.json"),
           **({"ask": ask["id"], "asks": [a["id"] for a in asks]} if ask else {})}
    save(out, rows + [row])
    return row, None


def start(params, out, why, until, most=1, rework=False, attempts=1, late=True):
    """Fill the first free place of the build line. Returns (the builder's row, None) or (None, why not). With `late` off
    (the policy's, from the fourth design on) only a design that lost with a paying part is taken: a fourth or later new
    design's first run paid 0 times in 9 on record, a second try 9 times in 22, so the sessions go to second tries."""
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
    if not late:
        todo = list(state.get("rework") or [])
    # One go at a new design from here, and one more when its run lost with a paying part (the build line's `rework`): six
    # recorded designs in thirty-nine were ever run again, and a second run paid three times in eight.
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


def start_preparer(params, out, until):
    """Prepare only the highest-ranked untaken offer (`top_offer` on the build line) in an isolated builder worktree via
    `explore prepare`, so a subsequent `explore take` immediately receives the prepared builder and patch without
    spending tokens on lower-ranked offers. Returns `(row, None)` or `(None, reason)`."""
    out = Path(out)
    state = line(params)
    benched = bench()
    # with the quick checks a preparer is the outer loop's own, beside the main agent's builders: it needs none of their places
    if not state or (not state.get("slots_free") and not benched):
        return None, "every builder place is taken"
    memory = read(Path(params.get("workspace") or "/workspace") / "explore" / "memory.json", {})
    prep, taken = memory.get("prepared") or {}, memory.get("offers_taken") or {}
    top = state.get("top_offer")
    again = benched.retries(out) if benched else {}       # a candidate that did not run on the bench goes back once, with the log
    todo = [top] if top and top not in taken and (top not in prep or (top in again and (prep.get(top) or {}).get("status") != "building")) else []
    if not todo:
        return None, "the pool's top offer is prepared or taken"
    oid = todo[0]
    failed = again.get(oid)
    code, said = explore(params, "prepare", oid, "--why", (f"its patch did not run on the outer loop's bench ({failed.get('stage')}: "
                                                            f"{' '.join(str(failed.get('why') or '').split())[:200]}); fixed and delivered again")
                         if failed else "prepared while the main agent measures, so that its take finds a patch")
    try:
        row_of = json.loads([x for x in said.strip().splitlines() if x.startswith("{")][-1])
    except (IndexError, ValueError):
        row_of = None
    if code != 0 or not row_of:
        return None, f"`explore prepare {oid}` was refused: {' '.join(said.split())[-240:]}"
    by, brief, patch = row_of["by"], row_of["brief"], row_of["patch"]
    minutes = BENCH_PREPARE_MIN if benched else PREPARE_MIN
    until = min(float(until), time.time() + 60 * minutes)
    prompt = (f"You prepare {oid}, an offer of the outer loop's designer that the main agent has not taken yet, so that its take finds a "
              f"working patch. Read {brief} and do what it says; write {patch} when its first part is whole. You have about "
              f"{minutes:.0f} minutes: the smallest part that runs, not the whole design. Review your own patch; start no reviewer or "
              f"other subagent. Your last message is filed as your report, so end with the VERDICT and NEXT lines the brief asks for.")
    if benched:
        prompt += (f"\n\n**The main agent checks your patch the moment you deliver it.** When {patch} is delivered, the outer loop "
                   f"asks the main agent for its quick check, and the agent runs it first, before its next run, on its GPU: the patch "
                   f"started from a copy of the engine your worktree was cut from, with the agent's launch, the task's own requests one at a "
                   f"time against the same engine without the patch, and the parity probes. A patch that loses or fails parity is withdrawn "
                   f"from the agent's choices. You do not use the GPU (the outer loop never does): check what you can without it (the "
                   f"files compile and import, the project's CPU tests for the code you touched), and deliver as soon as the first part is "
                   f"complete; do not wait for a check, and do not polish past the first part. Its path has to be on by default, or "
                   f"switched on by a launch you leave beside it: if the design needs a launch argument, copy the agent's launch "
                   f"(/workspace/serve.sh) to {Path(patch).with_suffix('.serve.sh')} with the argument added, and both the check and the "
                   f"agent's take use it. An undelivered patch is not checked.")
        if failed:
            prompt += (f"\n\nThis is its second preparation. The first patch did not pass the quick check: {failed.get('stage')}: "
                       f"{' '.join(str(failed.get('why') or '').split())[:600]}."
                       + (f" The log's tail:\n```\n{str(failed.get('log'))[-3000:]}\n```\n" if failed.get("log") else " ")
                       + "Your worktree is as the first preparer left it. Find the cause in the log and the code, fix it and deliver "
                       "the patch again.")
            benched.retried(out, oid)
    logs = out / "builders"
    logs.mkdir(parents=True, exist_ok=True)
    name = f"prep-{oid}" + ("-2" if failed else "")
    cmd, env = role_session(params, out, by, min(float(params.get("build_usd_each") or BUILD_USD), BENCH_PREPARE_USD if benched else BUILD_USD),
                            name, prompt)
    try:
        with open(logs / f"{name}.json", "wb") as so, open(logs / f"{name}.err", "wb") as se:
            proc = subprocess.Popen(["nice", "-n", "10", *cmd], stdout=so, stderr=se, stdin=subprocess.DEVNULL, start_new_session=True,
                                    env=env, cwd=str(params.get("workspace") or "/workspace"))
    except OSError as e:
        explore(params, "prepare", oid, "--done", "--why", f"its session could not be started ({type(e).__name__})")
        return None, f"the preparer's session could not be started: {type(e).__name__}: {e}"
    row = {"design": oid, "by": by, "role": "preparer", "pid": proc.pid, "t": time.time(), "until": float(until), "status": "building",
           "why": "an offer nobody took, prepared while the GPU measures", "brief": brief, "patch": patch, "out": str(logs / f"{name}.json")}
    save(out, started(out) + [row])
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


def waste(params, r, memory, now=None):
    """Why a session this process started is no longer worth its dollars, or "": its work is shown to lose or to go unused.
    A builder whose patch is not delivered yet: its design was closed; the main agent ran the design on a changed engine
    after the builder started; or too little time is left before the freeze for its patch to take a window. The
    designer: too little time is left for a design it offers to be built and run. A builder's time on its own is not a
    reason: all 12 recorded builders that took more than 44 minutes delivered."""
    now = now or time.time()
    freeze = float(params.get("freeze_at") or 0)
    if r.get("role") == "designer":
        # Designers run until their session timeout or the outer-loop freeze so partial work is not cut off prematurely.
        return "the outer loop's freeze has passed" if freeze and now >= freeze else ""
    if r.get("role") or (r.get("patch") and Path(r["patch"]).is_file()):
        return ""
    design = str(r.get("design"))
    status = ((memory.get("points") or {}).get(design) or {}).get("status")
    if status in CLOSED:
        return f"its design was closed ({status})"
    ran = next((m for m in memory.get("measurements") or [] if m.get("point") == design and m.get("kind") == "engine" and float(m.get("t") or 0) > float(r["t"])), None)
    if ran:
        return f"the main agent ran {design} itself ({ran.get('id')}) after this builder started"
    if freeze and freeze - now < WINDOW_MIN * 60:
        return "its patch could no longer take a traffic window before the freeze"
    return ""


def reap(params, out):
    """File what has ended: the builder's last message as its report (the design manager marks the patch delivered when
    it is there and tells the main agent), its cost, and its place freed when it left no patch. A session past its time,
    or whose work is shown to lose or to go unused (`waste`), is stopped first. Returns the rows that ended in this call."""
    out = Path(out)
    rows, ended = started(out), []
    memory = read(Path(params.get("workspace") or "/workspace") / "explore" / "memory.json", {})
    import clock
    pauses = clock.paused_intervals(params.get("logs"), out)
    late = False
    for r in rows:
        if r.get("status") != "building" and r.get("result_missing"):
            # Reaped before its result could be read (a file the resume's restore put back older): read it once it is there.
            result = result_of(r.get("out") or "")
            if isinstance(result, dict) and result.get("type") == "result":
                end = ended_at(r, result, pauses=pauses)
                r.update({"ended": end, "minutes": round((end - float(r["t"])) / 60, 1), "cost_usd": float(result.get("total_cost_usd") or 0.0)})
                if session_failed(result):
                    r["failed"] = str(result.get("result") or "the session ended on an error")[:300]
                    r["limited"] = limited(result)
                r.pop("result_missing", None)
                r["usd"], r["usd_by"] = priced(r)
                late = True
            continue
        if r.get("status") != "building":
            continue
        if alive(r):
            why = waste(params, r, memory)
            if not why and time.time() < float(r.get("until") or 0):
                continue
            try:
                os.killpg(int(r["pid"]), signal.SIGTERM)
            except OSError:
                pass
            r["stopped"] = why or "its time was up"
        result = result_of(r.get("out") or "")
        text = str(result.get("result") or "").strip() if isinstance(result, dict) else ""
        failed = session_failed(result)
        if failed:
            r["failed"] = text[:300] or "the session ended on an error"
            r["limited"] = limited(result)
        if not result and not r.get("stopped"):
            r["result_missing"] = True
        end = ended_at(r, result, pauses=pauses)       # its own end, not the reaping's: a pause or a late reap is not its time
        if r.get("role") == "scout":
            if text and not failed:
                explore(params, "report", "--by", "prior-art", by="prior-art", text=text)
            if r.get("report_file") and not Path(r["report_file"]).is_file():
                # a designer may be waiting on it: write what the scout returned, or that it returned nothing
                with contextlib.suppress(OSError):
                    Path(r["report_file"]).write_text((f"The scout's session failed before it searched ({text[:200]})." if failed else
                                                       text or "The scout ended without a report.") + "\n")
            r.update({"status": "ended", "ended": end, "cost_usd": float((result or {}).get("total_cost_usd") or 0.0) if isinstance(result, dict) else 0.0,
                      "minutes": round((end - float(r["t"])) / 60, 1), "report": "" if failed else text[:6000]})
            ended.append(r)
            continue
        if r.get("role") == "preparer":
            pid = (memory.get("offers_taken") or {}).get(r["design"])
            if text and not failed:
                explore(params, "report", "--by", r["by"], *(["--design", pid] if pid else []), by=r["by"], text=text)
            explore(params, "prepare", r["design"], "--done", "--why", r.get("stopped") or ("its session failed" if failed else "its session ended"))
            delivered = Path(r.get("patch") or "/nonexistent").is_file() and Path(r["patch"]).stat().st_size > 0
            r.update({"status": "delivered" if delivered else "ended", "ended": end,
                      "cost_usd": float((result or {}).get("total_cost_usd") or 0.0) if isinstance(result, dict) else 0.0,
                      "minutes": round((end - float(r["t"])) / 60, 1)})
            ended.append(r)
            continue
        if r.get("role") in ("designer", "reader"):
            # Its candidates are ideas it filed; the first of them become designs, in its order, for the builders to take.
            if r.get("role") == "designer":
                promote_of(params, r)
            if text and not failed:
                explore(params, "report", "--by", "designer", by="designer", text=text)
            r.update({"status": "ended", "ended": end, "cost_usd": float((result or {}).get("total_cost_usd") or 0.0) if isinstance(result, dict) else 0.0,
                      "minutes": round((end - float(r["t"])) / 60, 1), "promoted": list(r.get("promoted") or [])})
            ended.append(r)
            continue
        delivered = bool(r.get("patch")) and Path(r["patch"]).is_file()
        r.update({"status": "delivered" if delivered else "ended", "ended": end, "cost_usd": float((result or {}).get("total_cost_usd") or 0.0) if isinstance(result, dict) else 0.0,
                  "turns": (result or {}).get("num_turns") if isinstance(result, dict) else None, "minutes": round((end - float(r["t"])) / 60, 1)})
        report = text or f"VERDICT: no report. The builder of {r['design']} ended without a last message" + (f" ({r['stopped']})" if r.get("stopped") else "") + "."
        explore(params, "report", "--by", r["by"], "--design", r["design"], by=r["by"], text=report)
        if not delivered:
            explore(params, "build", r["design"], "--by", r["by"], "--done", "--why",
                    "its builder (started by the self-improving process) ended with no patch" + (f": {r['stopped']}" if r.get("stopped") else ""))
        ended.append(r)
    for r in ended:
        r["usd"], r["usd_by"] = priced(r)
    if ended or late:
        save(out, rows)
    return ended


def spent(out):
    return sum(float(r.get("cost_usd") or 0.0) for r in started(out))


UNBOUNDED = 10 ** 6         # sessions the process may start with no dollar bound on them together


def room(out, bound, each=None):
    """Return how many additional sessions fit within aggregate USD `bound` (`UNBOUNDED` when `bound` is 0 or unset).
    Completed sessions count at actual cost and in-flight sessions at the running mean (or per-session cap `BUILD_USD`)."""
    if not bound or float(bound) <= 0:
        return UNBOUNDED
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
