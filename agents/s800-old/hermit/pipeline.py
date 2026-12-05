"""The bridge between Hermit's Trainer and one running serving engagement: a step of the stream is the engagement's
productive work up to the next update boundary, not a fresh task and not a candidate's trial.

    run(task, adapter, params) -> RunOutput     install the adapter the last step handed back (the exact version, with
                                                its revision notice for the agent), then wait in the same engagement
                                                for the next boundary and hand back the evidence ledger up to it
    score(task, output) -> JudgeResult          a record of the boundary's benchmark. Not an objective: the engine and
                                                the plan change under every measurement, so two scores of the stream
                                                are not two trials of one harness, and nothing ranks by them

The engagement is SSD's own: its sandbox, its CLI driver, its workspace, its GPU, its deadline. Nothing is
launched, paused or restarted here. (Hermit's own StreamClient holds a Harbor task environment open between steps;
SSD does not run on Harbor, so this pipeline is that bridge: `run` is its `step`, `install` its
`set_deploy_dir`.)

A boundary is a settled moment of the engagement: a completed main benchmark (a traffic run that tried something and
was graded by its gate; repeats, other seeds and profiled runs are not), or a failure the agent filed with its cause.
An update opens on a boundary when

  schedule   at least `every_min` have passed since the last update and `min_new` main benchmarks have completed
             since it: there is new evidence, and the last revision has had experiments to show in; or
  review     the search has stopped paying (`review_after` main benchmarks in a row set no new best) and at least
             `review_gap_min` have passed since the last update: the update is the review; or
  failure    the agent has filed a failure since the last update and `review_gap_min` have passed (`on_failure`): the
             evidence about a decision is freshest then, and the stream does not wait for the clock; or
  plan       the agent has filed a plan step (what it will run next) or recorded a decision since the last update and
             `review_gap_min` have passed (`on_plan`): a review that speaks against a planned run is worth most before
             its window is spent; or
  ask        the agent asked (`explore advise "..."`, a record of kind `ask`) and `ask_gap_min` have passed since the
             last update: the agent says itself that it is at a decision, and the update is its answer; or
  kept       a main benchmark set a new best since the last update and `review_gap_min` have passed (`on_kept`): the
             agent keeps that version and chooses what comes next, which is the decision a review is worth most at; or
  failed_run a main benchmark failed its gate (`on_failed_run`), after the same gap; or
  stall      no main benchmark has completed for `stall_min` (60) and nothing above opened an update in that time: an
             agent that is stuck files nothing a trigger could open on, so this one goes by the clock.

Together they mean that an engagement the agent is working in does not go without an update: results that pay open
one, results that do not open the review, and no results at all open the stall.

These are the engagement's decision points. The stream is consulted there as an advisor is, with one difference: its
answer is not only words. What it finds goes to the agent as a review within minutes; where an instruction failed
it changes the instruction and what the tools show beside it; where a page lacks what this task's records show it
adds a researched example to the page. The agent never waits for any of it.

The ledger of a boundary runs to `settle_s` (90 s) after it so that next-step plans filed immediately after a
benchmark completes are included in the review's input before the following traffic window begins.

The learner works beside the agent, which is never paused: the wait that matters is from the evidence to the
revision, and it is the gap above plus one update (about ten minutes), not the clock's ninety.

The stream gives way to the agent (yielding.py). While the account's usage meter is at or over `yield_at` of a window
no update opens, and the design manager is told the stream takes no review; once the agent's own session, or a
learner's, was refused by the account, the stream ends for the engagement.

A refused change is followed by another candidate (`follow_up`): when the learner leaves a carry (carry.json: the
failure or gap, what was tried for it and why each was refused), the next step is a follow-up on the same boundary,
before any new one. It makes no analysis and no review and has two thirds of an update's clock.

The stream's time is bounded three ways, and not by the size of a change: one update's clock (`cap_min`, all its
stages together), the time all updates take together (`budget_min`: 240 of a 12-hour engagement; when it is spent no
update opens), and the account (above). No update opens after the freeze (`freeze_min` before the deadline), after
`max_updates` revisions were deployed or `max_attempts` updates were tried (follow-ups count), or with less than the
update's clock left before the freeze. At the freeze one
last step reads what followed the revisions and proposes nothing. The minutes are for a 12-hour engagement and
scale with the budget.

params (stream.py writes them into the run's config):
  explore   the engagement's design-manager directory (memory.json, journal.jsonl, plan.md, stack.md)
  out       this stream's own directory: its state (stream.json), each boundary's material, revisions.json and
            updates.jsonl (the learner's records), installed.jsonl (what was installed, with the adapter's digest)
  live      the CLI's install roots, which the adapter is installed over
  activity  the agent's activity log, for the tail before a boundary
  deadline  the engagement's deadline (unix time)
  replay    true: `explore` is a finished engagement's; the boundaries its schedule would have had are handed out in
            order, with nothing to wait for
  engine    the engine's source the learner may read; named in each step's where.md
  outcome   where the engagement's adapter is saved after every installation (outcome.py); always_on: its always-on file
  schedule  {every_min, review_gap_min, ask_gap_min, freeze_min, cap_min, max_updates, max_attempts, budget_min, min_new,
            review_after, on_failure, on_plan, on_ask, on_kept, on_failed_run, stall_min, settle_s}
  logs      the agent's log directory (its transcript carries the account's usage meter, its activity log the sessions
            the account refused); yield_at: the share of a usage window at which the stream gives way
  once      true: the stream is not kept alive. It was started because a boundary is due (stream.py --once, from the
            design manager's trigger); it makes that update and any that follows at once, and with nothing due the
            process ends. Hermit's Trainer carries on from its own record at the next trigger
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

from hermit.task import JudgeResult, RunOutput

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evidence  # noqa: E402
import yielding  # noqa: E402
from promote import transplant  # noqa: E402

POLL_S = 15
HOURS_12 = 43200.0
SCHEDULE = {"every_min": 90, "review_gap_min": 30, "ask_gap_min": 10, "freeze_min": 120, "cap_min": 30, "max_updates": 8, "max_attempts": 24,
            "budget_min": 240, "min_new": 2, "review_after": 3, "on_failure": True, "on_plan": True, "on_ask": True, "settle_s": 90,
            "on_kept": True, "on_failed_run": True, "stall_min": 60,
            # method "self-improving" (`evolver/self_improving.py`): reviews open only after a filed benchmark or saved
            # checkpoint, separated by at least `cooldown_min` and bounded by `budget_usd` (0 disables the cap).
            "method": "rrsi", "cooldown_min": 30, "budget_usd": 0.0}
TOOLS = "skills/learned-tools"  # where a self-improving step's tools live in the adapter, and in each live root
FOLLOW_UP = 2 / 3           # a follow-up update's clock, as a share of an update's (the learner's FOLLOW_UP)
NOTICE = ("id", "kind", "status", "file", "files", "boundary", "summary", "instruction", "failure", "evidence_ids", "applies_when", "applies_at", "adapter", "trigger",
          "step", "defect", "defect_note", "present", "sources", "tool", "replaces", "seen", "expected", "priced")
NOTES = {"fail": "failure", "step": "plan", "decision": "decision", "ask": "ask"}      # the records an update can open on, and what each opens it as

read_json = evidence.read_json
main_benchmarks = evidence.main_benchmarks
gain_of = evidence.gain_of


class StreamEnds(RuntimeError):
    """No further step: the engagement is past its freeze, or a replayed one has no boundary left."""


def schedule_of(params, memory):
    """The schedule in seconds for this engagement: the settings are minutes of a 12-hour budget and scale with it."""
    s = {**SCHEDULE, **(params.get("schedule") or {})}
    began = float(memory.get("began") or 0)
    deadline = float(params.get("deadline") or memory.get("deadline") or 0)
    budget = deadline - began if deadline > began > 0 else HOURS_12
    scale = budget / HOURS_12
    if s["method"] == "self-improving":
        s = {**s, "review_gap_min": s["cooldown_min"], "every_min": 1e9, "review_after": 10 ** 9, "on_failure": False, "on_plan": False,
             "on_ask": False, "on_kept": False, "on_failed_run": False, "stall_min": 0}
    return {"method": s["method"], "budget_usd": float(s["budget_usd"] or 0),
            "began": began, "budget": budget, "freeze_at": began + budget - s["freeze_min"] * 60 * scale,
            "every": s["every_min"] * 60 * scale, "gap": s["review_gap_min"] * 60 * scale, "cap": s["cap_min"] * 60,
            "max_updates": int(s["max_updates"]), "max_attempts": int(s["max_attempts"]), "min_new": int(s["min_new"]),
            "budget_s": float(s["budget_min"]) * 60 * scale,
            "review_after": int(s["review_after"]), "on_failure": bool(s["on_failure"]), "on_plan": bool(s["on_plan"]),
            "on_ask": bool(s["on_ask"]), "ask_gap": s["ask_gap_min"] * 60 * scale, "settle": float(s["settle_s"]),
            "on_kept": bool(s["on_kept"]), "on_failed_run": bool(s["on_failed_run"]), "stall": float(s["stall_min"]) * 60 * scale}


def revisions_of(out):
    return read_json(Path(out) / "revisions.json", []) if (Path(out) / "revisions.json").is_file() else []


def spent_s(out):
    """The stream's own clock so far: how long its updates have run, all together (updates.jsonl)."""
    total = 0.0
    try:
        for line in (Path(out) / "updates.jsonl").read_text().splitlines():
            total += float(((json.loads(line).get("timings") or {}).get("total_s")) or 0)
    except (OSError, ValueError):
        pass
    return total


def spent_usd(out):
    """What the stream's sessions have cost so far (updates.jsonl: each update's usage)."""
    total = 0.0
    try:
        for line in (Path(out) / "updates.jsonl").read_text().splitlines():
            total += sum(float(u.get("cost_usd") or 0) for u in json.loads(line).get("usage") or [])
    except (OSError, ValueError):
        pass
    return total


def checkpoints_of(params):
    """The checkpoints the agent saved, oldest first: every `finish` it made (the engagement's finish.json, and the
    ones the harness set aside because time was left: early-finish-<n>/finish.json). A replay names them itself."""
    if params.get("checkpoints") is not None:
        return sorted(({"t": float(c.get("t") or 0), "message": str(c.get("message") or "")} for c in params["checkpoints"]), key=lambda c: c["t"])
    home = Path(params.get("engagement") or "/engagement")
    out = []
    for path in [home / "finish.json", *sorted(home.glob("early-finish-*/finish.json"))]:
        made = read_json(path, None) if path.is_file() else None
        if isinstance(made, dict) and float(made.get("t") or 0) > 0:
            out.append({"t": float(made["t"]), "message": str(made.get("message") or "")[:300]})
    return sorted(out, key=lambda c: c["t"])


def carry_of(out):
    """The failure or gap whose last candidate was refused, waiting for another (the learner's carry.json), or None."""
    carry = read_json(Path(out) / "carry.json", None) if (Path(out) / "carry.json").is_file() else None
    return carry if isinstance(carry, dict) and carry.get("kind") in ("revision", "extension") else None


def open_updates(state, sched, revisions):
    """Whether the stream may still open an update: not frozen, and none of its budgets is used up: the changes
    deployed, the updates tried, and the time its updates have taken together (`budget_min`: what bounds the stream
    now that a change has no limit of files and a refused one is followed by another candidate)."""
    return (not state.get("final") and int(state.get("attempts") or 0) < sched["max_attempts"]
            and float(state.get("spent_s") or 0) < sched["budget_s"]
            and (not sched.get("budget_usd") or float(state.get("spent_usd") or 0) < sched["budget_usd"]))


def changes_left(sched, revisions):
    """Return True while the stream may still deploy adapter edits (`max_updates` cap). Once exhausted, subsequent
    updates run in review-only mode (dual-analyst review without proposing further edits)."""
    # Reminders do not modify any adapter file and therefore do not count against `max_updates`.
    deployed = sum(1 for r in revisions if r.get("status") in ("deployed_unvalidated", "rolled_back") and r.get("kind") != "reminder")
    return deployed < sched["max_updates"]


def step_events(memory, checkpoints):
    """What a self-improving step can open on: every benchmark the agent filed (any traffic run the design manager holds, a
    repeat or another seed too: each is a moment the agent has a result in hand) and every checkpoint it saved."""
    runs = [m for m in memory.get("measurements") or [] if m.get("id") and float(m.get("t") or 0) > 0]
    saved = [{"id": f"CK{n}", "t": c["t"], "note": True, "checkpoint": True, "opens": "checkpoint", "kind": "checkpoint", "text": c["message"]}
             for n, c in enumerate(checkpoints or [], 1)]
    return sorted(runs + saved, key=lambda e: float(e.get("t") or 0))


def step_boundary(events, state, sched, now, replay):
    """The look that is due: (the event, "benchmark" or "checkpoint", False), or None. One opens on a benchmark or a
    checkpoint that was not looked at yet, `cooldown_min` after the last step's at the earliest, while the stream's
    budgets hold and there is room before the freeze. Nothing else opens one: not the clock, not a plan, not a stall.
    A look that revises the harness is a step; one that finds nothing to revise is not, and leaves `last_t` and the
    count of steps where they were (self_improving.py), so the cooldown runs from the last revision."""
    if state.get("final"):
        raise StreamEnds("the stream was ended")
    given = set(state.get("given") or [])
    last = float(state.get("last_t") or sched["began"] or 0)

    def opened(e):
        t = float(e.get("t") or 0)
        return (t - last >= sched["gap"] and t + sched["cap"] + 180 < sched["freeze_at"] and open_updates(state, sched, []))

    todo = [e for e in events if e.get("id") not in given]
    if replay:
        for e in todo:
            if opened(e):
                return e, "checkpoint" if e.get("checkpoint") else "benchmark", False
        raise StreamEnds("the replayed engagement has no benchmark or checkpoint left for a self-improving step")
    if now >= sched["freeze_at"] - sched["cap"] - 180 or not open_updates(state, sched, []):
        raise StreamEnds("no self-improving step can open any more: the freeze is near, or the stream's budgets are spent")
    if todo and opened(todo[-1]):
        return todo[-1], "checkpoint" if todo[-1].get("checkpoint") else "benchmark", False
    return None


def events_of(memory):
    """The settled moments an update can open on, in time order: every completed main benchmark, and the agent's own
    decision points: every failure it filed (a failed attempt with its cause is evidence about a decision the moment
    it is on record), every plan step and decision it recorded (what it will run next), and every question it asked
    the stream (`explore advise`). All but the benchmarks are notes (`note`), not runs."""
    notes = [{"id": r.get("id"), "t": float(r.get("t") or 0), "note": True, "fail": r.get("kind") == "fail", "plan": r.get("kind") in ("step", "decision"),
              "ask": r.get("kind") == "ask", "opens": NOTES[r["kind"]], "kind": r.get("kind"), "text": r.get("text")} for r in memory.get("records") or []
             if r.get("kind") in NOTES and r.get("id") and float(r.get("t") or 0) > 0]
    return sorted(main_benchmarks(memory) + notes, key=lambda e: float(e.get("t") or 0))


def boundary(memory, state, sched, revisions, now, replay, carry=None, checkpoints=None):
    """The boundary this step is for: (the event, what opened it, whether it is the last reading), or None while
    there is none yet. Raises StreamEnds when there will be none. A refused change that has a candidate left comes
    first (`carry`): a follow-up on the boundary it was refused at, with nothing to wait for."""
    if sched.get("method") == "self-improving":
        return step_boundary(step_events(memory, checkpoints), state, sched, now, replay)
    events = events_of(memory)
    if carry and not state.get("final") and open_updates(state, sched, revisions) and changes_left(sched, revisions):
        e = next((x for x in events if x.get("id") == carry.get("event")), None)
        t = float((e or {}).get("t") or 0)
        if e and (t if replay else now) + sched["cap"] * FOLLOW_UP + 180 < sched["freeze_at"]:
            return e, "follow_up", False
    mains = [e for e in events if not e.get("note")]
    given = set(state.get("given") or [])
    last = float(state.get("last_t") or sched["began"] or (events[0].get("t") if events else 0) or 0)
    pending = any(r.get("status") == "deployed_unvalidated" for r in revisions)

    def opened(e, upto):
        t = float(e.get("t") or 0)
        if t + sched["cap"] + 180 >= sched["freeze_at"] or not open_updates(state, sched, revisions):
            return None
        new = [x for x in upto if x.get("id") not in given]
        runs = [x for x in upto if not x.get("note")]
        if t - last >= sched["every"] and sum(1 for x in new if not x.get("note")) >= sched["min_new"]:
            return "schedule"
        if sched["on_ask"] and t - last >= sched["ask_gap"] and any(x.get("ask") for x in new):
            return "ask"                                # the agent asked: answered sooner than anything the stream opens itself
        if t - last >= sched["gap"]:
            if not e.get("note") and evidence.unpaid_streak(runs) >= sched["review_after"]:
                return "review"
            fresh = [(i, x) for i, x in enumerate(runs) if x.get("id") not in given]
            if sched["on_kept"] and any((gain_of(x, runs[:i]) or 0) > evidence.GAIN_BAR for i, x in fresh):
                return "kept"                           # a run set a new best: the agent keeps it and chooses what comes next
            if sched["on_failed_run"] and any(x.get("gate") != 1 for _, x in fresh):
                return "failed_run"                     # a run failed its gate: what the agent does with that is a decision
            if sched["on_failure"] and any(x.get("fail") for x in new):
                return "failure"
            if sched["on_plan"] and any(x.get("plan") for x in new):
                return next((x["opens"] for x in reversed(new) if x.get("plan")), "plan")
        return None

    if state.get("final"):
        raise StreamEnds("the last reading was made: harness learning is frozen")
    if replay:
        for i, e in enumerate(events):
            if e.get("id") in given:
                continue
            why = opened(e, events[:i + 1])
            if why:
                return e, why, False
        if pending and mains:
            return mains[-1], "freeze", True
        raise StreamEnds("the replayed engagement has no boundary left")
    if now >= sched["freeze_at"]:
        if pending and mains:
            return mains[-1], "freeze", True
        raise StreamEnds("the engagement is past its freeze and no revision is waiting to be read")
    todo = [e for e in events if e.get("id") not in given]
    if todo:
        why = opened(todo[-1], events)
        if why:
            return todo[-1], why, False
    # A stall: no main benchmark has completed for `stall_min`, and none of the triggers above opened an update in that
    # time. An agent that is stuck (a build that does not end, the same check again and again, a server that does not
    # come up) files nothing a trigger could open on, so this one goes by the clock. It is the boundary "now".
    quiet_since = max([last] + [float(x.get("t") or 0) for x in mains])
    if sched["stall"] and now - quiet_since >= sched["stall"] and open_updates(state, sched, revisions) and now + sched["cap"] + 180 < sched["freeze_at"]:
        newest = events[-1] if events else {"id": "start", "note": True}
        return {**newest, "t": now, "opens": "stall", "stalled": True}, "stall", False
    return None


def heartbeat(live, review=False, ask=False, **more):
    """Tell the design manager the stream follows this engagement, whether it will take a review that is due now
    (explore's stream_active) and whether it answers a question now (`explore advise`, stream_takes_questions): a
    file beside `explore` in each live root. A stream that is kept running writes it while it waits, and the design
    manager takes it while it is fresh; one that starts only when triggered (`mark`) writes the times instead."""
    for root in live:
        mark = Path(root) / "skills" / "serving-plan" / "stream.json"
        if mark.parent.is_dir():
            try:
                tmp = mark.with_name(mark.name + ".new")
                tmp.write_text(json.dumps({"t": time.time(), "pid": os.getpid(), "review": bool(review), "ask": bool(ask), **more}) + "\n")
                os.replace(tmp, mark)
            except OSError:
                pass


def mark(live, sched, state, revisions, held=False, closed=False):
    """Write trigger-mode availability windows to `stream.json` beside `explore` when no persistent stream daemon runs.
    Records whether updates remain open (`open`), earliest timestamps for review/question triggers (`review_from`,
    `ask_from`), and the pre-deadline cutoff (`until`) so `explore` can evaluate eligibility against wall-clock time."""
    last = float(state.get("last_t") or sched.get("began") or 0)
    able = not closed and not held and open_updates(state, sched, revisions)
    heartbeat(live, review=False, ask=False, mode="trigger", open=bool(able), review_from=last + sched["gap"],
              ask_from=(last + sched["ask_gap"]) if sched["on_ask"] else None, until=sched["freeze_at"] - sched["cap"] - 180)


def splice(root, before, after):
    """ADAPTER.md is part of the always-on file (S800's run.sh composes it in after the fixed rules): where a file of
    this root holds the old page word for word, the new one takes its place. The agent's CLI reads the always-on
    file when a session starts and after a compaction, so that is when a new map reaches it."""
    done = []
    for path in sorted(p for p in root.glob("*.md") if p.name not in ("ADAPTER.md", "process_safety.md")):
        text = path.read_text(errors="replace")
        if before.strip() in text:
            tmp = path.with_name(path.name + ".hermit-new")
            tmp.write_text(text.replace(before.strip(), after.strip()))
            os.replace(tmp, path)
            done.append(str(path))
    return done


def digest_of(adapter):
    """The adapter's digest, as the learner records it for a revision: its learnable files, by path and content."""
    h = hashlib.sha256()
    for p in sorted(Path(adapter).rglob("*")):
        rel = p.relative_to(adapter).as_posix()
        if p.is_file() and not rel.startswith((".hermit/", ".git/")) and rel not in ("README.md", "exports.yaml"):
            h.update(rel.encode() + b"\0" + p.read_text(errors="replace").encode() + b"\0")
    return h.hexdigest()[:12]


def link_tools(live, bin_dir):
    """A self-improving step's tools as commands: each `skills/learned-tools/<name>.py` of the first live root is executable and has a
    link `<name>` in `bin_dir` (/usr/local/bin in a sandbox), so the agent calls it by its name. A link of ours whose
    tool is gone is removed; a name that belongs to something else is never touched."""
    if not live or not bin_dir:
        return []
    home, bin_dir, done = Path(live[0]) / TOOLS, Path(bin_dir), []
    try:
        bin_dir.mkdir(parents=True, exist_ok=True)
        for link in bin_dir.iterdir():
            if link.is_symlink() and Path(os.readlink(link)).parent == home and not link.exists():
                link.unlink()
        for tool in sorted(home.glob("*.py")) if home.is_dir() else []:
            tool.chmod(0o755)
            link = bin_dir / tool.stem
            if link.is_symlink() and Path(os.readlink(link)) == tool:
                continue
            if link.exists() or link.is_symlink():
                if not (link.is_symlink() and Path(os.readlink(link)).parent == home):
                    continue                            # another program's name
                link.unlink()
            link.symlink_to(tool)
            done.append(str(link))
    except OSError:
        pass
    return done


def install(adapter, live, out, bin_dir=None):
    """Install this exact version of the adapter over each live root: its pages and settings where the agent reads
    them (written beside and moved over, so a reader never sees half a page), and beside `explore` the revisions the
    agent is to be told of (explore's revision_news tells each once, at the agent's next boundary, and journals it).
    What was installed is recorded with the adapter's digest. Returns what changed."""
    changed = []
    # Apply only files actually modified since the previous `laid/` snapshot, transplanting hunks onto each install
    # root's CLI-rendered file (falling back to full replacement only if context matching fails) so multi-root path
    # rendering differences do not cause spurious overwrites.
    began, laid = Path(out) / "copy", Path(out) / "laid"
    for src in sorted(p for p in Path(adapter).rglob("*") if p.is_file()):
        rel = src.relative_to(adapter)
        if rel.parts[0] not in ("skills", "agents") and rel.as_posix() != "ADAPTER.md":
            continue
        data = src.read_bytes()
        last = laid / rel if (laid / rel).is_file() else began / rel
        if last.is_file() and last.read_bytes() == data:
            continue
        for root in live:
            dst = Path(root) / rel
            if rel.parts[0] == "agents" and not dst.parent.is_dir():
                dst = Path(root) / "subagents" / rel.name          # a CLI that keeps its role pages there
            if not dst.parent.is_dir():
                continue
            if dst.is_file() and dst.read_bytes() == data:
                continue
            before = dst.read_text(errors="replace") if dst.is_file() else ""
            text = data.decode(errors="replace")
            if before and last.is_file() and before != last.read_text(errors="replace") and rel.suffix == ".md":
                placed = transplant(before, last.read_text(errors="replace"), text)      # this root renders the page its own way
                text = placed if placed is not None else text
            tmp = dst.with_name(dst.name + ".hermit-new")
            tmp.write_text(text)
            os.replace(tmp, dst)
            changed.append(str(dst))
            if rel.as_posix() == "ADAPTER.md" and before.strip():
                changed += splice(Path(root), before, src.read_text(errors="replace"))
        (laid / rel).parent.mkdir(parents=True, exist_ok=True)
        (laid / rel).write_bytes(data)
    # A tool a self-improving step took out again (its change was read as harmful): gone from the adapter, so gone from every root.
    for old in sorted((laid / TOOLS).glob("*.py")) if (laid / TOOLS).is_dir() else []:
        if not (Path(adapter) / TOOLS / old.name).is_file():
            for root in live:
                (Path(root) / TOOLS / old.name).unlink(missing_ok=True)
            changed.append(f"removed {TOOLS}/{old.name}")
            old.unlink()
    changed += link_tools(live, bin_dir)
    notices = [{k: r.get(k) for k in NOTICE} for r in revisions_of(out)]
    for root in live:
        mark = Path(root) / "skills" / "serving-plan" / "revisions.json"
        if mark.parent.is_dir() and (notices or mark.is_file()):
            tmp = mark.with_name(mark.name + ".new")
            tmp.write_text(json.dumps(notices, indent=1, default=str) + "\n")
            os.replace(tmp, mark)
    told = read_json(Path(out) / "reviews.json", []) if (Path(out) / "reviews.json").is_file() else []
    if told:
        evidence.tell(live, "stream-reviews.json", told)      # the learner writes them itself when it files one; again here after a restart
    if changed:
        with open(Path(out) / "installed.jsonl", "a") as f:
            f.write(json.dumps({"t": time.time(), "adapter": digest_of(adapter), "from": str(adapter), "files": changed,
                                "revisions": [n["id"] for n in notices]}) + "\n")
    return changed


def save_outcome(params, out):
    """The adapter this engagement stands on, saved beside its logs after every installation (outcome.py): it is an
    outcome of the engagement as the serving system is. Never fatal: the stream goes on without it."""
    live = params.get("live") or []
    if not live or not params.get("outcome"):
        return
    try:
        import importlib.util
        spec = importlib.util.spec_from_file_location("s800_outcome", Path(__file__).resolve().parent / "outcome.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        module.save(live[0], params["outcome"], start=Path(out) / "copy", stream=out, always_on=params.get("always_on"))
    except Exception as e:  # noqa: BLE001
        with open(Path(out) / "installed.jsonl", "a") as f:
            f.write(json.dumps({"t": time.time(), "outcome_not_saved": f"{type(e).__name__}: {e}"}) + "\n")


def material(explore, m, trigger, final, since_t, out, params, revisions, settle=0.0, review_only=False):
    """The log directory of one boundary: the evidence ledger up to it, the plan as it stands, the agent's last tool
    calls, and what else the learner may read. Nothing of the final grader is in it (evidence.py)."""
    out.mkdir(parents=True, exist_ok=True)
    until = float(m.get("t") or time.time()) + (0.0 if final else settle)     # with what the agent filed right after it: its next step
    ledger = evidence.build(explore, until=until, since=since_t, revisions=revisions)
    (out / "evidence.json").write_text(json.dumps(ledger, indent=1, default=str) + "\n")
    (out / "evidence.md").write_text(evidence.render(ledger))
    asked = [r for r in ledger["records"] if r.get("type") == "ask" and r.get("new")]
    row = {"benchmark": m.get("id"), "event": m.get("opens") or "benchmark", "event_id": m.get("id"), "trigger": trigger, "final": final, "t": until, "since": since_t,
           "minutes_into_the_engagement": ledger["summary"].get("minutes_into_the_engagement"),
           # The decision the agent is at, in its own words (evidence.present), and the question this update answers.
           "decision": [] if final else evidence.present(explore, until), "asked": asked[-1]["id"] if asked and trigger == "ask" else None,
           "review_only": bool(review_only)}
    (out / "boundary.json").write_text(json.dumps(row, indent=1) + "\n")
    # Record the exact read-only engine source path so offline or multi-checkout hosts inspect only the target engine.
    engine = str(params.get("engine") or "")
    (out / "where.md").write_text(
        "# What you may read besides this material\n\n"
        + (f"- The engine's source, read-only: `{engine}`. This is the engine the engagement serves with; no other copy on\n"
           f"  this machine is the same version.\n" if engine and Path(engine).is_dir() else
           "- No engine source is available to you in this run: write from the record alone.\n")
        + "- The related projects' code, where the `refs` command exists: `refs grep \"...\" --repos deepinfer,sglang,vllm`.\n\n"
          "Nothing else: do not search the machine for other checkouts, other runs' records or other people's files.\n")
    if params.get("replay"):
        (out / "plan.md").write_text("(a replayed engagement: the plan as it stood at this boundary was not kept; the ledger's designs are)\n")
    else:
        for name in ("plan.md", "stack.md"):
            if (explore / name).is_file():
                shutil.copy2(explore / name, out / name)
        activity = Path(params.get("activity") or "")
        if activity.is_file():
            (out / "activity-tail.log").write_text("\n".join(activity.read_text(errors="replace").splitlines()[-150:]) + "\n")
    return row


def trajectory_into(log, explore, params, revisions, since_t, until):
    """The agent's trajectory for a self-improving step (trajectory.py): where its time went, as a page and as numbers, and how
    often it has called each tool an earlier self-improving step added. Never fatal: without the CLI's log the review has the ledger."""
    try:
        import trajectory
        rows = [r for r in (trajectory.calls(params["logs"]) if params.get("logs") else []) if r["t"] <= until]
        digest = trajectory.digest(rows, read_json(explore / "memory.json", {}), since=since_t, now=until)
        digest["runs"] = [r for r in digest["runs"] if r["at_min"] * 60 + float(read_json(explore / "memory.json", {}).get("began") or 0) <= until + 60]
        (log / "trajectory.md").write_text(trajectory.render(digest))
        (log / "trajectory.json").write_text(json.dumps(digest, indent=1) + "\n")
        used = {}
        for r in revisions:
            if r.get("kind") == "ability" and r.get("tool"):
                used[r["tool"]] = trajectory.uses(rows, [r["tool"]], float(r.get("t") or 0))[r["tool"]]
        (log / "abilities.json").write_text(json.dumps(used, indent=1) + "\n")
    except Exception as e:  # noqa: BLE001
        rows = []
        (log / "trajectory.md").write_text(f"# The agent's trajectory\n\nIt could not be read ({type(e).__name__}: {e}): the review has the ledger only.\n")
    try:
        # The accounts (accounts.py): where the GPU's and the agent's time went since the last self-improving step, the losses, the
        # binding one; and, for each intervention still open, the same count over the time since it was made.
        import accounts
        memory = read_json(explore / "memory.json", {})
        import builder
        working = trajectory.helpers(params["logs"], extra=builder.spans(params["out"], until)) if params.get("logs") else builder.spans(params["out"], until)
        acc = accounts.at(memory, rows, until, working=working)
        (log / "accounts.json").write_text(json.dumps(acc, indent=1) + "\n")
        (log / "accounts.md").write_text(accounts.render(acc))
        checks = {}
        for iv in read_json(Path(params["out"]) / "interventions.json", []) if (Path(params["out"]) / "interventions.json").is_file() else []:
            if iv.get("status") == "open":
                after = accounts.account(memory, rows, float(iv["t"]), until, working=working)
                checks[iv["id"]] = {"metric": accounts.metric(after, iv["key"]), "runs": len(after["now"]["runs"]), "minutes": after["now"]["minutes"]}
                # A tool is judged by the loss only if the agent ran it: a loss that fell beside an unused tool fell by itself.
                built = next((r for r in revisions if r.get("id") == iv.get("revision") and r.get("kind") == "ability" and r.get("tool")), None)
                if built is not None:
                    checks[iv["id"]]["uses"] = int(trajectory.uses(rows, [built["tool"]], float(iv["t"]))[built["tool"]]["uses"])
        (log / "verify.json").write_text(json.dumps(checks, indent=1) + "\n")
    except Exception as e:  # noqa: BLE001
        (log / "accounts.md").write_text(f"# The engagement's accounts\n\nThey could not be counted ({type(e).__name__}: {e}).\n")


def state_of(out):
    state = read_json(Path(out) / "stream.json", {}) if (Path(out) / "stream.json").is_file() else {}
    return {"given": [], "last_t": 0.0, "attempts": 0, **state}


def look(params, state):
    """One look at the engagement: (the boundary that is due or None, why the stream holds off or "", the memory, the
    schedule, the revisions, the carry). Raises StreamEnds when the stream is over for the engagement."""
    out, explore, live = Path(params["out"]), Path(params["explore"]), params.get("live") or []
    # The account is the agent's first (yielding.py): ended for good once a session was refused, held while the
    # usage meter is over. A replay has no agent to wait for, so a hold ends it.
    what, why = yielding.stop(out, params.get("logs") or None, params.get("yield_at") or yielding.YIELD_AT)
    if what == "end" or (what == "hold" and params.get("replay")):
        memory = read_json(explore / "memory.json", {})
        mark(live, schedule_of(params, memory), state, revisions_of(out), closed=True) if params.get("once") else heartbeat(live, review=False)
        with open(out / "timing.jsonl", "a") as f:
            f.write(json.dumps({"gave_way": what, "why": why, "t": time.time()}) + "\n")
        print(f"stream: it gives way to the agent and ends: {why}", flush=True)
        raise StreamEnds(why)
    memory = read_json(explore / "memory.json", {})
    sched = schedule_of(params, memory)
    revisions = revisions_of(out)
    state["spent_s"] = round(spent_s(out), 1)
    state["spent_usd"] = round(spent_usd(out), 2)
    carry = carry_of(out)
    found = boundary(memory, state, sched, revisions, time.time(), bool(params.get("replay")), carry, checkpoints_of(params))
    return found, why, memory, sched, revisions, carry


def due(params):
    """For a stream that starts only when triggered (stream.py --once): whether a boundary is due right now. The
    design manager's file is written either way, so it knows from when the stream takes a review or a question.
    Raises StreamEnds when the stream is over."""
    params = {**params, "once": True}
    state = state_of(params["out"])
    try:
        found, held, memory, sched, revisions, carry = look(params, state)
    except StreamEnds:
        raise
    mark(params.get("live") or [], sched, state, revisions, held=bool(held))
    return None if held else found


def run(task: dict, adapter: Path | None, params: dict | None = None) -> RunOutput:
    params = params or {}
    t_call = time.time()
    out, explore, live = Path(params["out"]), Path(params["explore"]), params.get("live") or []
    out.mkdir(parents=True, exist_ok=True)
    state = state_of(out)
    laid = install(adapter, live, out, params.get("bin")) if adapter else []
    installed = time.time()
    save_outcome(params, out)
    told = ""
    while True:
        found, held, memory, sched, revisions, carry = look(params, state)
        if held != told:
            print(f"stream: {'it gives way to the agent and opens no update: ' + held if held else 'the account has room again: updates may open'}", flush=True)
            told = held
        if found and not held:
            break
        if params.get("once"):
            # Not kept alive: with nothing due the process ends here, and the next trigger starts it again. Hermit's
            # Trainer takes that as a run that was cut off before this step and carries on after the last completed
            # one (its resume), which is why the process is left and the run is not finished: a finished run cannot
            # be started again. Everything of the last step is already on disk, and what it deployed was laid over
            # the live pages a few lines up.
            mark(live, sched, state, revisions, held=bool(held))
            print(f"stream: nothing is due{' (' + held + ')' if held else ''}: it ends until the next trigger", flush=True)
            sys.stdout.flush(), sys.stderr.flush()
            os._exit(0)
        if held:
            heartbeat(live, review=False)                # a review that is due goes to the reviewer, as without a stream
            time.sleep(POLL_S)
            continue
        last = float(state.get("last_t") or sched["began"] or 0)
        able = open_updates(state, sched, revisions) and time.time() + sched["cap"] + 180 < sched["freeze_at"]
        heartbeat(live, review=able and time.time() - last >= sched["gap"], ask=able and sched["on_ask"])
        time.sleep(POLL_S)
    m, trigger, final = found
    if params.get("once"):
        mark(live, sched, state, revisions)
    else:
        heartbeat(live, review=trigger == "review",        # the update that is about to run is the review, when one opened it
                  ask=not final and sched["on_ask"] and open_updates(state, sched, revisions))
    if not params.get("replay") and not final and trigger not in ("ask", "follow_up", "stall"):
        # Let the agent file what it does next (settle_s after the boundary), so the review can look at that plan. A
        # question it asked is answered without that wait.
        while time.time() < float(m.get("t") or 0) + sched["settle"]:
            time.sleep(min(POLL_S, 5))
        memory = read_json(explore / "memory.json", {})
    events = step_events(memory, checkpoints_of(params)) if sched.get("method") == "self-improving" else events_of(memory)
    upto = [e for e in events if float(e.get("t") or 0) <= float(m.get("t") or 0)]
    runs = [e for e in upto if not e.get("note")]
    newest = runs[-1] if runs else {}                    # the benchmark the step's record is about: the newest at the boundary
    log = out / "material" / str(task.get("id"))
    follow = trigger == "follow_up"
    since = float((carry or {}).get("since") or 0) if follow else float(state.get("last_t") or 0)
    row = material(explore, m, trigger, final, since, log, params, revisions, sched["settle"], review_only=not changes_left(sched, revisions))
    if sched.get("method") == "self-improving":
        row["left_min"] = round(max(0.0, sched["began"] + sched["budget"] - float(row["t"])) / 60, 1)
        (log / "boundary.json").write_text(json.dumps(row, indent=1) + "\n")
        trajectory_into(log, explore, params, revisions, since, float(row["t"]))
    if not follow:                                       # a follow-up is on a boundary already given: the schedule's clock is not moved by it
        state["given"] = sorted(set(state["given"]) | {x.get("id") for x in upto})
        state["prev_t"] = float(state.get("last_t") or 0)      # a look that revises nothing puts the clock back (self_improving.py: not a step)
        state["last_t"] = float(m.get("t") or time.time())
    state["attempts"] = int(state["attempts"]) + (0 if final else 1)
    state["final"] = bool(final)
    (out / "stream.json").write_text(json.dumps(state) + "\n")
    with open(out / "timing.jsonl", "a") as f:
        f.write(json.dumps({"task": task.get("id"), "benchmark": m.get("id"), "trigger": trigger, "final": final, "called": t_call,
                            "install_s": round(installed - t_call, 2), "given": time.time(), "waited_s": round(time.time() - t_call, 1),
                            "laid_over": len(laid)}) + "\n")
    output = {"id": newest.get("id"), "kind": newest.get("kind"), "point": newest.get("point"), "load": newest.get("load"),
              "seed": newest.get("seed"), "income": newest.get("income"), "gate": newest.get("gate"),
              "gain": gain_of(newest, runs[:-1]) if runs else None, "attempt": newest.get("attempt"), **row}
    return RunOutput(output=output, log=log, cost_usd=0.0, wall_s=time.time() - t_call, tokens=0,
                     extra={"benchmark": m.get("id"), "trigger": trigger, "final": final, "laid_over": laid})


def score(task: dict, output: RunOutput) -> JudgeResult:
    r = output.output if isinstance(output.output, dict) else {}
    gain = r.get("gain")
    value = 0.0 if r.get("gate") == 0 else 0.5 if gain is None else max(0.0, min(1.0, 0.5 + 2.5 * gain))
    how = ("it failed its gate" if r.get("gate") == 0 else "the first run on its seed" if gain is None
           else f"{gain:+.1%} against the best before it on its seed")
    feedback = (f"A record, not an objective. The boundary is {r.get('id')}: a {r.get('kind')} run under {r.get('point') or 'no design'}"
                + (f" ({str(r.get('attempt'))[:120]})" if r.get("attempt") else "")
                + f" at load {r.get('load')}, seed {r.get('seed')}: ${r.get('income')}/GPU-h, {how}.")
    return JudgeResult(score=round(value, 3), feedback=feedback, extra={"benchmark": r})
