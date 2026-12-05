#!/usr/bin/env python3
"""The engagement's accounts: where its GPU hours and the agent's hours went, what each kind of run returned, and
which loss is the largest one that could be recovered. Code, no model.

    python3 agents/s800-ssd/hermit/accounts.py --explore /workspace/explore [--logs /agent-logs] [--since T] [--json]

Why accounts and not a predictor. On the fourteen recorded engagements of the development tasks (444 traffic runs):

  - Which run will pay cannot be told beforehand from what the record holds (its kind, its layer, the unpaid runs
    before it, the hour, the agent's own estimate): a model fitted on the other engagements and updated run by run
    scores AUC 0.56 on runs it has not seen, and the agent's gain estimate was below its own range in 55 of 71 engine
    runs. A harness that tries to choose the winner in advance has nothing to choose by.
  - Where the hours go can be told exactly, and much of it buys nothing: seed and repeat checks took 26% of the traffic
    time and set 3 new bests in 182 runs; configuration runs on an unchanged engine took 16%; engine candidates, the
    only runs that open new headroom, took 31%, a median of seven a twelve-hour engagement; and the agent sat in single
    blocking calls for most of its own time.

So the harness is improved against what is measured, not against a guess of what will win: every loss below is a
number of minutes with the records that show it, the largest recoverable one is what a self-improving step targets
(evolver/self_improving.py), and the same number, read again two benchmarks later, says whether the intervention worked.
There is no reference answer in this and no second arm: a loss is time that bought no evidence, counted the same way
before and after.

    classify(memory)            every traffic run with its class, its minutes of GPU and whether it set a new best
    account(memory, calls, ...) the accounts between two times: classes, losses, the binding loss
    metric(account, key)        the one number a targeted intervention is judged by
    render(account)             the accounts as a page (accounts.md in a self-improving step's material)

Classes of a run: `baseline` (the first), `candidate` (a changed engine), `sprint` (configuration before any engine
change), `harvest` (configuration within two runs of a kept engine change: the load step that collects it), `flat`
(any other configuration run), `check` (another seed, a repeat, a profiled run).
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import evidence  # noqa: E402

RESTART_MIN = 4.0           # a server restart and a drain around one traffic window
IDLE_SHARE = 0.20           # the share of the time with no traffic run in flight that a loop needs (profiles, micro-benchmarks, restarts)
CHECKS_A_BEST = 1           # one hedge on another seed for each kept change is not a loss
FLAT_FREE = 2               # two unpaid configuration runs on an unchanged engine before more of them count as a loss
SUPPLY_MIN = 75.0           # minutes of a 12-hour engagement without a changed engine on traffic before that is a loss
BAR_MIN, BAR_SHARE = 20.0, 0.12   # a loss is worth a self-improving step above both: this many minutes, and this share of the period
HELPED = 0.30               # an intervention worked when its loss fell by this share of what it was
WINDOW_MIN = 120.0          # the accounts a self-improving step decides by cover this much of a 12-hour engagement before it: a loss shows over
                            # several runs, and the time since the last self-improving step alone holds one or two
RATE_MIN = 60.0             # ... and a loss's rate, the number an intervention is judged by, is read over this much before it


def run_start(memory, deadline=None):
    """Where the run's clock started: the deadline less the run's budget (TASK_BUDGET_S from the runner, kept in memory as
    budget_s), so the time a pause stopped the clock is not counted as run time; else when the engagement began."""
    deadline = float(deadline or memory.get("deadline") or 0)
    try:
        budget = float(os.environ.get("TASK_BUDGET_S") or memory.get("budget_s") or 0)
    except (TypeError, ValueError):
        budget = 0.0
    return deadline - budget if deadline > 0 and budget > 0 else float(memory.get("began") or 0)


def at(memory, calls, until, working=()):
    """The accounts a self-improving step decides by, at one moment: over the last WINDOW_MIN, with each loss's rate over the last
    RATE_MIN (minutes of the loss an hour), which is what an intervention made now is later compared with."""
    deadline = float(memory.get("deadline") or 0)
    began = run_start(memory, deadline)
    scale = (deadline - began) / HOURS_12 if deadline > began > 0 else 1.0
    acc = account(memory, calls, until - WINDOW_MIN * 60 * scale, until, working=working)
    recent = account(memory, calls, until - RATE_MIN * 60 * scale, until, working=working)
    acc["rate"] = {key: metric(recent, key) for key in LOSSES}
    return acc
HOURS_12 = 43200.0
DOWN_S = 600.0              # gap with no tool call or turn treated as an external login/provider outage rather than agent idle time
HANDWORK_N, HANDWORK_MIN = 4, 0.5   # a sequence of three commands typed this often is handwork; each call of it costs about this long a turn
ABANDON_MIN = 45.0          # minutes of a 12-hour engagement after which a candidate that lost with a paying part inside it, and
                            # was not run again, counts as abandoned. On the recorded engagements 10 of 17 losing candidates held a
                            # paying part (median +11.5%) behind one that regressed, and three designs in four were run once
PART_PAID, PART_LOST = 0.03, -0.03
PART_NOISE = {"decode": 0.09, "prefill": 0.14, "cache": 0.05}     # what a part differs by between two runs of one system (the 90th percentile
                                    # of 14 recorded repeats): a part inside it has not been shown to move
UNRUN_MIN = 30.0            # a delivered patch this long with no window, of a 12-hour engagement, while windows went elsewhere
LOSSES = ("unbuilt", "unrun", "checks", "flat", "idle", "blocked", "supply", "crashes", "handwork", "abandoned")
WAIT_S = 120.0              # a foreground call this long is a wait: the agent does nothing else in it
TOOL_LOSSES = ("handwork",)         # a loss only a tool removes: its self-improving step goes to the reviewer at once
READS = ("grep", "sed", "cat", "ls", "head", "tail", "find", "rg", "wc", "awk", "less", "tree", "stat", "file", "diff", "refs grep", "refs show",
         "prsearch search", "prsearch show", "git log", "git show", "git diff", "git status", "git grep")
                                    # sequences composed purely of code/source reads are excluded from repetitive handwork counts


def classify(memory, bar=None):
    """Every traffic run in time order: its class, its GPU minutes, its gain over the best before it on its seed, and
    whether that set a new best."""
    bar = evidence.GAIN_BAR if bar is None else bar
    ms = sorted((m for m in memory.get("measurements") or [] if m.get("id") and float(m.get("t") or 0) > 0), key=lambda m: float(m["t"]))
    out, engine_seen, since_keep = [], False, None
    for i, m in enumerate(ms):
        gain = evidence.gain_of(m, ms[:i])
        best = bool(gain is not None and gain > bar)
        kind = m.get("kind")
        if kind == "first" or i == 0:
            cls = "baseline"
        elif kind == "engine":
            cls = "candidate"
        elif kind in ("seed", "repeat") or m.get("profiled"):
            cls = "check"
        elif not engine_seen:
            cls = "sprint"
        elif since_keep is not None and since_keep < 2:
            cls = "harvest"
        else:
            cls = "flat"
        end = float(m.get("t_end") or m["t"])
        start = float(m.get("t_start") or (end - float(m.get("window_s") or 900)))
        out.append({"id": m["id"], "t": float(m["t"]), "start": start, "end": end, "class": cls, "kind": kind, "point": m.get("point"),
                    "minutes": max(1.0, (end - start) / 60) + RESTART_MIN, "gain": gain, "best": best, "gate": m.get("gate"),
                    "postmortem": m.get("postmortem") if isinstance(m.get("postmortem"), dict) else None,
                    "seed": m.get("seed"), "load": m.get("load"), "income": m.get("income")})
        if kind == "engine":
            engine_seen = True
            since_keep = 0 if best else since_keep
        elif since_keep is not None and kind == "config":
            since_keep += 1
    return out


def spread(runs):
    """The run-to-run spread of this engagement, as a share: the median size of the gains of its checks (a repeat or
    another seed of a system that did not change says how far two runs differ). None with fewer than two."""
    sizes = [abs(r["gain"]) for r in runs if r["class"] == "check" and r["gain"] is not None and abs(r["gain"]) < 0.25]
    return round(statistics.median(sizes), 4) if len(sizes) >= 2 else None


def account(memory, calls=None, since=0.0, until=None, bar=None, working=()):
    """The accounts of the engagement from `since` to `until` (and, under `whole`, from its start). `working` are the
    spans in which a subagent (or a builder the self-improving process started) was working (trajectory.helpers)."""
    first = min((float(m.get("t_start") or m.get("t") or 0) for m in memory.get("measurements") or [] if float(m.get("t") or 0) > 0), default=0.0)
    began = float(memory.get("began") or 0) or max(0.0, first - 1200)        # a record without its start: twenty minutes before its first run
    until = float(until or time.time())
    since = max(float(since or 0), began)
    deadline = float(memory.get("deadline") or 0)
    clock = run_start(memory, deadline) if memory.get("began") else began
    scale = (deadline - clock) / HOURS_12 if deadline > clock > 0 else 1.0
    runs = [r for r in classify(memory, bar) if r["t"] <= until]
    calls = [c for c in (calls or []) if c["t"] <= until]
    points = memory.get("points") or {}
    # When the agent was down: between the end of one call of its own and the start of the next, DOWN_S or more with
    # nothing (a turn of the model takes seconds to a few minutes). Not the agent's time, so no loss is counted in it.
    ordered = sorted(calls, key=lambda c: c["t"])
    down = [(float(a.get("end") or a["t"]), b["t"]) for a, b in zip(ordered, ordered[1:]) if b["t"] - float(a.get("end") or a["t"]) >= DOWN_S]

    def down_min(lo, hi):
        return sum(max(0.0, min(hi, d1) - max(lo, d0)) for d0, d1 in down) / 60

    def period(lo):
        lo = max(lo, began)
        mine = [r for r in runs if r["t"] > lo]
        span = max(1.0, (until - lo) / 60)
        by = {}
        for r in mine:
            c = by.setdefault(r["class"], {"runs": 0, "minutes": 0.0, "bests": 0, "gain": 0.0, "ids": []})
            c["runs"] += 1
            c["minutes"] += r["minutes"]
            c["bests"] += int(r["best"])
            c["gain"] += r["gain"] if r["best"] else 0.0
            c["ids"].append(r["id"])
        traffic = sum(c["minutes"] for c in by.values())
        out_min = down_min(lo, until)
        mine_calls = [c for c in calls if c["t"] > lo]
        blocked = [c for c in mine_calls if float(c.get("s") or 0) >= 300 and not c.get("background")]
        edits = [c["t"] for c in calls if _edits(c)]
        helpers = [c["t"] for c in mine_calls if c["tool"] in ("Task", "Agent")]
        # Waiting with nobody building: the main agent inside a foreground call of two minutes or more, less the part of
        # it in which a subagent was working. The GPU takes one window at a time, so that is the time in which the next
        # window's candidate is built, or is not.
        waits = [c for c in mine_calls if float(c.get("s") or 0) >= WAIT_S and not c.get("background") and c["tool"] == "Bash"]
        nobody = 0.0
        for c in waits:
            a, e = max(c["t"], lo), min(c["t"] + float(c["s"]), until)
            nobody += max(0.0, (e - a) - sum(max(0.0, min(e, h1) - max(a, h0)) for h0, h1 in working))
        # Blocked with nothing being built: a wait during which the main agent had edited no engine file for half an hour
        # and had started no subagent in that time.
        alone = 0.0
        for c in blocked:
            recent = lambda ts: any(c["t"] - 1800 <= t <= c["t"] + float(c["s"]) for t in ts)  # noqa: E731
            if not recent(edits) and not recent(helpers):
                alone += float(c["s"]) / 60
        return {"minutes": round(span, 1), "classes": {k: {**v, "minutes": round(v["minutes"], 1), "gain": round(v["gain"], 4)} for k, v in by.items()},
                "traffic_min": round(traffic, 1), "idle_min": round(max(0.0, span - traffic - out_min), 1), "down_min": round(out_min, 1),
                "blocked_min": round(sum(float(c["s"]) for c in blocked) / 60, 1), "blocked_alone_min": round(alone, 1),
                "wait_min": round(sum(float(c["s"]) for c in waits) / 60, 1), "unbuilt_min": round(nobody / 60, 1),
                "calls": len(mine_calls), "engine_edits": sum(1 for c in mine_calls if _edits(c)), "subagents": len(helpers), "runs": [r["id"] for r in mine]}

    now, whole = period(since), period(began)
    sigma = spread(runs)
    candidates = [r for r in runs if r["class"] == "candidate"]
    last_candidate = max((r["t"] for r in candidates), default=None)
    untried = sorted(pid for pid, p in points.items() if isinstance(p, dict) and p.get("status") in ("open", "active", "working")
                     and (p.get("layer") or "config") != "config" and not (p.get("attempts") or []) and not any(r["point"] == pid for r in runs))
    bests = [r for r in runs if r["best"]]
    last_best = max((r["t"] for r in bests), default=began)
    losses = []

    def loss(key, minutes, text, ids=(), **more):
        if minutes > 0:
            losses.append({"key": key, "minutes": round(minutes, 1), "share": round(minutes / max(1.0, now["minutes"]), 3), "text": " ".join(text.split()),
                           "ids": [str(i) for i in ids][:10], **more})

    mine = [r for r in runs if r["t"] > since]
    # checks: seed and repeat runs beyond one hedge for each kept change, outside the finish phase
    finish_from = (deadline - 3600 * scale) if deadline else float("inf")
    checks = [r for r in mine if r["class"] == "check" and r["t"] < finish_from]
    free = CHECKS_A_BEST * max(1, sum(1 for r in mine if r["best"]))
    extra = checks[free:]
    if extra:
        seeds = sorted({str(r["seed"]) for r in checks})
        loss("checks", sum(r["minutes"] for r in extra),
             f"{len(checks)} of the {len(mine)} runs since {_at(since, began)} were checks on another seed or repeats ({', '.join(r['id'] for r in checks)}; seeds {', '.join(seeds)}): "
             f"{sum(r['minutes'] for r in checks):.0f} min of GPU. None changed what is served; {len(extra)} of them came after the first hedge of a kept change.",
             [r["id"] for r in checks])
    # flat: configuration runs on an unchanged engine that set no new best, beyond the first two in a row
    streak, flat = 0, []
    for r in [r for r in runs if r["t"] > last_best or r["t"] > since]:
        if r["class"] == "flat" and not r["best"]:
            streak += 1
            if streak > FLAT_FREE and r["t"] > since:
                flat.append(r)
        elif r["class"] in ("candidate", "harvest", "sprint") or r["best"]:
            streak = 0
    if flat:
        gains = [r["gain"] for r in flat if r["gain"] is not None]
        loss("flat", sum(r["minutes"] for r in flat),
             f"{len(flat)} configuration runs on an engine that did not change ({', '.join(r['id'] for r in flat)}) set no new best: {sum(r['minutes'] for r in flat):.0f} min of GPU. "
             + (f"Their gains ran from {min(gains):+.1%} to {max(gains):+.1%}" + (f", against a run-to-run spread of about {sigma:.1%} in this engagement." if sigma else ".") if gains else ""),
             [r["id"] for r in flat])
    # idle: no traffic run in flight for more of the period than a loop needs
    idle = now["idle_min"] - IDLE_SHARE * now["minutes"]
    if mine or now["minutes"] > 45:
        loss("idle", idle, f"No traffic run was in flight for {now['idle_min']:.0f} of the {now['minutes']:.0f} min since {_at(since, began)} "
                           f"({now['idle_min'] / now['minutes']:.0%}; a loop's profiles, micro-benchmarks and restarts take about {IDLE_SHARE:.0%}).")
    # unrun: a builder's patch delivered and given no window, while windows went to runs on an engine that did not change.
    # On 31 recorded engagements 35 of 43 builders delivered a patch (median 20 min), 18 of those patches got a window,
    # and one waited a median 38 min for it; a patch that ran set a new best about as often as the main agent's own.
    closed = ("completed", "shipped", "rejected", "parked", "infeasible")
    held = {pid: float(b["delivered"]) for pid, b in (memory.get("builders") or {}).items()
            if isinstance(b, dict) and not b.get("applied") and b.get("delivered")
            and not float(b["delivered"]) <= float((((points.get(pid) or {}).get("verification") or {}).get("result") or {}).get("t") or 0) <= until
            and (points.get(pid) or {}).get("status") not in closed and until - float(b["delivered"]) > UNRUN_MIN * 60 * scale}
    if held:
        first = min(held.values())
        elsewhere = [r for r in mine if r["t"] > first and r["class"] in ("flat", "check") and r.get("start", r["t"]) >= first]
        if elsewhere:
            loss("unrun", sum(r["minutes"] for r in elsewhere),
                 "; ".join(f"{pid}'s patch was delivered {(until - t) / 60:.0f} min ago" for pid, t in sorted(held.items(), key=lambda kv: kv[1])[:4])
                 + f" and has had no window. Since then {len(elsewhere)} window{'s' if len(elsewhere) > 1 else ''} went to runs on an engine that did not change "
                 f"({', '.join(r['id'] for r in elsewhere)}: {sum(r['minutes'] for r in elsewhere):.0f} min of GPU).", list(held)[:6] + [r["id"] for r in elsewhere][:4])
    # unbuilt: the main agent waiting with nobody building, while designs above config have no patch and no builder
    taken = {pid for pid, b in (memory.get("builders") or {}).items() if isinstance(b, dict) and b.get("status") in ("building", "delivered")}
    nogo = {pid for l in memory.get("loops") or [] for pid, b in (l.get("bench") or {}).items() if isinstance(b, dict) and b.get("says") == "no-go"}
    line = [pid for pid in untried if pid not in taken and pid not in nogo]
    if now["unbuilt_min"] > 0 and line:
        loss("unbuilt", now["unbuilt_min"],
             f"The main agent sat in foreground waits for {now['wait_min']:.0f} min since {_at(since, began)}, and for {now['unbuilt_min']:.0f} of them no subagent was "
             f"working: nobody was building. {len(line)} design{'s' if len(line) > 1 else ''} above the configuration layer ha{'ve' if len(line) > 1 else 's'} no "
             f"patch and no builder: {', '.join(line[:6])}. The GPU takes one window at a time, so what the next window measures is built during this one.", line[:6])
    # blocked: the agent in one call for five minutes or more while nothing was being built (when no design is left to
    # build, or the line's own count is zero)
    elif now["blocked_alone_min"] > 0:
        loss("blocked", now["blocked_alone_min"],
             f"The agent sat in single calls of five minutes or more for {now['blocked_min']:.0f} min since {_at(since, began)}; for {now['blocked_alone_min']:.0f} of them "
             f"no engine file had been edited in the half hour before and no subagent had been started. "
             + (f"Designs with no attempt yet: {', '.join(untried[:6])}." if untried else "Every open design has had an attempt."), untried[:6])
    # supply: elapsed active minutes without a changed-engine traffic run while untried designs remain open,
    # measured from the later of the last engine candidate or the end of the initial config sprint.
    last_sprint = max((r["t"] for r in runs if r["class"] in ("sprint", "baseline")), default=began)
    quiet = (until - max(last_candidate or began, last_sprint)) / 60 - down_min(max(last_candidate or began, last_sprint), until)
    if untried and quiet > SUPPLY_MIN * scale and until - began > 5400 * scale:
        loss("supply", quiet - SUPPLY_MIN * scale,
             f"No changed engine has been on traffic for {quiet:.0f} min"
             + (f" (the last was {max(candidates, key=lambda r: r['t'])['id']})" if candidates else " since the config sprint's last run (none has yet)")
             + f", and {len(untried)} design{'s' if len(untried) > 1 else ''} above the configuration layer ha{'ve' if len(untried) > 1 else 's'} had no attempt: {', '.join(untried[:6])}.",
             untried[:6])
    # abandoned: a candidate that lost while one part of it paid (the design manager's post-mortem of the run), and whose
    # design has had no other run since
    left = []
    for r in runs:
        split = {k: v for k, v in ((r.get("postmortem") or {}).get("parts") or {}).items() if v is not None}
        parts = list(split.values())
        if (r["class"] != "candidate" or r["best"] or not parts or not any(v >= max(PART_PAID, PART_NOISE.get(k, 0.05)) for k, v in split.items())
                or not any(v <= min(PART_LOST, -PART_NOISE.get(k, 0.05)) for k, v in split.items())):
            continue
        again = any(x["point"] == r["point"] and x["t"] > r["t"] and x["class"] == "candidate" for x in runs)
        if not again and until - r["t"] - down_min(r["t"], until) * 60 > ABANDON_MIN * 60 * scale:
            left.append(r)
    if left:
        def told(r):
            p = r["postmortem"]["parts"]
            up, dn = max(p, key=lambda k: p[k] or 0), min(p, key=lambda k: p[k] or 0)
            return f"{r['point']} ({r['id']}): {up} was worth {p[up]:+.0%} while {dn} took {p[dn]:+.0%}, {(until - r['t']) / 60:.0f} min ago"
        loss("abandoned", sum(r["minutes"] for r in left),
             f"{len(left)} engine candidate{'s' if len(left) > 1 else ''} lost with a paying part inside, by the run's own post-mortem, and "
             f"{'their designs have' if len(left) > 1 else 'its design has'} had no other run since: {'; '.join(told(r) for r in left[-3:])}. "
             f"The window{'s' if len(left) > 1 else ''} that found this took {sum(r['minutes'] for r in left):.0f} min of GPU.",
             [x for r in left[-3:] for x in (r["id"], r["point"]) if x])
    # crashes: runs that failed their gate
    failed = [r for r in mine if r["gate"] != 1]
    if failed:
        loss("crashes", sum(r["minutes"] for r in failed),
             f"{len(failed)} run{'s' if len(failed) > 1 else ''} failed the gate ({', '.join(r['id'] for r in failed)}): {sum(r['minutes'] for r in failed):.0f} min of GPU with no result.",
             [r["id"] for r in failed])
    # handwork: the same three commands in a row, typed again and again: what one tool call would do
    import trajectory
    order = [(trajectory.family(c), c) for c in calls if c["t"] > since and c["tool"] == "Bash"]
    grams = {}
    for i in range(len(order) - 2):
        g = tuple(f for f, _ in order[i:i + 3])
        if len(set(g)) > 1 and not any(f in ("wait-for", "sleep") for f in g) and not all(f in READS for f in g):
            grams.setdefault(g, []).append(i)
    often = sorted(((g, at) for g, at in grams.items() if len(at) >= HANDWORK_N), key=lambda x: -len(x[1]))
    if often:
        g, at = often[0]
        # What one round of it cost on the record: from its first call to the end of its third, the model's turns between
        # them included; how often it comes; and what a single turn costs here. A tool is priced against these.
        spans = sorted(max(0.0, float(order[i + 2][1].get("end") or order[i + 2][1]["t"]) - float(order[i][1]["t"])) for i in at)
        gaps = sorted(b["t"] - float(a.get("end") or a["t"]) for (_, a), (_, b) in zip(order, order[1:]) if 0 <= b["t"] - float(a.get("end") or a["t"]) < 600)
        per_use, turn = spans[len(spans) // 2], (gaps[len(gaps) // 2] if gaps else 20.0)
        minutes = max(len(at) * 3 * HANDWORK_MIN, sum(spans) / 60)
        loss("handwork", minutes,
             f"The same three commands in a row, {' -> '.join('`' + f + '`' for f in g)}, were typed {len(at)} times since {_at(since, began)}: "
             f"about {minutes:.0f} min for what one call could return (a round took {per_use:.0f} s on the record; one turn here takes about {turn:.0f} s). "
             f"For example: `{order[at[-1]][1]['text'][:160]}`.",
             per_use_s=round(per_use, 1), turn_s=round(turn, 1), per_hour=round(60.0 * len(at) / max(1.0, now["minutes"]), 2), times=len(at), gram=list(g))
    losses.sort(key=lambda x: -x["minutes"])
    above = [x for x in losses if x["minutes"] >= BAR_MIN * scale and x["share"] >= BAR_SHARE]
    binding = above[0] if above else None
    return {"t": until, "since": since, "began": began, "minutes_in": round((until - began) / 60), "scale": round(scale, 3), "spread": sigma,
            "now": now, "whole": whole, "losses": losses, "binding": binding, "above": above,
            "candidates": {"run": len(candidates), "paid": sum(1 for r in candidates if r["best"]), "untried": untried,
                           "minutes_since_last": None if last_candidate is None else round((until - last_candidate) / 60)},
            "bests": [{"id": r["id"], "at_min": round((r["t"] - began) / 60), "gain": round(r["gain"], 4), "class": r["class"]} for r in bests],
            "minutes_since_best": round((until - last_best) / 60)}


def _edits(call):
    import trajectory
    return trajectory.edits_engine(call)


def _at(t, began):
    return f"+{(t - began) / 60:.0f} min" if t > began else "the start"


def metric(acc, key):
    """The number an intervention on this loss is judged by, in the account's own period: minutes of the loss for each
    hour of the period. The same code reads it before and after, so the two are comparable."""
    found = next((x for x in acc["losses"] if x["key"] == key), None)
    return round(60.0 * (found["minutes"] if found else 0.0) / max(1.0, acc["now"]["minutes"]), 2)


def verdict(before, after):
    """What became of a loss: `helped` when it fell by HELPED of what it was, `worse` when it grew by that much,
    else `no_effect`."""
    if before <= 0:
        return "no_effect"
    return "helped" if after <= before * (1 - HELPED) else "worse" if after >= before * (1 + HELPED) else "no_effect"


def render(acc):
    out = ["# The engagement's accounts", "",
           f"{acc['minutes_in']} minutes in; the last new best was {acc['minutes_since_best']} min ago"
           + (f"; run-to-run spread about {acc['spread']:.1%}" if acc["spread"] else "; no repeat yet says what the run-to-run spread is") + ".", ""]
    for name, p in (("The time these accounts cover", acc["now"]), ("The whole engagement", acc["whole"])):
        out += [f"## {name} ({p['minutes']:.0f} min)", "", "| class of run | runs | GPU min | new bests | gain of those | ids |", "|---|---|---|---|---|---|"]
        for cls in ("baseline", "sprint", "candidate", "harvest", "flat", "check"):
            c = p["classes"].get(cls)
            if c:
                out.append(f"| {cls} | {c['runs']} | {c['minutes']:.0f} | {c['bests']} | {c['gain']:+.1%} | {', '.join(c['ids'][-8:])} |")
        if p.get("down_min"):
            out += ["", f"The agent was down for {p['down_min']:.0f} min of this (no call and no turn: its login or the provider); no loss is counted in that time."]
        out += ["", f"No traffic run in flight: {p['idle_min']:.0f} min. The agent in single calls of five minutes or more: {p['blocked_min']:.0f} min "
                    f"({p['blocked_alone_min']:.0f} with nothing being built). Tool calls {p['calls']}, engine edits {p['engine_edits']}, subagents started {p['subagents']}.", ""]
    c = acc["candidates"]
    out += ["## Engine candidates", "", f"{c['run']} run on traffic, {c['paid']} set a new best; "
            + (f"the last one {c['minutes_since_last']} min ago; " if c["minutes_since_last"] is not None else "none yet; ")
            + (f"designs with no attempt: {', '.join(c['untried'])}." if c["untried"] else "every open design has had an attempt."), "",
            "## Losses in the time these accounts cover, largest first", ""]
    out += [f"- **{x['key']}**: {x['minutes']:.0f} min ({x['share']:.0%} of the period). {x['text']}" for x in acc["losses"]] or ["- none above zero."]
    out += ["", "Binding: " + (f"**{acc['binding']['key']}**." if acc["binding"] else "none is above the bar for an intervention.")]
    return "\n".join(out) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--explore", required=True)
    ap.add_argument("--logs")
    ap.add_argument("--since", type=float, default=0.0)
    ap.add_argument("--until", type=float, default=0.0)
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    memory = json.loads((Path(a.explore) / "memory.json").read_text())
    calls = []
    if a.logs:
        import trajectory
        calls = trajectory.calls(a.logs)
    last = max([float(m.get("t") or 0) for m in memory.get("measurements") or []] + [c["end"] or c["t"] for c in calls] + [0.0])
    acc = account(memory, calls, a.since, a.until or last or None)
    print(json.dumps(acc, indent=1) if a.json else render(acc), end="")


if __name__ == "__main__":
    sys.exit(main())
