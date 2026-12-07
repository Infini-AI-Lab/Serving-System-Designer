"""The engagement as loops, and the three numbers the harness is judged by.

The work of an engagement is one loop, repeated: find what binds (a profile, a money map) -> research the designs
that could remove it and put them in order -> micro-benchmark the first -> build it and verify it on traffic. A loop
ends when a traffic run sets a new best; until then every further candidate is a pass that cost a window. Three
numbers say how well a harness drives that loop, and they are what its self-improvement is for:

  1. the loop        how long one loop takes (from one new best to the next) and what it gains: the speedup of the
                     system over the loop. Faster loops and larger steps are both "loop speedup"; both are given.
  2. the speedup     the system's income over the baseline's, on the baseline's seed: where it stands at a
                     given time (final), and its average over the time so far (accumulated: a gain made early counts
                     for every hour it was held).
  3. the first       of the loops, the share whose first proposal worked: the candidate the agent ranked first (or,
     proposal        where it ranked none, the one it ran first) set the new best on its first traffic run. Every miss
                     is a traffic window, a re-profile and a new choice; a miss the micro-benchmark caught cost minutes.

Beside them, the discoveries: designs no skill card held that were kept or shipped with a credited gain (the design
manager's `discoveries`), how many were made and how many the agent wrote up (`explore discovery`). A written-up
discovery becomes a reference card for later engagements (tools/harvest_discoveries.py), so the count says how much an
engagement added to what the next one can look up.

Self-improvement objective: shorten loop duration so more iterations fit within the budget, increase per-loop
gain through upfront micro-benchmarking and analysis, and raise the first-proposal hit rate without overfitting to a
single workload. These three terms compound: log-speedup per hour (`rate` below) scales approximately as
(passes per hour) x (share of passes that pay) x (gain per paying pass), exposing trade-offs where improving one
metric degrades another.

All of it is read from the design manager's own record (memory.json), so the numbers exist for every run, with or without
the stream, and two arms of an ablation are compared on them. `explore loops` prints them; the stream's analysts read
them at every update (hermit/evidence.py); the run's report carries them (hermit/report.py).

Nothing here chooses or holds anything: it reads the record.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

CANDIDATE = ("config", "engine")        # a run that tried something; a repeat or another seed of it measures noise
GAIN_BAR = 0.055                        # a run paid above this over the best before it (the design manager's gain_floor)
MARKS_MIN = (120, 240, 360, 480, 600, 720)


PAUSES = "pauses.json"                  # beside the agent's logs: the runner's pauses ([{from, to}]; hermit/clock.py)
PAUSES_JSONL = "pauses.jsonl"           # in-container pauses appended by agents/_lib/harness.sh


def paused_intervals(logs=None):
    """[(from, to)] of the run's pauses from pauses.json and pauses.jsonl; [] when there is none."""
    base = Path(logs or os.environ.get("AGENT_LOGS") or "/agent-logs")
    raw = []
    path = base / PAUSES
    if path.is_file():
        try:
            rows = json.loads(path.read_text())
            if isinstance(rows, list):
                raw.extend(rows)
        except (OSError, ValueError):
            pass
    jpath = base / PAUSES_JSONL
    if jpath.is_file():
        try:
            for line in jpath.read_text(errors="replace").splitlines():
                if line.strip():
                    raw.append(json.loads(line))
        except (OSError, ValueError):
            pass
    out = []
    for r in raw:
        try:
            a, b = float(r["from"]), float(r["to"])
        except (KeyError, TypeError, ValueError):
            continue
        if b > a:
            out.append((a, b))
    merged = []
    for a, b in sorted(out):
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))
    return merged


def active_s(since, now, pauses=()):
    """The seconds from `since` to `now` outside the pauses: the engagement's own time (hermit/clock.py's active_s)."""
    since, now = float(since or 0), float(now)
    if now <= since:
        return 0.0
    return (now - since) - sum(max(0.0, min(b, now) - max(a, since)) for a, b in pauses or ())


def wall_at(began, active, pauses=()):
    """The clock time at which `active` seconds of the engagement's own time had passed since `began`."""
    t = float(began)
    left = float(active)
    for a, b in sorted(pauses or ()):
        if b <= t:
            continue
        a = max(a, t)
        if t + left <= a:
            break
        left -= a - t
        t = b
    return t + left


def counted(m):
    return m.get("gate") == 1 and (m.get("income") or 0) > 0 and not m.get("profiled") and not m.get("screen")


def gain_of(m, earlier):
    """m's income over the best counted run before it on its seed and window, as a fraction; None without one."""
    best = max((x["income"] for x in earlier if counted(x) and x.get("seed") == m.get("seed") and x.get("window_s") == m.get("window_s")), default=None)
    return None if not best or not counted(m) else m["income"] / best - 1


def runs_of(memory, until=None):
    ms = [m for m in memory.get("measurements") or [] if m.get("t") and (until is None or float(m["t"]) <= until)]
    return sorted(ms, key=lambda m: float(m["t"]))


def explicit(memory, until=None):
    """The loops the agent opened itself (`explore loop`): what binds, the candidates in its order, each one's
    micro-benchmark."""
    return [l for l in memory.get("loops") or [] if l.get("t") and (until is None or float(l["t"]) <= until)]


def cycles(memory, bar=GAIN_BAR, until=None, pauses=()):
    """The loops of the record, in order: each runs from one new best to the next (the last may be open). A loop holds
    its passes (every candidate run in it, with whether it paid) and, where the agent opened it with `explore loop`,
    what it named as the bottleneck, its ranked candidates and their micro-benchmarks."""
    ms = runs_of(memory, until)
    began = float(memory.get("began") or (ms[0]["t"] if ms else 0) or 0)
    opened = explicit(memory, until)
    out, cur, start = [], None, began
    for i, m in enumerate(ms):
        if m.get("kind") not in CANDIDATE:
            if not out and cur is None and m.get("kind") == "first" and counted(m):
                start = float(m["t"])                   # the first loop starts at the baseline: what binds is read from it
            continue
        g = gain_of(m, ms[:i])
        if counted(m) and g is None:
            continue                                    # the first visit to a seed or window: nothing to compare it with
        if cur is None:
            cur = {"n": len(out) + 1, "t0": start, "passes": []}
        paid = bool(g is not None and g > bar)
        cur["passes"].append({"id": m.get("id"), "design": m.get("point"), "kind": m.get("kind"), "t": float(m["t"]), "gain": g, "paid": paid,
                              "gate": m.get("gate")})
        if paid:
            cur.update({"t1": float(m["t"]), "speedup": 1 + g, "improved": m.get("id")})
            out.append(cur)
            cur, start = None, float(m["t"])
    if cur:
        out.append(cur)
    end = float(until or max([float(m["t"]) for m in ms] + [float(l["t"]) for l in opened] + [began]))
    for c in out:
        t1 = c.get("t1") or end
        c["minutes"] = round(active_s(c["t0"], t1, pauses) / 60, 1)
        mine = [l for l in opened if c["t0"] <= float(l["t"]) < (c.get("t1") or float("inf"))]
        c["opened"] = [l.get("id") for l in mine]
        run1 = c["passes"][0]
        # Several loops may be open at once (one bottleneck the agent is on, others its builders are): the first proposal
        # is read from the one whose order holds the design that ran first, else from the earliest that was ranked.
        ranked = [l for l in mine if l.get("first")]
        first = next((l for l in ranked if run1["design"] in (l.get("ranked") or [])), ranked[0] if ranked else None)
        bench = ((first or {}).get("bench") or {}).get((first or {}).get("first")) or {}
        c["bottleneck"] = (mine[0].get("bottleneck") if mine else None)
        c["ranked_first"] = (first or {}).get("first")
        if first and bench.get("says") == "no-go" and float(bench.get("t") or 0) <= run1["t"] and run1["design"] != first["first"]:
            c["first"] = {"design": first["first"], "worked": False, "caught_at": "micro-benchmark", "kind": "engine"}
        else:
            ranked = bool(first and float(first.get("ranked_t") or first["t"]) <= run1["t"])
            c["first"] = {"design": first["first"] if ranked else run1["design"], "kind": run1["kind"], "caught_at": None,
                          "worked": bool(run1["paid"] and (not ranked or run1["design"] == first["first"]))}
        c["first"]["ranked"] = bool(first)
        if first:
            # The stages of the loop the agent opened: from what binds to its order, its micro-benchmark and its verdict.
            marks = [("research", float(first["t"]), float(first.get("ranked_t") or 0)),
                     ("micro-benchmark", float(first.get("ranked_t") or 0), min([float(b.get("t") or 0) for b in (first.get("bench") or {}).values()] or [0])),
                     ("build and verify", max([float(b.get("t") or 0) for b in (first.get("bench") or {}).values()] or [float(first.get("ranked_t") or 0)]), t1)]
            c["stages"] = {name: round((b - a) / 60, 1) for name, a, b in marks if a and b and b >= a}
            c["stages"]["profile"] = round(max(0.0, float(first["t"]) - c["t0"]) / 60, 1)
    return out


def curve(memory, until=None):
    """(the baseline run, [(t, speedup)]): the best counted income so far on the baseline's seed and window over the
    baseline's, each time it rose."""
    ms = runs_of(memory, until)
    base = next((m for m in ms if counted(m)), None)
    if not base:
        return None, []
    best, steps = base["income"], [(float(base["t"]), 1.0)]
    for m in ms:
        if counted(m) and m.get("seed") == base.get("seed") and m["income"] > best:        # income is a rate: windows of different length compare
            best = m["income"]
            steps.append((float(m["t"]), best / base["income"]))
    return base, steps


def speedup_at(steps, t):
    value = 1.0
    for when, s in steps:
        if when <= t:
            value = s
    return value


def metrics(memory, bar=GAIN_BAR, until=None, pauses=None):
    """Compute the three loop metrics up to `until` (default: end of record), along with component breakdowns.
    All durations reflect active engagement time with pause intervals (`pauses` or $AGENT_LOGS/pauses.json) subtracted."""
    pauses = paused_intervals() if pauses is None else list(pauses)
    cs = cycles(memory, bar, until, pauses)
    ms = runs_of(memory, until)
    began = float(memory.get("began") or (ms[0]["t"] if ms else 0) or 0)
    end = float(until or max([float(m["t"]) for m in ms] + [float(r.get("t") or 0) for r in memory.get("records") or []] + [began]))
    closed = [c for c in cs if c.get("improved")]
    judged = [c for c in cs if c["passes"]]
    engine = [c for c in judged if c["first"]["kind"] == "engine"]
    worked = lambda rows: sum(1 for c in rows if c["first"]["worked"])
    geo = 1.0
    for c in closed:
        geo *= c["speedup"]
    minutes = sorted(c["minutes"] for c in closed)
    # One pass: from one candidate's result to the next one's (the first, from the baseline's). And how much of the time
    # since the baseline no traffic run was in flight: the GPU measured nothing then.
    stamps = [float(p["t"]) for c in judged for p in c["passes"]]
    first_t = next((float(m["t"]) for m in ms if counted(m)), began)
    gaps = sorted((b - a) / 60 for a, b in zip([first_t] + stamps, stamps) if b > a)
    flown = sum(max(0.0, min(float(m.get("t_end") or m["t"]), end) - max(float(m.get("t_start") or float(m["t"]) - float(m.get("window_s") or 0)), first_t))
                for m in ms if float(m["t"]) > first_t)
    import math
    base, steps = curve(memory, until)
    area, last_t, last_s = 0.0, began, 1.0
    for when, s in steps:
        when = min(max(when, began), end)
        area += active_s(last_t, when, pauses) * last_s
        last_t, last_s = when, s
    area += active_s(last_t, end, pauses) * last_s
    passes = sum(len(c["passes"]) for c in judged)
    span = active_s(began, end, pauses)                 # the engagement's own seconds, the pauses out
    flown_span = active_s(first_t, end, pauses)
    return {
        "minutes": round(span / 60, 1) if end > began else 0.0,
        "loop": {"closed": len(closed), "open": len(cs) - len(closed), "passes": passes,
                 "minutes_median": minutes[len(minutes) // 2] if minutes else None,
                 "pass_minutes_median": round(gaps[len(gaps) // 2], 1) if gaps else None,
                 "no_traffic_share": round(max(0.0, 1 - flown / flown_span), 3) if flown_span > 0 else None,
                 "speedup_mean": round(geo ** (1 / len(closed)), 4) if closed else None,
                 "passes_per_improvement": round(sum(len(c["passes"]) for c in closed) / len(closed), 2) if closed else None,
                 "loops_per_hour": round(len(closed) / (span / 3600), 2) if closed and span > 0 else None},
        "speedup": {"baseline": (base or {}).get("id"), "final": round(steps[-1][1], 4) if steps else None,
                    "accumulated": round(area / span, 4) if steps and span > 0 else None,
                    "rate": round(math.log(steps[-1][1]) / (span / 3600), 4) if steps and span > 0 and steps[-1][1] > 0 else None,
                    "at_min": {str(k): round(speedup_at(steps, wall_at(began, k * 60, pauses)), 4) for k in MARKS_MIN
                               if steps and k * 60 <= span}},
        "first_proposal": {"worked": worked(judged), "of": len(judged), "rate": round(worked(judged) / len(judged), 3) if judged else None,
                           "engine_worked": worked(engine), "engine_of": len(engine),
                           "caught_at_micro_benchmark": sum(1 for c in judged if c["first"].get("caught_at")),
                           "ranked": sum(1 for c in judged if c["first"].get("ranked"))},
        "discoveries": discoveries(memory, until),
        "loops": [{"n": c["n"], "minutes": c["minutes"], "improved": c.get("improved"), "speedup": round(c["speedup"], 4) if c.get("speedup") else None,
                   "passes": [f"{p['id']}:{p['design'] or '-'}:{p['kind']}:" + ("paid" if p["paid"] else "gate" if p["gate"] != 1 else "no") for p in c["passes"]],
                   "first": c["first"], "bottleneck": c.get("bottleneck"), "opened": c.get("opened") or [], "stages": c.get("stages")} for c in cs],
    }


def discoveries(memory, until=None):
    """{made, written_up, ids}: the design manager's discoveries (designs no card held that paid) up to `until`."""
    rows = [d for d in memory.get("discoveries") or [] if isinstance(d, dict)
            and (until is None or float(d.get("t") or 0) <= until)]
    return {"made": len(rows), "written_up": sum(1 for d in rows if d.get("writeup")),
            "ids": [f"{d.get('id')}:{d.get('design')}" for d in rows]}


def discoveries_text(m):
    """The discoveries beside the three numbers; "" with harness.toml's `discoveries` off (S800_DISCOVERIES=0)."""
    if os.environ.get("S800_DISCOVERIES", "1") == "0":
        return ""
    d = m.get("discoveries") or {}
    return (f"Discoveries (designs no card held that paid): {d.get('made', 0)} made, {d.get('written_up', 0)} written up"
            + (f" ({', '.join(d['ids'])})" if d.get("ids") else "") + ".")


def pct(x):
    return "-" if x is None else f"{x:.0%}"


def times(x):
    return "-" if x is None else f"{x:.2f}x"


def summary(m):
    """One line: the three numbers."""
    lp, sp, fp = m["loop"], m["speedup"], m["first_proposal"]
    if not fp["of"]:
        return ("No loop has a verdict yet: the three numbers start with the first run that tries something."
                + (" " + discoveries_text(m) if (m.get("discoveries") or {}).get("made") and discoveries_text(m) else ""))
    return (f"Loops: {lp['closed']} improvement{'s' if lp['closed'] != 1 else ''} in {lp['passes']} candidate runs"
            + (f", {lp['pass_minutes_median']:g} min a pass" if lp.get("pass_minutes_median") else "")
            + (f", {lp['minutes_median']:g} min a loop (median), {times(lp['speedup_mean'])} a loop" if lp["closed"] else "")
            + (f"; no traffic run in flight {pct(lp['no_traffic_share'])} of the time" if lp.get("no_traffic_share") is not None else "")
            + f". Speedup over the baseline: {times(sp['final'])} now, {times(sp['accumulated'])} averaged over the time so far."
            + f" First proposal worked in {fp['worked']} of {fp['of']} loops ({pct(fp['rate'])})"
            + (f"; on a changed engine {fp['engine_worked']} of {fp['engine_of']}" if fp["engine_of"] else "") + "."
            + (" " + discoveries_text(m) if discoveries_text(m) else ""))


def render(m):
    """The table `explore loops` prints."""
    out = [summary(m), ""]
    if m["loops"]:
        out.append("loop  min    result            first proposal                 passes (run:design:kind:verdict)")
    for c in m["loops"]:
        f = c["first"]
        first = f"{f['design'] or '-'} " + ("worked" if f["worked"] else "caught at its micro-benchmark" if f.get("caught_at") else "did not") + ("" if f.get("ranked") else " (unranked)")
        result = f"{c['improved']} {times(c['speedup'])}" if c.get("improved") else "open"
        out.append(f"{c['n']:<5} {c['minutes']:<6g} {result:<17} {first:<30} {' '.join(c['passes'])}")
        if c.get("bottleneck"):
            out.append(f"      binds: {c['bottleneck'][:150]}" + (f"   stages (min): {', '.join(f'{k} {v:g}' for k, v in (c.get('stages') or {}).items())}" if c.get("stages") else ""))
    at = m["speedup"]["at_min"]
    if at:
        out += ["", "Speedup reached by: " + ", ".join(f"{int(k) // 60} h {times(v)}" for k, v in at.items()) + "."]
    return "\n".join(out)
