#!/usr/bin/env python3
"""The engagement as a model: what a change of the harness's policy is worth, before any time is spent on it.

    engsim.py [--hours 10] [--policy '{"race": true, "build": 2}'] [--n 2000] [--json]

A self-improving step has no time for an A/B test: one traffic window is twenty minutes and an engagement has thirty
of them. What it has is the record of earlier engagements and of this one so far. This file turns that record into a
small simulator of the loop, and a step prices a revision on it (revise.py): the engagement is played forward from
its state now to its deadline many times under the policy as it is and as it would be, and the difference in what is
served at the end is the revision's worth. Minutes of CPU, no GPU, no model.

The loop it plays, one traffic window after another (priors.json has the numbers, from 233 recorded dev runs):

  windows     19.5 min each with its restart, the GPU busy 80% of the time. After the baseline and the first
              configuration step (+19% to +69%, the largest single step), a window goes to an engine candidate when
              one is built and waiting, and otherwise to configuration on the unchanged engine or to a check (a repeat,
              another seed): half of all recorded windows were those two.
  the stall   tuning an engine that did not change runs out (each such window pays half as often as the one
              before), so an engagement with no new engine stops improving, as the recorded ones did: in those of 6
              hours and more the last new best came at a median 7% of the time (quartiles 3% to 39%).
  candidates  the main agent builds one about every four hours of the record; a builder delivers a patch in a median
              20 minutes, four times in five. What a new design's first window gains depends on how many designs ran
              before it: on the search's own seed the first set a new best 9 times in 15, the second 5 in 10, the third
              2 in 6, the fourth and later 0 in 6 (sampled from the record's deciles, never above +30%). A second or
              later run of a design paid 2 times in 4 on the search's seed and 9 in 22 counting every seed; the record's
              agents ran a design again 15% of the time. One window in twenty breaks the server.
  the race    a window that is behind the best run is stopped part-way (sweep --race): 78% of the runs that ended
              behind, 16% of those that ended level, 5% of those that ended ahead (which are then lost), giving half
              a window back.
  waiting     the main agent sat in a wait with nobody building for 60% of the time. What share of a moved wait
              becomes building is not on record: it is a parameter (`response`), and every result is given across it.

The policy is what the harness decides and the agent does not: `race` (every window raced by default), `build` (the
builders the self-improving process keeps working), `rework` (once three designs have run, its builders take a design
that lost with a paying part before a new one), `attempts` (how many times a losing design is taken up again: the record
has second runs only, so a third is played on the second's rates and is an extrapolation), `wait` (0: no wait is moved, as on the record; 1: the first long wait
of a run; 2: every one), `patch_first` (a delivered patch is offered the next window before a check is).

What it is not: a prediction of any one engagement, whose outcome depends on which design happens to pay. It gives
the expected difference between two policies on the same draws, which is what choosing between them needs.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
GAIN_CAP = 0.30             # a single step's gain as the simulator plays it: the record's top decile holds first steps that changed the load too
KEEP = 0.02                 # a run is a new best when it gains this much: the run-to-run spread
BASE = {"race": False, "build": 0, "wait": 1, "patch_first": False, "rework": False, "attempts": 1, "design": False}       # the harness as it ships: the first long wait of a run is moved
MOVED = {0: 0.0, 1: 0.35, 2: 1.0}   # the share of the main agent's waiting that is moved to the background: never (the record), the
                                    # first wait of each run, every wait (a run has about three long waits)


def priors(path=None):
    return json.loads(Path(path or HERE / "priors.json").read_text())


def draw(deciles, rng, cap=GAIN_CAP):
    """A value from a distribution given by its eleven deciles, linear between them."""
    u = rng.random() * 10
    i = min(9, int(u))
    return min(cap, deciles[i] + (deciles[i + 1] - deciles[i]) * (u - i))


def paid_share(deciles):
    """The share of a decile-given distribution at or above KEEP."""
    return sum(max(0.0, min(1.0, (deciles[i + 1] - KEEP) / (deciles[i + 1] - deciles[i]))) if deciles[i + 1] > deciles[i] else float(deciles[i] >= KEEP)
               for i in range(10)) / 10


def draw_at(deciles, rng, p=None):
    """A gain from the record's distribution, with the share that pays moved to `p`: what this engagement's own runs have
    shown so far (revise.posterior). The sizes stay the record's."""
    g = draw(deciles, rng)
    p0 = paid_share(deciles)
    if p is None or p0 <= 0 or p0 >= 1:
        return g
    if g >= KEEP and p < p0 and rng.random() > p / p0:
        return -0.01
    if g < KEEP and p > p0 and rng.random() < (p - p0) / (1 - p0):
        for _ in range(40):
            g = draw(deciles, rng)
            if g >= KEEP:
                return g
    return g


engsim_share = paid_share


def lognormal(median, q1, q3, rng):
    sigma = (math.log(q3) - math.log(q1)) / 1.349
    return math.exp(math.log(median) + sigma * rng.gauss(0, 1))


def state0():
    return {"t": 0.0, "best": 1.0, "stepped": False, "kept_engine": False, "queue": [], "builders": [], "designs": None, "built_by_process": 0}


def simulate(pri, policy, hours, rng, state=None, response=0.5, schedule=(), marks=(), controller=None):
    """One engagement from `state` (its start by default) to its deadline under `policy`. `schedule` is the revisions made
    on the way, [(minute, {knob: value})], each in force from its minute on. Returns what is served at the end over the
    baseline, the same averaged over the time, the counts a harness is judged by, and the best at each of `marks`.
    `controller(snapshot, evidence)` is asked after every window and may return knobs to move: the self-improving process
    itself, played inside the engagement on what the engagement has shown so far (revise.Controller)."""
    pol = {**BASE, **(policy or {})}
    schedule = sorted(schedule, key=lambda x: x[0])
    at_marks = {}
    s = {**state0(), **(state or {})}
    W, T = float(pri["window_min"]), hours * 60.0
    finish = T - max(60.0, 0.1 * T) if T > 240 else T - 45.0              # the hedge and the final run: no new best after it
    gap = W * (1 / float(pri["gpu_share"]) - 1)                            # between two windows: restarts, profiles, micro-benchmarks
    mix, b = pri["mix"], pri["builder"]
    designs = int(pri["designs"]) if s["designs"] is None else int(s["designs"])
    waiting = float(pri["agent"]["waiting_nobody_building"])
    # What the main agent builds an hour. A moved wait gives it the window's time back; `response` of that becomes building.
    def rate():
        work = (1 - waiting) + response * MOVED[int(pol["wait"])] * waiting
        return float(pri["engine_first_an_hour"]["main"]) * work / (1 - waiting)       # the record's rate is at the record's waiting
    rate_main = rate()
    t, best, area, last = float(s["t"]), float(s["best"]), 0.0, float(s["t"])
    queue = [dict(q) for q in s["queue"]]
    builders = [dict(x) for x in s["builders"]]
    bests, loops, first_ok, first_n, awaiting_first = [], [], 0, 0, True
    order = int(s.get("order") or 0)                                      # designs that have run
    # losers with a paying part that may be taken up again: for each, how many times it has been already
    losers = list(s["losers"]) if isinstance(s.get("losers"), (list, tuple)) else [0] * int(s.get("losers") or 0)
    seen = {"by": {}, "again": [0, 0], "builders": [0, 0]}                # what this engagement has shown: paid and run, delivered and ended
    out = {"windows": 0, "candidates": 0, "paid": 0, "stopped": 0, "builders_started": int(s.get("built_by_process") or 0), "checks": 0, "flat": 0}
    next_main = t + rng.expovariate(rate_main / 60.0) if rate_main > 0 else float("inf")
    for x in s.get("working") or []:
        # builders at work when the state was taken: each delivers when the record says one does, less the time it has had
        builders.append({"at": t + max(2.0, lognormal(*[b["minutes_quartiles"][i] for i in (1, 0, 2)], rng) - float(x.get("minutes") or 0)), "by": "builder",
                         "ok": rng.random() < b["deliver"], "process": bool(x.get("process")), "again": bool(x.get("again"))})
    if not s["t"]:
        # the agent's own builders, early, as the record has them
        for _ in range(min(designs, max(0, round(rng.gauss(float(b["an_engagement"]) - 1, 1))))):
            builders.append({"at": rng.uniform(10, 90) + lognormal(*[b["minutes_quartiles"][i] for i in (1, 0, 2)], rng), "by": "builder", "ok": rng.random() < b["deliver"]})
            designs -= 1
        next_main = max(next_main, float(pri["first_engine_min"]) - W)

    def advance(to):
        nonlocal area, last
        for m in marks:
            if last < m <= to:
                at_marks[m] = best
        area += best * (to - last)
        last = to

    pending = [0.0]
    flat_since = [int(s.get("flat_since") or 0)]

    def supply(now):
        nonlocal next_main, designs
        while next_main <= now and (designs > 0 or losers):
            if losers and (designs <= 0 or rng.random() < float(pri["again"]["rerun_share"])):
                queue.append({"by": "main", "at": next_main, "again": True, "tries": losers.pop(0)})
            else:
                queue.append({"by": "main", "at": next_main})
                designs -= 1
            next_main += rng.expovariate(rate_main / 60.0)
        if next_main == float("inf") and rate_main > 0:
            next_main = now + rng.expovariate(rate_main / 60.0)
        for x in [x for x in builders if x["at"] <= now]:
            builders.remove(x)
            seen["builders"] = [seen["builders"][0] + int(x["ok"]), seen["builders"][1] + 1]
            if x["ok"]:
                queue.append({"by": "builder", "at": x["at"], "again": bool(x.get("again")), "tries": x.get("tries", 0)})
        # `design`: when the line has nothing left to build or to rework, a designer session adds two new designs
        # (builder.py), as long after it starts as the one such session that has run took (priors.json `designer`). On the record a design made after two bests never paid on its first run (0 of 8); what such a
        # design is worth here is its second and third runs.
        if (pol["design"] and designs <= 0 and not losers and not pending[0] and now < finish - 90
                and out["builders_started"] < int(pol.get("budget") or 10 ** 6)):          # a designer session is a session of the same dollar bound
            pending[0] = now + float((pri.get("designer") or {}).get("minutes", 46.0))
            out["builders_started"] += 1
        if pending[0] and pending[0] <= now:
            designs += 2
            pending[0] = 0.0
            out["designer_sessions"] = out.get("designer_sessions", 0) + 1
        # the self-improving process keeps `build` builders working while a design is left and the time allows one
        while (pol["build"] and sum(1 for x in builders if x.get("process")) < int(pol["build"]) and now < finish - 45 and now >= W
               and out["builders_started"] < int(pol.get("budget") or 10 ** 6)):          # `budget`: the builders the dollar bound allows
            again = bool(losers) and (designs <= 0 or (pol["rework"] and order >= 3))
            if not again and designs <= 0:
                break
            builders.append({"at": now + lognormal(*[b["minutes_quartiles"][i] for i in (1, 0, 2)], rng), "by": "builder", "ok": rng.random() < b["deliver"],
                             "process": True, "again": again, "t0": now, "tries": losers.pop(0) if again else 0})
            if not again:
                designs -= 1
            out["builders_started"] += 1

    def window(kind, gain_of):
        nonlocal t, best, awaiting_first, first_ok, first_n
        g = gain_of()
        took = W
        if pol["race"] and kind != "baseline":
            p = pri["race"]["stop_loser"] if g <= -KEEP else pri["race"]["stop_winner"] if g >= KEEP else pri["race"]["stop_flat"]
            if rng.random() < p:
                took, g = W * (1 - float(pri["race"]["share_saved"]) * 0.75), -1.0     # stopped: no result, and a winner stopped is lost
                out["stopped"] += 1
        t += took
        advance(min(t, T))
        out["windows"] += 1
        if kind == "candidate":
            out["candidates"] += 1
            if awaiting_first:
                first_n += 1
        if g >= KEEP and t <= finish:
            if bests:
                loops.append(t - bests[-1])
            bests.append(t)
            best *= 1 + g
            if kind == "candidate":
                out["paid"] += 1
                first_ok += 1 if awaiting_first else 0
            awaiting_first = True
            return True
        if kind == "candidate":
            awaiting_first = False
        return False

    if not s["t"]:
        window("baseline", lambda: 0.0)
    while t < T - W:
        while schedule and schedule[0][0] <= t:
            pol.update(schedule.pop(0)[1])
            rate_main = rate()
        supply(t)
        if not s["stepped"]:
            # the configuration sprint: one or two windows to the first step
            if window("sprint", lambda: draw(pri["first_step"]["gain_deciles"], rng, cap=1.2) if rng.random() < 0.7 else -0.1):
                s["stepped"] = True
        elif t >= finish:
            window("check", lambda: 0.0)
            out["checks"] += 1
        else:
            ready = sorted([q for q in queue if q["at"] <= t], key=lambda q: q["at"])
            take = None
            for q in ready:
                p_take = 0.9 if q["by"] == "main" else (0.85 if pol["patch_first"] else 0.3)     # a builder's patch got a window half the time, 38 min later
                if rng.random() < p_take:
                    take = q
                    break
            if take:
                queue.remove(take)
                if not take.get("again"):
                    order += 1
                key = "again" if take.get("again") else str(min(order, 4))
                paid = False
                if rng.random() < float(pri["crash"]):
                    window("candidate", lambda: -1.0)
                else:
                    dec = pri["again"]["deciles"] if take.get("again") else pri["by_order"]["deciles"][key]
                    live = (pri.get("live") or {}).get(key)
                    # a third run and later: the second's rates, less what the world says each further try loses
                    fade = float(pri["again"].get("fade", 1.0)) ** int(take.get("tries") or 0) if take.get("again") else 1.0
                    paid = window("candidate", lambda: draw_at(dec, rng, (engsim_share(dec) if live is None else live) * fade if fade < 1 else live))
                    if paid:
                        s["kept_engine"] = True
                        flat_since[0] = 0
                    elif rng.random() < float(pri["again"]["paying_part"]) and (not take.get("again") or int(take.get("tries") or 0) + 1 < int(pol["attempts"])):
                        losers.append(int(take.get("tries") or 0) + 1 if take.get("again") else 0)   # it lost with a part that paid: a defect to fix
                if take.get("again"):
                    seen["again"] = [seen["again"][0] + int(paid), seen["again"][1] + 1]
                else:
                    seen["by"][key] = [seen["by"].get(key, [0, 0])[0] + int(paid), seen["by"].get(key, [0, 0])[1] + 1]
            else:
                u = rng.random() * (mix["harvest"] + mix["flat"] + mix["check"])
                if u < mix["harvest"] and s["kept_engine"]:
                    window("harvest", lambda: draw(pri["gain_deciles"]["harvest"], rng))
                    s["kept_engine"] = False
                elif u < mix["harvest"] + mix["flat"]:
                    # Tuning an engine that did not change runs out: every such window since the last kept engine change
                    # pays less often than the one before (`flat_fade`). The record's long engagements went ten hours and
                    # thirty windows with no new best; with a constant rate they could not have.
                    keep_p = paid_share(pri["gain_deciles"]["flat"]) * float(pri.get("flat_fade", 0.5)) ** flat_since[0]
                    if window("flat", lambda: draw_at(pri["gain_deciles"]["flat"], rng, keep_p) * 0.5):
                        pass
                    flat_since[0] += 1
                    out["flat"] += 1
                else:
                    window("check", lambda: 0.0)
                    out["checks"] += 1
        t += gap
        advance(min(t, T))
        if controller and t < finish:
            moved = controller({"t": t, "best": best, "stepped": s["stepped"], "kept_engine": s["kept_engine"], "queue": [dict(q) for q in queue if q["at"] <= t],
                                "designs": designs, "order": order, "losers": list(losers), "built_by_process": out["builders_started"],
                                "working": [{"minutes": t - x.get("t0", t), "process": bool(x.get("process")), "again": bool(x.get("again"))} for x in builders]},
                               {"by": {k: list(v) for k, v in seen["by"].items()}, "again": list(seen["again"]), "builders": list(seen["builders"])}, dict(pol))
            if moved:
                pol.update(moved)
                rate_main = rate()
    advance(T)
    span = T - float(s["t"])
    res = {"speedup_end": round(best, 4), "speedup_avg": round(area / span, 4) if span > 0 else best, **out,
           "last_best_at": round(bests[-1] / T, 3) if bests else 0.0,
           "loop_min": round(statistics.median(loops), 1) if loops else None, "first_rate": round(first_ok / first_n, 3) if first_n else None,
           "marks": {m: at_marks.get(m, best) for m in marks}}
    return res


def expect(pri, policy, hours, n=1000, seed=0, state=None, response=0.5):
    """The mean outcome of `n` engagements under a policy. The same seed gives two policies the same draws where their
    paths agree, so their difference is steadier than either mean."""
    rows = [simulate(pri, policy, hours, random.Random(seed * 100003 + i), state, response) for i in range(n)]
    keys = ("speedup_end", "speedup_avg", "windows", "candidates", "paid", "stopped", "builders_started", "checks", "flat")
    out = {k: round(statistics.mean(r[k] for r in rows), 4) for k in keys}
    loops = [r["loop_min"] for r in rows if r["loop_min"]]
    firsts = [r["first_rate"] for r in rows if r["first_rate"] is not None]
    out.update({"loop_min": round(statistics.mean(loops), 1) if loops else None, "first_rate": round(statistics.mean(firsts), 3) if firsts else None,
                "end_sd": round(statistics.pstdev(r["speedup_end"] for r in rows), 4), "n": n})
    return out


def worth(pri, now, then, hours, n=1000, seed=0, state=None, response=0.5):
    """What moving from policy `now` to policy `then` is worth, in what is served at the end and over the time: the
    paired difference of the two policies on the same draws, with its standard error."""
    a = [simulate(pri, now, hours, random.Random(seed * 100003 + i), state, response) for i in range(n)]
    b = [simulate(pri, then, hours, random.Random(seed * 100003 + i), state, response) for i in range(n)]
    d_end = [y["speedup_end"] / x["speedup_end"] - 1 for x, y in zip(a, b)]
    d_avg = [y["speedup_avg"] / x["speedup_avg"] - 1 for x, y in zip(a, b)]
    se = statistics.pstdev(d_end) / math.sqrt(n)
    return {"end": round(statistics.mean(d_end), 4), "end_se": round(se, 4), "avg": round(statistics.mean(d_avg), 4),
            "candidates": round(statistics.mean(y["candidates"] - x["candidates"] for x, y in zip(a, b)), 2),
            "paid": round(statistics.mean(y["paid"] - x["paid"] for x, y in zip(a, b)), 2),
            "builders": round(statistics.mean(y["builders_started"] - x["builders_started"] for x, y in zip(a, b)), 2)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hours", type=float, default=10)
    ap.add_argument("--policy", default="{}")
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--response", type=float, default=0.5)
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    pri = priors()
    base, new = expect(pri, {}, a.hours, a.n, response=a.response), expect(pri, json.loads(a.policy), a.hours, a.n, response=a.response)
    if a.json:
        return print(json.dumps({"base": base, "policy": new, "worth": worth(pri, {}, json.loads(a.policy), a.hours, a.n, response=a.response)}))
    for name, r in (("as recorded", base), ("this policy", new)):
        print(f"{name}: {r['speedup_end']:.3f}x at the end ({r['speedup_avg']:.3f}x averaged), {r['windows']:.1f} windows, {r['candidates']:.1f} engine candidates, "
              f"{r['paid']:.2f} paid, a loop {r['loop_min']} min, first proposal {r['first_rate']}")


if __name__ == "__main__":
    main()
