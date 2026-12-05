#!/usr/bin/env python3
"""A self-improving step's revision: which knob of the harness's policy to move, and what the move is worth.

    revise.py --explore DIR [--logs DIR] [--out DIR] [--json]      the state now, the knobs, each move's worth

A step does not tell the agent what to do. It changes what the harness does, by one move of its policy, and the move
is chosen by playing the rest of the engagement forward under each candidate (engsim.py) from the state the record is
in now. The policy is a file of S800's adapter (skills/serving-plan/policy.toml, with each knob's range), so a move is
a version of the adapter like any other change a learner makes: checked (.hermit/check.py), committed by Hermit, laid
over what the agent's harness reads, saved with the run. It is read by the hook, by `sweep` and by the builder line:

  race     every traffic window is raced against the best run on its seed and stopped early when clearly behind
           (`sweep --race` enabled by default).
  build    target concurrent builders maintained on the build line, from 0 to 3 (`builder.py`).
  rework   once three designs have run, prioritize reworking candidates whose post-mortem shows a positive component
           delta offset by another component's regression ahead of unbuilt designs.
  wait     which long foreground waits the hook moves to the background: 1 the first of each run, 2 every one.

What makes this more than a table of constants is `posterior`: before it prices anything, the step replaces the
record's rates with what this engagement has shown (how its own builders delivered, how its own candidates of each
order paid, whether a moved wait was followed by building). A knob whose worth was positive on the record and is not
here is moved back by the same rule that moved it.

A move is taken when its worth at the end of the engagement is positive beyond the simulation's own error, or when it
raises the average over the time and costs nothing at the end. With no such move the policy stays, and the look that
priced it is not a step: nothing is told, no version is made, and the next benchmark is priced again.
"""
from __future__ import annotations

import argparse
import copy
import json
import re
import sys
import time
import tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import engsim  # noqa: E402

DEFAULT = {k: v for k, v in engsim.BASE.items() if k != "patch_first"}
POLICY_FILE = "skills/serving-plan/policy.toml"        # where the policy lives: a file of S800's adapter, as Hermit has it
RANGES = {"race": (False, True), "build": (0, 3), "wait": (0, 2), "rework": (False, True), "attempts": (1, 3), "design": (False, True)}   # explore's POLICY_KNOBS
ROLLOUTS = 1500             # engagements played for each candidate move: the error of a difference is about a third of a point
BACK_SE, BACK_END = 4.0, 0.015    # higher threshold required to reverse the most recent move on a knob and prevent oscillation
MIN_END, MIN_AVG = 0.004, 0.004
SAVE_END, SAVE_BUILDERS = 0.01, 1.0     # a move that starts at least one builder session fewer is made when it surely costs under a point of what is
                                        # served: the spend is kept only while this engagement's own results still price it
SAY = {"race": {True: "every traffic window is now raced against the best run on its seed: one that is clearly behind part-way is stopped and the GPU comes back "
                      "(as `sweep --race` does; a run you need whole takes `sweep --no-race`)",
                False: "traffic windows are no longer raced unless you ask (`sweep --race`)"},
       "rework": {True: "the builders this process starts now take a design that lost with a paying part before a new design",
                  False: "the builders this process starts take new designs first again"},
       "wait": {2: "every long foreground wait is now run in the background while the build line has room, not only the first of each run",
                1: "only the first long wait of each run is moved to the background again", 0: "no wait is moved to the background"}}


def read(path, default):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return default


def policy_from(text):
    """The policy a policy.toml holds: each knob's value when it is of the knob's kind and in its range, else the default."""
    try:
        found = tomllib.loads(text)
    except tomllib.TOMLDecodeError:
        found = {}
    out = dict(DEFAULT)
    for key, (low, high) in RANGES.items():
        value = found.get(key)
        if isinstance(low, bool):
            out[key] = value if isinstance(value, bool) else DEFAULT[key]
        elif isinstance(value, int) and not isinstance(value, bool):
            out[key] = min(high, max(low, value))
    return out


def policy_of(*roots):
    """The harness's policy now: the policy.toml of the first of `roots` that holds one. A root is the adapter (the
    learner's copy, a version of it) or an install root, where the adapter's skills lie beside the tools."""
    for root in roots:
        path = Path(root) / POLICY_FILE if root else None
        if path and path.is_file():
            return policy_from(path.read_text(errors="replace"))
    return dict(DEFAULT)


def policy_text(text, policy):
    """The file with each knob's value replaced, its comments and layout as they were; a knob the file lacks is added."""
    lines, seen = text.splitlines(), set()
    for i, line in enumerate(lines):
        m = re.match(r"^([a-z_]+)(\s*=\s*)(\S+)(\s*)(#.*)?$", line)
        if not m or m.group(1) not in RANGES or m.group(1) not in policy:
            continue
        value = policy[m.group(1)]
        shown = ("true" if value else "false") if isinstance(value, bool) else str(int(value))
        pad = max(1, len(m.group(3)) + len(m.group(4)) - len(shown)) if m.group(5) else 0
        lines[i] = f"{m.group(1)}{m.group(2)}{shown}{' ' * pad}{m.group(5) or ''}"
        seen.add(m.group(1))
    for key in RANGES:
        if key not in seen and key in policy:
            value = policy[key]
            lines.append(f"{key} = {('true' if value else 'false') if isinstance(value, bool) else int(value)}")
    return "\n".join(lines) + "\n"


def write_policy(adapter, policy):
    """One version of the adapter's policy file. Returns its path in the adapter."""
    path = Path(adapter) / POLICY_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(policy_text(path.read_text(errors="replace") if path.is_file() else "", policy))
    return POLICY_FILE


def said(knob, value, old):
    if knob == "design":
        return ("when the build line has nothing left to build or to take up again, this process now asks the designer for candidates for the largest loss "
                "and adds its first two to the plan as designs (close or reorder them as you see fit)" if value
                else "this process no longer asks the designer when the build line is empty")
    if knob == "attempts":
        return f"a design that lost with a paying part is now taken up again up to {value} time{'s' if value != 1 else ''} by this process's builders (it was {old})"
    if knob == "build":
        return (f"this process now keeps {value} builder{'s' if value != 1 else ''} working on the build line (it was {old}); a patch one delivers is yours to run"
                if value else "this process no longer starts builders")
    return SAY[knob][value]


def moves(policy):
    """Every one-knob move from here."""
    out = [("race", not policy["race"]), ("rework", not policy["rework"]), ("design", not policy.get("design", False))]
    out += [("build", b) for b in (policy["build"] - 1, policy["build"] + 1) if 0 <= b <= 3]
    out += [("wait", w) for w in (1, 2) if w != policy["wait"]]
    if policy["rework"] or policy.get("attempts", 1) > 1:
        out += [("attempts", a) for a in (policy.get("attempts", 1) - 1, policy.get("attempts", 1) + 1) if 1 <= a <= 3]
    return out


def counts(memory):
    """This engagement's own candidates: how each new design's first window on a changed engine went, by its order, and
    how second runs went."""
    ms = [m for m in memory.get("measurements") or [] if m.get("t")]
    best, seen, by, again = {}, {}, {}, [0, 0]
    for m in sorted(ms, key=lambda m: m["t"]):
        key = (m.get("seed"), m.get("window_s"))
        ok = m.get("gate") == 1 and m.get("income")
        gain = (m["income"] / best[key] - 1) if ok and best.get(key) else None
        if m.get("kind") == "engine" and m.get("point"):
            paid = gain is not None and gain >= engsim.KEEP
            if m["point"] in seen:
                again = [again[0] + int(paid), again[1] + 1]
            else:
                seen[m["point"]] = True
                k = str(min(len(seen), 4))
                by[k] = [by.get(k, [0, 0])[0] + int(paid), by.get(k, [0, 0])[1] + 1]
        if ok and m["income"] > best.get(key, 0):
            best[key] = m["income"]
    return {"order": len(seen), "by": by, "again": again}


def posterior(pri, memory, built=(), hook=None, calls=()):
    """The record's rates, moved by what this engagement has shown. Each is a share with the record's count behind it,
    so one run moves it little and ten move it most of the way."""
    pri = copy.deepcopy(pri)
    c = counts(memory)
    live = {}
    for k, dec in pri["by_order"]["deciles"].items():
        paid, n = c["by"].get(k, [0, 0])
        if n:
            n0 = float(pri["by_order"]["n"][k])
            live[k] = (engsim.paid_share(dec) * n0 + paid) / (n0 + n)
    if c["again"][1]:
        n0 = float(pri["again"].get("n") or 8)
        live["again"] = (engsim.paid_share(pri["again"]["deciles"]) * n0 + c["again"][0]) / (n0 + c["again"][1])
    pri["live"] = live
    ended = [b for b in list((memory.get("builders") or {}).values()) + list(built) if isinstance(b, dict) and b.get("status") in ("delivered", "ended")]
    if ended:
        got = sum(1 for b in ended if b.get("status") == "delivered" or b.get("delivered"))
        pri["builder"]["deliver"] = round((float(pri["builder"]["deliver"]) * 10 + got) / (10 + len(ended)), 3)
    # A moved wait that was followed, within ten minutes, by a builder started or an engine file edited: the agent built.
    moved = [float(w.get("t") or 0) for w in (hook or {}).get("waits_moved") or [] if isinstance(w, dict)]
    built_after = 0
    for t in moved:
        built_after += any(t < r["t"] <= t + 600 and (r["tool"] in ("Agent", "Task") or "explore build" in r.get("text", "") or
                                                      (r["tool"] in ("Edit", "Write", "MultiEdit") and any(str(r.get("file") or "").startswith(p) for p in ("/ref/", "/workspace/wt/"))))
                           for r in calls)
    pri["response"] = round((1 + built_after) / (2 + len(moved)), 3)
    pri["seen"] = {"designs_run": c["order"], "paid_by_order": c["by"], "second_runs": c["again"], "waits_moved": len(moved), "built_after_a_move": built_after,
                   "builders_ended": len(ended)}
    return pri


def state_of(memory, line=None, built=(), now=None):
    """Where the engagement stands, as the simulator takes it."""
    ms = sorted([m for m in memory.get("measurements") or [] if m.get("t")], key=lambda m: m["t"])
    began = float(memory.get("began") or (ms[0]["t"] - 1200 if ms else time.time()))
    now = float(now or time.time())
    deadline = float(memory.get("deadline") or began + 12 * 3600)
    home = (ms[0].get("seed"), ms[0].get("window_s")) if ms else None
    mine = [m for m in ms if m.get("gate") == 1 and m.get("income") and (m.get("seed"), m.get("window_s")) == home and m["t"] <= now]
    best = max((m["income"] for m in mine), default=0) / mine[0]["income"] if mine else 1.0
    top = max(mine, key=lambda m: m["income"]) if mine else None
    c = counts({**memory, "measurements": [m for m in ms if m["t"] <= now]})
    line = line or {}
    ours = {str(b.get("design")) for b in built if b.get("status") == "building"}
    reworks = {x["id"] for x in line.get("rework") or []}
    return {"t": round((now - began) / 60, 1), "best": round(best, 4), "stepped": best >= 1 + engsim.KEEP, "kept_engine": bool(top and top.get("kind") == "engine"),
            "queue": [{"by": "builder", "at": 0.0} for _ in line.get("waiting") or []], "designs": len(line.get("unbuilt") or []), "order": c["order"],
            "losers": len(reworks), "built_by_process": len(list(built)),
            "working": [{"minutes": x.get("minutes") or 0, "process": x["id"] in ours, "again": x["id"] in reworks} for x in line.get("building") or []]}, (deadline - began) / 3600


def believed(pri, evidence):
    """`posterior` for an engagement that is being played: the same shares, from the counts the simulator kept."""
    pri = copy.deepcopy(pri)
    live = {}
    for k, dec in pri["by_order"]["deciles"].items():
        paid, n = evidence["by"].get(k, [0, 0])
        if n:
            n0 = float(pri["by_order"]["n"][k])
            live[k] = (engsim.paid_share(dec) * n0 + paid) / (n0 + n)
    if evidence["again"][1]:
        n0 = float(pri["again"].get("n") or 8)
        live["again"] = (engsim.paid_share(pri["again"]["deciles"]) * n0 + evidence["again"][0]) / (n0 + evidence["again"][1])
    pri["live"] = live
    if evidence["builders"][1]:
        pri["builder"]["deliver"] = (float(pri["builder"]["deliver"]) * 10 + evidence["builders"][0]) / (10 + evidence["builders"][1])
    return pri


class Controller:
    """Closed-loop policy controller for simulated engagements: at each benchmark after `cooldown_min`, evaluates
    single-knob policy moves using prior rates updated with observed run outcomes and applies the highest-value move.
    Checks that find no worthwhile move do not record a step or start a cooldown unless `idle=True`."""

    def __init__(self, belief, hours, n=120, cooldown_min=30.0, response=0.5, save=True, idle=False):
        self.belief, self.hours, self.n, self.response, self.save, self.idle = belief, hours, n, response, save, idle
        self.cooldown = cooldown_min * hours / 12.0
        self.last_t, self.last, self.made, self.looks = -1e9, {}, [], 0

    def __call__(self, snapshot, evidence, policy):
        if snapshot["t"] - self.last_t < self.cooldown or not snapshot["stepped"] and snapshot["t"] < 30:
            return None
        self.looks += 1
        if self.idle:
            self.last_t = snapshot["t"]
        pri = believed(self.belief, evidence)
        pri["response"] = self.response
        move, _ = choose(pri, snapshot, {**DEFAULT, **policy}, self.hours, n=self.n, seed=len(self.made) + 1, last=self.last, save=self.save)
        if not move:
            return None
        self.last_t = snapshot["t"]
        self.last[move["knob"]] = move["from"]
        self.made.append((round(snapshot["t"]), move["knob"], move["from"], move["to"], move["end"]))
        return {move["knob"]: move["to"]}


def line_at(memory, now):
    """The build line as the record had it at `now`: for a replay, and when the design manager does not answer."""
    ms = [m for m in memory.get("measurements") or [] if m.get("t") and m["t"] <= now]
    ran = {m.get("point") for m in ms if m.get("kind") == "engine"}
    bs = {k: b for k, b in (memory.get("builders") or {}).items() if isinstance(b, dict) and float(b.get("t") or 0) <= now}
    done = lambda b, key: b.get(key) and float(b[key]) <= now          # noqa: E731
    building = [k for k, b in bs.items() if not done(b, "delivered") and not done(b, "ended") and k not in ran]
    waiting = [k for k, b in bs.items() if done(b, "delivered") and not any(m.get("point") == k and m.get("kind") == "engine" and m["t"] > float(b["delivered"]) for m in ms)]
    import trajectory
    unbuilt = [k for k, p in (memory.get("points") or {}).items() if isinstance(p, dict) and (p.get("layer") or "config") != "config"
               and (not p.get("added") or trajectory.stamp(p["added"]) <= now) and k not in ran and k not in bs]
    best, lost, again = {}, {}, set()
    for m in sorted(ms, key=lambda m: m["t"]):
        key, ok = (m.get("seed"), m.get("window_s")), m.get("gate") == 1 and m.get("income")
        if m.get("kind") == "engine" and ok and best.get(key):
            if m.get("point") in lost:
                again.add(m["point"])
            if m["income"] / best[key] - 1 < engsim.KEEP:
                lost[m.get("point")] = m["id"]
        if ok and m["income"] > best.get(key, 0):
            best[key] = m["income"]
    return {"building": [{"id": k, "minutes": round((now - float(bs[k].get("t") or now)) / 60)} for k in building], "waiting": waiting,
            "unbuilt": [{"id": k} for k in unbuilt], "rework": [{"id": k, "run": v} for k, v in lost.items() if k not in again and k not in building]}


def choose(pri, state, policy, hours, n=ROLLOUTS, seed=1, last=None, save=True, held=()):
    """The move worth most from this state, or None; and every move with its worth, best first. `last` is {knob: the
    value it was moved from, most recently}: going back there is held to a higher bar. With no move that gains, a move
    that spends less is made when what it gives up is surely under a point (`save`): builder sessions cost the
    engagement's account, and a knob that this engagement's results no longer price is moved back. `held` are the
    knobs this engagement's CLI cannot act on (the hook moves a wait to the background only where the CLI backgrounds
    commands): they are not priced and not moved."""
    last = last or {}
    response = float(pri.get("response", 0.5))
    ranked = []
    for knob, value in moves(policy):
        if knob in held:
            continue
        w = engsim.worth(pri, policy, {**policy, knob: value}, hours, n, seed, state, response)
        ranked.append({"knob": knob, "from": policy[knob], "to": value, **w, "score": round(w["end"] + 0.5 * w["avg"], 4)})
    ranked.sort(key=lambda r: -r["score"])
    for r in ranked:
        if r["knob"] in last and last[r["knob"]] == r["to"]:
            if r["end"] >= max(BACK_END, BACK_SE * r["end_se"]):
                return r, ranked
            continue
        if r["end"] >= max(MIN_END, 2.0 * r["end_se"]) or (r["avg"] >= MIN_AVG and r["end"] >= 0):
            return r, ranked
    if save:
        saving = [r for r in ranked if r["builders"] <= -SAVE_BUILDERS and r["end"] - 2.0 * r["end_se"] >= -SAVE_END and r["avg"] >= -SAVE_END]
        if saving:
            r = min(saving, key=lambda r: r["builders"])
            r["saving"] = True
            return r, ranked
    return None, ranked


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--explore", required=True)
    ap.add_argument("--logs")
    ap.add_argument("--out")
    ap.add_argument("--adapter", help="the adapter whose policy.toml holds the policy now (default: S800 as it ships)")
    ap.add_argument("--at-min", type=float, help="the state as it stood this many minutes in (a replay)")
    ap.add_argument("--policy", default="")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    memory = read(Path(a.explore) / "memory.json", {})
    began = float(memory.get("began") or 0)
    now = began + a.at_min * 60 if a.at_min else None
    if now:
        memory = {**memory, "measurements": [m for m in memory.get("measurements") or [] if m.get("t", 0) <= now]}
    built = read(Path(a.out) / "builders.json", []) if a.out else []
    calls = []
    if a.logs:
        import trajectory
        calls = [r for r in trajectory.calls(a.logs) if not now or r["t"] <= now]
    pri = posterior(engsim.priors(), memory, built, read(Path(a.logs) / "hooks-state.json", {}) if a.logs else {}, calls)
    state, hours = state_of(memory, read(Path(a.explore) / "line.json", {}), built, now)
    policy = {**DEFAULT, **(json.loads(a.policy) if a.policy else policy_of(a.adapter) if a.adapter else {})}
    best, ranked = choose(pri, state, policy, hours)
    if a.json:
        return print(json.dumps({"state": state, "hours": hours, "policy": policy, "seen": pri["seen"], "response": pri["response"], "move": best, "ranked": ranked}))
    print(f"{state['t']:.0f} min into {hours:.1f} h: {state['best']:.2f}x; {state['order']} designs run, {state['designs']} unbuilt, {state['losers']} to rework, "
          f"{len(state['queue'])} patches waiting, {len(state['working'])} builders working. Policy: {policy}.")
    for r in ranked:
        print(f"  {r['knob']} {r['from']} -> {r['to']}: {r['end']:+.1%} at the end (±{r['end_se']:.1%}), {r['avg']:+.1%} over the time" + ("   <- taken" if r is best else ""))
    if not best:
        print("  no move is worth taking: the policy stays.")


if __name__ == "__main__":
    main()
