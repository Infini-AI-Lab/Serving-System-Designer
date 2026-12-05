"""What a direction review is worth: the design windows of a ledger, read against the profile each was chosen from.

A direction review (search_policy.profile_focus) turns the search to the profile's largest loss when the next
experiment acts on a much smaller one. Whether that pays is an empirical question about windows: did a window that
acted on the largest loss gain more than one that acted on a smaller loss? This module reads those windows from a
ledger (explore's memory.json), and turns a set of them into the simulator's `direction` priors (engsim.py `focus`):

  fires       the share of design windows at which the review's rule would have fired (the next experiment acts on a
              smaller loss while the largest is at least FOCUS_MIN and FOCUS_RATIO times it)
  to_largest  the deciles of the kept gain of windows that acted on the largest loss
  smaller     the same, of windows that acted on a smaller one
  n           how many windows are behind each

Its gains are on the agent's own development traffic (the gated income of the window against the best before it on
the same seed and load), capped as engsim caps a step. No grader result is read.
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for where in (HERE.parent / "skills" / "serving-plan", HERE.parent / "explore"):
    if (where / "search_policy.py").is_file():
        sys.path.insert(0, str(where))
        break
import search_policy as sp  # noqa: E402

from engsim import GAIN_CAP  # noqa: E402

LOSSES = tuple(sid[4:] for sid in sp.PROFILE_SIGNALS)
OWN_WEIGHT = 3          # one window of this engagement counts as this many of the record's: it is the same task, model and code


def windows(memory, name=""):
    """Each design window (a non-config design's counted run) with a profile before it and a reference on its seed and
    load: what it acted on, the profile's largest loss, whether the review's rule would have fired, and its kept gain."""
    points = memory.get("points") or {}
    ms = sorted(memory.get("measurements") or [], key=lambda x: x.get("t", 0))
    good = [x for x in ms if x.get("gate") == 1 and (x.get("income") or 0) > 0 and not x.get("screen") and not x.get("profiled")]
    out, began = [], float(memory.get("began") or (ms[0].get("t", 0) if ms else 0))
    for x in ms:
        p = points.get(x.get("point")) or {}
        if p.get("layer") in (None, "config") or x.get("screen") or x.get("profiled"):
            continue
        t0 = x.get("t_start") or x.get("t") or 0
        before = [g for g in good if g["t"] < t0]
        anchor = [g for g in before if (g.get("map") or {}).get("share")]
        ref = [g["income"] for g in before if g.get("seed") == x.get("seed") and g.get("load") == x.get("load")]
        if not anchor or not ref:
            continue
        shares = anchor[-1]["map"]["share"]
        income = x["income"] if x.get("gate") == 1 and (x.get("income") or 0) > 0 else 0.0
        gain = min(max(income / max(ref) - 1, 0.0), GAIN_CAP) if income else 0.0
        on = sp.acts_on(p)
        largest = max(LOSSES, key=lambda k: shares.get(k) or 0.0)
        touched = float(shares.get(on[4:]) or 0.0) if on else 0.0
        fires = bool(on) and on[4:] != largest and float(shares.get(largest) or 0) >= max(sp.FOCUS_MIN, sp.FOCUS_RATIO * touched)
        out.append({"run": name, "design": x.get("point"), "layer": p.get("layer"), "on": on, "largest": largest,
                    "largest_share": shares.get(largest), "touched": touched, "gain": round(gain, 4),
                    "to_largest": bool(on) and on[4:] == largest, "fires": fires, "min": round((t0 - began) / 60, 1)})
    return out


def deciles(values):
    v = sorted(values)
    if not v:
        return [0.0] * 11
    return [round(v[min(len(v) - 1, round(i * (len(v) - 1) / 10))], 4) for i in range(11)]


def priors(rows, about=""):
    """The simulator's `direction` section from a set of windows."""
    known = [r for r in rows if r["on"]]
    big = [r["gain"] for r in known if r["to_largest"]]
    small = [r["gain"] for r in known if not r["to_largest"]]
    return {"about": about or "Design windows of recorded engagements against the profile each was chosen from (direction.py).",
            "fires": round(sum(r["fires"] for r in rows) / len(rows), 3) if rows else 0.0,
            "to_largest": deciles(big), "smaller": deciles(small), "n": [len(big), len(small)],
            "gains_to_largest": [round(g, 4) for g in sorted(big)], "gains_smaller": [round(g, 4) for g in sorted(small)]}


def posterior(section, memory):
    """The record's direction priors, moved by this engagement's own windows (each counted OWN_WEIGHT times)."""
    if not section:
        return section
    own = windows(memory)
    if not own:
        return section
    big = list(section.get("gains_to_largest") or []) + [r["gain"] for r in own if r["on"] and r["to_largest"]] * OWN_WEIGHT
    small = list(section.get("gains_smaller") or []) + [r["gain"] for r in own if r["on"] and not r["to_largest"]] * OWN_WEIGHT
    n0 = sum(section.get("n") or [0])
    fires = (float(section.get("fires") or 0) * n0 + OWN_WEIGHT * sum(r["fires"] for r in own)) / (n0 + OWN_WEIGHT * len(own))
    return {**section, "to_largest": deciles(big), "smaller": deciles(small), "fires": round(fires, 3),
            "n": [len(big), len(small)], "own_windows": len(own)}
