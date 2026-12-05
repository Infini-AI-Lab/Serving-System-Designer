"""The engagement's own clock: the time that was not inside a pause.

A paused run (e.g., waiting for account quota or manually paused by the runner) suspends execution; wall-clock time
during a pause does not count toward stall thresholds, session durations, or holds. Pause intervals are read from
`pauses.json` / `pauses.jsonl` beside the agent logs (`runner/run.py`), falling back to long trigger silences.
"""
from __future__ import annotations

import json
from pathlib import Path

PAUSES = "pauses.json"      # beside the agent's logs: the runner's pauses of this run ({from, to}), written at each resume
PAUSES_JSONL = "pauses.jsonl"  # in-container pauses appended by agents/_lib/harness.sh (e.g. park_for_credit)
GAP_PAUSE_S = 3600          # with no such file: a silence of the design manager's triggers this long is taken as a pause


def _merge_intervals(intervals):
    merged = []
    for a, b in sorted(intervals):
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))
    return merged


def read_pause_files(logs):
    if not logs:
        return []
    found = []
    p_json = Path(logs) / PAUSES
    if p_json.is_file():
        try:
            rows = json.loads(p_json.read_text())
            if isinstance(rows, list):
                found += [(float(r["from"]), float(r["to"])) for r in rows
                          if isinstance(r, dict) and r.get("from") and r.get("to") and float(r["to"]) > float(r["from"])]
        except (OSError, ValueError, TypeError):
            pass
    p_jsonl = Path(logs) / PAUSES_JSONL
    if p_jsonl.is_file():
        try:
            for line in p_jsonl.read_text(errors="replace").splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                if isinstance(r, dict) and r.get("from") and r.get("to") and float(r["to"]) > float(r["from"]):
                    found.append((float(r["from"]), float(r["to"])))
        except (OSError, ValueError, TypeError):
            pass
    return _merge_intervals(found)


def paused_intervals(logs, out=None):
    """[(from, to)] of the engagement's pauses: the runner's and harness's own records (pauses.json / pauses.jsonl), else
    every silence of GAP_PAUSE_S or more between two of the design manager's triggers (out/triggers.jsonl)."""
    recorded = read_pause_files(logs)
    if recorded or (logs and ((Path(logs) / PAUSES).is_file() or (Path(logs) / PAUSES_JSONL).is_file())):
        return recorded
    trig = Path(out) / "triggers.jsonl" if out else None
    if not trig or not trig.is_file():
        return []
    ts = []
    for line in trig.read_text(errors="replace").splitlines():
        try:
            t = float(json.loads(line).get("t") or 0)
        except (ValueError, AttributeError, TypeError):
            continue
        if t:
            ts.append(t)
    ts.sort()
    return [(a, b) for a, b in zip(ts, ts[1:]) if b - a >= GAP_PAUSE_S]


def active_s(since, now, pauses=()):
    """The seconds from `since` to `now` that were not inside a pause."""
    since, now = float(since or 0), float(now)
    if now <= since:
        return 0.0
    return (now - since) - sum(max(0.0, min(b, now) - max(a, since)) for a, b in pauses or ())


def first_pause_after(t, pauses=()):
    """When the first pause after `t` began, or None: a session alive at `t` ran at most until then."""
    starts = [a for a, _ in pauses or () if a > float(t)]
    return min(starts) if starts else None
