"""The design manager's board for the console: what an s800-ssd engagement is designing, building and shipping.

Read-only. Everything comes from the run's own record under files/agent-logs/:
  memory-changes/*.jsonl                  the design manager's change log (designs, traffic runs, current step)
  claude/skills/serving-plan/offers.json  the outer loop's offers as the agent sees them
  hermit/builders.json                    the outer loop's sessions (designer, scout) with their start and end
  engagement-start, task-deadline         the engagement's clock
A run of another agent has no such record; the board then says so and the page shows nothing else.
`until_h` gives the board as it stood that many hours into the engagement (the record is replayed up to then).
"""
import calendar
import json
import re
import time
from pathlib import Path

FIELDS = {"config": "configuration", "architecture": "model-specific", "kernel": "kernel", "cache": "cache",
          "scheduler": "scheduler", "engine": "host path", "host": "host path", "speculative": "speculative decoding",
          "spec": "speculative decoding"}
SOURCES = {"an earlier engagement": "earlier engagement", "a skill's catalog": "field skill",
           "the outer loop": "outer loop", "the agent": "agent"}
_CACHE = {}


def _first_number(path):
    try:
        return float(path.read_text().split()[0])
    except (OSError, ValueError, IndexError):
        return None


def _replay(logs, cutoff=None):
    state = {}
    for f in sorted((logs / "memory-changes").glob("*.jsonl")):
        for line in f.open():
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            if cutoff is not None and (_iso(rec.get("timestamp")) or 0) > cutoff:
                continue
            for ch in rec.get("changes", []):
                after = ch.get("after")
                if isinstance(after, dict):
                    key = (ch.get("collection"), ch.get("id"))
                    state[key] = {**state.get(key, {}), **after}
    return state


def _iso(s):
    try:
        return calendar.timegm(time.strptime(s, "%Y-%m-%dT%H:%M:%SZ"))
    except (TypeError, ValueError):
        return None


_RESTART = re.compile(r"^\[runner (\d\d):(\d\d):(\d\d)\] (?:the clock starts now|started the stopped sandbox \S+ again in place)")
_STAMP = re.compile(r"^\[runner (\d\d):(\d\d):(\d\d)\]")


def _stopped(run_dir):
    """[[from, to], ...]: merged intervals when the engagement's clock was stopped (for usage limits, manual pause, or
    disk headroom). A pause in run.json starts a stop; the stop ends when the runner logs the clock restarting (whereas
    the pause's own "to" marks when resume began, prior to GPU wait and sandbox rebuild)."""
    try:
        rec = json.loads((run_dir / "run.json").read_text())
    except (OSError, ValueError):
        return []
    pauses = [p for p in rec.get("pauses") or [] if isinstance(p, dict) and p.get("from")]
    if not pauses:
        return []
    again, last = [], None
    log = run_dir.parent / "_logs" / f"{run_dir.name}.log"
    if log.exists():
        day = time.localtime(float(rec.get("started_at") or pauses[0]["from"]))
        base = time.mktime((day.tm_year, day.tm_mon, day.tm_mday, 0, 0, 0, 0, 0, -1))
        for line in log.read_text(errors="replace").splitlines():
            m = _STAMP.match(line)
            if not m:
                continue
            sec = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3))
            if last is not None and last - sec > 12 * 3600:
                base += 86400                       # past midnight
            last = sec
            if _RESTART.match(line):
                again.append(base + sec)
    out = sorted([float(p["from"]), next((t for t in again if t > float(p["from"])), None) or float(p.get("to") or p["from"])]
                 for p in pauses)
    merged = []
    for a_, b_ in out:
        if merged and a_ <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b_)
        else:
            merged.append([a_, b_])
    return merged


def _paired_gain(plan):
    """The gain the design's closing evidence states for its paired comparison ("... (+34%)"), else the design
    manager's own measured gain against the registered parent."""
    ev = (plan.get("closure") or {}).get("evidence") or ""
    m = re.search(r"\(([+\-−]?\d+(?:\.\d+)?)\s*%\)", ev)
    if m:
        return float(m.group(1).replace("−", "-")), "paired"
    if isinstance(plan.get("measured"), (int, float)):
        return round(100 * plan["measured"], 1), "parent"
    return None, None


def board(run_dir, until_h=None):
    run_dir = Path(run_dir)
    logs = run_dir / "files" / "agent-logs"
    if not (logs / "memory-changes").is_dir():
        return {"available": False, "why": "this run keeps no design manager record"}
    offer_files = sorted(logs.glob("*/skills/serving-plan/offers.json"))
    files = (sorted((logs / "memory-changes").glob("*.jsonl")) + offer_files
             + [logs / "hermit/builders.json", logs / "engagement-start", logs / "task-deadline",
                run_dir / "run.json", run_dir / "files" / "workspace" / "explore" / "memory.json"])
    sig = tuple((str(f), f.stat().st_mtime, f.stat().st_size) for f in files if f.exists())
    key = (str(run_dir), until_h)
    hit = _CACHE.get(key)

    t0 = _first_number(logs / "engagement-start")
    stops = _stopped(run_dir)
    agent = lambda t: t - sum(max(0.0, min(t, e) - s_) for s_, e in stops)        # noqa: E731  wall time less the stopped time
    deadline = _first_number(logs / "task-deadline")
    if hit and hit[0] == sig:
        cached = dict(hit[1])
        if until_h is None and cached.get("t0") is not None:
            now_t = min(time.time(), deadline or time.time())
            cached["now_h"] = round((agent(now_t) - agent(cached["t0"])) / 3600.0, 3)
        return cached

    def wall(h):
        """The wall time at which the agent's clock read h hours."""
        t = t0 + 3600.0 * h
        for s_, e in stops:
            if s_ < t:
                t += e - s_
        return t
    cutoff = wall(until_h) if (t0 is not None and until_h is not None) else None
    state = _replay(logs, cutoff)
    runs_all = [v for (c, _), v in state.items() if c == "measurements" and "income" in v and "t" in v]
    if t0 is None:
        t0 = min([r["t"] for r in runs_all], default=time.time())
    hr = lambda t: round((agent(t) - agent(t0)) / 3600.0, 3) if t else None      # hours on the agent's clock

    runs = []
    for v in sorted(runs_all, key=lambda m: m["t"]):
        runs.append({"id": v.get("id"), "h": hr(v["t"]), "income": round(v["income"], 2), "seed": v.get("seed"),
                     "load": v.get("load"), "gate": v.get("gate"), "slo_met": v.get("slo_met"),
                     "design": v.get("point"), "ttft_p90_s": v.get("ttft_p90_s"),
                     "decode_p10_tps": v.get("decode_p10_tps"), "cache_hit": v.get("cache_hit"),
                     "window_s": v.get("window_s")})
    search_seed = runs[0]["seed"] if runs else None
    best, best_line = None, []
    for r in runs:
        if r["seed"] == search_seed and r["gate"] and (best is None or r["income"] > best):
            best = r["income"]
            best_line.append({"h": r["h"], "income": best, "run": r["id"], "design": r["design"]})

    offers_raw = []
    for of in offer_files:
        try:
            offers_raw = json.loads(of.read_text()).get("offers", [])
            if offers_raw:
                break
        except (OSError, ValueError):
            pass
    record = {}
    try:        # the design manager's own file, synced with the workspace: the offers as filed, and the pool's evictions
        record = json.loads((run_dir / "files" / "workspace" / "explore" / "memory.json").read_text())
    except (OSError, ValueError):
        pass
    if not offers_raw:          # an engagement whose installed offers.json was not synced keeps them in its record
        offers_raw = [o for o in record.get("offers") or [] if isinstance(o, dict) and o.get("id")]
    by_title = {o.get("title"): o for o in offers_raw}

    designs = []
    for (c, pid), v in state.items():
        if c != "plans":
            continue
        gain, basis = _paired_gain(v)
        offer = by_title.get(v.get("title"))
        closed = (v.get("closure") or {}).get("at")
        designs.append({"id": pid, "title": v.get("title", ""), "field": FIELDS.get(v.get("layer"), v.get("layer")),
                        "source": SOURCES.get(v.get("source"), v.get("source")), "status": v.get("status"),
                        "expected": v.get("gain"), "gain": gain, "gain_basis": basis,
                        "runs": [m.get("run") for m in (v.get("measured_runs") or [])],
                        "offer": offer.get("id") if offer else None, "added_h": hr(_iso(v.get("added"))),
                        "closed_h": hr(_iso(closed)) if closed else None,
                        "evidence": ((v.get("closure") or {}).get("evidence") or "")[:400],
                        "basis": (v.get("basis") or "")[:300]})
    designs.sort(key=lambda d: int(re.sub(r"\D", "", d["id"]) or 0))
    taken = {d["offer"]: d["id"] for d in designs if d["offer"]}
    # Proposal pool evictions: offers evicted from the active pool along with their score and repeat count.
    evicted = state.get(("state", "evicted"))
    if not isinstance(evicted, dict) or (cutoff is None and isinstance(record.get("evicted"), dict)):
        evicted = record.get("evicted") if isinstance(record.get("evicted"), dict) else {}
    offers = [{"id": o.get("id"), "title": o.get("title", ""), "field": FIELDS.get(o.get("field"), o.get("field")),
               "expected": o.get("gain"), "share": o.get("share"), "h": hr(o.get("t")),
               "taken_by": taken.get(o.get("id")),
               "evicted": (None if taken.get(o.get("id")) or o.get("id") not in evicted else
                           {"score": (evicted[o["id"]] or {}).get("score"), "repeats": (evicted[o["id"]] or {}).get("repeats"),
                            "h": hr((evicted[o["id"]] or {}).get("t"))})} for o in offers_raw
              if cutoff is None or (o.get("t") or 0) <= cutoff]

    sessions = []
    try:
        for s in json.loads((logs / "hermit" / "builders.json").read_text()):
            if s.get("role") in ("designer", "scout", "reader", "preparer") and s.get("t") and (cutoff is None or s["t"] <= cutoff):
                end = s.get("ended") or s.get("until")
                if cutoff is not None and end and end > cutoff:
                    end = None
                sessions.append({"role": s["role"], "start_h": hr(s["t"]), "end_h": hr(end) if end else None})
    except (OSError, ValueError, TypeError):
        pass

    now = {k[1]: v for k, v in state.items() if k[0] == "state"}
    now_t = min(time.time(), deadline or time.time()) if cutoff is None else cutoff
    out = {"available": True, "t0": t0, "deadline_h": hr(deadline) if deadline else None,
           "now_h": hr(now_t), "search_seed": search_seed,
           "now": {"text": (now.get("now") or {}).get("text"), "next": (now.get("now") or {}).get("next"),
                   "h": hr((now.get("now") or {}).get("t"))},
           "runs": runs, "best": best_line, "designs": designs, "offers": offers, "sessions": sessions,
           "stack": [d["id"] for d in designs if d["status"] == "shipped"]}
    _CACHE[key] = (sig, out)
    return out


if __name__ == "__main__":
    import sys
    b = board(sys.argv[1])
    print(json.dumps({k: (v if k not in ("runs", "designs", "offers") else len(v)) for k, v in b.items()}, indent=1))
