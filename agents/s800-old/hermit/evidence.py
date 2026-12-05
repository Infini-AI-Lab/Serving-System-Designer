#!/usr/bin/env python3
"""The evidence ledger of one engagement: its completed experiments and what the agent recorded about them, each
under the id the design manager gave it, for the harness learner (evolver/streaming_rrsi.py).

    python3 agents/s800-old/hermit/evidence.py --explore DIR [--until T] [--since T] [--out DIR]

A proposal to change S800's instructions must rest on records of this ledger, named by id; the learner's code checks
that every id a proposal cites is here. What is in it:

  M<k>   a traffic run: its kind (first, config, engine, repeat, seed), design, what it changed, load, seed, income,
         gate, its gain over the best run before it on its seed, whether its engine was a changed one and whether the
         change was seen running (armed), the money map's largest shares
  P<k>   a design: layer, status, the attempts made on it, its closure
  other  the agent's own records (facts, failures with their causes, decisions, ideas, steps, code, reports), by the
         id the design manager gave each
  REV<k> an S800 revision of this engagement: when it was installed and when the agent was told (R<k> is a report
         the agent filed)

What is not in it, by rule: anything from the final grader (the acceptance run, its score, its report). The ledger is
built only from the engagement's own design-manager directory, which the grader never writes to, and holds only
records completed by `until`: a run still in flight is not evidence.
"""
import argparse
import calendar
import json
import os
import sys
import time
from pathlib import Path

MAIN_KINDS = ("first", "config", "engine")
GAIN_BAR = 0.055            # a run "paid" above this over the best before it: the design manager's own floor (tunables.toml)
TEXT = 420                  # characters of a record's text kept in the ledger


def read_json(path, default):
    """A file another process rewrites: tried a few times, then the default."""
    for _ in range(5):
        try:
            return json.loads(Path(path).read_text())
        except (OSError, ValueError):
            time.sleep(0.2)
    return default


def is_main(m):
    """A main benchmark: a traffic run that tried something (the first run, a configuration, a changed engine) and was
    graded by its gate; repeats, other seeds and profiled runs are not."""
    return m.get("kind") in MAIN_KINDS and m.get("income") is not None and m.get("gate") in (0, 1) and not m.get("profiled")


def tell(live, name, rows):
    """Put a list the design manager reads beside `explore` in each install root (written beside and moved over): the
    stream's reviews and revision notices reach the agent this way, at the agent's own next boundary."""
    done = []
    for root in live or []:
        mark = Path(root) / "skills" / "serving-plan" / name
        if mark.parent.is_dir():
            try:
                tmp = mark.with_name(mark.name + ".new")
                tmp.write_text(json.dumps(rows, indent=1, default=str) + "\n")
                os.replace(tmp, mark)
                done.append(str(mark))
            except OSError:
                pass
    return done


def lay(live, out, rel, text):
    """Put one file of the adapter where the agent's harness reads it, in every install root, now (written beside and
    moved over), and note it as laid, so that the pipeline's own install of the next version finds nothing to do for it.
    For a change that is to be in force at once: a move of the policy."""
    done = []
    for root in live or []:
        dst = Path(root) / rel
        if dst.parent.is_dir():
            try:
                tmp = dst.with_name(dst.name + ".hermit-new")
                tmp.write_text(text)
                os.replace(tmp, dst)
                done.append(str(dst))
            except OSError:
                pass
    if out:
        laid = Path(out) / "laid" / rel
        laid.parent.mkdir(parents=True, exist_ok=True)
        laid.write_text(text)
    return done


def main_benchmarks(memory):
    return [m for m in memory.get("measurements") or [] if is_main(m)]


def gain_of(m, earlier):
    """The run's income over the best passing run before it on its seed and window, as a fraction; None without one."""
    best = max((x["income"] for x in earlier if x.get("gate") == 1 and x.get("income") and x.get("seed") == m.get("seed")
                and x.get("window_s") == m.get("window_s")), default=None)
    return None if not best or m.get("gate") != 1 else m["income"] / best - 1


def unpaid_streak(mains):
    """Main benchmarks in a row, newest first, that set no new best above the gain bar."""
    streak = 0
    for i in range(len(mains) - 1, 0, -1):
        gain = gain_of(mains[i], mains[:i])
        if gain is not None and gain > GAIN_BAR:
            break
        streak += 1
    return streak


def short(text, n=TEXT):
    return " ".join(str(text).split())[:n]


def t_of(row):
    try:
        return float(row.get("t") or 0)
    except (TypeError, ValueError):
        return 0.0


def when(stamp):
    """Parse an `explore` timestamp: epoch seconds or an ISO-8601 UTC string (`YYYY-MM-DDTHH:MM:SSZ`), returning 0.0 on failure."""
    if isinstance(stamp, (int, float)):
        return float(stamp)
    try:
        return calendar.timegm(time.strptime(str(stamp), "%Y-%m-%dT%H:%M:%SZ"))
    except (TypeError, ValueError):
        return 0.0


def build(explore, until=None, since=0.0, revisions=()):
    """The ledger up to `until` (default: everything completed so far). `since` marks what is new since the last
    update: the learner reads those first. `revisions` are this engagement's S800 revisions (the stream's history)."""
    explore = Path(explore)
    memory = read_json(explore / "memory.json", {})
    until = float(until) if until else float("inf")
    t0 = float(memory.get("began") or 0) or min([t_of(m) for m in memory.get("measurements") or [] if t_of(m)] or [0.0])
    minute = lambda t: round(max(0.0, t - t0) / 60) if t and t0 else None
    stock = memory.get("stock_engine")
    runs = [m for m in memory.get("measurements") or [] if m.get("income") is not None and 0 < t_of(m) <= until]
    records = []
    for i, m in enumerate(runs):
        earlier = [x for x in runs[:i]]
        row = {"id": m.get("id"), "type": "run", "minute": minute(t_of(m)), "t": t_of(m), "new": t_of(m) > since, "main": is_main(m)}
        # When the run was decided: before it started. A replay of that decision sees only what was on record then.
        row["decided_t"] = float(m.get("t_start") or 0) or t_of(m) - float(m.get("window_s") or 0)
        row.update({k: m.get(k) for k in ("kind", "point", "layer", "seed", "load", "window_s", "income", "gate", "slo_met",
                                          "ttft_p90_s", "decode_p10_tps", "cache_hit") if m.get(k) is not None})
        if m.get("attempt"):
            row["changed"] = short(m["attempt"], 240)
        gain = gain_of(m, earlier)
        if gain is not None:
            row["gain_over_best_before"] = round(gain, 4)
        if stock:
            row["engine_changed"] = m.get("engine") not in (None, stock)
        if m.get("armed") is not None:
            row["change_seen_running"] = bool(m.get("armed"))
        if isinstance(m.get("map"), dict) and isinstance(m["map"].get("share"), dict):
            top = sorted(m["map"]["share"].items(), key=lambda kv: -float(kv[1] or 0))[:4]
            row["largest_losses"] = {k: round(float(v or 0), 3) for k, v in top}
        records.append(row)
    for pid, p in (memory.get("points") or {}).items():
        # Filter designs, attempts, and closures strictly to `until` so offline replays over a completed run's
        # `memory.json` do not leak future designs or outcomes into earlier boundaries.
        added = when(p.get("added"))
        if added > until:
            continue
        closure = p.get("closure")
        closed = when(closure.get("at")) if isinstance(closure, dict) else 0.0
        later = closed > until or when((p.get("last_change") or {}).get("at") if isinstance(p.get("last_change"), dict) else None) > until
        row = {"id": pid, "type": "design", "title": short(p.get("title"), 160), "layer": p.get("layer"),
               "status": "open" if later and p.get("status") not in ("open", "active") else p.get("status"),
               "runs": [r["id"] for r in records if r["type"] == "run" and str(r.get("point")) == str(pid)],
               "new": added > since if added else False}
        if added:
            row["t"] = added
        attempts = [a for a in p.get("attempts") or [] if not (isinstance(a, dict) and when(a.get("at")) > until)]
        if attempts:
            row["attempts"] = [short(a.get("try") or a.get("text") or a, 160) if isinstance(a, dict) else short(a, 160) for a in attempts[-4:]]
        if closure and closed <= until:
            row["closure"] = short(closure, 240)
        if p.get("basis"):
            row["basis"] = short(p["basis"], 200)
        records.append(row)
    for r in memory.get("records") or []:
        if not r.get("id") or not 0 < t_of(r) <= until:
            continue
        row = {"id": r["id"], "type": r.get("kind") or "record", "minute": minute(t_of(r)), "t": t_of(r), "new": t_of(r) > since,
               "by": r.get("by"), "text": short(r.get("text"))}
        for k in ("cause", "why", "design", "status", "after_measurement"):
            if r.get(k) not in (None, "", "None", []):
                row[k] = short(r[k], 240)
        records.append(row)
    for v in memory.get("reviews") or []:
        if 0 < t_of(v) <= until:
            records.append({"id": f"V{len([x for x in records if x['type'] == 'review']) + 1}", "type": "review", "minute": minute(t_of(v)),
                            "new": t_of(v) > since, "by": v.get("by") or "reviewer", "verdict": v.get("verdict"), "text": short(v.get("text"))})
    told = {}
    journal = explore / "journal.jsonl"
    if journal.is_file():
        for raw in journal.read_text(errors="replace").splitlines():
            try:
                e = json.loads(raw)
            except ValueError:
                continue
            if e.get("event") == "revision" and e.get("id") and 0 < t_of(e) <= until:
                told.setdefault(str(e["id"]), t_of(e))
    for rev in revisions:
        row = {"id": rev.get("id"), "type": "revision", "status": rev.get("status"), "file": rev.get("file"),
               "minute": minute(float(rev.get("t") or 0)), "new": False, "instruction": short(rev.get("instruction"), 600),
               "applies_when": short(rev.get("applies_when"), 300), "expected_behavior": short(rev.get("expected_behavior"), 300),
               "contradicting_observation": short(rev.get("contradicting_observation"), 300), "outcome": rev.get("outcome") or "not yet read",
               "agent_was_told_at_minute": minute(told.get(str(rev.get("id")), 0.0))}
        records.append(row)
    mains = [m for m in runs if is_main(m)]
    passing = [m["income"] for m in mains if m.get("gate") == 1 and m.get("income")]
    by_layer = {}
    for m in runs:
        if stock and m.get("engine") not in (None, stock):
            by_layer[m.get("layer") or "?"] = by_layer.get(m.get("layer") or "?", 0) + 1
    points = memory.get("points") or {}
    tested = {str(m.get("point")) for m in runs if stock and m.get("engine") not in (None, stock)}
    never = {}
    for pid, p in points.items():
        if p.get("status") == "open" and p.get("layer") != "config" and str(pid) not in tested:
            never[p.get("layer") or "?"] = never.get(p.get("layer") or "?", 0) + 1
    with_map = next((m for m in reversed(runs) if isinstance(m.get("map"), dict) and isinstance(m["map"].get("share"), dict)), None)
    losses = sorted(with_map["map"]["share"].items(), key=lambda kv: -float(kv[1] or 0))[:4] if with_map else []
    leaps = [{"design": pid, "parts": len(p["leap"].get("parts") or []), "done": sum(1 for part in p["leap"].get("parts") or [] if part.get("done"))}
             for pid, p in points.items() if isinstance(p.get("leap"), dict)]
    summary = {"minutes_into_the_engagement": minute(min(until, time.time()) if until != float("inf") else (t_of(runs[-1]) if runs else t0)),
               "main_benchmarks": len(mains), "new_main_benchmarks": sum(1 for m in mains if t_of(m) > since),
               "best_income": max(passing, default=None), "first_income": passing[0] if passing else None,
               "main_benchmarks_in_a_row_with_no_gain": unpaid_streak(mains),
               "stock_engine_runs": sum(1 for m in runs if stock and m.get("engine") == stock),
               "changed_engine_runs_by_layer": by_layer, "open_designs_never_run_on_a_changed_engine_by_layer": never,
               "largest_losses_in_the_newest_money_map": [{"loss": k, "share": round(float(v or 0), 3), "run": with_map.get("id")} for k, v in losses],
               "leaps": leaps,
               # Designs earlier engagements left open on this model: candidates the agent can take up (`explore catalog`).
               "catalog_candidates_not_taken_up": [f"{c.get('id')} [{c.get('layer')}] {c.get('title')}" + (f" (attacks {c['gap']})" if c.get("gap") else "")
                                                   for c in memory.get("catalog") or [] if not c.get("taken")],
               "designs": {s: sum(1 for p in (memory.get("points") or {}).values() if p.get("status") == s)
                           for s in sorted({str(p.get("status")) for p in (memory.get("points") or {}).values()})}}
    return {"summary": summary, "records": records, "began": t0, "loops": loop_numbers(memory, until)}


def loop_numbers(memory, until=None):
    """The three numbers the harness is judged by, at this moment of the engagement, and the loops they are read from
    (skills/serving-plan/loops.py: the design manager's own reading, so the learner and the agent see the same). The
    loop: how long from one new best to the next, and what it gained. The speedup: over the baseline now, and averaged
    over the time so far. The first proposal: how often the candidate the agent ranked or ran first set the new best."""
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "skills" / "serving-plan"))
        import loops
        m = loops.metrics(memory, bar=GAIN_BAR, until=None if until in (None, float("inf")) else until)
        return {**m, "summary": loops.summary(m), "table": loops.render(m)}
    except Exception as e:  # noqa: BLE001
        return {"summary": f"(the loops could not be read: {type(e).__name__}: {e})", "loops": [], "table": ""}


def before(ledger, rid, last=40):
    """Reconstruct the ledger state immediately preceding record `rid` for counterfactual decision replay
    (`evolver/streaming_rrsi.py`). Includes all earlier traffic runs, designs by title and layer only (excluding later
    status/closure), up to `last` preceding records, and `at_this_moment` (the planned run without its outcome, or the
    just-filed step/decision/failure) so control probes evaluate the agent's concrete plan under each version of the page.
    Returns None when `rid` has no timestamp."""
    at = next((r for r in ledger["records"] if str(r.get("id")) == str(rid)), None)
    if not at or not at.get("t"):
        return None
    moment = at.get("decided_t") or at["t"]
    earlier = [r for r in ledger["records"] if r.get("t") and r["t"] < moment and r["type"] not in ("revision", "design")]
    drop = ("new", "t", "main", "decided_t")
    runs = [{k: v for k, v in r.items() if k not in drop} for r in earlier if r["type"] == "run"]
    notes = [{k: v for k, v in r.items() if k not in drop} for r in earlier if r["type"] != "run"][-last:]
    designs = [{"id": r["id"], "title": r.get("title"), "layer": r.get("layer")} for r in ledger["records"]
               if r["type"] == "design" and not (r.get("t") and r["t"] >= moment)]            # a design added later was not on record yet
    passing = [r["income"] for r in runs if r.get("gate") == 1 and r.get("income")]
    if at["type"] == "run":
        plan = {"the_run_you_have_planned": {k: at[k] for k in ("kind", "point", "layer", "changed", "load", "seed", "window_s") if at.get(k) is not None}}
    elif at["type"] == "design":
        plan = {"the_design_you_have_just_added": {k: at[k] for k in ("id", "title", "layer", "basis") if at.get(k)}}
    else:
        plan = {"what_you_have_just_filed": {k: at[k] for k in ("type", "text", "cause", "design") if at.get(k)}}
    return {"minute": at.get("minute"), "best_income_so_far": max(passing, default=None), "runs": runs, "designs": designs, "records": notes,
            "at_this_moment": plan}


def now(ledger, last=40):
    """What the agent has on record at the ledger's end: the decision it is at. Built as `before` builds a past one,
    so that the two are read the same way: every traffic run, the designs by title and layer, the last other records."""
    drop = ("new", "t", "main", "decided_t")
    rows = [r for r in ledger["records"] if r["type"] != "revision"]
    runs = [{k: v for k, v in r.items() if k not in drop} for r in rows if r["type"] == "run"]
    notes = sorted((r for r in rows if r["type"] not in ("run", "design") and r.get("t")), key=lambda r: r["t"])[-last:]
    designs = [{"id": r["id"], "title": r.get("title"), "layer": r.get("layer")} for r in rows if r["type"] == "design"]
    passing = [r["income"] for r in runs if r.get("gate") == 1 and r.get("income")]
    return {"minute": ledger["summary"].get("minutes_into_the_engagement"), "best_income_so_far": max(passing, default=None), "runs": runs,
            "designs": designs, "records": [{k: v for k, v in r.items() if k not in drop} for r in notes]}


def present(explore, until, memory=None):
    """The decision the agent is at when a boundary's ledger ends, in its own words: the newest plan step, decision
    and question it filed, and what it last said it is doing (the journal's `now` and `work`). A list of lines for the
    analysts, newest kinds first; [] when it filed none. Nothing after `until`."""
    explore = Path(explore)
    memory = memory if memory is not None else read_json(explore / "memory.json", {})
    t0 = float(memory.get("began") or 0)
    minute = lambda t: f"+{round(max(0.0, t - t0) / 60)} min" if t and t0 else "?"
    out = []
    for kind, label in (("ask", "it asked"), ("step", "the step it filed"), ("decision", "the decision it recorded")):
        rows = [r for r in memory.get("records") or [] if r.get("kind") == kind and r.get("id") and 0 < t_of(r) <= until]
        if rows:
            r = max(rows, key=t_of)
            out.append(f"{label} ({r['id']}, {minute(t_of(r))}): {short(r.get('text'), 500)}")
    said = {}
    journal = explore / "journal.jsonl"
    if journal.is_file():
        for raw in journal.read_text(errors="replace").splitlines():
            try:
                e = json.loads(raw)
            except ValueError:
                continue
            if e.get("event") in ("now", "work") and 0 < t_of(e) <= until:
                said[e["event"]] = e
    if "now" in said:
        e = said["now"]
        out.append(f"what it said it is doing ({minute(t_of(e))}): {short(e.get('text'), 300)}" + (f" Then: {short(e.get('next'), 200)}" if e.get("next") else ""))
    if "work" in said:
        e = said["work"]
        what = short(e.get("try") or e.get("attempt") or e.get("why") or "", 300)
        out.append(f"the run it planned ({minute(t_of(e))}), under {e.get('design') or 'no design'}" + (f": {what}" if what else ""))
    return out


def ids(ledger):
    return {str(r["id"]) for r in ledger["records"] if r.get("id")}


def render(ledger):
    """The ledger as a page: the summary, then what is new since the last update, then the rest by kind."""
    def line(r):
        head = f"- **{r['id']}** [{r['type']}" + (f", +{r['minute']} min" if r.get("minute") is not None else "") + "]"
        rest = {k: v for k, v in r.items() if k not in ("id", "type", "minute", "new", "t", "decided_t") and v not in (None, "", [], {})}
        return head + " " + "; ".join(f"{k}: {v}" for k, v in rest.items())
    out = ["# The evidence ledger", "", "Every record is cited by its id. Nothing here comes from the final grader.", "",
           "## Where the engagement stands", ""] + [f"- {k}: {v}" for k, v in ledger["summary"].items()] + [""]
    numbers = ledger.get("loops") or {}
    if numbers.get("table"):
        out += ["## The loops so far, and the three numbers the harness is judged by", "",
                "A loop runs from one new best to the next: what binds -> candidates in the agent's order -> a micro-benchmark of the first -> "
                "build and verify on traffic. Each pass in a loop is one candidate run; the first proposal is the candidate the agent ranked "
                "first (`explore rank`) or, where it ranked none, ran first.", "", "```", numbers["table"], "```", ""]
    new = [r for r in ledger["records"] if r.get("new")]
    out += [f"## New since the last update ({len(new)} records)", ""] + [line(r) for r in new] + [""]
    for kind, title in (("run", "Traffic runs"), ("design", "Designs"), ("revision", "S800 revisions of this engagement"),
                        ("fail", "Failures"), ("decision", "Decisions"), ("review", "Reviews")):
        rows = [r for r in ledger["records"] if r["type"] == kind]
        if rows:
            out += [f"## {title} ({len(rows)})", ""] + [line(r) for r in rows] + [""]
    rest = [r for r in ledger["records"] if r["type"] not in ("run", "design", "revision", "fail", "decision", "review") and not r.get("new")]
    if rest:
        out += [f"## Earlier records ({len(rest)}: facts, ideas, steps, code, reports)", ""] + [line(r) for r in rest[-160:]] + [""]
    return "\n".join(out) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--explore", required=True)
    ap.add_argument("--until", type=float)
    ap.add_argument("--since", type=float, default=0.0)
    ap.add_argument("--out")
    a = ap.parse_args()
    ledger = build(a.explore, a.until, a.since)
    if a.out:
        Path(a.out).mkdir(parents=True, exist_ok=True)
        (Path(a.out) / "evidence.json").write_text(json.dumps(ledger, indent=1, default=str) + "\n")
        (Path(a.out) / "evidence.md").write_text(render(ledger))
    print(f"{len(ledger['records'])} records, {ledger['summary']['main_benchmarks']} main benchmarks")


if __name__ == "__main__":
    sys.exit(main())
