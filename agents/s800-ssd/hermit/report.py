#!/usr/bin/env python3
"""What the streaming adaptation did in one engagement, and what it cost: the numbers of the ablation.

    python3 agents/s800-ssd/hermit/report.py --run runs/<id> [--run runs/<id> ...] [--json]
    python3 agents/s800-ssd/hermit/report.py --stream DIR --explore DIR          a replay, or a run's parts by hand

The ablation is two engagements matched on task, hardware, actor model, initial S800 and final evaluator: one with
`hermit_stream=false` (S800 as it is for the whole run) and one with it on (run_comparison.py's `s800-frozen-*` and
`s800-adapt-*` arms). The adaptive arm pays for its learner out of its own run: the learner's sessions share the
agent's model account, and nothing is paused or added to the budget. For each run this prints

  the result     the final score and whether it is valid (acceptance's reward and gates, from run.json)
  the three numbers  what the harness is judged by, and what its self-improvement is to raise (skills/serving-plan/
                 loops.py, read from the design manager's record, so a frozen run has them too): the loop (how long
                 from one new best to the next, and what it gained), the speedup over the baseline (reached by each
                 two-hour mark, at the end, and averaged over the time: the accumulated speedup), and the first
                 proposal (how often the candidate the agent ranked or ran first set the new best)
  the search     the best valid development result against elapsed time (the design manager's passing main benchmarks)
  the budget     the wall time from start to end (one GPU allocated throughout)
  the controller every update: what opened it, the review it gave the agent and how soon, its result, the time of each stage, the learner's tokens and cost; and
                 how much of each update fell where no traffic run was in flight (the GPU was not measuring then; the
                 agent, which is never paused, was working either way)
  the revisions  proposed, deployed, rolled back; for each one, when the agent was told (the design manager's journal)
                 and what the learner later read the agent do with it
  the accounts   where the GPU's and the agent's time went over the whole engagement, by class of run, and the losses in
                 minutes (accounts.py): the same count for a frozen run and an adaptive one, so the two compare on it;
                 and each intervention of a self-improving step with the loss's rate before it and after
  the agent's share  what the stream took from the agent: the notices put into its context (how many, how many words),
                 the CPU its sessions used at the lowest priority, where the account's usage meter stood, and whether
                 the stream gave way (yielding.py). The agent is never paused and no call of its waits on the stream

It reads records only: no model, no GPU. A frozen run has no controller rows.
"""
import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evidence  # noqa: E402


def lines_of(path):
    out = []
    if Path(path).is_file():
        for raw in Path(path).read_text(errors="replace").splitlines():
            try:
                out.append(json.loads(raw))
            except ValueError:
                continue
    return out


def report(stream, explore, run=None):
    stream, explore = Path(stream) if stream else None, Path(explore)
    memory = evidence.read_json(explore / "memory.json", {})
    began = float(memory.get("began") or 0)
    mains = evidence.main_benchmarks(memory)
    # Track best-over-time on the baseline's own seed and window duration so cross-seed hedge runs do not skew the curve.
    best, curve, elsewhere = None, [], {}
    home = (mains[0].get("seed"), mains[0].get("window_s")) if mains else None
    for m in mains:
        if m.get("gate") != 1 or not m.get("income"):
            continue
        if (m.get("seed"), m.get("window_s")) != home:
            where = f"seed {m.get('seed')}" + ("" if m.get("window_s") == home[1] else f" in a {float(m.get('window_s') or 0):.0f} s window")
            elsewhere[where] = max(elsewhere.get(where, 0), m["income"])
        elif best is None or m["income"] > best:
            best = m["income"]
            curve.append({"minute": round((float(m["t"]) - began) / 60), "run": m.get("id"), "income": best})
    spans = [(float(m.get("t_start") or float(m["t"]) - float(m.get("window_s") or 0)), float(m.get("t_end") or m["t"]))
             for m in memory.get("measurements") or [] if m.get("t")]
    updates = [u for u in lines_of(stream / "updates.jsonl") if u.get("result") != "ended"] if stream else []
    revisions = evidence.read_json(stream / "revisions.json", []) if stream and (stream / "revisions.json").is_file() else []
    told, notices, words = {}, 0, 0
    for e in lines_of(explore / "journal.jsonl"):
        if e.get("event") == "revision" and e.get("id"):
            told.setdefault(f"{e['id']}:{e.get('status')}", float(e.get("t") or 0))
        if e.get("event") in ("revision", "revision_shown") and e.get("by") == "stream":
            notices, words = notices + 1, words + int(e.get("words") or 0)
    account = evidence.read_json(stream / "account.json", {}) if stream and (stream / "account.json").is_file() else {}
    yielded = evidence.read_json(stream / "yielded.json", {}) if stream and (stream / "yielded.json").is_file() else {}
    rows, cost, tokens, total = [], 0.0, 0, 0.0
    for u in updates:
        t0, took = float(u.get("t") or 0), float((u.get("timings") or {}).get("total_s") or 0)
        busy = sum(max(0.0, min(t0 + took, b) - max(t0, a)) for a, b in spans)
        usage = u.get("usage") or []
        c = sum(float(x.get("cost_usd") or 0) for x in usage)
        n = sum(int(x.get("input_tokens") or 0) + int(x.get("output_tokens") or 0) for x in usage)
        cost, tokens, total = cost + c, tokens + n, total + took
        rows.append({"step": u.get("step"), "boundary": u.get("boundary"), "minute": round((t0 - began) / 60) if began and 0 < t0 - began < 172800 else None,      # None in a replay: the update ran later
                     "opened_by": u.get("trigger"), "result": u.get("result"), "reason": u.get("reason"), "revision": u.get("revision"),
                     **{k: (u.get("timings") or {}).get(k) for k in ("analysis_s", "proposal_s", "replay_s", "critic_s", "check_s", "total_s")},
                     "no_traffic_run_in_flight_s": round(max(0.0, took - busy), 1), "learner_calls": sum(int(x.get("calls") or 0) for x in usage),
                     "learner_tokens": n, "learner_cost_usd": round(c, 2), "review": (u.get("review") or {}).get("id"),
                     "review_verdict": (u.get("review") or {}).get("verdict"), "review_told_s": (u.get("timings") or {}).get("review_told_s")})
    revs = []
    for r in revisions:
        at = told.get(f"{r.get('id')}:deployed_unvalidated")
        revs.append({"id": r.get("id"), "after": r.get("boundary"), "opened_by": r.get("trigger"), "file": ", ".join(r.get("files") or [str(r.get("file"))]), "kind": r.get("kind") or "revision",
                     "words_added": r.get("words_added"),
                     "status": r.get("status"), "adapter": r.get("adapter"), "summary": r.get("summary"), "evidence_ids": r.get("evidence_ids"),
                     "agent_told_after_s": round(at - float(r.get("t") or 0), 1) if at else None,
                     "read": [o.get("outcome") for o in r.get("outcomes") or []], "last_read": r.get("outcome"), "defect": r.get("defect")})
    out = {"search": {"main_benchmarks": len(mains), "best_valid_income": best, "best_over_time": curve, "seed": home[0] if home else None, "other_seeds": elsewhere},
           "controller": {"updates": len(rows), "reviews": sum(1 for r in rows if r["review"]), "deployed": sum(1 for r in rows if r["result"] == "deployed"),
                          "extended": sum(1 for r in rows if r["result"] == "extended"),
                          "reminded": sum(1 for r in rows if r["result"] == "reminded"),
                          "rolled_back": sum(1 for r in rows if r["result"] == "rolled_back"),
                          "skipped": sum(1 for r in rows if r["result"] == "skipped"), "learner_wall_min": round(total / 60, 1),
                          "learner_tokens": tokens, "learner_cost_usd": round(cost, 2),
                          "no_traffic_run_in_flight_min": round(sum(r["no_traffic_run_in_flight_s"] for r in rows) / 60, 1), "rows": rows},
           "revisions": revs,
           "agents_share": {"notices": notices, "notice_words": words, "agent_waited_s": 0,
                            "learner_cpu_s": round(sum(float((u.get("timings") or {}).get("cpu_s") or 0) for u in updates), 1),
                            "gave_way_before": sum(1 for u in updates if str(u.get("reason") or "").startswith("gave way")),
                            "account_meter": account.get("utilization"), "account_window": account.get("window"),
                            "ended_for_the_agent": yielded.get("why")}}
    out["loops"] = evidence.loop_numbers(memory)
    try:
        import accounts
        import trajectory
        logs = Path(run) / "files" / "agent-logs" if run else (stream.parent if stream else None)
        calls = trajectory.calls(logs) if logs else []
        last = max([float(m.get("t") or 0) for m in memory.get("measurements") or []] + [float(c["end"] or c["t"]) for c in calls] + [0.0])
        import builder
        working = trajectory.helpers(str(logs), extra=builder.spans(stream, last or None) if stream else ()) if logs else ()
        whole = accounts.account(memory, calls, 0.0, last or None, working=working)
        out["accounts"] = {"minutes": whole["now"]["minutes"], "classes": whole["now"]["classes"], "idle_min": whole["now"]["idle_min"],
                           "blocked_min": whole["now"]["blocked_min"], "blocked_alone_min": whole["now"]["blocked_alone_min"],
                           "wait_min": whole["now"].get("wait_min"), "unbuilt_min": whole["now"].get("unbuilt_min"),
                           "losses": {x["key"]: x["minutes"] for x in whole["losses"]}, "candidates": whole["candidates"], "spread": whole["spread"]}
    except Exception as e:  # noqa: BLE001
        out["accounts"] = {"error": f"{type(e).__name__}: {e}"}
    out["interventions"] = (evidence.read_json(stream / "interventions.json", []) or []) if stream and (stream / "interventions.json").is_file() else []
    built = (evidence.read_json(stream / "builders.json", []) or []) if stream and (stream / "builders.json").is_file() else []
    out["builders"] = [{**{k: b.get(k) for k in ("design", "by", "status", "minutes", "cost_usd", "stopped", "why")},
                        "at_min": round((float(b["t"]) - began) / 60) if b.get("t") and began else None} for b in built]
    if run:
        record = evidence.read_json(Path(run) / "run.json", {})
        accept = record.get("acceptance") or {}
        gates = accept.get("gates") or {}
        out["result"] = {"run": Path(run).name, "tag": record.get("tag"), "final_score": accept.get("reward"),
                         "valid": bool(gates) and all(v == 1 for v in gates.values()), "gates_failed": sorted(k for k, v in gates.items() if v != 1),
                         "stream": (record.get("agent_config") or {}).get("hermit_stream")}
        if record.get("started_at") and record.get("ended_at"):
            out["budget"] = {"wall_h": round((float(record["ended_at"]) - float(record["started_at"])) / 3600, 2),
                             "budget_h": round(float(record.get("budget_s") or 0) / 3600, 2)}
    return out


def page(r):
    out = []
    if r.get("result"):
        x = r["result"]
        out += [f"# {x['run']}", "", f"- stream: {'on' if x.get('stream') else 'off (frozen S800)'}; run kind: {x.get('tag')}",
                f"- final score: {x.get('final_score')} ({'valid' if x.get('valid') else 'not valid: ' + ', '.join(x.get('gates_failed') or ['no acceptance'])})"]
        if r.get("budget"):
            out.append(f"- wall time: {r['budget']['wall_h']} h of a {r['budget']['budget_h']} h budget")
        out.append("")
    s, c = r["search"], r["controller"]
    n = r.get("loops") or {}
    if n.get("table"):
        lp, sp, fp = n["loop"], n["speedup"], n["first_proposal"]
        f = lambda x, unit="": "-" if x is None else f"{x:.2f}x" if unit == "x" else f"{x:g}{unit}"
        out += ["## The three numbers", "",
                "| | |", "|---|---|",
                f"| the loop | {lp['closed']} improvements in {lp['passes']} candidate runs; {f(lp['minutes_median'], ' min')} a loop (median), "
                f"{f(lp['speedup_mean'], 'x')} a loop, {f(lp['passes_per_improvement'])} runs an improvement |",
                f"| the speedup | {f(sp['final'], 'x')} over the baseline at the end; {f(sp['accumulated'], 'x')} averaged over the time (accumulated); by "
                + (", ".join(f"{int(k) // 60} h {v:.2f}x" for k, v in (sp.get('at_min') or {}).items()) or "no two-hour mark yet") + " |",
                f"| the first proposal | worked in {fp['worked']} of {fp['of']} loops ({'-' if fp['rate'] is None else format(fp['rate'], '.0%')}); on a changed engine "
                f"{fp['engine_worked']} of {fp['engine_of']}; {fp['ranked']} ranked by the agent, {fp['caught_at_micro_benchmark']} misses caught at a micro-benchmark |",
                *([f"| the discoveries | {(n.get('discoveries') or {}).get('made', 0)} made (designs no card held that paid), "
                   f"{(n.get('discoveries') or {}).get('written_up', 0)} written up |"]
                  if (n.get("discoveries") or {}).get("made") or os.environ.get("S800_DISCOVERIES", "1") != "0" else []),
                "", "```", n["table"], "```", ""]
    out += ["## The search", "", f"{s['main_benchmarks']} main benchmarks; best valid development result {s['best_valid_income']} on the search's own seed ({s.get('seed')})"
            + ("; on other traffic, not comparable with it: " + ", ".join(f"{k} {v}" for k, v in s["other_seeds"].items()) if s.get("other_seeds") else "") + ".", "",
            "| minute | run | best so far |", "|---|---|---|"] + [f"| {p['minute']} | {p['run']} | {p['income']} |" for p in s["best_over_time"]] + [""]
    out += ["## The controller", "", f"{c['updates']} updates: {c['reviews']} reviews given to the agent, {c['deployed']} revisions deployed, {c.get('extended', 0)} examples added, {c['reminded']} reminders, {c['rolled_back']} rolled back, {c['skipped']} skipped. "
            f"Learner time {c['learner_wall_min']} min beside the agent ({c['no_traffic_run_in_flight_min']} min of it with no traffic run in flight); "
            f"{c['learner_tokens']:,} tokens, ${c['learner_cost_usd']} at API prices.", ""]
    if c["rows"]:
        out += ["| step | boundary | min | opened by | review (told after s) | result | analysis s | proposal s | replay s | critic s | total s | reason |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        out += [f"| {x['step']} | {x['boundary']} | {x['minute']} | {x['opened_by']} | {(str(x['review']) + ' ' + str(x['review_verdict'] or 'finding') + ' (' + str(x['review_told_s']) + ')') if x['review'] else 'none'} | {x['result']} | {x['analysis_s']} | {x['proposal_s']} | {x['replay_s']} | {x['critic_s']} | "
                f"{x['total_s']} | {' '.join(str(x['reason'] or '').split())[:160].replace('|', '/')} |" for x in c["rows"]] + [""]
    a = r["agents_share"]
    out += ["## What it took from the agent", "",
            f"- The agent waited {a['agent_waited_s']} s: it is never paused and no call of its waits on the stream.",
            f"- Its context got {a['notices']} notice(s), {a['notice_words']} words in all (about {round(a['notice_words'] * 1.4):,} tokens); "
            "a notice holds the changed text, so none asked for a page to be read again.",
            f"- The learner's sessions used {a['learner_cpu_s']} CPU-seconds, at the lowest priority, and no GPU.",
            "- The account: " + (f"at {a['account_meter']:.0%} of its {str(a['account_window']).replace('_', '-')} window at the learner's last session"
                                 if isinstance(a.get("account_meter"), (int, float)) else "no usage meter was reported (a key, not a subscription)")
            + (f"; {a['gave_way_before']} update(s) gave way to the agent" if a["gave_way_before"] else "")
            + (f"; the stream ended for the agent: {a['ended_for_the_agent']}" if a.get("ended_for_the_agent") else "") + ".", ""]
    out += ["## The revisions", ""]
    if r["revisions"]:
        out += ["Deployed after review, unmeasured. `read` is what the learner later saw the agent do with each.", "",
                "| id | kind | after | files | words | status | agent told after | read | what changed |", "|---|---|---|---|---|---|---|---|---|"]
        out += [f"| {x['id']} | {x.get('kind', 'revision')} | {x['after']} | `{x['file']}` | +{x['words_added']} | {x['status']} | "
                f"{str(x['agent_told_after_s']) + ' s' if x['agent_told_after_s'] is not None else 'not recorded'} | {', '.join(x['read']) or 'not read'} | "
                f"{' '.join(str(x['summary'] or '').split())[:200].replace('|', '/')} |" for x in r["revisions"]]
    else:
        out.append("None.")
    a = r.get("accounts") or {}
    if a.get("classes"):
        out += ["", f"## The accounts of the whole engagement ({a['minutes']:.0f} min)", "", "| class of run | runs | GPU min | new bests |", "|---|---|---|---|"]
        out += [f"| {k} | {c['runs']} | {c['minutes']:.0f} | {c['bests']} |" for k, c in a["classes"].items()]
        out += ["", f"No traffic run in flight: {a['idle_min']:.0f} min. The agent in single calls of five minutes or more: {a['blocked_min']:.0f} min "
                    f"({a['blocked_alone_min']:.0f} with nothing being built); in foreground waits {a.get('wait_min') or 0:.0f} min, "
                    f"{a.get('unbuilt_min') or 0:.0f} of them with no subagent or builder working. Engine candidates on traffic: {a['candidates']['run']}, {a['candidates']['paid']} set a new best.",
                "", "Losses, in minutes: " + (", ".join(f"{k} {v:.0f}" for k, v in a["losses"].items()) or "none") + "."]
    if r.get("interventions"):
        out += ["", "## Interventions (a loss's minutes an hour, before and after)", "", "| id | loss | level | at | before | after | reading | told as | change |", "|---|---|---|---|---|---|---|---|---|"]
        out += [f"| {i.get('id')} | {i.get('key')} | {'words' if i.get('level') == 1 else 'a builder' if i.get('builder') else 'reviewer'} | {i.get('boundary')} | {i.get('baseline')} | "
                f"{i.get('after') if i.get('after') is not None else '-'} | {i.get('status')} | {i.get('review') or '-'} | {i.get('revision') or i.get('builder') or '-'} |" for i in r["interventions"]]
    if r.get("builders"):
        out += ["", "## Builders the self-improving process started (the agent was waiting with nobody building)", "",
                "| design | builder | started at | minutes | cost | ended as |", "|---|---|---|---|---|---|"]
        out += [f"| {b.get('design')} | {b.get('by')} | {b.get('at_min', '-')} min | {b.get('minutes', '-')} | ${float(b.get('cost_usd') or 0):.2f} | "
                f"{b.get('status')}{' (' + str(b['stopped']) + ')' if b.get('stopped') else ''} |" for b in r["builders"]]
    return "\n".join(out) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", action="append", default=[])
    ap.add_argument("--stream")
    ap.add_argument("--explore")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    reports = [report(Path(run) / "files" / "agent-logs" / "hermit", Path(run) / "files" / "workspace" / "explore", run) for run in a.run]
    if a.explore:
        reports.append(report(a.stream, a.explore))
    if not reports:
        ap.error("give --run, or --stream and --explore")
    print(json.dumps(reports, indent=1, default=str) if a.json else "\n".join(page(r) for r in reports))


if __name__ == "__main__":
    sys.exit(main())
