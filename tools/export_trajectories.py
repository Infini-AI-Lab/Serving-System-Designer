#!/usr/bin/env python3
"""Export agent trajectories from runs/ into a HuggingFace-shaped tree.

    <date>/<run_id>/description.json   result, spend, agent, task, metadata
    <date>/<run_id>/trajectory.jsonl   one event per line: reasoning, message, tool_call, tool_result

The trajectory is normalised rather than raw: the harness writes several overlapping logs, and a raw
copy carries duplicated system reminders and injected attachments that say more about the harness than
about the agent. Each line here is one thing the agent thought, said, called, or got back -- untruncated,
so the file is a faithful record and not a preview.

    python3 tools/export_trajectories.py <out_dir> [run_id ...]
"""
import json
import re
import sys
from pathlib import Path

RUNS = Path(__file__).resolve().parent.parent / "runs"
COST = re.compile(r"session ended: \w+, turns (\d+), cost \$([0-9.]+)")
# Reasoning is not uniformly named: Anthropic models emit `thinking`, other providers `reasoning` or
# `reasoning_content`, some redact it, and a non-reasoning model emits none. All are normalised to "reasoning".
THINK_TYPES = ("thinking", "reasoning", "redacted_thinking")


def transcript_files(run: Path):
    """(label, path) for the main session and its subagents. The same layout the console reads."""
    root = run / "files" / "agent-logs"
    out = []
    if not root.is_dir():
        return out
    for main in sorted(root.glob("*/projects/*/*.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True):
        out.append(("main", main))
        for sub in sorted((main.parent / main.stem / "subagents").glob("*.jsonl")):
            out.append((f"subagent:{sub.stem.replace('agent-', '')[:12]}", sub))
    if not out:                                    # harnesses that write a single flat transcript
        flat = root / "transcript.jsonl"
        if flat.is_file():
            out.append(("main", flat))
    return out


def events(run: Path):
    for label, path in transcript_files(run):
        try:
            lines = path.read_text(errors="replace").splitlines()
        except OSError:
            continue
        for lineno, line in enumerate(lines):
            if not line.strip():
                continue
            try:
                d = json.loads(line)
            except ValueError:
                continue
            base = {"agent": label, "seq": lineno, "t": d.get("timestamp"),
                    "sidechain": bool(d.get("isSidechain"))}
            if d.get("type") == "system" and d.get("subtype") == "compact_boundary":
                yield dict(base, kind="compaction")
                continue
            message = d.get("message") or {}
            content = message.get("content")
            if isinstance(content, str):
                content = [{"type": "text", "text": content}]
            if not isinstance(content, list):
                continue
            for b in content:
                if not isinstance(b, dict):
                    continue
                btype = b.get("type")
                if btype in THINK_TYPES:
                    text = next((b[k] for k in ("thinking", "reasoning", "reasoning_content", "text")
                                 if isinstance(b.get(k), str) and b[k].strip()), "")
                    yield dict(base, kind="reasoning", text=text,
                               redacted=btype == "redacted_thinking")
                elif btype == "text":
                    if (b.get("text") or "").strip():
                        yield dict(base, kind="message", role=message.get("role"), text=b["text"])
                elif btype == "tool_use":
                    yield dict(base, kind="tool_call", name=b.get("name"),
                               id=b.get("id"), input=b.get("input"))
                elif btype == "tool_result":
                    c = b.get("content")
                    yield dict(base, kind="tool_result", id=b.get("tool_use_id"),
                               error=bool(b.get("is_error")),
                               text=c if isinstance(c, str) else json.dumps(c, default=str))


def spend(run: Path):
    """Agent spend, from the harness's own per-session accounting. activity.log and harness.log
    duplicate each other, so the first that parses wins."""
    for log in sorted((run / "files" / "agent-logs").glob("*.log")):
        try:
            hits = COST.findall(log.read_text(errors="replace"))
        except OSError:
            continue
        if hits:
            return {"agent_usd": round(sum(float(c) for _, c in hits), 4),
                    "turns": sum(int(t) for t, _ in hits), "sessions": len(hits)}
    return {"agent_usd": None, "turns": None, "sessions": 0}


def describe(run: Path, rec: dict, counts: dict):
    acc = rec.get("acceptance") or {}
    cfg = rec.get("agent_config") or {}
    started, ended = rec.get("started_at"), rec.get("ended_at")
    traffic = acc.get("traffic") or {}
    return {
        "run_id": rec.get("run_id", run.name),
        "agent": {"harness": rec.get("agent"), "model": cfg.get("model"),
                  "base_url": cfg.get("base_url"), "effort": cfg.get("effort"),
                  "claude_code_version": cfg.get("version")},
        "task": {"env": rec.get("env"), "task": rec.get("task"),
                 "budget_minutes": round((rec.get("budget_s") or 0) / 60, 1),
                 "acceptance_mode": rec.get("accept")},
        "result": {"reward": acc.get("reward"), "gates": acc.get("gates"),
                   "traffic_summary": traffic.get("summary"),
                   "traffic_metrics": traffic.get("metrics"),
                   "tests": {k: {"gate": v.get("gate"), "summary": v.get("summary")}
                             for k, v in (acc.get("tests") or {}).items()}},
        "spend": spend(run),
        "run": {"phase": rec.get("phase"), "stop_reason": rec.get("stop_reason"),
                "started_at": started, "ended_at": ended,
                "wall_minutes": round((ended - started) / 60, 1) if started and ended else None,
                "preemption_recoveries": len(rec.get("resumes") or [])},
        "trajectory": counts,
    }


def _run_date(rid, rec):
    m = re.search(r"(20\d\d)(\d\d)(\d\d)-\d{6}$", rid)
    if m:
        return f"{m.group(1)}-{m.group(2)}-{m.group(3)}"
    if re.match(r"^20\d{6}\b", rid):
        return f"{rid[0:4]}-{rid[4:6]}-{rid[6:8]}"
    started = rec.get("started_at")
    if started:
        import time
        return time.strftime("%Y-%m-%d", time.gmtime(float(started)))
    return "unknown-date"


def main():
    import argparse
    ap = argparse.ArgumentParser(description="Export run trajectories and metadata into date-grouped folders.")
    ap.add_argument("out", help="Output directory")
    ap.add_argument("runs", nargs="*", help="Optional run IDs to export (default: all)")
    args = ap.parse_args()
    out = Path(args.out)
    wanted = set(args.runs)
    out.mkdir(parents=True, exist_ok=True)
    total = 0
    seen_ids = set()
    candidates = list(sorted(RUNS.glob("*/run.json"))) + list(sorted((RUNS / "archive").glob("*/run.json")))
    for rj in candidates:
        run = rj.parent
        rec = json.loads(rj.read_text())
        rid = rec.get("run_id", run.name)
        if rid in seen_ids or (wanted and rid not in wanted):
            continue
        seen_ids.add(rid)
        dest = out / _run_date(rid, rec) / rid
        dest.mkdir(parents=True, exist_ok=True)

        counts = {"events": 0, "reasoning": 0, "message": 0, "tool_call": 0,
                  "tool_result": 0, "compaction": 0, "subagents": 0}
        agents = set()
        with (dest / "trajectory.jsonl").open("w") as fh:
            for e in events(run):
                fh.write(json.dumps(e, default=str) + "\n")
                counts["events"] += 1
                counts[e["kind"]] = counts.get(e["kind"], 0) + 1
                agents.add(e["agent"])
        counts["subagents"] = len([a for a in agents if a != "main"])
        (dest / "description.json").write_text(json.dumps(describe(run, rec, counts), indent=2))
        size = (dest / "trajectory.jsonl").stat().st_size
        total += size
        print(f"  {rid[:44]:44s} {counts['events']:6d} events  {size/1e6:6.1f} MB  "
              f"reward={str((rec.get('acceptance') or {}).get('reward')):8s}")
    print(f"\ntotal trajectory bytes: {total/1e6:.0f} MB")


if __name__ == "__main__":
    main()
