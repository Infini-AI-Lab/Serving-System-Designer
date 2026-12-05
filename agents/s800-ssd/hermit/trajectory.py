#!/usr/bin/env python3
"""What the agent did with its time, from its CLI's own session log: the trajectory a self-improving step reviews.

    python3 agents/s800-ssd/hermit/trajectory.py --logs /agent-logs [--explore /workspace/explore] [--since T] [--json]

The design manager's ledger says what was measured and decided. It does not say where the hours went: how long the
agent sat in a wait, which commands it typed again and again, when it last changed the engine, whether anything was
built while the GPU ran traffic. A review that is to cut the cost of the work, or to say where the budget goes, needs
those (BoxBox, arXiv:2611.09218: "execution failures, repeated work, and successful patterns that could be automated
or reused"). They are in the CLI's session log, which holds every tool call with the time it was made and the time its
result came back.

    calls(logs)                  every tool call of the main agent: {t, end, s, tool, text, error}
    digest(calls, memory, ...)   the numbers below, as a dict
    render(digest)               the same as a page (trajectory.md in a self-improving step's material)
    uses(calls, names, since)    how often each command was run since a time, and how often it failed

The digest: tool calls, engine edits, subagents started and minutes blocked in one call, hour by hour; the commands by
family with their count and their time; sequences of three families that came three times or more (what a tool could
do in one call); the longest single calls; the runs filed, by kind, with the gain of each. A CLI whose log is not
there (another driver) gives an empty digest, and the review works from the ledger alone.
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import sys
import time
from datetime import datetime
from pathlib import Path

BLOCKED_S = 300             # one tool call that lasts this long is time the agent sat in it
WAITS = ("wait-for", "sleep", "explore watch", "explore gpu --wait", "tail -f")
ENGINE = ("/ref/sglang", "/workspace/wt/", "/workspace/patches")
WRITES = re.compile(r"(\bgit apply\b|\bpatch -p|\bsed -i\b|>\s*\S*(/ref/sglang|/workspace/wt/)|\bcat\s*>\s*\S+\.(py|rs|cu|cpp|h)\b|apply_patch)")
WRAPPERS = ("timeout", "nice", "env", "time", "sudo", "exec", "nohup", "setsid", "until", "while", "do", "if", "then", "for")
TRIVIAL = ("cd", "echo", "export", "set", "source", "date", "true", "X", "done", "fi", "printf", "wait")
SUB = ("explore", "sweep", "roofline", "simulate", "refs", "prsearch", "git", "docker", "cargo", "pip", "uv")


def stamp(text):
    try:
        return datetime.fromisoformat(str(text).replace("Z", "+00:00")).timestamp()
    except ValueError:
        return 0.0


def session_logs(logs):
    """The main agent's session logs under a CLI's log directory, oldest first (a subagent's are in a folder of its own).
    Claude Code's; a Codex engagement's are its main threads' rollout files (codex_logs)."""
    root = Path(logs)
    found = [p for p in root.glob("claude/projects/*/*.jsonl")] + [p for p in root.glob("projects/*/*.jsonl")]
    return sorted(found, key=lambda p: p.stat().st_mtime) or codex_logs(logs)[0]


def codex_logs(logs):
    """A Codex CLI's session logs under its home: (the main agent's, its subagents'), oldest first. Every thread has a
    rollout file whose first line says what it is: a subagent's names its parent."""
    root = Path(logs)
    main, subs = [], []
    paths = {*root.glob("codex/sessions/*/*/*/rollout-*.jsonl"), *root.glob("sessions/*/*/*/rollout-*.jsonl")}
    for path in sorted(paths, key=lambda p: p.stat().st_mtime):
        try:
            with open(path, errors="replace") as f:
                meta = json.loads(f.readline()).get("payload")
        except (OSError, ValueError, AttributeError):
            continue
        if not isinstance(meta, dict):
            continue
        (subs if meta.get("thread_source") == "subagent" or meta.get("parent_thread_id") else main).append(path)
    return main, subs


CODEX_CMD = re.compile(r'\b(?:cmd|command)\s*:\s*("(?:[^"\\]|\\.)*")')
CODEX_PAIR = re.compile(r'\[\s*"[^"\\]*"\s*,\s*("(?:[^"\\]|\\.)*")\s*\]')
CODEX_SHELL = ("shell", "exec_command", "shell_command", "local_shell", "container.exec", "unified_exec")
CODEX_FAILED = re.compile(r"exited with code [1-9]|exit code:? [1-9]|\"exit_code\":\s*[1-9]|Script failed|Script error", re.I)
PATCH_FILE = re.compile(r"^\*\*\* (?:Update|Add|Delete) File: (\S+)", re.M)


def codex_call(payload):
    """One tool call of a Codex thread in the shape of Claude Code's: (tool, text, file). A shell command is `Bash`, a
    patch `Edit`, a started subagent `Agent`; Codex's script tool (`exec`) is the shell commands it runs."""
    kind, name = payload.get("type"), str(payload.get("name") or payload.get("type") or "")
    raw = payload.get("input") if kind == "custom_tool_call" else payload.get("arguments")
    raw = raw if isinstance(raw, str) else json.dumps(raw if raw is not None else payload.get("action") or {})
    try:
        given = json.loads(raw)
    except ValueError:
        given = {}
    given = given if isinstance(given, dict) else {}
    if name == "apply_patch" or "*** Begin Patch" in raw:
        found = PATCH_FILE.search(raw.replace("\\n", "\n"))
        return "Edit", " ".join(raw.split())[:600], found.group(1) if found else None
    if name in CODEX_SHELL or kind == "local_shell_call":
        command = given.get("command") or given.get("cmd") or (payload.get("action") or {}).get("command") or raw
        if isinstance(command, list):
            command = command[-1] if len(command) >= 3 and command[1] in ("-lc", "-c") else " ".join(str(x) for x in command)
        return "Bash", " ".join(str(command).split())[:600], None
    if name == "exec":
        commands = []
        for quoted in CODEX_CMD.findall(raw):
            try:
                commands.append(json.loads(quoted))
            except ValueError:
                commands.append(quoted.strip('"'))
        if not commands:                      # a script that runs a list of [label, command] pairs
            for quoted in CODEX_PAIR.findall(raw):
                try:
                    commands.append(json.loads(quoted))
                except ValueError:
                    commands.append(quoted.strip('"'))
        if commands:
            return "Bash", " ".join("; ".join(commands).split())[:600], None
        return "exec", " ".join(raw.split())[:600], None
    if name == "spawn_agent":
        return "Agent", str(given.get("agent_type") or given.get("task_name") or "subagent"), None
    return name, " ".join(raw.split())[:300], None


def codex_calls(paths):
    """Every tool call of a Codex main agent, from its rollout files. A resumed thread's file repeats what came before:
    a call is counted once, by its id."""
    out, open_calls, seen = [], {}, set()
    for path in paths:
        try:
            lines = path.read_text(errors="replace").splitlines()
        except OSError:
            continue
        for line in lines:
            try:
                e = json.loads(line)
            except ValueError:
                continue
            payload = e.get("payload") if isinstance(e, dict) else None
            if not isinstance(payload, dict) or e.get("type") != "response_item":
                continue
            kind, key, t = payload.get("type"), payload.get("call_id") or payload.get("id"), stamp(e.get("timestamp"))
            if kind in ("function_call", "custom_tool_call", "local_shell_call"):
                if key in seen:
                    continue
                seen.add(key)
                tool, text, file = codex_call(payload)
                row = {"t": t, "end": None, "s": None, "tool": tool, "text": text, "error": False, "file": file, "background": False}
                open_calls[key] = row
                out.append(row)
            elif kind in ("function_call_output", "custom_tool_call_output", "local_shell_call_output") and key in open_calls:
                row = open_calls.pop(key)
                said = payload.get("output")
                said = said if isinstance(said, str) else json.dumps(said)
                row["end"], row["s"], row["error"] = t, max(0.0, t - row["t"]), bool(CODEX_FAILED.search(said[:4000]))
    return sorted(out, key=lambda r: r["t"])


def calls(logs):
    """Every tool call of the main agent, in time order."""
    out, open_calls = [], {}
    claude = [p for p in session_logs(logs) if "rollout-" not in p.name]
    if not claude:
        return codex_calls(codex_logs(logs)[0])
    for path in claude:
        try:
            lines = path.read_text(errors="replace").splitlines()
        except OSError:
            continue
        for line in lines:
            try:
                e = json.loads(line)
            except ValueError:
                continue
            if e.get("isSidechain") or not isinstance(e.get("message"), dict):
                continue
            content = e["message"].get("content")
            if not isinstance(content, list):
                continue
            t = stamp(e.get("timestamp"))
            for c in content:
                if not isinstance(c, dict):
                    continue
                if e.get("type") == "assistant" and c.get("type") == "tool_use":
                    given = c.get("input") if isinstance(c.get("input"), dict) else {}
                    text = given.get("command") or given.get("file_path") or given.get("subagent_type") or given.get("skill") or json.dumps(given)[:300]
                    row = {"t": t, "end": None, "s": None, "tool": c.get("name"), "text": " ".join(str(text).split())[:600], "error": False,
                           "file": given.get("file_path"), "background": bool(given.get("run_in_background"))}
                    open_calls[c.get("id")] = row
                    out.append(row)
                elif e.get("type") == "user" and c.get("type") == "tool_result" and c.get("tool_use_id") in open_calls:
                    row = open_calls.pop(c["tool_use_id"])
                    row["end"], row["s"], row["error"] = t, max(0.0, t - row["t"]), bool(c.get("is_error"))
    return sorted(out, key=lambda r: r["t"])


HELPER_GAP_S = 300          # a subagent's log silent this long: it was not working then


def helpers(logs, extra=()):
    """When anyone but the main agent was working: the spans of every subagent's own session log (each line carries its
    time), merged; a silence of HELPER_GAP_S in one log ends a span. `extra` are spans known otherwise (a builder the
    self-improving process started, which has no log under the main agent's)."""
    spans = [(float(a), float(b)) for a, b in extra if b > a]
    root = Path(logs)
    # Claude Code keeps a subagent's log in a folder of the main agent's; Codex gives every thread a rollout file, and a
    # subagent's begins with its parent's history: only what follows its own start is its work.
    for path in list(root.glob("claude/projects/*/*/subagents/*.jsonl")) + list(root.glob("projects/*/*/subagents/*.jsonl")) + codex_logs(logs)[1]:
        times, born = [], 0.0
        try:
            for k, line in enumerate(path.read_text(errors="replace").splitlines()):
                at = line.find('"timestamp"')
                if at < 0:
                    continue
                found = re.search(r'"timestamp"\s*:\s*"([^"]+)"', line[at:at + 80])
                t = stamp(found.group(1)) if found else 0.0
                if k == 0 and "rollout-" in path.name:
                    born = t
                if t and t >= born:
                    times.append(t)
        except OSError:
            continue
        times.sort()
        start = prev = None
        for t in times:
            if start is None:
                start = prev = t
            elif t - prev >= HELPER_GAP_S:
                spans.append((start, prev))
                start = prev = t
            else:
                prev = t
        if start is not None and prev > start:
            spans.append((start, prev))
    merged = []
    for a, b in sorted(spans):
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))
    return merged


def family(call):
    """The family of one call: the tool, or for a shell command its program and, for the harness's own, its subcommand.
    A line of several commands is the wait in it when it has one (that is where its time goes), else its first command
    that does something."""
    if call["tool"] != "Bash":
        return str(call["tool"])
    text = re.sub(r"\$\((?:[^()]|\([^()]*\))*\)", "X", call["text"].split("<<", 1)[0])
    found = []
    for seg in re.split(r"\s*(?:;|&&|\|\||\|)\s*", text):
        words = [w for w in seg.split() if not re.match(r"^\d*[<>]", w)]
        k = 0
        while k < len(words) and (re.match(r"^\w+=", words[k]) or words[k] in WRAPPERS or words[k].startswith("-") or re.match(r"^\d+[smh]?$", words[k])):
            k += 1
        if k >= len(words):
            continue
        prog = words[k].rsplit("/", 1)[-1]
        if prog in TRIVIAL or not re.match(r"^[A-Za-z_][\w.+-]*$", prog):
            continue
        nxt = words[k + 1] if k + 1 < len(words) else ""
        if prog in ("python3", "python") and nxt:
            prog = "python -c" if nxt in ("-c", "-") else "python " + nxt.rsplit("/", 1)[-1]
        elif prog in SUB and re.match(r"^[a-z][a-z-]+$", nxt):
            prog = f"{prog} {nxt}"
        found.append(prog)
    for prog in found:
        if prog in ("wait-for", "sleep") or prog == "explore watch":
            return prog
    return found[0] if found else "shell"


def edits_engine(call):
    if call["tool"] in ("Edit", "Write", "MultiEdit", "NotebookEdit"):
        return any(str(call.get("file") or "").startswith(p) for p in ENGINE)
    return call["tool"] == "Bash" and any(p in call["text"] for p in ENGINE) and bool(WRITES.search(call["text"]))


def waits(call):
    return call["tool"] == "Bash" and any(w in call["text"] for w in WAITS)


def uses(rows, names, since=0.0):
    """{name: {"uses", "failed", "first"}}: how often the agent ran each command since a time."""
    out = {n: {"uses": 0, "failed": 0, "first": None} for n in names}
    for r in rows:
        if r["tool"] != "Bash" or r["t"] < since:
            continue
        for n in names:
            if re.search(rf"(^|[\s;&|(/]){re.escape(n)}(\.py)?(\s|$)", r["text"]):
                out[n]["uses"] += 1
                out[n]["failed"] += 1 if r["error"] else 0
                out[n]["first"] = out[n]["first"] or r["t"]
    return out


def digest(rows, memory=None, since=0.0, now=None):
    memory = memory or {}
    began = float(memory.get("began") or (rows[0]["t"] if rows else 0) or 0)
    now = float(now or (max((r["end"] or r["t"]) for r in rows) if rows else time.time()))
    hours = collections.defaultdict(lambda: {"calls": 0, "engine_edits": 0, "subagents": 0, "blocked_min": 0.0, "runs": 0})
    fam, blocked, order = collections.defaultdict(lambda: {"n": 0, "s": 0.0, "failed": 0}), [], []
    for r in rows:
        h = hours[int(max(0.0, r["t"] - began) // 3600)]
        h["calls"] += 1
        h["engine_edits"] += 1 if edits_engine(r) else 0
        h["subagents"] += 1 if r["tool"] in ("Task", "Agent") else 0
        s = float(r["s"] if r["s"] is not None else 0.0)
        if s >= BLOCKED_S and not r["background"]:
            h["blocked_min"] += s / 60
            blocked.append(r)
        f = family(r)
        fam[f]["n"] += 1
        fam[f]["s"] += s
        fam[f]["failed"] += 1 if r["error"] else 0
        order.append(f)
    runs = []
    best = {}
    for m in memory.get("measurements") or []:
        t = float(m.get("t") or 0)
        hours[int(max(0.0, t - began) // 3600)]["runs"] += 1
        key = m.get("seed")
        prev = best.get(key)
        income = float(m.get("income") or 0)
        gain = (income / prev - 1) if prev else None
        if m.get("gate") == 1 and (prev is None or income > prev):
            best[key] = income
        runs.append({"id": m.get("id"), "kind": m.get("kind"), "point": m.get("point"), "seed": key, "load": m.get("load"), "income": round(income, 2),
                     "at_min": round((t - began) / 60), "gain_on_its_seed": None if gain is None else round(gain, 4), "gate": m.get("gate")})
    grams = collections.Counter(tuple(order[i:i + 3]) for i in range(len(order) - 2) if len(set(order[i:i + 3])) > 1)
    edits = [r["t"] for r in rows if edits_engine(r)]
    recent = [r for r in rows if r["t"] >= since] if since else rows
    span = max(1.0, now - (since or began))
    return {
        "minutes": round((now - began) / 60), "since_min": round((since - began) / 60) if since else 0, "calls": len(rows),
        "hours": [{"hour": h, **{k: (round(v, 1) if isinstance(v, float) else v) for k, v in hours[h].items()}} for h in sorted(hours)],
        "since": {"minutes": round(span / 60), "calls": len(recent), "engine_edits": sum(1 for r in recent if edits_engine(r)),
                  "subagents": sum(1 for r in recent if r["tool"] in ("Task", "Agent")),
                  "blocked_min": round(sum(float(r["s"] or 0) for r in recent if float(r["s"] or 0) >= BLOCKED_S and not r["background"]) / 60, 1),
                  "runs": [x["id"] for x in runs if x["at_min"] * 60 + began >= (since or began)]},
        "last_engine_edit_min_ago": round((now - edits[-1]) / 60) if edits else None,
        "families": [{"family": f, "n": v["n"], "minutes": round(v["s"] / 60, 1), "failed": v["failed"]}
                     for f, v in sorted(fam.items(), key=lambda kv: -kv[1]["n"])[:14]],
        "by_time": [{"family": f, "n": v["n"], "minutes": round(v["s"] / 60, 1)} for f, v in sorted(fam.items(), key=lambda kv: -kv[1]["s"])[:8] if v["s"] >= 60],
        "sequences": [{"sequence": list(g), "n": n} for g, n in grams.most_common(8) if n >= 3],
        "longest": [{"at_min": round((r["t"] - began) / 60), "minutes": round(float(r["s"]) / 60, 1), "wait": waits(r), "call": r["text"][:200]}
                    for r in sorted(blocked, key=lambda r: -float(r["s"]))[:8]],
        "runs": runs,
    }


def render(d):
    if not d.get("calls"):
        return ("# The agent's trajectory\n\nNo session log of the agent's CLI was found: the review has the ledger only.\n")
    s = d["since"]
    out = ["# The agent's trajectory", "",
           f"{d['minutes']} minutes into the engagement, {d['calls']} tool calls by the main agent. "
           + (f"The engine was last edited {d['last_engine_edit_min_ago']} minutes ago." if d["last_engine_edit_min_ago"] is not None
              else "No edit of the engine is on record."), "",
           f"Since the last self-improving step ({s['minutes']} min): {s['calls']} tool calls, {s['engine_edits']} engine edits, {s['subagents']} subagents started, "
           f"{s['blocked_min']} min blocked in single calls of five minutes or more, runs filed: {', '.join(str(x) for x in s['runs']) or 'none'}.", "",
           "## Hour by hour", "", "| hour | tool calls | engine edits | subagents started | min blocked in one call | runs filed |", "|---|---|---|---|---|---|"]
    out += [f"| {h['hour']} | {h['calls']} | {h['engine_edits']} | {h['subagents']} | {h['blocked_min']} | {h['runs']} |" for h in d["hours"]]
    out += ["", "## Runs", "", "| run | at min | kind | design | seed | load | $/GPU-h | against the best before it on its seed |", "|---|---|---|---|---|---|---|---|"]
    out += [f"| {r['id']} | {r['at_min']} | {r['kind']} | {r['point']} | {r['seed']} | {r['load']} | {r['income']} | "
            f"{'first on its seed' if r['gain_on_its_seed'] is None else format(r['gain_on_its_seed'], '+.1%')}{'' if r['gate'] == 1 else ' (gate failed)'} |" for r in d["runs"]]
    out += ["", "## Commands by family (count, minutes inside them, failed)", ""]
    out += [f"- `{f['family']}`: {f['n']} calls, {f['minutes']} min, {f['failed']} failed" for f in d["families"]]
    if d["by_time"]:
        out += ["", "## Where the call time went", ""] + [f"- `{f['family']}`: {f['minutes']} min in {f['n']} calls" for f in d["by_time"]]
    if d["sequences"]:
        out += ["", "## Sequences that repeat (three calls in a row, three times or more)", ""]
        out += [f"- {x['n']} times: " + " -> ".join(f"`{f}`" for f in x["sequence"]) for x in d["sequences"]]
    if d["longest"]:
        out += ["", "## The longest single calls", ""]
        out += [f"- +{x['at_min']} min, {x['minutes']} min{' (a wait)' if x['wait'] else ''}: `{x['call']}`" for x in d["longest"]]
    return "\n".join(out) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--logs", required=True, help="the CLI's log directory (the one that holds claude/projects)")
    ap.add_argument("--explore", help="the design manager's directory (memory.json): the runs and the engagement's start")
    ap.add_argument("--since", type=float, default=0.0)
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    memory = {}
    if a.explore:
        try:
            memory = json.loads((Path(a.explore) / "memory.json").read_text())
        except (OSError, ValueError):
            memory = {}
    d = digest(calls(a.logs), memory, a.since)
    print(json.dumps(d, indent=1) if a.json else render(d), end="")


if __name__ == "__main__":
    sys.exit(main())
