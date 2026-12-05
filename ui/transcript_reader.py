"""The agent's own transcript, read from a run's collected artifacts: what it thought, said, called and got back.

The live feed of a run is the runner's stdout, one summary line per action. This is the other half, read from the
transcript Claude Code (inside the harness) wrote and the runner syncs to runs/<id>/files/agent-logs/.
"""
import json
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
RUNS = REPO / "runs"


def run_dir(run_id) -> Path:
    d = RUNS / run_id
    if not d.is_dir() and (RUNS / "archive" / run_id).is_dir():
        return RUNS / "archive" / run_id
    return d


def run_record(run_id):
    try:
        return json.loads((run_dir(run_id) / "run.json").read_text())
    except (OSError, ValueError):
        return {}


def list_runs():
    rows = []
    seen = set()
    for base in (RUNS, RUNS / "archive"):
        if not base.is_dir():
            continue
        for rj in base.glob("*/run.json"):
            try:
                rec = json.loads(rj.read_text())
            except (OSError, ValueError):
                continue
            rid = rec.get("run_id") or rj.parent.name
            if rid in seen:
                continue
            seen.add(rid)
            rows.append({"run_id": rid, "task": rec.get("task"), "agent": rec.get("agent"),
                         "phase": rec.get("phase"), "started_at": rec.get("started_at") or rj.stat().st_mtime,
                         "reward": (rec.get("acceptance") or {}).get("reward")})
    rows.sort(key=lambda r: float(r.get("started_at") or 0), reverse=True)
    return rows


BLOCK_CHARS = 4000                      # per block sent to the page; the full text is one fetch away


def transcript_files(run_id):
    """(label, path) for the main session and every subagent, newest session first.

    Layout: files/agent-logs/<harness>/projects/<cwd>/<session>.jsonl, with that session's subagents in a
    sibling <session>/subagents/*.jsonl."""
    root = run_dir(run_id) / "files" / "agent-logs"
    out = []
    if not root.is_dir():
        return out
    for main in sorted(root.glob("*/projects/*/*.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True):
        out.append(("main", main))
        for sub in sorted((main.parent / main.stem / "subagents").glob("*.jsonl")):
            out.append((f"subagent {sub.stem.replace('agent-', '')[:12]}", sub))
    return out


def _clip(text):
    text = text if isinstance(text, str) else json.dumps(text, indent=1, default=str)
    if len(text) <= BLOCK_CHARS:
        return text, 0
    return text[:BLOCK_CHARS], len(text)


def transcript(run_id):
    """Flatten the transcript into events the page can render: reasoning, message, tool_call, tool_result.

    Everything is derived, nothing is interpreted: a block's own type decides its kind. `thinking` is the
    reasoning the model did before acting, which is the part no other view in this console shows."""
    events, files = [], transcript_files(run_id)
    for label, path in files:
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
            kind_hint, stamp = d.get("type"), d.get("timestamp")
            base = {"agent": label, "line": lineno, "t": stamp, "sidechain": bool(d.get("isSidechain"))}
            if kind_hint == "system" and d.get("subtype") == "compact_boundary":
                events.append(dict(base, kind="compaction", text="context compacted"))
                continue
            if kind_hint == "attachment":
                a = d.get("attachment") or {}
                body, full = _clip(a.get("content") or "")
                events.append(dict(base, kind="attachment", name=a.get("type") or "attachment",
                                   text=body, full_len=full))
                continue
            message = d.get("message") or {}
            content = message.get("content")
            if isinstance(content, str):
                content = [{"type": "text", "text": content}]
            if not isinstance(content, list):
                continue
            for bi, b in enumerate(content):
                if not isinstance(b, dict):
                    continue
                btype = b.get("type")
                # Reasoning is optional and not uniformly named. Anthropic models emit `thinking` blocks;
                # a provider may send `reasoning`/`reasoning_content` instead, may redact it, or -- for a
                # non-reasoning model -- send none at all. All four are normal, so take whichever key is
                # present and let a run with no reasoning simply have no reasoning events.
                if btype in ("thinking", "reasoning", "redacted_thinking"):
                    text = next((b[k] for k in ("thinking", "reasoning", "reasoning_content", "text")
                                 if isinstance(b.get(k), str) and b[k].strip()), "")
                    if not text and btype == "redacted_thinking":
                        text = "[the provider redacted this reasoning block]"
                    body, full = _clip(text)
                    events.append(dict(base, kind="reasoning", block=bi, text=body, full_len=full,
                                       redacted=btype == "redacted_thinking"))
                elif btype == "text":
                    body, full = _clip(b.get("text") or "")
                    if body.strip():
                        events.append(dict(base, kind="message", role=message.get("role"), block=bi,
                                           text=body, full_len=full))
                elif btype == "tool_use":
                    body, full = _clip(b.get("input") or {})
                    events.append(dict(base, kind="tool_call", block=bi, name=b.get("name"),
                                       id=b.get("id"), text=body, full_len=full))
                elif btype == "tool_result":
                    body, full = _clip(b.get("content") or "")
                    events.append(dict(base, kind="tool_result", block=bi, id=b.get("tool_use_id"),
                                       error=bool(b.get("is_error")), text=body, full_len=full))
    record = run_record(run_id)
    acceptance = record.get("acceptance") or {}
    counts = {}
    for e in events:
        counts[e["kind"]] = counts.get(e["kind"], 0) + 1
    # `counts` lets the page tell "this model emitted no reasoning" apart from "the viewer is broken" --
    # the two look identical in an empty pane, and only one of them is worth investigating.
    return {"run_id": run_id, "task": record.get("task"), "agent": record.get("agent"),
            "phase": record.get("phase"), "reward": acceptance.get("reward"), "counts": counts,
            "sources": [{"label": lb, "file": p.name} for lb, p in files], "events": events}


def transcript_block(run_id, agent, line, block):
    """One block, untruncated. The page asks for this only when someone opens a clipped event."""
    for label, path in transcript_files(run_id):
        if label != agent:
            continue
        try:
            lines = path.read_text(errors="replace").splitlines()
            d = json.loads(lines[line])
        except (OSError, ValueError, IndexError):
            return {"text": ""}
        if d.get("type") == "attachment":
            return {"text": (d.get("attachment") or {}).get("content") or ""}
        content = (d.get("message") or {}).get("content")
        if isinstance(content, str):
            return {"text": content}
        if not isinstance(content, list) or block is None or block >= len(content):
            return {"text": ""}
        b = content[block]
        for key in ("thinking", "text"):
            if isinstance(b.get(key), str):
                return {"text": b[key]}
        for key in ("input", "content"):
            if b.get(key) is not None:
                v = b[key]
                return {"text": v if isinstance(v, str) else json.dumps(v, indent=1, default=str)}
        return {"text": ""}
    return {"text": ""}

