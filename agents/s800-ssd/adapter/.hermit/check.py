"""The check of S800's adapter (agents/s800-ssd/adapter, template `s800`): what a learner's edit may not do, against the
adapter as it was when the run started.

baseline.json and skill_lint.py beside this file are written by ../../hermit/make_copy.py at the start of the run: the
baseline holds, for every file of the starting copy, its size and the lint findings it already had. An edit is
refused when it
  - adds text the lint refuses (task identities, bare serving constants, precision reductions, permission to stop,
    flags first, noise thresholds, shedding) that the page did not already have;
  - grows a page past 1.25x its starting size, shrinks it below 0.9x, or removes it: the copy learns by deltas, and
    a rewrite or a deletion is how a page's content is lost;
  - adds more than three new pages, or one above 12 KB;
  - puts a key in tunables.toml that is not a setting, or a value outside the setting's range;
  - puts a key in policy.toml (the harness's policy, moved by a self-improving step) that is not a knob, or a value that
    is not of the knob's kind or is outside its range;
  - makes ADAPTER.md longer than 3 KB (it is in the agent's always-on file) or drops one of its parts;
  - changes a file outside the engagement's editable surface (baseline.json's `surface`, when the run set one);
  - writes an example under a page's `## Examples from this engagement` without its fields, or more than six of them;
  - writes an entry of the records' examples.md (records/: the one store of earlier engagements' examples) without its
    fields in their order, with a layer that is not one of the records' layers, or with an id another entry has;
  - writes a tool (skills/learned-tools/<name>.py, a self-improving step's ability) that does not compile, is above 24 KB, has a name
    that is not lower-case words joined by `-`, or makes more than eight of them; or grows the tools' index past 6 KB;
  - in the codebook (codebook.json): removes a row, changes what the tools read a signal by (tool, field, unit,
    better, summary, family, profile), adds a row that breaks the rules of a row or more than three rows, names code
    the engine's source does not have, or leaves codebook.md different from the page of the json.
The check runs where only the adapter is visible, so everything it needs is under .hermit/.
"""
from __future__ import annotations

import fnmatch
import hashlib
import importlib.util
import json
import tomllib
from pathlib import Path

META = Path(__file__).resolve().parent
GROWTH, SHRINK = 1.25, 0.9
NEW_FILE_MAX, NEW_FILES = 12000, 3
TUNABLES = "skills/serving-plan/tunables.toml"
POLICY = "skills/serving-plan/policy.toml"          # the harness's policy: what a self-improving step moves, one knob a step
SEARCH = "skills/serving-plan/search.json"
DIRECTION = "skills/serving-plan/direction.md"      # the review a search priority is made from: this engagement's own numbers
OFFERS = "skills/serving-plan/offers.json"          # the outer loop's designs for this engagement: the main agent takes one (`explore take`)
HORIZON = "skills/serving-plan/horizon.md"          # directions outside the plan: it starts empty and is meant to grow
HORIZON_MAX, HORIZON_ENTRIES = 16000, 12
CODEBOOK, CODEBOOK_PAGE = "skills/serving-plan/codebook.json", "skills/serving-plan/codebook.md"
CODEBOOK_NEW = 3
MAP = "ADAPTER.md"                                   # the adapter's map, composed into the agent's always-on file
MAP_MAX = 3000
MAP_PARTS = ("**The horizon**", "**The settings**", "**The policy**", "**What may change**")
EXAMPLES, EXAMPLES_MAX = "## Examples from this engagement", 6     # worked examples that fit a page to this task (EVOLVER.md)
EXAMPLES_KEPT = "## Examples from earlier engagements"        # carried by hermit/promote.py: each holds only where its `shows as` is seen
EXAMPLE_FIELDS = ("- shows as:", "- where:", "- mechanism:", "- smallest test:")
RECORDS_EXAMPLES = "records/examples.md"              # the one store of earlier engagements' examples (records/README.md)
RECORD_FIELDS = ("- layer:", "- signals:", "- structure:", "- did:", "- measured:", "- seen:", "- from:")
RECORD_LAYERS = ("cache", "scheduler", "speculative", "kernel", "fusion", "engine", "architecture", "runtime", "config", "process")
TOOLS, TOOL_INDEX = "skills/learned-tools/", "skills/learned-tools/SKILL.md"    # a self-improving step's abilities (../../hermit/evolver/self_improving.py)
TOOL_MAX, TOOLS_MAX, TOOL_INDEX_MAX = 24000, 8, 6000


def _load(name):
    spec = importlib.util.spec_from_file_location(name + "_copy", META / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _lint():
    return _load("skill_lint")


def check(adapter_path: str) -> list[dict]:
    root = Path(adapter_path)
    try:
        lint = _lint()
        base = json.loads((META / "baseline.json").read_text())
    except Exception as e:  # noqa: BLE001  the check must say why, not crash the Trainer
        return [{"path": ".hermit/check.py", "problem": f"the lint or its baseline could not be loaded: {e}"}]
    issues, seen, new, tools = [], set(), 0, 0
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root).as_posix()
        if not path.is_file() or rel.startswith((".hermit/", ".git/")) or rel in ("README.md", "exports.yaml"):
            continue
        seen.add(rel)
        text = path.read_text(errors="replace")
        known = base["files"].get(rel)
        surface = base.get("surface")
        if surface and not any(fnmatch.fnmatch(rel, pattern) for pattern in surface):
            # Outside this engagement's editable surface: the file is exactly what it was when the engagement began.
            if not known or hashlib.sha256(path.read_bytes()).hexdigest() != known.get("sha256"):
                issues.append({"path": rel, "problem": "not in this engagement's editable surface (" + ", ".join(surface) + "): it stays as it was"})
            continue
        if rel == TUNABLES:
            issues += [{"path": rel, "problem": p} for p in tunables_problems(text, base.get("tunables") or {})]
            continue
        if rel == POLICY:
            issues += [{"path": rel, "problem": p} for p in policy_problems(text, base.get("policy") or {})]
            continue
        if rel == DIRECTION:                           # a report, not a skill's text: bounded in size, and not linted
            if len(text) > NEW_FILE_MAX:
                issues.append({"path": rel, "problem": f"the direction review is over {NEW_FILE_MAX} bytes"})
            continue
        if rel == OFFERS:
            issues += [{"path": rel, "problem": p} for p in offers_problems(text)]
            continue
        if rel == SEARCH:
            if not _load("search_policy").valid(text):
                issues.append({"path": rel, "problem": "invalid search policy"})
            continue
        if rel.startswith(TOOLS) and rel.endswith(".py"):
            tools += 1
            issues += [{"path": rel, "problem": p} for p in tool_problems(rel, text)]
            continue
        if rel == CODEBOOK:
            issues += [{"path": rel, "problem": p} for p in codebook_problems(root, text, base.get("codebook") or {})]
        elif not rel.endswith(".md"):
            issues.append({"path": rel, "problem": "only pages (.md), tunables.toml, policy.toml, codebook.json and offers.json belong in the adapter"})
            continue
        mine = {(rule, " ".join(line.split())) for _, rule, line in lint.lint(path)}
        theirs = {tuple(x) for x in known["findings"]} if known else set()
        for rule, line in sorted(mine - theirs):
            issues.append({"path": rel, "problem": f"{rule}: {line[:120]}"})
        size = len(text.encode())
        issues += [{"path": rel, "problem": p} for p in examples_problems(text)]
        if rel == RECORDS_EXAMPLES:
            issues += [{"path": rel, "problem": p} for p in records_problems(text)]
        if rel == HORIZON:
            issues += [{"path": rel, "problem": p} for p in horizon_problems(text, size)]
        elif rel == TOOL_INDEX:
            if size > TOOL_INDEX_MAX:                # it starts nearly empty and gains an entry a tool
                issues.append({"path": rel, "problem": f"{size} bytes, above {TOOL_INDEX_MAX}: one short entry a tool"})
        elif rel == MAP:
            if size > MAP_MAX:
                issues.append({"path": rel, "problem": f"{size} bytes, above {MAP_MAX}: the map is in the agent's always-on "
                                                       f"file and costs context every turn"})
            for part in MAP_PARTS:
                if part not in text:
                    issues.append({"path": rel, "problem": f"the map lost its part {part}"})
        elif known:
            if size > int(known["bytes"] * GROWTH) + 400:
                issues.append({"path": rel, "problem": f"{size} bytes, above {int(known['bytes'] * GROWTH) + 400}: a page grows "
                                                       f"by deltas, not rewrites"})
            if size < int(known["bytes"] * SHRINK):
                issues.append({"path": rel, "problem": f"{size} bytes, under {int(known['bytes'] * SHRINK)}: the edit removed "
                                                       f"more than a tenth of the page"})
        else:
            new += 1
            if size > NEW_FILE_MAX:
                issues.append({"path": rel, "problem": f"a new page of {size} bytes, above {NEW_FILE_MAX}"})
    for rel in sorted(set(base["files"]) - seen):
        issues.append({"path": rel, "problem": "the page was removed; no page of the copy is removed"})
    if new > NEW_FILES:
        issues.append({"path": "skills", "problem": f"{new} new pages, above {NEW_FILES}"})
    if tools > TOOLS_MAX:
        issues.append({"path": TOOLS, "problem": f"{tools} tools, above {TOOLS_MAX}: repair or replace one instead of adding"})
    return issues


FIELDS = ("cache", "scheduler", "speculative", "kernel", "engine", "architecture")     # explore's LAYERS without config
OFFER_FIELDS = ("id", "title", "field", "skill", "signal", "from", "basis", "sources", "gain", "route", "metric", "target", "mechanism", "next")


def offers_problems(text):
    """Why an offers.json is refused. Each offer is a design the main agent may take and build as it stands: it names
    its field and the skill that implements it, the measured loss it attacks (a signal, the run and its share), what it
    rests on, where the idea or its code comes from, its gain range and the quick check that verifies it."""
    import re
    try:
        data = json.loads(text)
        rows = data["offers"]
        assert isinstance(rows, list) and all(isinstance(r, dict) for r in rows)
    except Exception as e:  # noqa: BLE001
        return [f"does not load as offers ({type(e).__name__}: {e})"]
    layers = set(FIELDS)
    out, ids = [], [r.get("id") for r in rows]
    out += [f"two offers have the id {i}" for i in sorted({i for i in ids if ids.count(i) > 1 and i})]
    for r in rows:
        rid = r.get("id") or "?"
        out += [f"{rid}: no `{k}`" for k in OFFER_FIELDS if r.get(k) in (None, "", [])]
        if r.get("id") and not re.fullmatch(r"C\d+", str(r["id"])):
            out.append(f"{rid}: an offer's id is C<k>")
        if r.get("field") and r["field"] not in layers:
            out.append(f"{rid}: field {r['field']!r} is not one of {', '.join(sorted(layers))} (config is the agent's own sprint, not an offer)")
        if r.get("route") and r["route"] not in ("single", "traffic"):
            out.append(f"{rid}: route is single (paired requests) or traffic (paired AgentX), not {r['route']!r}")
        if r.get("from") and not re.fullmatch(r"M\d+|boot", str(r["from"])):
            out.append(f"{rid}: `from` is the run whose profile shows the loss (M<k>), or boot before any run is measured")
        g = r.get("gain")
        if g is not None and not (isinstance(g, list) and len(g) == 2 and all(isinstance(x, (int, float)) for x in g) and g[0] <= g[1]):
            out.append(f"{rid}: gain is a range [low, high] in percent")
        src = r.get("sources")
        if src is not None and not (isinstance(src, list) and all(isinstance(x, str) and x.strip() for x in src)):
            out.append(f"{rid}: sources is a list of URLs, repo:path references or catalog entries")
    return out


def tool_problems(rel, text):
    """A self-improving step's tool: one Python file the agent calls by its name."""
    import re
    out = []
    name = rel[len(TOOLS):-3]
    if not re.match(r"^[a-z][a-z0-9]*(-[a-z0-9]+)*$", name) or len(name) > 32:
        out.append(f"the tool's name `{name}` is not lower-case words joined by `-`")
    if len(text.encode()) > TOOL_MAX:
        out.append(f"{len(text.encode())} bytes, above {TOOL_MAX}")
    try:
        compile(text, rel, "exec")
    except SyntaxError as e:
        out.append(f"it does not compile: {e.msg} (line {e.lineno})")
    return out


def codebook_problems(root, text, book):
    """Why a codebook.json is refused. The tools read each signal by its id and its wired fields, and designs name
    signals by id, so those stay; what a learner improves is what a signal means, the code behind it, the design
    families that address it, its owner and how it is confirmed, and it may add a few rows."""
    try:
        page = _load("codebook_page")
        data = json.loads(text)
        rows = data["signals"]
        assert isinstance(rows, list) and all(isinstance(r, dict) for r in rows)
    except Exception as e:  # noqa: BLE001
        return [f"does not load as a codebook ({type(e).__name__}: {e})"]
    import re
    out = []
    known = book.get("rows") or {}
    ids = [r.get("id") for r in rows]
    out += [f"two rows have the id {i}" for i in sorted({i for i in ids if ids.count(i) > 1})]
    out += [f"the row {i} was removed; no row of the codebook is removed" for i in sorted(set(known) - set(ids))]
    try:
        families = set(re.findall(r"^\*\*([A-Z]+\d+)\.", (root / "skills" / "serving-plan" / "designs.md").read_text(), re.M))
    except OSError:
        families = set()
    owners = set(book.get("owners") or []) | {p.name for p in (root / "skills").iterdir() if (p / "SKILL.md").is_file()}
    tree = Path(book["engine"]) if book.get("engine") and Path(book["engine"]).is_dir() else None
    new = 0
    for r in rows:
        rid = r.get("id", "?")
        out += page.row_problems(r, families, owners)
        was = known.get(rid)
        if was:
            out += [f"{rid}: `{k}` is how the tools read this signal and stays as it was" for k in page.WIRED if r.get(k) != was.get(k)]
        else:
            new += 1
            if str(rid).startswith("kernel."):
                out.append(f"{rid}: a kernel row needs a family in roofline's registry, which is a tool: not added here")
        if tree and isinstance(r.get("code"), list):
            fresh = {"id": rid, "code": [c for c in r["code"] if isinstance(c, str) and c not in (was or {}).get("code", [])]}
            out += page.code_problems(fresh, tree)
    if new > CODEBOOK_NEW:
        out.append(f"{new} new rows, above {CODEBOOK_NEW}")
    try:
        if not out and (root / CODEBOOK_PAGE).read_text() != page.page(data):
            out.append("codebook.md is not the page of this json: run `python3 .hermit/codebook_page.py --dir skills/serving-plan`")
    except (OSError, KeyError, SystemExit) as e:
        out.append(f"the page could not be written from this json: {e}")
    return out


def examples_problems(text):
    """Why a page's examples are refused: one without its fields, two with one number, or more than a page may hold.
    A page with no such section has nothing to check."""
    import re
    out = []
    for section in (EXAMPLES, EXAMPLES_KEPT):       # the ones added in this engagement, and the ones earlier engagements left
        if section in text:
            out += section_problems(text, section, re)
    return out


def records_problems(text):
    """Why the records' examples.md is refused: an entry without its fields in their order, a layer the records do not
    have, or two entries with one id."""
    import re
    heads = list(re.finditer(r"^## (E\d+)\.\s+\S", text, re.M))
    ids = [m.group(1) for m in heads]
    out = [f"two entries are numbered {i}" for i in sorted({i for i in ids if ids.count(i) > 1})]
    for i, m in enumerate(heads):
        entry = text[m.end():heads[i + 1].start() if i + 1 < len(heads) else len(text)]
        at = [entry.find("\n" + f) for f in RECORD_FIELDS]
        missing = [f for f, k in zip(RECORD_FIELDS, at) if k < 0]
        if missing:
            out.append(f"entry {m.group(1)} lacks {', '.join(missing)}")
        elif at != sorted(at):
            out.append(f"entry {m.group(1)}: its fields are not in the records' order ({' '.join(RECORD_FIELDS)})")
        layer = re.search(r"^- layer:\s*(.*)$", entry, re.M)
        bad = [x.strip() for x in (layer.group(1) if layer else "").split(",") if x.strip() and x.strip() not in RECORD_LAYERS]
        if bad:
            out.append(f"entry {m.group(1)}: layer {', '.join(bad)} is not one of {', '.join(RECORD_LAYERS)}")
    return out


def section_problems(text, section, re):
    body = text[text.index(section) + len(section):]
    nxt = re.search(r"^## ", body, re.M)
    body = body[:nxt.start()] if nxt else body
    heads = list(re.finditer(r"^### (E\d+)\.\s+\S", body, re.M))
    out = []
    if len(heads) > EXAMPLES_MAX:
        out.append(f"{len(heads)} examples, above {EXAMPLES_MAX}: drop one a run has refuted")
    ids = [m.group(1) for m in heads]
    out += [f"two examples are numbered {i}" for i in sorted({i for i in ids if ids.count(i) > 1})]
    for i, m in enumerate(heads):
        entry = body[m.end():heads[i + 1].start() if i + 1 < len(heads) else len(body)]
        missing = [f for f in EXAMPLE_FIELDS if f not in entry]
        if missing:
            out.append(f"example {m.group(1)} lacks {', '.join(missing)}")
    return out


def horizon_problems(text, size):
    """Why a horizon.md is refused: too long, too many entries, or an entry without its three fields. It may grow from
    nothing and lose entries (one taken up or refuted goes), so the growth and shrink rules of other pages do not apply."""
    import re
    out = []
    if size > HORIZON_MAX:
        out.append(f"{size} bytes, above {HORIZON_MAX}: drop the entries the plan has taken up or the runs refuted")
    heads = list(re.finditer(r"^### (H\d+)\.\s+\S", text, re.M))
    if len(heads) > HORIZON_ENTRIES:
        out.append(f"{len(heads)} entries, above {HORIZON_ENTRIES}: a horizon is a short list")
    ids = [m.group(1) for m in heads]
    for dup in sorted({i for i in ids if ids.count(i) > 1}):
        out.append(f"two entries are numbered {dup}")
    for i, m in enumerate(heads):
        body = text[m.end():heads[i + 1].start() if i + 1 < len(heads) else len(text)]
        missing = [f for f in ("- because:", "- mechanism:", "- smallest test:") if f not in body]
        if missing:
            out.append(f"{m.group(1)} lacks {', '.join(missing)}")
    if "## Entries" not in text or "## Verdict" not in text:
        out.append("the page's header was removed (everything above `## Verdict`, and both section titles, stay)")
    else:
        verdict = text[text.index("## Verdict") + len("## Verdict"):text.index("## Entries")].strip()
        if verdict and verdict != "(none yet)":
            if not re.match(r"\**(continue|switch|drop)\b", verdict, re.I):
                out.append("the verdict starts with one of continue, switch, drop")
            if len(verdict) > 1200:
                out.append(f"the verdict is {len(verdict)} characters, above 1200: it is a few sentences with run ids")
    return out


def tunables_problems(text, ranges):
    """Why a tunables.toml is refused: it does not parse, names a key that is not a setting, or holds a value that is
    not a number in the setting's range."""
    try:
        found = tomllib.loads(text)
    except tomllib.TOMLDecodeError as e:
        return [f"does not parse: {e}"]
    out = []
    for key, value in found.items():
        if key not in ranges:
            out.append(f"`{key}` is not a setting ({', '.join(sorted(ranges))})")
        elif isinstance(value, bool) or not isinstance(value, (int, float)) or not ranges[key][0] <= value <= ranges[key][1]:
            out.append(f"`{key} = {value}` is outside its range {ranges[key][0]} to {ranges[key][1]}")
    return out


def policy_problems(text, ranges):
    """Why a policy.toml is refused: it does not parse, names a key that is not a knob, lacks a knob, or holds a value
    that is not of the knob's kind (true or false, or a whole number) or is outside its range."""
    try:
        found = tomllib.loads(text)
    except tomllib.TOMLDecodeError as e:
        return [f"does not parse: {e}"]
    out = []
    for key, value in found.items():
        if key not in ranges:
            out.append(f"`{key}` is not a knob of the policy ({', '.join(sorted(ranges))})")
            continue
        low, high = ranges[key]
        if isinstance(low, bool):
            if not isinstance(value, bool):
                out.append(f"`{key} = {value}` is not true or false")
        elif isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
            out.append(f"`{key} = {value}` is not a whole number from {low} to {high}")
    out += [f"the knob `{key}` was removed; every knob of the policy stays in the file" for key in sorted(set(ranges) - set(found))]
    return out
