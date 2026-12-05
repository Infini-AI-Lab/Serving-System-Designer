#!/usr/bin/env python3
"""Writes codebook.md, the agent's page, from codebook.json (the tools' copy). Edit the json, then run this.

    python3 codebook_page.py                 write codebook.md beside codebook.json
    python3 codebook_page.py --stdout        print the page instead (test_codebook.sh diffs it against the file)
    python3 codebook_page.py --dir DIR       the directory that holds codebook.json (a learner's copy of the adapter:
                                             `python3 .hermit/codebook_page.py --dir skills/serving-plan`)

The codebook is part of S800's adapter (agents/s800-ssd/adapter/skills/serving-plan): installed, it lies beside this file.
`row_problems` holds the rules of a row, for test_codebook.sh and for the adapter's check (.hermit/check.py).
"""
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def home():
    """The directory of codebook.json: beside this file when installed, the adapter's in S800's source tree."""
    return HERE if (HERE / "codebook.json").is_file() else HERE.parent.parent / "adapter" / "skills" / "serving-plan"


REQUIRED = ("id", "tool", "unit", "better", "layers", "meaning", "code", "designs", "owner", "confirm")
UNITS = {"share", "s", "tok/s", "tokens", "ms", "%", "count", "$/GPU-h"}
LAYERS = {"config", "scheduler", "cache", "speculative", "kernel", "engine", "architecture"}
PREFIXES = {"run", "map", "cache", "hw", "log", "step", "kernel", "thread", "ncu"}
PROFILE_ONLY = {"step", "kernel", "thread", "ncu"}
WIRED = ("tool", "field", "unit", "better", "summary", "family", "profile")   # what the tools read a signal by


def row_problems(r, families, owners):
    """Why a row is refused: a missing key, a value outside its set, a design family designs.md does not have, an
    owner that is neither a skill nor a role, or no way to read it."""
    rid = r.get("id", "?")
    missing = [k for k in REQUIRED if k not in r]
    if missing:
        return [f"{rid}: missing {', '.join(missing)}"]
    out = []
    prefix = rid.split(".", 1)[0]
    if prefix not in PREFIXES or "." not in rid:
        out.append(f"{rid}: id prefix not one of {sorted(PREFIXES)}")
    if r["unit"] not in UNITS:
        out.append(f"{rid}: unit {r['unit']!r}")
    if r["better"] not in ("higher", "lower"):
        out.append(f"{rid}: better {r['better']!r}")
    if not r["layers"] or set(r["layers"]) - LAYERS:
        out.append(f"{rid}: layers {r['layers']}")
    if set(r["designs"]) - families:
        out.append(f"{rid}: designs not in designs.md: {sorted(set(r['designs']) - families)}")
    if r["owner"] not in owners:
        out.append(f"{rid}: owner {r['owner']!r} is neither a skill nor a subagent")
    if not isinstance(r["code"], list) or not all(isinstance(c, str) and c for c in r["code"]):
        out.append(f"{rid}: code must be a list of path[:function]")
    field = r.get("field")
    if field:
        # explore's signal_value splits on "-" (a difference) and then on "."; a segment must be a plain key.
        if prefix in PROFILE_ONLY:
            out.append(f"{rid}: a profile-only row has a field")
        if not all(re.fullmatch(r"[A-Za-z_][\w]*(\.[A-Za-z_][\w]*)*", part) for part in field.split("-")):
            out.append(f"{rid}: field {field!r} is not a dotted path or a difference of them")
    elif not (r.get("summary") or r.get("profile")):
        out.append(f"{rid}: no field, and neither summary nor profile says how it is read")
    if prefix in PROFILE_ONLY and not r.get("profile"):
        out.append(f"{rid}: a profile-only row needs profile, the command that produces it")
    if r.get("summary"):
        stage, _, path = r["summary"].rpartition(":")
        if stage not in ("decode", "prefill") or not path or "-" in path:
            out.append(f"{rid}: summary {r['summary']!r} is not <decode|prefill>:<dotted path>")
    if prefix == "kernel":
        if not r.get("family"):
            out.append(f"{rid}: a kernel row needs family, roofline's family string")
        elif r.get("summary", "").split(":", 1)[-1] != f"family_ms.{r['family']}":
            out.append(f"{rid}: summary {r.get('summary')!r} does not read family_ms.{r['family']}")
    return out


def code_problems(r, root):
    """A row's code references that do not resolve under ROOT (an SGLang tree's python/sglang): no such file, or no
    such def or class in it."""
    out = []
    for c in r.get("code") or []:
        file, _, fn = c.partition(":")
        src = Path(root) / file
        if not src.is_file():
            out.append(f"{r.get('id', '?')}: {c}: no file {file} in {root}")
            continue
        text = src.read_text(errors="replace")
        for part in fn.split(".") if fn else ():
            if not re.search(rf"^\s*(?:async\s+)?(?:def|class)\s+{re.escape(part)}\b", text, re.M):
                out.append(f"{r.get('id', '?')}: {c}: no def or class {part} in {file}")
    return out

HEADER = [
    "# Signal codebook (generated from codebook.json by codebook_page.py; edit the json)",
    "Pick the signal of the loss you attack (top loss in `explore map`, `roofline run`, `roofline step`): its row gives the SGLang 0.5.22 code (python/sglang/), designs.md families, owner.",
    "Declare it on the design: `explore add|edit ... --signal ID --signal-from M<k>`. Every run filed under the design reads it back beside income.",
    "Rows with a field (run., map., cache., most hw.) are read from the filed run, the rest with the command in **bold** or [ ]; step., kernel. from its summary.json. Fields, confirms: the json.",
]

# Source prefix -> (heading, how it is read).
GROUPS = [
    ("run", "explore file: the traffic result"),
    ("map", "explore map M<k>: shares of request time"),
    ("cache", "roofline run: the cache model's lost hits"),
    ("hw", "roofline run: counters, verdicts"),
    ("log", "roofline run M<k>: engine log fields"),
    ("step", "profile-traffic --stage decode (prefill_ms: --stage prefill), or roofline step <trace>"),
    ("kernel", "ms/step per roofline kernel family: profile-traffic --stage decode (gdn_prefill, inductor_glue: prefill)"),
    ("thread", "py-spy, or the busiest thread"),
    ("ncu", "roofline kernel --ncu NAME -- <repro>"),
]


def short_code(ref):
    """srt/mem_cache/unified_radix_cache.py:_evict -> unified_radix_cache:_evict; Class.method keeps the method."""
    path, _, fn = ref.partition(":")
    name = path.rsplit("/", 1)[-1].removesuffix(".py")
    return f"{name}:{fn.rsplit('.', 1)[-1]}" if fn else name


def brief(meaning):
    """The page's meaning: the row's first clause (the json keeps the whole line)."""
    return re.split(r": |; |, (?:or|and) ", meaning, maxsplit=1)[0]


def cell(text):
    return str(text).replace("|", "/")


def read_how(r):
    if r.get("field"):
        return ""
    if r.get("summary") or r["id"].startswith(("log.", "ncu.")) or r["profile"].startswith("roofline run M<k>") and r["id"].startswith("hw."):
        return ""                        # the group heading names the command
    return f" [`{r['profile']}`]" if r.get("profile") else ""


def page(data):
    rows = data["signals"]
    out = HEADER + ["", "| id | meaning | code | designs | owner |", "|---|---|---|---|---|"]
    for prefix, heading in GROUPS:
        group = [r for r in rows if r["id"].split(".", 1)[0] == prefix]
        if not group:
            continue
        out.append(f"| **{prefix}.** | **{heading}** | | | |")
        for r in group:
            meaning = brief(r["meaning"])
            if r.get("family"):
                meaning = f"`{r['family']}`"      # roofline step prints it; the json has the line
            code = short_code(r["code"][0]) if r["code"] else "-"
            out.append(f"| {r['id']} | {cell(meaning)}{read_how(r)} | {cell(code)} | {', '.join(r['designs']) or '-'} | {r['owner']} |")
    known = {p for p, _ in GROUPS}
    stray = [r["id"] for r in rows if r["id"].split(".", 1)[0] not in known]
    if stray:
        sys.exit(f"codebook.json rows with an unknown prefix: {', '.join(stray)}")
    return "\n".join(out) + "\n"


def main():
    args = sys.argv[1:]
    where = Path(args[args.index("--dir") + 1]) if "--dir" in args else home()
    text = page(json.loads((where / "codebook.json").read_text()))
    if "--stdout" in args:
        sys.stdout.write(text)
    else:
        (where / "codebook.md").write_text(text)
        print(f"{where / 'codebook.md'}: {len(text):,} characters")


if __name__ == "__main__":
    main()
