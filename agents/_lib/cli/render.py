#!/usr/bin/env python3
"""Render method pages and prefaces in the target CLI's vocabulary (stdlib only).

    render.py roles SRC_DIR OUT_DIR             every SRC_DIR/*.md not starting with "_", its shared parts put back in
    render.py page FILE METHOD_DIR ROOT         one page, rendered for the install root ROOT (as the agent sees its path)
    render.py context METHOD_DIR ROOT           the method's always-on text (method.json `context`), rendered
    render.py preface METHOD_DIR ROOT [k=v ...] the driver's preface for this method; k=v are the driver's facts (searches=400)

What a page may hold:

* `{{include: NAME}}`, alone on a line: the shared part NAME from the subagents directory, its own includes expanded too.
  The ten engineer pages carry `{{include: _engineer-common.md}}` (engineers/build.py writes it) instead of 9k of rules each.
* `{{cli:KEY}}` where the wording differs between CLIs, and only there: everywhere else a page speaks Claude Code's
  vocabulary, which each driver's preface maps onto its own tools. KEY is, in order:
  - `skill NAME`: the name this CLI loads a skill by (dsh: `kernel-wiki` for KernelWiki);
  - one of the method's own clauses (method.json `vocab`): text the method states only on a CLI that has, or lacks, a
    capability of its driver (`"unless": "subagent_events"`), or only while a switch of the method is on (`"env": "VAR"`:
    stated unless VAR is 0); its own `{{cli:...}}` are rendered too;
  - the driver's vocabulary (driver.json `vocab`), with `{root}` the install root as the agent sees it;
  - the driver's capabilities, a number or word of its `config` (the value the CLI itself is configured with, e.g.
    `job_wait_max_s`), and its `process`, `label` and `home`.
  Arguments are `key=value` or `key="value"` (a value may span lines) and fill the text's `{key}`.
An unknown KEY, or a missing part, leaves its marker in the page and is reported (exit 1); the other pages are still
written. A preface also takes `{{method:KEY}}` (the method's preface words) and `{{if NS:KEY}}...{{else}}...{{end}}`.
"""
import json
import os
import re
import shlex
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cli as C  # noqa: E402

INCLUDE = re.compile(r"^[ \t]*\{\{\s*include:\s*([\w.-]+)\s*\}\}[ \t]*$", re.M)
PLACE = re.compile(r"\{\{(cli|method):([\w-]+)((?:\s[^{}]*?)?)\}\}", re.S)
IF = re.compile(r"\{\{if (!?)(cli|method):([\w-]+)\}\}((?:(?!\{\{if ).)*?)(?:\{\{else\}\}((?:(?!\{\{if ).)*?))?\{\{end\}\}", re.S)
TAG_LINE = re.compile(r"^[ \t]*(\{\{(?:if [^}]*|else|end)\}\})[ \t]*\n", re.M)
VALUE_LINE = re.compile(r"^(\{\{(?:cli|method):[\w-]+\}\})\n", re.M)


def expand(text, lib, missing, depth=0):
    """`{{include: NAME}}` lines replaced by the parts in `lib`, recursively."""
    def part(m):
        path = Path(lib) / m.group(1)
        if depth > 4 or not path.is_file():
            missing.append(m.group(1))
            return m.group(0)
        return expand(path.read_text(), lib, missing, depth + 1).strip("\n")
    return INCLUDE.sub(part, text)


class Context:
    """What a placeholder resolves against: the run's CLI (cli.json), the method's manifest, the root being installed."""

    def __init__(self, cli, manifest, root="", facts=None, words=None):
        self.cli, self.manifest, self.root = cli or {}, manifest or {}, root
        self.facts, self.words = facts or {}, words or {}

    def gate(self, entry):
        if "env" in entry:                       # a method's switch (run.sh exports it): on unless it is 0
            return os.environ.get(entry["env"], "1") != "0"
        if "if" in entry:
            return C.capable(self.cli, entry["if"])
        if "unless" in entry:
            return not C.capable(self.cli, entry["unless"])
        return True

    def lookup(self, ns, key, args, missing):
        positional = [a for a in args if "=" not in a]
        named = dict(a.split("=", 1) for a in args if "=" in a)
        if ns == "method":
            if key in self.words:
                return str(self.words[key])
            missing.append(f"method:{key}")
            return None
        if key == "skill" and positional:
            return C.skill_name(self.cli, positional[0])
        clause = self.manifest.get("vocab", {}).get(key)
        if clause is not None:
            text = clause.get("text", "") if self.gate(clause) else clause.get("else", "")
            return self.render(C.fill(text, **named), missing)
        if key == "renamed_skills":
            return renamed_skills(self)
        words = self.cli.get("vocab", {})
        if key in words:
            return C.fill(words[key], root=self.root, home=self.cli.get("home", ""), **named)
        if key in self.facts:
            return str(self.facts[key])
        if key in self.cli.get("capabilities", {}):
            return str(self.cli["capabilities"][key])
        if key in self.cli.get("config", {}) and isinstance(self.cli["config"][key], (int, float, str)):
            value = self.cli["config"][key]          # a number the CLI is configured with, so a page and the CLI agree
            return f"{value:g}" if isinstance(value, float) else str(value)
        if key in ("process", "label", "home", "name") and key in self.cli:
            return str(self.cli[key])
        missing.append(f"cli:{key}")
        return None

    def truth(self, ns, key):
        if ns == "method":
            return bool(self.words.get(key))
        return bool(self.facts.get(key) or C.capable(self.cli, key))

    def render(self, text, missing, namespaces=("cli",)):
        def place(m):
            if m.group(1) not in namespaces:
                return m.group(0)
            try:
                args = shlex.split(m.group(3)) if m.group(3).strip() else []
            except ValueError:
                args = []
            value = self.lookup(m.group(1), m.group(2), args, missing)
            return m.group(0) if value is None else value
        return PLACE.sub(place, text)


def renamed_skills(ctx):
    """One preface row per method skill this CLI loads by another name (the driver's `renamed_skill_row`)."""
    row = ctx.cli.get("vocab", {}).get("renamed_skill_row")
    if not row:
        return ""
    names = list(ctx.manifest.get("skill_names", []))
    out = ""
    for name in names:
        new = C.skill_name(ctx.cli, name)
        if new != name:
            out += C.fill(row, old=name, new=new) + "\n"
    return out


def render_page(text, ctx, missing, include_lib=None):
    if include_lib:
        text = expand(text, include_lib, missing)
    return ctx.render(text, missing) if "{{" in text else text


def render_template(text, ctx, missing):
    """A driver's preface: tag lines vanish, a line holding one placeholder becomes its value (which ends its own line)."""
    text = VALUE_LINE.sub(r"\1", text)
    text = TAG_LINE.sub(r"\1", text)
    while True:
        m = IF.search(text)
        if not m:
            break
        neg, ns, key, yes, no = m.groups()
        keep = ctx.truth(ns, key) != bool(neg)
        text = text[:m.start()] + (yes if keep else (no or "")) + text[m.end():]
    return ctx.render(text, missing, namespaces=("cli", "method"))


def preface_words(method_dir, ctx, missing):
    """The method's words for the driver's preface, with its notes (each on a CLI that needs it) rendered and joined."""
    manifest = ctx.manifest
    words = dict(manifest.get("preface", {}).get("words", {}))
    words["subagents"] = bool(manifest.get("agents"))
    notes = ""
    for note in manifest.get("preface", {}).get("notes", []):
        if ctx.gate(note):
            notes += render_page((Path(method_dir) / note["file"]).read_text(), ctx, missing) + "\n"
    words["notes"] = notes
    return words


def root_shown(cli, root):
    """The install root as the agent's pages name it (Claude Code's home root is `~/.claude`)."""
    for r in (cli or {}).get("roots", []):
        if r["path"] == str(root):
            return r.get("shown", r["path"])
    return str(root)


def main(argv):
    cmd = argv[1] if len(argv) > 1 else ""
    missing = []
    if cmd == "roles":
        src, out = Path(argv[2]), Path(argv[3])
        out.mkdir(parents=True, exist_ok=True)
        for page in sorted(src.glob("*.md")):
            if not page.name.startswith("_"):
                (out / page.name).write_text(expand(page.read_text(), src, missing))
    elif cmd in ("page", "context", "preface"):
        cli = C.load()
        method_dir = Path(argv[3] if cmd == "page" else argv[2])
        manifest = C.method(method_dir)
        root = root_shown(cli, argv[4] if cmd == "page" else argv[3])
        ctx = Context(cli, manifest, root=root)
        if cmd == "page":
            sys.stdout.write(render_page(Path(argv[2]).read_text(), ctx, missing))
        elif cmd == "context":
            sys.stdout.write(render_page((method_dir / manifest["context"]).read_text(), ctx, missing))
        else:
            facts = {}
            for item in argv[4:]:
                k, _, v = item.partition("=")
                facts[k] = int(v) if v.strip().isdigit() else v
            ctx.facts = facts
            ctx.words = preface_words(method_dir, ctx, missing)
            template = (cli or {}).get("preface")
            if template:
                sys.stdout.write(render_template((Path(cli["driver_dir"]) / template).read_text(), ctx, missing))
    else:
        sys.exit(__doc__)
    if missing:
        print(f"render: unknown or missing {', '.join(sorted(set(missing)))}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
