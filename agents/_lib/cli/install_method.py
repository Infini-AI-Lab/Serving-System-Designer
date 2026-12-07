#!/usr/bin/env python3
"""`install_method.py METHOD_DIR`: install a method (its method.json) into every root of this run's CLI ($AGENT_LOGS/cli.json).

Into each root, in this order: the method's skills (every directory its manifest lists: a method with a Hermit adapter
keeps its tools in one and the adapter's pages in another), then the external skills present (KDA's), then the subagent
role pages (shared parts put back in, the ones config turns off left out, in the form the CLI reads), then the method's
records (`records` in its manifest: reference pages of earlier engagements, installed at the root's records/, beside
skills/, and read by both of a method's loops), then the learned layer laid over them; then the cards discovered in
earlier engagements (`discovered`: files kept with the skills, each skill's beside its own catalog, installed with the
skills and dropped from the installed skills while the switch it names is off). A method with a Hermit adapter (`adapter` in its manifest) names what of it exists only for its
self-improving stream (`when_on`: the adapter's ADAPTER.md, which the method's run.sh composes into the always-on file,
and pages or settings only the stream writes): those are installed only when the method's run.sh has the stream on (it
sets the variable the manifest names to 1), and are absent otherwise, so that an engagement without the stream gets the
method as it is without it; every page rendered for this CLI and this root (render.py); a path to Claude Code's skill root in a page
the method did not write (an external or learned one) pointed at this root; the CLI's own rules on skill names; and
process_safety.md in this CLI's words. The always-on file is the method's own (its run.sh), since it composes it.

Prints what is worth a line in harness.log; exit 1 after installing everything when a page kept a marker it could not
fill (a missing shared part, an unknown {{cli:KEY}}), naming it.
"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cli as C  # noqa: E402
import render as R  # noqa: E402

CLAUDE_SKILLS = "~/.claude/skills/"


def copy_tree(src, dst):
    """`cp -r SRC/. DST/`: modes kept, existing files replaced, nothing removed."""
    shutil.copytree(src, dst, dirs_exist_ok=True, copy_function=shutil.copy, symlinks=True)


def pages(*dirs):
    for d in dirs:
        if d.is_dir():
            yield from sorted(p for p in d.rglob("*") if p.is_file())


def external_dir(manifest):
    ext = manifest.get("external_skills") or {}
    return Path(os.environ.get(ext["env"]) or ext["default"]) if ext else None


def install(method_dir, cli, config):
    manifest = C.method(method_dir)
    said, missing = [], []
    agents = manifest.get("agents")
    roles = {}
    if agents:
        lib = method_dir / agents["dir"]
        off = {name for name in str(config.get(agents.get("off", ""), "") or "").replace(",", " ").split()}
        found = sorted(lib.glob("*.md")) + [p for d in agents.get("more", []) for p in sorted((method_dir / d).glob("*.md"))]
        for page in found:
            if not page.name.startswith("_") and page.stem not in off:
                gone = []
                roles[page.name] = R.expand(page.read_text(), lib, gone)
                if gone:
                    said.append(f"render: {page.name} names a shared part that is missing ({', '.join(gone)}); "
                                "it was installed with the marker")
                    missing += gone
    overlay = method_dir / manifest["overlay"] if manifest.get("overlay") else None
    sub = cli.get("subagents", {})
    for root in cli["roots"]:
        path, shown = Path(root["path"]), root["shown"]
        ctx = R.Context(cli, manifest, root=shown)
        skills = path / "skills"
        skills.mkdir(parents=True, exist_ok=True)
        for src in manifest.get("skills", []):
            copy_tree(method_dir / src, skills)
        records = method_dir / manifest["records"] if manifest.get("records") else None
        if records and records.is_dir():
            (path / "records").mkdir(parents=True, exist_ok=True)
            copy_tree(records, path / "records")
        ext = external_dir(manifest)
        if ext and ext.is_dir():
            try:
                copy_tree(ext, skills)
            except (OSError, shutil.Error):
                pass                                   # an engagement without them is diminished, not broken
        if roles:
            target = path / sub["dir"]
            target.mkdir(parents=True, exist_ok=True)
            for name, text in roles.items():
                text = R.render_page(text, ctx, missing)
                if sub.get("convert"):                # Codex: a custom agent in TOML
                    tmp = target / (name + ".tmp")
                    tmp.write_text(text)
                    subprocess.run([sys.executable, str(Path(cli["driver_dir"]) / sub["convert"]), str(tmp),
                                    str(target / (Path(name).stem + sub.get("ext", ".toml")))], check=True)
                    tmp.unlink()
                else:
                    (target / name).write_text(text)
        adapter = manifest.get("adapter") or {}
        if adapter:
            on = os.environ.get(adapter.get("env") or "", "") == "1"
            for rel in adapter.get("when_on") or []:
                src, dst = method_dir / adapter["dir"] / rel, path / rel
                if on and rel == "ADAPTER.md" and src.is_file():
                    dst.write_text(R.render_page(src.read_text(), ctx, missing))
                elif not on and dst.is_file():
                    dst.unlink()                      # copied with the adapter's skills above, or left by an earlier run
        # The learned layer (agents/s800-old/learned, and a staged adapter's over it): files promoted from earlier engagements,
        # laid over what was just installed. A learned page edited from a source page may still name a shared part.
        if overlay and overlay.is_dir():
            if (overlay / "skills").is_dir():
                copy_tree(overlay / "skills", skills)
            if (overlay / "agents").is_dir():
                (path / "agents").mkdir(parents=True, exist_ok=True)
                copy_tree(overlay / "agents", path / "agents")
            for d in (path / "agents", path / "subagents"):
                for page in sorted(d.glob("*.md")) if d.is_dir() and agents else []:
                    text = page.read_text()
                    if R.INCLUDE.search(text):
                        gone = []
                        page.write_text(R.expand(text, method_dir / agents["dir"], gone))
                        if gone:
                            said.append(f"render: a learned role page names a shared part that is missing ({', '.join(gone)})")
                            missing += gone
        # Cards promoted from earlier engagements' discoveries (`discovered`: kept with the skills, each skill's in a file
        # beside its catalog and never in it), installed with the skills above; while the switch it names is off, the
        # installed skills hold none of them (`files`: globs under skills/).
        found = manifest.get("discovered") or {}
        if found:
            if os.environ.get(found.get("env") or "", "1") == "0":
                for pattern in found.get("files") or []:
                    for page in sorted(skills.glob(pattern)):
                        page.unlink()
        for page in pages(skills, path / "agents", path / "subagents", path / "records"):
            if page.suffix == ".md":
                try:
                    text = page.read_text()
                except UnicodeDecodeError:
                    continue
                if "{{cli:" in text:
                    page.write_text(R.render_page(text, ctx, missing))
        # A page the method did not write (KDA's skills, a learned page) may name Claude Code's skill root; on any other
        # root that path does not exist, so it is pointed at this one.
        if shown != CLAUDE_SKILLS.rsplit("/skills/", 1)[0]:
            for page in pages(skills, path / "subagents", path / "agents", path / "records"):
                try:
                    text = page.read_text()
                except UnicodeDecodeError:
                    continue
                if CLAUDE_SKILLS in text:
                    page.write_text(text.replace(CLAUDE_SKILLS, f"{path}/skills/"))
        # A CLI with rules of its own on what a skill may be called fixes the installed names (dsh: KernelWiki).
        if cli.get("skill_names"):
            run = subprocess.run([sys.executable, str(Path(cli["driver_dir"]) / cli["skill_names"]), str(skills),
                                  str(path / "subagents"), str(path / "agents")], capture_output=True, text=True)
            out = (run.stdout + run.stderr).strip()
            if run.returncode:
                out = f"skill_names failed: {out}"
            if out:
                said.append(out)
        # Not a skill: a page read once, early. It is about the processes that ARE this session, so it is the CLI's.
        safety = (Path(cli["lib"]) / "process_safety.md").read_text()
        for old, new in cli.get("process_safety", []):
            safety = safety.replace(old, new)
        (path / "process_safety.md").write_text(safety)
    if missing:
        said.append(f"render: left unfilled: {', '.join(sorted(set(missing)))}")
    return said, bool(missing)


def main():
    method_dir = Path(sys.argv[1]).resolve()
    cli = C.load()
    said, bad = install(method_dir, cli, C.agent_config())
    for line in said:
        print(line)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
