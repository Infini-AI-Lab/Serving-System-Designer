#!/usr/bin/env python3
"""`skill_names.py <skills dir> [<page dir> ...]`: give every installed skill a name dsh can load.

dsh accepts a skill name only in the Agent Skills grammar, lowercase words joined by hyphens, and leaves any other skill
out of its catalog and refuses it in its `skill` tool ("invalid skill name"). KDA's KernelWiki is named `KernelWiki`, so on
dsh it could not be used at all. This rewrites such a name in the skill's frontmatter to its lowercase form, and the
name as a code span (`KernelWiki`) in the pages under the other directories, the subagent role files that name it. The
directory keeps its name: paths to the skill's files stay as they are. Prints each rename.
"""
import pathlib
import re
import sys

VALID = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")


def dsh_name(name):
    words = re.sub(r"([a-z0-9])([A-Z])", r"\1-\2", name)
    return "-".join(w for w in re.split(r"[^a-z0-9]+", words.lower()) if w)


def main():
    skills, pages = pathlib.Path(sys.argv[1]), [pathlib.Path(d) for d in sys.argv[2:]]
    renames = {}
    for page in sorted(skills.glob("*/SKILL.md")):
        text = page.read_text()
        m = re.search(r"\A---\n(?:.*\n)*?name:[ \t]*['\"]?([^'\"\n]+?)['\"]?[ \t]*\n", text)
        if not m or VALID.match(m.group(1)):
            continue
        new = dsh_name(m.group(1))
        page.write_text(text[:m.start(1)] + new + text[m.end(1):])
        renames[m.group(1)] = new
        print(f"skill_names: {m.group(1)} -> {new}")
    for d in pages:
        for page in d.rglob("*.md") if d.is_dir() else []:
            text = page.read_text()
            out = text
            for old, new in renames.items():
                out = out.replace(f"`{old}`", f"`{new}`")
            if out != text:
                page.write_text(out)


if __name__ == "__main__":
    main()
