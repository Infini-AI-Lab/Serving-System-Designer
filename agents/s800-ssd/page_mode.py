#!/usr/bin/env python3
"""The always-on page for the engagement's loops (run.sh's always_on): CLAUDE.md holds a few passages in more than one
wording, between `<!-- when: MODE ... -->` and `<!-- end -->`, and this filter keeps the one for the mode and drops the
markers.

    page_mode.py MODE < page > page          MODE: catalog | advise | single

catalog: the outer loop designs and the main agent chooses among its offers. advise: the main agent takes techniques
and designs of its own, and the outer loop's offers compete with them. single: no outer loop follows the engagement
(the Hermit stream is off), so the page describes one loop and the designer and the scout are the main agent's own.
"""
import re
import sys

WHEN = re.compile(r"^<!-- when: ([a-z ]+) -->\s*$")
END = re.compile(r"^<!-- end -->\s*$")


def mode_of(source, hermit_on):
    """The wording for a design source (run.sh's S800_DESIGN_SOURCE) and whether the Hermit stream is on."""
    if not hermit_on:
        return "single"
    return "catalog" if source == "catalog" else "advise"


def render(text, mode):
    out, keep = [], True
    for line in text.splitlines(keepends=True):
        m = WHEN.match(line)
        if m:
            keep = mode in m.group(1).split()
        elif END.match(line):
            keep = True
        elif keep:
            out.append(line)
    return "".join(out)


if __name__ == "__main__":
    sys.stdout.write(render(sys.stdin.read(), sys.argv[1] if len(sys.argv) > 1 else "catalog"))
