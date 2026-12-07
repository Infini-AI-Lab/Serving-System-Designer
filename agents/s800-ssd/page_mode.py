#!/usr/bin/env python3
"""The always-on page for the engagement's loops (run.sh's always_on): CLAUDE.md holds a few passages in more than one
wording, between `<!-- when: MODE ... -->` and `<!-- end -->`, and this filter keeps the one for the mode and drops the
markers.

    page_mode.py MODE < page > page          MODE: catalog | advise | single, with ",discoveries" when that is on

catalog: the outer loop designs and the main agent chooses among its offers. advise: the main agent takes techniques
and designs of its own, and the outer loop's offers compete with them. single: no outer loop follows the engagement
(the Hermit stream is off), so the page describes one loop and the designer and the scout are the main agent's own.
A switch adds a word to the mode, comma-separated: `discoveries` (harness.toml's `discoveries`, on by default) keeps the
passages under `<!-- when: discoveries -->`, and `<!-- when: catalog+discoveries -->` is kept only when both words are in
the mode. With the switch off those passages go, and the page reads as it did before the switch existed.
"""
import re
import sys

WHEN = re.compile(r"^<!-- when: ([a-z +]+) -->\s*$")
END = re.compile(r"^<!-- end -->\s*$")


def mode_of(source, hermit_on):
    """The wording for a design source (run.sh's S800_DESIGN_SOURCE) and whether the Hermit stream is on."""
    if not hermit_on:
        return "single"
    return "catalog" if source == "catalog" else "advise"


def modes_of(mode):
    """The words of a mode: "catalog,discoveries" -> {"catalog", "discoveries"}."""
    return {w for w in re.split(r"[,\s]+", mode or "") if w}


def kept(words, modes):
    """Whether a passage marked `when: WORDS` is kept: one of its words is in the mode (`a+b`: both are)."""
    return any(all(part in modes for part in w.split("+")) for w in words.split())


def render(text, mode):
    out, keep, modes = [], True, modes_of(mode)
    for line in text.splitlines(keepends=True):
        m = WHEN.match(line)
        if m:
            keep = kept(m.group(1), modes)
        elif END.match(line):
            keep = True
        elif keep:
            out.append(line)
    return "".join(out)


if __name__ == "__main__":
    sys.stdout.write(render(sys.stdin.read(), sys.argv[1] if len(sys.argv) > 1 else "catalog"))
