#!/usr/bin/env python3
"""Every SGLang launch flag and SGLANG_* variable a skill names exists in the pinned engine, or says it does not.

    python3 agents/s800-old/skill_flags.py [--engine DIR] [FILE ...]   default: every skill page, subagent page and CLAUDE.md
    python3 agents/s800-old/skill_flags.py --notes --engine DIR         what the pages say that this engine does not bear out
    python3 agents/s800-old/skill_flags.py --record [--check]           after editing pages: rewrite (or check) engine_checked.json

The pages are written once and the engine's version changes under them (a task pins its own). The first form is the
check at writing time, against the version the pages were last checked on. `--notes` is the check at run time, against
the engine the engagement serves with: agents/s800-old/run.sh puts its output in the always-on file, so the agent is told
this engine's version and exactly where a page is out of date for it. A new SGLang version therefore needs no edit to
any page before a run; engine-check.sh shows what a version changes.

The engine is read from --engine, $SGLANG_SRC, /ref/sglang, or the newest ~/.cache/ssd-refs/sglang-* (the first
that exists; --notes takes --engine only). Launch flags are read from the source in every layout SGLang has used: the
fields of srt/server_args.py and of srt/arg_groups (an underscore a dash), field_order.py's names, and any literal
"--flag"; variables are any "SGLANG_..." literal. A flag or variable the engine
lacks is fine on a line that says why: an upstream PR (#12345), a backport, a patch, "not in 0.5.22", vLLM, or a
design's own switch (a patch adds it). Flags of our own tools (explore, roofline, profile-traffic, kbench, ...) and of
external commands on the same line are not SGLang's and are skipped.

 referencing an unmerged flag in a skill without noting its upstream PR or version status can mislead the agent into
passing an unsupported flag at launch or re-implementing stock functionality (e.g. `--enable-linear-lossless-verify`
from PR #42388 when running against SGLang 0.5.22).
"""
import argparse
import contextlib
import json
import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
FLAG = re.compile(r"(?<![\w/-])--([a-z][a-z0-9]+(?:-[a-z0-9]+)+)\b(?![-{*])")
ENV = re.compile(r"\bSGLANG_[A-Z0-9_]*[A-Z0-9]\b")
# A reason on the line: the thing is not stock, and the text says so.
SAYS_WHY = re.compile(r"#\d{4,6}|backport|not in (?:the pinned engine|0\.5\.\d\d|this engine)|absent|upstream|\bvLLM\b|vllm|"
                      r"\bpatch|a design|the design|its own switch|PR\b|newer|older|removed|renamed|was called|fork|"
                      r"earlier engagement|e\.g\.|for example|such as", re.I)
# Commands whose flags are not SGLang's.
OTHER_TOOL = re.compile(r"\b(?:explore|roofline|profile-traffic|kbench|workload\.py|machine|refs|prsearch|finish|setup-check|"
                        r"precision-check|git|ncu|nsys|pip|py-spy|curl|docker|nvidia-smi|pytest|torchrun|python3? -m (?!sglang)|"
                        r"sed|grep|tee|tail|head|find|sort|jq|du|ls|rsync|tar|ssh|run\.py|record_runs|task_build|calibrate)\b")


def engine_root(arg, only=False):
    cached = sorted((Path.home() / ".cache/ssd-refs").glob("sglang-*"), reverse=True)
    for c in ([arg] if only else [arg, os.environ.get("SGLANG_SRC"), "/ref/sglang", *map(str, cached)]):
        if c and (Path(c) / "python/sglang/srt").is_dir():
            return Path(c)
    return None


def engine_version(root):
    """The engine's version as it names itself: its git tag or commit, else its version file."""
    import subprocess
    try:
        out = subprocess.run(["git", "-C", str(root), "describe", "--tags", "--always"], capture_output=True, text=True, timeout=10)
        if out.returncode == 0 and out.stdout.strip():
            return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    for name in ("_version.py", "version.py"):
        with contextlib.suppress(OSError):
            m = re.search(r"""__version__\s*=\s*(?:version\s*=\s*)?['"]([^'"]+)['"]""", (root / "python/sglang" / name).read_text())
            if m:
                return m.group(1)
    return "an unnamed version"


def engine_names(root):
    srt = root / "python/sglang"
    flags, envs = set(), set()
    order = srt / "srt/arg_groups/field_order.py"
    if order.is_file():
        flags |= {"--" + n.replace("_", "-") for n in re.findall(r'"([a-z][a-z0-9_]+)"', order.read_text(errors="replace"))}
    for path in srt.rglob("*.py"):
        text = path.read_text(errors="replace")
        flags |= set(re.findall(r'["\'](--[a-z][a-z0-9-]+)["\']', text))
        # A flag is a field of the server's arguments: in srt/server_args.py before 0.5.22, in srt/arg_groups since.
        if "arg_groups" in path.parts or path.name == "server_args.py":
            flags |= {"--" + n.replace("_", "-") for n in re.findall(r"^\s{4}([a-z][a-z0-9_]+)\s*:", text, re.M)}
        envs |= set(ENV.findall(text))
    return flags, envs


# What the pages were last checked against, and the names they use that it lacks (each on a line that says why: an
# upstream PR, a patch). Written by --record; at run time a name from this list that the engine has is news for the agent.
CHECKED = HERE / "skills" / "serving-plan" / "engine_checked.json"
# A path into the engine's source.
ENGINE_PATH = re.compile(r"(?<![\w/.-])(?:python/sglang/|sglang/)?(srt/[\w/.-]+?\.(?:py|rs|cu|cuh|cpp|h))\b")
SHOWN = 14


def named(paths, ours):
    """Every SGLang flag and variable the pages name, with the page and whether its line says why it may be missing."""
    for path in paths:
        lines = path.read_text(errors="replace").splitlines()
        for n, line in enumerate(lines, 1):
            why = bool(SAYS_WHY.search(" ".join(lines[max(0, n - 3):n])))
            tool = OTHER_TOOL.search(line)
            for name, at in ([("--" + m.group(1), m.start()) for m in FLAG.finditer(line)]
                             + [(m.group(0), m.start()) for m in ENV.finditer(line)]):
                if name in ours or (name.startswith("--") and tool and tool.start() < at):
                    continue
                yield name, path, why


def record(root, paths, flags, envs, ours):
    """engine_checked.json's content: the version checked, and the names the pages use that it does not have."""
    missing = sorted({name for name, _, _ in named(paths, ours) if name not in (flags if name.startswith("--") else envs)})
    return json.dumps({"checked": engine_version(root), "not_in_checked": missing}, indent=1) + "\n"


def notes(root, paths, flags, envs, ours):
    """What the pages say that this engine does not bear out, as a section of the always-on file: names the pages use as
    stock that it lacks, names the pages call missing that it has, and source paths the pages cite that it has moved."""
    lacking, arrived, moved = {}, {}, {}
    have = lambda name: name in (flags if name.startswith("--") else envs)  # noqa: E731
    for name, path, why in named(paths, ours):
        if not have(name) and not why:
            lacking.setdefault(name, path.name)
    try:
        checked = json.loads(CHECKED.read_text())
    except (OSError, ValueError):
        checked = {}
    for name in checked.get("not_in_checked") or []:
        if have(name):
            arrived[name] = ""
    for path in paths:
        for m in ENGINE_PATH.finditer(path.read_text(errors="replace")):
            if not (root / "python/sglang" / m.group(1)).exists():
                moved.setdefault(m.group(1), path.name)
    def listed(found):
        names = sorted(found)
        return ", ".join(f"`{x}`" for x in names[:SHOWN]) + (f" and {len(names) - SHOWN} more" if len(names) > SHOWN else "")
    out = ["## This engine", "",
           f"`{root}` is SGLang {engine_version(root)}. The skills and role pages were last checked against "
           f"{checked.get('checked') or 'another version'}, so where a page and this engine differ the engine is right: its "
           f"`--help`, its source, its startup log."]
    if lacking:
        out.append(f"- **Named in the pages, not in this engine** (do not launch them; a design that needs one builds it): {listed(lacking)}.")
    if arrived:
        out.append(f"- **Called missing, upstream-only or patch-only in the pages, present in this engine** (stock here: use it, "
                   f"do not build it): {listed(arrived)}.")
    if moved:
        out.append(f"- **Source paths the pages cite that this engine does not have** (moved or renamed: `grep -rn` for the "
                   f"class or function before editing): {listed(moved)}.")
    if not (lacking or arrived or moved):
        out.append("Every flag, variable and source path the pages name exists in it.")
    return "\n".join(out)


def own_flags():
    """Flags our own tools define (argparse), so a skill's `explore ... --signal` is not taken for SGLang's."""
    out = set()
    for path in (HERE / "skills").rglob("*"):
        if path.is_file() and path.suffix not in (".md", ".json", ".txt") and path.stat().st_size < 2_000_000:
            text = path.read_text(errors="replace")
            out |= set(re.findall(r'add_argument\(\s*["\'](--[a-z][a-z0-9-]+)', text))
    return out


def files_default():
    """Pages that speak of SGLang. Another project's engineer page names that project's flags (vLLM, TensorRT-LLM, ...)."""
    out = (sorted((HERE / "skills").glob("*/*.md")) + sorted((HERE / "adapter" / "skills").glob("*/*.md"))
           + sorted((HERE / "subagents").glob("*.md")) + sorted((HERE / "adapter" / "agents").glob("*.md"))
           + [HERE / "CLAUDE.md", HERE / "adapter" / "ADAPTER.md"])
    return [p for p in out if p.is_file() and not (p.name.endswith("-engineer.md") and p.name != "sglang-engineer.md")]


def check(paths, flags, envs, ours):
    found = []
    for path in paths:
        lines = path.read_text(errors="replace").splitlines()
        for n, line in enumerate(lines, 1):
            if SAYS_WHY.search(" ".join(lines[max(0, n - 3):n])):     # the reason may open the sentence a line or two up
                continue
            tool = OTHER_TOOL.search(line)
            for m in FLAG.finditer(line):
                flag = "--" + m.group(1)
                if flag in flags or flag in ours:
                    continue
                if tool and tool.start() < m.start():
                    continue
                found.append((path, n, flag, line.strip()))
            for m in ENV.finditer(line):
                if m.group(0) not in envs:
                    found.append((path, n, m.group(0), line.strip()))
    return found


def tool_assumptions(root):
    """What S800's own tools assume of the engine's source, each as (what, holds, what depends on it). A version that
    breaks one is where a tool needs a look; nothing else in S800 reads the engine's internals."""
    srt = root / "python/sglang"
    def has(pattern, glob="*.py"):
        rx = re.compile(pattern)
        return any(rx.search(p.read_text(errors="replace")) for p in srt.rglob(glob))
    frames = ("decode_cuda_graph_runner.py", "prefill_cuda_graph_runner.py", "eager_runner.py", "cuda_graph_runner.py")
    return [
        ("the server starts as `python -m sglang.launch_server`", (srt / "launch_server.py").is_file(),
         "the hooks' server-start rule; serve.sh"),
        ("the model runner wraps each forward in a `step[...]` span, or has a runner file profile-traffic knows",
         has(r"step\["), "profile-traffic and `roofline step` split decode from prefill by it")
        if has(r"step\[") else
        ("the model runner wraps each forward in a `step[...]` span, or has a runner file profile-traffic knows",
         any(any(srt.rglob(f)) for f in frames), "profile-traffic and `roofline step` split decode from prefill by it"),
        ("srt/utils/nvtx_utils.py has profile_range", "def profile_range" in ((srt / "srt/utils/nvtx_utils.py").read_text(errors="replace")
                                                                               if (srt / "srt/utils/nvtx_utils.py").is_file() else ""),
         "a builder's `design:P<k>` spans (the brief leaves the line out when it is missing)"),
        ("launch flags can be read from the source (server_args.py or arg_groups)", len(engine_names(root)[0]) > 200,
         "this checker and the engine notes"),
    ]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="*")
    ap.add_argument("--engine")
    ap.add_argument("--notes", action="store_true", help="the always-on section for the engine at --engine; nothing without one")
    ap.add_argument("--record", action="store_true", help="rewrite engine_checked.json from the engine the pages are checked on")
    ap.add_argument("--check", action="store_true", help="with --record: exit 1 when engine_checked.json is stale, and write nothing")
    ap.add_argument("--tools", action="store_true", help="what S800's tools assume of the engine at --engine, and whether it holds")
    a = ap.parse_args()
    root = engine_root(a.engine, only=a.notes)
    if not root:
        if not a.notes:
            print("skipped: no SGLang source (--engine, $SGLANG_SRC, /ref/sglang or the refs cache)")
        return 0
    if a.tools:
        rows = tool_assumptions(root)
        for what, ok, uses in rows:
            print(f"  {'ok  ' if ok else 'FAIL'} {what}  ({uses})")
        return 0 if all(ok for _, ok, _ in rows) else 1
    flags, envs = engine_names(root)
    paths = [Path(f) for f in a.files] or files_default()
    if a.notes:
        print(notes(root, paths, flags, envs, own_flags()))
        return 0
    if a.record:
        text = record(root, paths, flags, envs, own_flags())
        if a.check:
            try:
                was = json.loads(CHECKED.read_text()).get("checked")
            except (OSError, ValueError):
                was = None
            if was and was != engine_version(root):     # another version's source on this machine: nothing to compare
                print(f"skipped: {CHECKED.name} was checked against {was}, and {root} is {engine_version(root)}")
                return 0
            stale = not CHECKED.is_file() or CHECKED.read_text() != text
            print(f"{CHECKED.name} is {'STALE: run agents/s800-old/skill_flags.py --record' if stale else 'current'} (against {root})")
            return 1 if stale else 0
        CHECKED.write_text(text)
        print(f"wrote {CHECKED} ({len(json.loads(text)['not_in_checked'])} names the pages use that {engine_version(root)} lacks)")
        return 0
    found = check(paths, flags, envs, own_flags())
    for path, n, name, line in found:
        shown = path.relative_to(HERE.parents[1]) if path.is_absolute() and path.is_relative_to(HERE.parents[1]) else path
        print(f"{shown}:{n}: {name} is not in {root}: {line[:160]}")
    print(f"{len(found)} name{'s' if len(found) != 1 else ''} the engine lacks, in {len(paths)} files "
          f"({len(flags)} flags, {len(envs)} variables in {root})")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
