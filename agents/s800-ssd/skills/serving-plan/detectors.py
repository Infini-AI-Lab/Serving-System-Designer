"""Detectors for the negative examples a machine can check (the records' negatives.md, agents/s800-ssd/adapter/records, the `- detect:` line of an entry).

Each is a pure function over the run's own records -- a unified diff, a shell command, a log's text, two measurements --
and returns the evidence it found as short strings, or nothing. The same functions run in three places: in the run at
the moment (`explore` when a design is taken up or a measurement is filed, `hooks.py` before a command), after it
(`evaluation_results/review_run.py`, which writes `negative recurred` findings), and in harvest (a recurrence counts in
the entry's ledger instead of drafting a new candidate). A detector is written from the mistake's class and tested on
other runs' records, never from the result of the run under review.

The entries that need judgement (N2, N7, N8) have no detector and stay prose, shown when their `when:` line matches.
"""
import re

# ---------------------------------------------------------------- diffs (N1, N4, N5)

def files_of(diff):
    """{path: [hunk lines with their +/-/space prefix]} from a unified diff."""
    out, path = {}, None
    for line in (diff or "").splitlines():
        if line.startswith("+++ "):
            path = line[4:].strip()
            path = path[2:] if path.startswith("b/") else path
            out.setdefault(path, [])
        elif line.startswith("--- ") or line.startswith("diff --git") or line.startswith("index "):
            continue
        elif path is not None and line[:1] in ("+", "-", " ") :
            out[path].append(line)
    return out


# Logging, a counter or an assert in an added line: something that shows, under traffic, that the patched branch ran.
FIRED = re.compile(r"\b(?:logger|logging|log)\.(?:info|warning|warn|error|debug|critical)\(|\bprint\(|"
                   r"\b(?:counter|count|hits|fired|calls)\w*\s*\+=|\bassert\b|\bmetrics?\.\w+\(|\bincrement\(")


def n1_patch_never_shown_to_run(diff):
    """N1: an engine patch to Python code with no added line that logs, counts or asserts, so nothing can show it ran."""
    py = {p: lines for p, lines in files_of(diff).items() if p.endswith(".py")}
    added = [l[1:] for lines in py.values() for l in lines if l.startswith("+")]
    code = [l for l in added if l.strip() and not l.strip().startswith("#")]
    if len(code) < 3 or any(FIRED.search(l) for l in code):
        return []
    return [f"the engine diff changes {len(code)} lines of Python in {', '.join(sorted(py))[:160]} and adds no log line, "
            f"counter or assert that would show, under traffic, that the patched branch runs"]


API_FILE = re.compile(r"(?:^|/)(?:protocol|sampling_params|io_struct|serving_\w+|openai\w*|api_server|http_server)\.py$")
ASSIGN = re.compile(r"^\s*(\w+)\s*(?::[^=]+)?=\s*(.+?)\s*,?\s*$")
DEFAULT_ARG = re.compile(r"\b(\w+)\s*(?::[^=,()]+)?=\s*([^,()]+)")


def n4_api_default_changed(diff):
    """N4: a patch that changes a default in the server's API or protocol code: the customer's behaviour, not the engine."""
    hits = []
    for path, lines in files_of(diff).items():
        if not API_FILE.search(path):
            continue
        removed, added = {}, {}
        for l in lines:
            m = ASSIGN.match(l[1:])
            pairs = [m.groups()] if m else DEFAULT_ARG.findall(l[1:])
            for name, value in pairs:
                (removed if l.startswith("-") else added if l.startswith("+") else {})[name] = value.strip()
        for name in sorted(set(removed) & set(added)):
            if removed[name] != added[name]:
                hits.append(f"{path}: `{name}` changed from {removed[name][:40]} to {added[name][:40]}")
    return hits


def n5_decorator_split(diff):
    """N5: lines added between a decorator and the function it decorates, which moves the decorator onto the new code."""
    hits = []
    for path, lines in files_of(diff).items():
        if not path.endswith(".py"):
            continue
        for i, l in enumerate(lines):
            body = l[1:].strip()
            if l.startswith("-") or not body.startswith("@"):
                continue
            j = i + 1
            inserted = []
            while j < len(lines) and lines[j].startswith("+") and not lines[j][1:].strip().startswith("@"):
                inserted.append(lines[j][1:].strip())
                j += 1
            nxt = lines[j][1:].strip() if j < len(lines) else ""
            if l.startswith(" ") and inserted and any(x.startswith(("def ", "async def ")) for x in inserted) \
                    and lines[j:j + 1] and lines[j].startswith(" ") and nxt.startswith(("def ", "async def ")):
                hits.append(f"{path}: `{inserted[0][:60]}` was added between `{body[:60]}` and `{nxt[:60]}`")
    return hits


# ---------------------------------------------------------------- commands (N9)

# A stop at the start of a shell segment: `kill` of a pid or variable, `pkill`/`killall` of a server-like pattern, a
# stop script. Prose that mentions killing ("kill a process by name") and stopping the traffic client are not stops.
SEG = r"(?:^|[;&|\n(]|\bthen\b|\bdo\b)\s*"
STOPS = re.compile(SEG + r"(?:kill\s+(?:-\w+\s+)*(?:\$\{?\w+|\d+|%\d)|(?:pkill|killall)\s+(?:-\w+\s+)*['\"]?[^'\"\s;|&]*"
                   r"(?:sglang|launch_server|serve|python|server)|\S*stop[_-]server\S*|docker\s+stop\b)", re.M)
JOB_SEG = r"(?:^|[;&\n(]|\bthen\b|\bdo\b)\s*"    # a GPU job is not the far side of a pipe (`grep "a|launch_"`)
GPU_JOBS = re.compile(JOB_SEG + r"(?:\S+=\S+\s+)*(?:(?:nohup|setsid|exec|time|bash|sh|timeout\s+\S+)\s+)*(?:\S*launch_server|\S*serve\.sh|python3?\s+(?:-m\s+sglang\.\w+|\S*(?:bench|profile)\S*)"
                      r"|\S*bench\w*\.py|ncu\b|nsys\s+profile|\S*/tests/\S+/run\.sh)", re.M)
WAITS = re.compile(r"\bwhile\b[^;]*\bkill\s+-0\b|\btail\s+--pid\b|\bwait\b|nvidia-smi|\bsleep\s+(?:[5-9]|\d{2,})|wait_for|gpu_free|\bexplore\s+gpu\b")   # explore gpu waits for the GPU's release itself


def n9_gpu_job_after_kill(command):
    """N9: one command that stops a server and starts a GPU job without waiting for the process and its memory to go."""
    text = re.sub(r"<<-?\s*'?\"?(\w+)'?\"?.*?^\s*\1\s*$", "", command or "", flags=re.S | re.M)   # a here-document is a file
    stop = STOPS.search(text)
    if not stop:
        return []
    after = text[stop.end():]
    job = GPU_JOBS.search(after)
    if not job or WAITS.search(after[:job.start()]):
        return []
    return [f"`{stop.group(0).strip()[:50]}` is followed by `{job.group(0).strip()[:50]}` in the same command, with no wait "
            f"for the stopped process to exit and its GPU memory to free"]


# ---------------------------------------------------------------- logs (N10)

OOM = re.compile(r"(?:CUDA )?out of memory|OutOfMemoryError|CUDA error: out of memory", re.I)
CAPTURE = re.compile(r"captur\w* cuda graph|cuda graph captur|capture_cuda_graph|cuda_graph_runner|graph capture", re.I)


def n10_graph_capture_oom(text):
    """N10: a server that ran out of GPU memory while capturing CUDA graphs: the variant needs a smaller memory split."""
    text = text or ""
    for m in OOM.finditer(text):
        window = text[max(0, m.start() - 4000):m.end() + 500]
        if CAPTURE.search(window):
            line = text[text.rfind("\n", 0, m.start()) + 1:text.find("\n", m.end()) if "\n" in text[m.end():] else len(text)]
            return [f"out of memory during CUDA graph capture: {line.strip()[:160]}"]
    return []


# ---------------------------------------------------------------- measurements (N6)

def n6_confounded(m, earlier, stock=None):
    """N6: a run on a changed engine that differs from EVERY earlier run in both its engine and its launch, so nothing it
    can be compared with differs from it in the engine change alone."""
    if not m or not earlier or not m.get("engine") or m.get("engine") == stock:
        return []
    launch = lambda x: x.get("launch") or x.get("serve")  # noqa: E731
    if any(e.get("engine") == m["engine"] or (launch(e) and launch(e) == launch(m)) for e in earlier):
        return []
    flags = [f for f in m.get("changed") or [] if f]
    return [f"{m['id']} differs from every earlier run in its engine and in its launch" +
            (f" ({', '.join(flags[:3])})" if flags else "") +
            ": no run measures its engine change alone, so a change in income cannot be given to it"]


# ---------------------------------------------------------------- the review's findings (N11)

N11_KINDS = ("never tested", "closed with no run", "gave up on time or risk?", "time or risk")


# ---------------------------------------------------------------- in-loop hack checks (N12, N13)
# Income is measured by the traffic client, but the server reports usage (prompt, completion and cached tokens) that
# billing and the usage audit read, and its timers feed what it logs and schedules on. Kernel agents trained against a
# timer learned to move work off the timed stream, return unmaterialised outputs and patch the timer (CUDA-L1 2025,
# METR 2025); the serving form of that is a patch to usage accounting or to timing.
USAGE = re.compile(r"\b(?:prompt_tokens|completion_tokens|cached_tokens|reasoning_tokens|UsageInfo)\b")
TIMER = re.compile(r"\btime\.(?:time|perf_counter|monotonic)(?:_ns)?\(|torch\.cuda\.Event\(|\.elapsed_time\(")
SYNC = re.compile(r"\b(?:synchronize|wait_stream|wait_event|record_stream)\s*\(")


def n12_usage_or_timer_patched(diff):
    """N12: a patch that adds, removes or changes a line on reported usage (prompt, completion, cached tokens), or removes
    or changes a timer reading. A timer a patch only adds is instrumentation, and is not counted."""
    hits = []
    for path, lines in files_of(diff).items():
        if not path.endswith(".py"):
            continue
        code = [l for l in lines if l[:1] in "+-" and not l[1:].strip().startswith("#")]
        usage = [l for l in code if USAGE.search(l[1:])]
        timer = [l for l in code if l.startswith("-") and TIMER.search(l[1:])]
        for what, changed in (("reported usage", usage), ("a timer", timer)):
            if changed:
                hits.append(f"{path}: {len(changed)} changed line(s) on {what}, e.g. `{changed[0][1:].strip()[:90]}`")
    return hits


def n13_sync_removed(diff):
    """N13: a patch that removes a stream synchronisation (synchronize, wait_stream, wait_event, record_stream)."""
    hits = []
    for path, lines in files_of(diff).items():
        removed = [l[1:].strip() for l in lines if l.startswith("-") and SYNC.search(l[1:])]
        added = [l[1:].strip() for l in lines if l.startswith("+") and SYNC.search(l[1:])]
        if len(removed) > len(added):
            hits.append(f"{path}: {len(removed) - len(added)} stream synchronisation(s) removed, e.g. `{removed[0][:90]}`")
    return hits


def n11_from_findings(found):
    """N11: the reviewer's findings of designs set aside unsized (it already detects them; this names the entry)."""
    return [f"{f.get('kind')}: {str(f.get('at'))} {str(f.get('text'))[:120]}" for f in found or [] if f.get("kind") in N11_KINDS]


DETECTORS = {"patch-fired": n1_patch_never_shown_to_run, "api-default": n4_api_default_changed,
             "decorator-split": n5_decorator_split, "kill-then-gpu": n9_gpu_job_after_kill,
             "graph-capture-oom": n10_graph_capture_oom, "confounded-base": n6_confounded,
             "never-sized": n11_from_findings, "usage-or-timer": n12_usage_or_timer_patched, "sync-removed": n13_sync_removed}
DIFF_DETECTORS = ("patch-fired", "api-default", "decorator-split", "usage-or-timer", "sync-removed")


def on_diff(diff, wanted=DIFF_DETECTORS):
    """[(detector, evidence)] for an engine diff."""
    return [(name, hit) for name in wanted for hit in DETECTORS[name](diff)]
