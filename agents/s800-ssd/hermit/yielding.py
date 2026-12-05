#!/usr/bin/env python3
"""When the stream gives way to the agent.

The engagement's budget is wall-clock time, and it is the agent's: serving-system design is what the run is for, and
harness learning is worth having only where it costs that work nothing. The stream never pauses the agent and the
agent never waits for it. What is left is what the two share, and for each the stream is the one that gives way:

  the machine   The learner's sessions run at the lowest CPU and IO priority (`lower_priority`), so they take a core
                only when the server, the load generator and the agent's builds leave one idle. They use no GPU.
  the account   The learner is on the agent's own model and account. Claude Code reports the account's usage meter in
                its event log (`rate_limit_event`: the share of each window used). At or over `yield_at` of any window
                the stream opens no update and drops the one in flight (`over`): what is left of the window is the
                agent's. When the agent's own session or a learner's session is refused for a quota/rate limit, the
                stream pauses for `REFUSED_HOLD_S` (`give_way`) and re-checks afterward rather than terminating before
                its freeze. Setting `--yield-at` above 1 disables the usage-window threshold when external login
                rotation or runner pause handling manages quota.
  the context   What the agent is told is one notice per revision with the changed text in it, at a boundary the agent
                chose (explore's stream_news), so a revision costs it no tool call and no re-reading.

    yielding.py --logs DIR --out DIR [--yield-at 0.75]      what the stream would do now, and why

Nothing here reads a credential: the meter is in the event logs the CLI writes (the agent's transcript, the learner's
own session logs).
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

YIELD_AT = 0.75             # of any usage window; Claude Code's own warning threshold
REFUSED_HOLD_S = 900        # with the meter taken out (yield_at over 1): how long a refusal holds the stream
TAIL = 4_000_000            # bytes of an event log read back for its newest meter reading
# An account that stopped serving: a subscription's usage limit, a rate limit the CLI's own retries did not get past,
# a key out of credit. Not a context overflow or a dropped stream: those are the session's, not the account's.
LIMIT = re.compile(r"hit your .{0,40}limit|usage limit|limit reached|rate.?limit|too many requests|(^|[^0-9])429([^0-9]|$)|"
                   r"key limit exceeded|insufficient (credit|balance|fund|quota)|exceeded your current quota|payment required|"
                   r"out of credits?|credit balance|spend(ing)? limit|(^|[^0-9])402([^0-9]|$)", re.I)


def lower_priority():
    """This process and every session it starts: the lowest CPU priority, and idle IO priority where the machine
    has `ionice`. Returns the niceness it now has."""
    try:
        now = os.nice(0)
        if now < 19:
            now = os.nice(19 - now)
    except OSError:
        now = None
    if shutil.which("ionice"):
        subprocess.run(["ionice", "-c", "3", "-p", str(os.getpid())], capture_output=True, check=False)
    return now


def cpu_s():
    """CPU seconds this process and the sessions it has waited for have used."""
    t = os.times()
    return t.user + t.system + t.children_user + t.children_system


def limited(text):
    """Whether an error text says the account stopped serving."""
    return bool(LIMIT.search(str(text or "")))


def reading_of(info, t):
    """One meter reading from a rate_limit_event: the most used window, its share, when it resets."""
    if not isinstance(info, dict):
        return None
    windows = {str(k): w for k, w in (info.get("unifiedWindows") or {}).items() if isinstance(w, dict)}
    if isinstance(info.get("utilization"), (int, float)):
        windows.setdefault(str(info.get("rateLimitType") or "window"), info)
    best = None
    for name, w in windows.items():
        used = w.get("utilization")
        if isinstance(used, (int, float)) and (best is None or used > best["utilization"]):
            best = {"window": name, "utilization": float(used), "resets_at": w.get("resetsAt") or info.get("resetsAt")}
    if best is None and info.get("status") != "rejected":
        return None
    best = best or {"window": str(info.get("rateLimitType") or "window"), "utilization": 1.0, "resets_at": info.get("resetsAt")}
    return {**best, "status": str(info.get("status") or ""), "t": t}


def last_reading(log):
    """The newest meter reading in a CLI event log (JSON lines), or None. Its time is the file's: the CLI writes a
    reading whenever the meter moves, so the last one in a log that is being written is current."""
    try:
        path = Path(log)
        size, t = path.stat().st_size, path.stat().st_mtime
        with open(path, "rb") as f:
            f.seek(max(0, size - TAIL))
            lines = f.read().decode(errors="replace").splitlines()
    except OSError:
        return None
    for line in reversed(lines):
        if '"rate_limit_event"' not in line:
            continue
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if event.get("type") == "rate_limit_event":
            found = reading_of(event.get("rate_limit_info"), t)
            if found:
                return found
    return None


def note(out, reading, source):
    """Keep a learner session's meter reading with the stream's records (account.json), when it is the newest."""
    if not reading:
        return
    path = Path(out) / "account.json"
    try:
        old = json.loads(path.read_text())
    except (OSError, ValueError):
        old = {}
    if float(old.get("t") or 0) <= float(reading.get("t") or 0):
        tmp = path.with_name(path.name + ".new")
        tmp.write_text(json.dumps({**reading, "from": source}) + "\n")
        os.replace(tmp, path)


def meter(out, logs=None, now=None):
    """The account's newest meter reading: the agent's own (its transcript, under `logs`) or the learner's last
    (account.json), whichever is newer; None without one, or when its window has reset since."""
    now = now or time.time()
    found = []
    if logs:
        found.append(last_reading(Path(logs) / "transcript.jsonl"))
    try:
        found.append(json.loads((Path(out) / "account.json").read_text()))
    except (OSError, ValueError):
        pass
    found = [r for r in found if isinstance(r, dict) and isinstance(r.get("utilization"), (int, float))]
    if not found:
        return None
    newest = max(found, key=lambda r: float(r.get("t") or 0))
    resets = newest.get("resets_at")
    if isinstance(resets, (int, float)) and now >= resets:
        return None
    return newest


def over(out, logs=None, at=YIELD_AT, now=None):
    """Why the stream opens no update now, or "": the account's meter is at or over `at` of a window."""
    r = meter(out, logs, now)
    if r and (r["utilization"] >= float(at) or r.get("status") == "rejected"):
        return (f"the account is at {r['utilization']:.0%} of its {r['window'].replace('_', '-')} usage window "
                f"(the stream gives way at {float(at):.0%}): what is left is the agent's")
    return ""


def agent_limited(out, logs):
    """Why the stream ends for this engagement, or "": the agent's own session was refused for a limit of the account
    (its activity log's `agent session FAILED:` lines, read from where the last call stopped; a session error or a
    credit pause the harness has on file now)."""
    if not logs:
        return ""
    logs = Path(logs)
    for name in ("credit-exhausted", "session-error.txt"):
        try:
            text = (logs / name).read_text(errors="replace")
        except OSError:
            continue
        if name == "credit-exhausted" or limited(text):
            return f"the agent's session was refused by the account ({' '.join(text.split())[:160]})"
    mark = Path(out) / "activity.offset"
    try:
        at = int(mark.read_text())
    except (OSError, ValueError):
        at = 0
    try:
        with open(logs / "activity.log", "rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            f.seek(at if at <= size else 0)
            data = f.read()
    except OSError:
        return ""
    end = data.rfind(b"\n") + 1                      # whole lines only: the rest is read next time
    mark.write_text(str((at if at <= size else 0) + end))
    for line in data[:end].decode(errors="replace").splitlines():
        if "session FAILED:" in line and limited(line):
            return f"the agent's session was refused by the account ({' '.join(line.split())[:160]})"
    return ""


def give_way(out, why):
    """End the stream for this engagement: recorded, so a restarted harness does not start it again."""
    path = Path(out) / "yielded.json"
    if not path.is_file():
        path.write_text(json.dumps({"t": time.time(), "why": why}) + "\n")


def gave_way(out):
    try:
        return str(json.loads((Path(out) / "yielded.json").read_text()).get("why") or "the stream gave way")
    except (OSError, ValueError):
        return ""


def stop(out, logs=None, at=YIELD_AT):
    """Return `("hold", reason)` for `REFUSED_HOLD_S` after an account limit refusal or while window utilization is at/above
    `at`, else `("", "")` (offline replays terminate on hold in `pipeline.look`). Values of `at > 1` disable meter checks
    when external credential rotation or runner pause handling manages account quota."""
    why = gave_way(out)
    if not why:
        why = agent_limited(out, logs)
        if why:
            give_way(out, why)
    if why:
        # Hold temporarily for REFUSED_HOLD_S rather than permanently ending the stream before its freeze, so credential
        # rotation or runner pause/resume can restore service for subsequent triggers.
        path = Path(out) / "yielded.json"
        try:
            since = float(json.loads(path.read_text()).get("t") or 0)
        except (OSError, ValueError, TypeError):
            since = 0.0
        if time.time() - since < REFUSED_HOLD_S:
            return "hold", why
        path.unlink(missing_ok=True)
        return "", ""
    why = over(out, logs, at)
    return ("hold", why) if why else ("", "")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--logs")
    ap.add_argument("--out", required=True)
    ap.add_argument("--yield-at", type=float, default=YIELD_AT)
    a = ap.parse_args()
    r = meter(a.out, a.logs)
    print("meter: " + (f"{r['utilization']:.0%} of the {r['window']} window ({r.get('status') or 'no status'})" if r else "no reading"))
    what, why = stop(a.out, a.logs, a.yield_at)
    print(f"{what or 'go'}{': ' + why if why else ''}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
