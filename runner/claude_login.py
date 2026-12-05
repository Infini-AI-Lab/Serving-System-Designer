"""This server's Claude Code login, lent to the runs that use Claude Code on a Claude model.

The account is the one the host's Claude Code is logged in with (~/.claude/.credentials.json). Its access token lives
about 8 hours, and its refresh token rotates. So only the host refreshes it, through the normal CLI. A sandbox gets the
access token alone, never the refresh token or the host's credentials file, and gets a new one whenever the host's changes:
  * at the start (resolve_secrets: `claude_login = "~/.claude/.credentials.json"`), as AGENT_API_KEY;
  * while the run goes, written into the sandbox through stdin: LOGIN_FILE (the bare token) and SANDBOX_CREDENTIALS
    (a credentials file holding that token and no refresh token). Relay.watch pushes a new token within about a second
    of it landing on the host's disk, whoever renewed it; Relay.tick, from the runner's drive loop, renews it when due.

A renewal revokes the token it replaces at once. A session that took its token from CLAUDE_CODE_OAUTH_TOKEN keeps that one,
so every renewal would otherwise cut running agents off at their next call. Claude Code re-reads its .credentials.json when the file changes, so the
harness (agents/_lib/harness.sh) links the session's to SANDBOX_CREDENTIALS, and a running session takes each new token at
its next call. It also parks a session that failed on the login until a new token arrives, instead of ending the run.

When the account's usage runs out, a session refused for usage leaves a sign in the sandbox (a rejected
`rate_limit_event`, a session error); the runner's drive loop passes it to Relay.refused, which asks the account itself
with one one-word session on the host (`probe`): a sign can be stale. An account that is out is marked until its window
resets (usage.json, shared by every runner on this host), and the sandbox gets the next login that has room: a spare
one from the file $SSD_CLAUDE_FALLBACK names (long-lived access tokens, one a line), handed over like a renewed
token, so the harness's next session and the running ones go on. When every login is out, refused() returns when the
first comes back and the runner pauses the run with its clock stopped (runner/run.py). The host's login is taken up
again once its window has reset.

Before it runs out: every METER_EVERY_S, host-wide, one one-word
session reads the host account's usage windows (`meter`). One at SPARE_AT or more sends every run to a spare login (`$SSD_CLAUDE_FALLBACK`) until
that window resets (a soft mark in usage.json: the host's account still serves, so a run whose spare logins are all out
goes on with it rather than pause, and the grid does not count it as out).
Nothing here prints a token or puts one on a command line.
"""
import fcntl
import hashlib
import json
import os
import re
import subprocess
import threading
import time
from pathlib import Path

CREDENTIALS = Path("~/.claude/.credentials.json").expanduser()
STATE = Path("~/.cache/ssd/claude-login").expanduser()   # the host lock, and the refresh call's working directory
LOGIN_FILE = "/run/agent-login/token"                          # in the sandbox; not under AGENT_LOGS, which is synced
SANDBOX_CREDENTIALS = "/run/agent-login/credentials.json"      # beside it: what the sandbox's Claude Code reads
LENT_FIELDS = ("scopes", "subscriptionType", "rateLimitTier")   # of the host's login, besides the access token
WATCH_S = 1.0                 # Claude Code retries a call that got a 401 for about 2 s before the session gives up
REFRESH_BEFORE_S = 240        # Claude Code refreshes a token that expires within 5 minutes; ask a little inside that
RETRY_S = 60                  # a refresh that did not change the token is retried at this pace
HOST = "host"                 # the account of the host's own login; the spare ones are spare-1, spare-2, ...
FALLBACK_ENV = "SSD_CLAUDE_FALLBACK"   # a file of spare logins: long-lived access tokens, one a line
USAGE = "usage.json"          # under STATE: account -> {"until": when its usage window resets, "window", "at"}, the accounts that are out
PROBE_GAP_S = 120             # one relay asks an account at most this often
UNKNOWN_RESET_S = 3600        # an account refused with no reset time is asked again after this
SPARE_SCOPES = ["user:inference"]   # what a long-lived token is good for; a spare login lends nothing of the host's
SPARE_AT = float(os.environ.get("SSD_CLAUDE_SPARE_AT", "0.9"))   # host window utilization threshold at which runs move to a spare login
METER_EVERY_S = 900           # how often, host-wide, the host account's windows are read
METER = "meter.json"          # under STATE: the last reading's time and windows
# A session refused for the account's usage, not for a key's credit (agents/_lib/harness.sh BILLING_RE: a credit pause).
USAGE_RE = re.compile(r"hit your .{0,40}limit|usage limit|limit reached|rate.?limit|too many requests|(^|[^0-9])429([^0-9]|$)", re.I)


def read(path=CREDENTIALS):
    """(access token, expiry epoch seconds), or (None, 0) when there is no login."""
    try:
        oauth = json.loads(Path(path).expanduser().read_text())["claudeAiOauth"]
        return oauth["accessToken"], oauth.get("expiresAt", 0) / 1000
    except (OSError, ValueError, KeyError, TypeError):
        return None, 0.0


def sandbox_credentials(token, path=CREDENTIALS, account=HOST):
    """The sandbox's .credentials.json: this access token, with no refresh token and no expiry. With no expiry Claude Code
    never tries a refresh it could not do; the host renews the token before it lapses, and the file changes then.
    Checked against the Claude Code CLI (2.1.322): a session started on this file, and one whose file was swapped
    mid-session, linked or not, used the new token at its next call and left the file as it was. A spare login is
    another account's: it gets its own scope and nothing of the host's."""
    if account != HOST:
        return json.dumps({"claudeAiOauth": {"accessToken": token, "expiresAt": None, "scopes": SPARE_SCOPES}}).encode()
    try:
        host = json.loads(Path(path).expanduser().read_text())["claudeAiOauth"]
    except (OSError, ValueError, KeyError, TypeError):
        host = {}
    lent = {k: host[k] for k in LENT_FIELDS if host.get(k) is not None}
    return json.dumps({"claudeAiOauth": {"accessToken": token, "expiresAt": None, **lent}}).encode()


def fingerprint(token):
    return hashlib.sha256(token.encode()).hexdigest()[:12] if token else "none"


_last_try = 0.0


def refresh_if_due(log=print, path=CREDENTIALS):
    """Have the host's own CLI refresh the login when it is about to expire. One process at a time on this host: the
    others wait on the lock and then find the new token in the file."""
    global _last_try
    token, expires = read(path)
    if token and expires - time.time() > REFRESH_BEFORE_S:
        return token
    if time.time() - _last_try < RETRY_S:
        return token
    _last_try = time.time()
    STATE.mkdir(parents=True, exist_ok=True)
    with open(STATE / "refresh.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        token, expires = read(path)
        if token and expires - time.time() > REFRESH_BEFORE_S:
            return token                                      # another runner refreshed it while this one waited
        before = fingerprint(token)
        # Clean environment: use the host account's CLI and config without inheriting runner process state.
        env = {k: os.environ[k] for k in ("HOME", "USER", "LOGNAME", "LANG", "PATH") if k in os.environ}
        try:
            r = subprocess.run(["claude", "-p", "--model", "haiku", "--max-turns", "1", "Reply with the single word ok"],
                               cwd=STATE, env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=180)
            said = f"exit {r.returncode}"
        except (OSError, subprocess.TimeoutExpired) as e:
            said = type(e).__name__
        token, expires = read(path)
        if fingerprint(token) != before:
            log(f"claude login: refreshed on the host; valid for {(expires - time.time()) / 3600:.1f} h")
        else:
            log(f"claude login: the host's refresh call ({said}) did not change the token; it expires in "
                f"{(expires - time.time()) / 60:.0f} min; retrying in {RETRY_S} s")
        return token


def spares():
    """Configured spare logins: [(account, token)], in file order; empty if unconfigured."""
    name = os.environ.get(FALLBACK_ENV)
    if not name:
        return []
    try:
        tokens = Path(name).expanduser().read_text().split()
    except OSError:
        return []
    return [(f"spare-{i}", token) for i, token in enumerate(tokens, 1)]


def usage_state():
    try:
        state = json.loads((STATE / USAGE).read_text())
    except (OSError, ValueError):
        return {}
    return state if isinstance(state, dict) else {}


def out_until(account, now=None):
    """When this account's usage comes back, or 0 when it is not known to be out. The host's mark is for the login the
    host had when it was made: once the host's credentials file is newer than it (a re-login to another account, or a
    renewal), the host is asked again, once for each change, before the mark is believed."""
    now = now or time.time()
    entry = usage_state().get(account) or {}
    try:
        until = float(entry.get("until") or 0)
    except (TypeError, ValueError):
        return 0.0
    if until > now and account == HOST and login_newer_than(entry):
        until = recheck_host()
    return until if until > now else 0.0


def login_newer_than(entry, path=None):
    """Whether the host's credentials file changed after this usage entry was written or last checked."""
    try:
        changed = (path or CREDENTIALS).stat().st_mtime
    except OSError:
        return False
    return changed > max(float(entry.get("at") or 0), float(entry.get("checked_at") or 0))


def recheck_host():
    """Ask the host's login whether it serves, for a mark made before its login changed: the mark is cleared when it
    does, renewed when it is still out, and left as it was when the session tells nothing. Returns the host's until."""
    found = probe(HOST)
    STATE.mkdir(parents=True, exist_ok=True)
    with open(STATE / "usage.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        state = usage_state()
        entry = {**(state.get(HOST) or {}), "checked_at": time.time()}
        if found is not None and not found.get("refused"):
            entry["until"] = 0.0
        elif found is not None and found.get("until"):
            entry["until"] = float(found["until"])
            entry["window"] = str(found.get("window") or entry.get("window") or "")
        state[HOST] = entry
        tmp = STATE / (USAGE + ".new")
        tmp.write_text(json.dumps(state, indent=1) + "\n")
        os.replace(tmp, STATE / USAGE)
    return float(entry.get("until") or 0)


def mark_out(account, until, window=""):
    """Record that an account's usage ran out until `until`: every runner on this host reads it."""
    STATE.mkdir(parents=True, exist_ok=True)
    with open(STATE / "usage.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        state = usage_state()
        state[account] = {**(state.get(account) or {}), "until": float(until), "window": str(window or ""), "at": time.time()}
        tmp = STATE / (USAGE + ".new")
        tmp.write_text(json.dumps(state, indent=1) + "\n")
        os.replace(tmp, STATE / USAGE)


def soft_until(now=None):
    """When the host account's window that passed SPARE_AT resets, or 0: until then runs prefer a spare login. A mark older
    than the host's login is not believed: the meter, which it holds off, reads the login as it is now."""
    entry = usage_state().get(HOST) or {}
    try:
        until = float(entry.get("soft_until") or 0)
    except (TypeError, ValueError):
        return 0.0
    if until > (now or time.time()) and login_newer_than({"at": entry.get("soft_at")}):
        return 0.0
    return until if until > (now or time.time()) else 0.0


def mark_soft(until, window=""):
    STATE.mkdir(parents=True, exist_ok=True)
    with open(STATE / "usage.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        state = usage_state()
        state[HOST] = {**(state.get(HOST) or {}), "soft_until": float(until), "soft_window": str(window or ""), "soft_at": time.time()}
        tmp = STATE / (USAGE + ".new")
        tmp.write_text(json.dumps(state, indent=1) + "\n")
        os.replace(tmp, STATE / USAGE)


def windows(events):
    """Each usage window a session's event log reports: {name: {"used": share, "resets": epoch seconds or None}}."""
    out = {}
    for line in events:
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if not isinstance(event, dict) or event.get("type") != "rate_limit_event" or not isinstance(event.get("rate_limit_info"), dict):
            continue
        info = event["rate_limit_info"]
        found = {str(k): w for k, w in (info.get("unifiedWindows") or {}).items() if isinstance(w, dict)}
        found.setdefault(str(info.get("rateLimitType") or "window"), info)
        for name, w in found.items():
            used, resets = w.get("utilization"), w.get("resetsAt") or info.get("resetsAt")
            if isinstance(used, (int, float)) and (name not in out or used >= out[name]["used"]):
                out[name] = {"used": float(used), "resets": float(resets) if isinstance(resets, (int, float)) else None}
    return out


def meter(log=print, now=None):
    """Read the host account's windows, at most every METER_EVERY_S on this host and only while a spare login is there
    to move to; mark it soft-out until the latest window at SPARE_AT or more resets. Returns the reading, or None."""
    now = now or time.time()
    if not spares() or out_until(HOST, now) or soft_until(now):
        return None
    STATE.mkdir(parents=True, exist_ok=True)
    with open(STATE / "meter.lock", "w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return None                               # another runner is reading it now
        try:
            last = float(json.loads((STATE / METER).read_text()).get("at") or 0)
        except (OSError, ValueError, TypeError, AttributeError):
            last = 0.0
        if now - last < METER_EVERY_S:
            return None
        (STATE / METER).write_text(json.dumps({"at": now}) + "\n")
        found = probe(HOST)
        if not found:
            return None
        (STATE / METER).write_text(json.dumps({"at": now, "used": found.get("used"), "windows": found.get("windows") or {}}) + "\n")
    hot = {n: w for n, w in (found.get("windows") or {}).items() if w["used"] >= SPARE_AT}
    if not hot and (found.get("used") or 0) >= SPARE_AT:
        hot = {found.get("window") or "a window": {"used": float(found["used"]), "resets": found.get("until")}}
    if hot and not found.get("refused"):
        name, w = max(hot.items(), key=lambda kv: kv[1]["resets"] or now + UNKNOWN_RESET_S)
        until = w["resets"] or now + UNKNOWN_RESET_S
        mark_soft(until, f"{name} at {w['used']:.0%}")
        log(f"claude login: the host's account is at {w['used']:.0%} of its {name} window; runs move to a spare login until "
            f"it resets at {time.strftime('%m-%d %H:%M', time.localtime(until))} (SPARE_AT {SPARE_AT:.0%})")
    return found


def reading(events, now=None):
    """What a session's event log says of the account: {"refused", "until", "window", "used"}, or None when it holds
    neither a meter reading nor a result. `events` are the lines of `claude -p --output-format stream-json`."""
    now = now or time.time()
    found, seen = {"refused": False, "until": None, "window": "", "used": None}, False
    for line in events:
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if not isinstance(event, dict):
            continue
        if event.get("type") == "rate_limit_event" and isinstance(event.get("rate_limit_info"), dict):
            info, seen = event["rate_limit_info"], True
            windows = {str(k): w for k, w in (info.get("unifiedWindows") or {}).items() if isinstance(w, dict)}
            windows.setdefault(str(info.get("rateLimitType") or "window"), info)
            for name, w in windows.items():
                used = w.get("utilization")
                if isinstance(used, (int, float)) and (found["used"] is None or used > found["used"]):
                    found["used"] = float(used)
                if w.get("status") == "rejected":
                    resets = w.get("resetsAt") or info.get("resetsAt")
                    found["refused"] = True
                    # Every window that refuses must reset before the account serves again: the latest of them.
                    if isinstance(resets, (int, float)) and resets > (found["until"] or 0):
                        found.update(until=float(resets), window=name)
        elif event.get("type") == "result":
            seen = True
            if event.get("is_error") and USAGE_RE.search(str(event.get("result") or "")):
                found["refused"] = True
    if not seen:
        return None
    if found["refused"] and not found["until"]:
        found["until"] = now + UNKNOWN_RESET_S
    return found


def probe(account=HOST, token=None, model="haiku", timeout=180):
    """Ask an account whether it serves this model now, with one one-word session of the host's own CLI: what `reading`
    says of it, or None when the session told nothing (no network, no CLI). The host's account is asked as the host is
    logged in; a spare one through a configuration directory of its own that holds only its credentials file, removed
    again. The token is never on a command line."""
    STATE.mkdir(parents=True, exist_ok=True)
    env = {k: os.environ[k] for k in ("HOME", "USER", "LOGNAME", "LANG", "PATH") if k in os.environ}
    made = None
    try:
        if account != HOST:
            if not token:
                return None
            home = STATE / f"probe-{account}-{os.getpid()}"
            home.mkdir(mode=0o700, parents=True, exist_ok=True)
            made = home / ".credentials.json"
            fd = os.open(made, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, "wb") as f:
                f.write(sandbox_credentials(token, account=account))
            env["CLAUDE_CONFIG_DIR"] = str(home)
        r = subprocess.run(["claude", "-p", "--model", model or "haiku", "--max-turns", "1", "--output-format", "stream-json",
                            "--verbose", "Reply with the single word ok"], cwd=STATE, env=env, stdin=subprocess.DEVNULL,
                           capture_output=True, text=True, timeout=timeout)
        lines = r.stdout.splitlines()
        found = reading(lines)
        if found is not None:
            found["windows"] = windows(lines)
        return found
    except (OSError, subprocess.SubprocessError):
        return None
    finally:
        if made is not None:
            try:
                made.unlink(missing_ok=True)
                for extra in sorted(made.parent.rglob("*"), reverse=True):
                    extra.unlink() if extra.is_file() or extra.is_symlink() else extra.rmdir()
                made.parent.rmdir()
            except OSError:
                pass


def current(log=print, path=CREDENTIALS, now=None):
    """(account, token) a sandbox should hold now: the host's login unless its usage is out or past SPARE_AT, then the
    first spare login that is not out; the host's past SPARE_AT when every spare is out; (None, None) when every one is out."""
    now = now or time.time()
    host_serves = not out_until(HOST, now)
    if host_serves and not soft_until(now):
        return HOST, refresh_if_due(log, path)
    for account, token in spares():
        if not out_until(account, now):
            return account, token
    if host_serves:
        return HOST, refresh_if_due(log, path)
    return None, None


def back_at(now=None):
    """When the first account that is out comes back; the time now when one is not out."""
    now = now or time.time()
    return min([out_until(HOST, now) or now] + [out_until(account, now) or now for account, _ in spares()])


def token_for_start(log=print, path=CREDENTIALS):
    """The access token a new sandbox starts with: the host's, refreshed first if it is about to expire; a spare login's
    while the host's account is out of usage."""
    token = refresh_if_due(log, path)
    if not token:
        raise RuntimeError(f"no Claude Code login on this host ({path}); log the host's Claude Code in first")
    try:
        meter(log)
    except Exception as e:  # noqa: BLE001 - a reading that fails leaves the choice as it was
        log(f"claude login: could not read the host account's usage ({type(e).__name__})")
    if out_until(HOST) or soft_until():
        account, spare = current(log, path)
        if spare and account != HOST:
            why = (f"out of usage until {time.strftime('%m-%d %H:%M', time.localtime(out_until(HOST)))}" if out_until(HOST) else
                   f"past {SPARE_AT:.0%} of a window until {time.strftime('%m-%d %H:%M', time.localtime(soft_until()))}")
            log(f"claude login: the host's account is {why}; starting on {account}")
            return spare
    return token


class Relay:
    """Keeps one sandbox's login current. tick() renews the host's login when it is due; watch() hands each new token to
    the sandbox within WATCH_S of it reaching the host's disk. Both are cheap: a read of the credentials file, and a
    write into the sandbox only on change."""

    def __init__(self, sb, log=print, path=CREDENTIALS, model=""):
        self.sb, self.log, self.path, self.model = sb, log, path, model
        self.account = HOST           # whose token the sandbox holds
        self.asked = 0.0              # when this relay last asked an account (probe)
        self.sent = None
        self.failed = None            # the token the last write failed for: the watcher leaves it to the next tick
        self.lock = threading.Lock()
        self.watching = None          # the watcher's stop event

    def tick(self):
        try:
            meter(self.log)
        except Exception as e:  # noqa: BLE001 - a reading that fails leaves the login as it is
            self.log(f"claude login: could not read the host account's usage ({type(e).__name__})")
        account, token = current(self.log, self.path)
        return self.push(token, account) if token else False

    def refused(self, sign=""):
        """A session in the sandbox was refused for usage, or so `sign` says. Asks the account the sandbox is on; when it
        is out, marks it and hands the sandbox the next login with room. Returns None when the sandbox can go on (the
        sign was stale, or it has another login now), else the time the first account comes back: every one is out."""
        now = time.time()
        if not out_until(self.account, now):
            if now - self.asked < PROBE_GAP_S:
                return None
            self.asked = now
            token = self.sent if self.account != HOST else None
            found = probe(self.account, token, self.model)
            if not found or not found["refused"]:
                return None
            mark_out(self.account, found["until"], found["window"])
            self.log(f"claude login: {self.account} is out of usage ({found['window'] or 'its window'}; {' '.join(str(sign).split())[:120]}) "
                     f"until {time.strftime('%m-%d %H:%M', time.localtime(found['until']))}")
        while True:
            account, token = current(self.log, self.path)
            if not token:
                return back_at()
            if account != self.account or token != self.sent:
                found = probe(account, token, self.model)
                if found and found["refused"]:
                    mark_out(account, found["until"], found["window"])
                    self.log(f"claude login: {account} is out of usage too, until "
                             f"{time.strftime('%m-%d %H:%M', time.localtime(found['until']))}")
                    continue
            self.push(token, account)
            return None

    def push(self, token, account=HOST):
        with self.lock:
            if not token or token == self.sent:
                return False
            d = os.path.dirname(LOGIN_FILE)
            # stdin: the token's line, then the credentials file. `read` and `printf` are bash builtins: no token on a
            # command line. The credentials go first: the running session reads those; the token is for the next one.
            script = (f"umask 077; mkdir -p {d} && {{ IFS= read -r t; printf %s \"$t\" > {LOGIN_FILE}.new; "
                      f"cat > {SANDBOX_CREDENTIALS}.new; }} && mv -f {SANDBOX_CREDENTIALS}.new {SANDBOX_CREDENTIALS} && "
                      f"mv -f {LOGIN_FILE}.new {LOGIN_FILE}")
            try:
                r = self.sb.exec(script, stdin=token.encode() + b"\n" + sandbox_credentials(token, self.path, account), timeout=60)
            except Exception:
                self.failed = token
                raise
            if r.returncode == 0:
                first, self.sent, self.failed = self.sent is None, token, None
                moved, self.account = account != self.account, account
                if moved:
                    self.log(f"claude login: the sandbox is on {account} now ({fingerprint(token)})")
                elif not first:
                    self.log(f"claude login: the sandbox has the new token ({fingerprint(token)})")
                return True
            if self.failed != token:
                self.log(f"claude login: could not write the token into the sandbox (exit {r.returncode})")
            self.failed = token
            return False

    def watch(self, every_s=WATCH_S):
        """Hand over a new token as soon as the host has one. A renewal revokes the old token at once, and any call the
        sandbox makes before it has the new one fails; the drive loop's tick comes only every 20 s or more, and another
        Claude Code session on this host may be the one that renewed it."""
        if self.watching is not None and not self.watching.is_set():
            return
        stop = self.watching = threading.Event()

        def loop():
            while not stop.wait(every_s):
                if self.account != HOST or out_until(HOST):
                    continue                      # on a spare login: the host's renewals are not the sandbox's
                token, _ = read(self.path)
                if token and token not in (self.sent, self.failed):
                    try:
                        self.push(token)
                    except Exception as e:  # noqa: BLE001 - the drive loop's tick tries again, and reports a lost sandbox
                        self.log(f"claude login: the hand-over failed ({type(e).__name__}); the next tick retries")
        threading.Thread(target=loop, name="claude-login-watch", daemon=True).start()

    def stop(self):
        if self.watching is not None:
            self.watching.set()
