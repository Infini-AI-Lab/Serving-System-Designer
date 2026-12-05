"""This server's Codex login, lent to runs that use the Codex CLI on a ChatGPT account.

The account is the one the host's Codex CLI is logged in with (~/.codex/auth.json, auth_mode chatgpt). Its access token
lives about ten days; the CLI renews it with a refresh token when it has lapsed. As with the Claude login
(runner/claude_login.py), only the host renews: a sandbox gets a login file that holds the access token and the account
id, an empty refresh token, and an identity token made here that carries the plan and the account id and nothing else
of the person (the real one holds their name and e-mail address). Checked against the Codex CLI (0.164.0): a
session runs on such a file; with an identity token the CLI cannot parse it falls back to an API key and fails.

  * at the start (resolve_secrets: `codex_login = "~/.codex/auth.json"`), the access token is AGENT_API_KEY, which the
    driver does not use for a login: it is there so that the run has its secret;
  * the login file is written into the sandbox through stdin, at SANDBOX_AUTH, outside AGENT_LOGS, which is synced to
    the host; the driver links $CODEX_HOME/auth.json to it (agents/_lib/cli/codex/driver.sh);
  * Relay.tick, from the runner's drive loop, has the host's CLI renew a token that has lapsed and writes the new one.

A session refused for the account's usage: Relay.refused asks the account with one one-word session on the host; when it
is refused too, the runner pauses the run with its clock stopped and the batch tries again later. There is no spare login.
Nothing here prints a token or puts one on a command line.
"""
import base64
import calendar
import datetime
import fcntl
import json
import os
import re
import subprocess
import threading
import time
from pathlib import Path

AUTH = Path("~/.codex/auth.json").expanduser()
STATE = Path("~/.cache/ssd/codex-login").expanduser()   # the host lock, and the host CLI's working directory
SANDBOX_AUTH = "/run/agent-login/codex-auth.json"             # in the sandbox; not under AGENT_LOGS, which is synced
CLAIM = "https://api.openai.com/auth"
LENT_CLAIMS = ("chatgpt_plan_type", "chatgpt_account_id")       # of the host's identity token: nothing of the person
RENEW_BEFORE_S = 300          # a token this close to lapsing is renewed on the host first
RETRY_S = 120                 # a renewal that did not change the token is retried at this pace
RETRY_USAGE_S = 1800          # an account out of usage whose refusal names no reset time is asked again after this
RESET_RE = re.compile(r"try again (?:at|on) ([A-Za-z]{3,9})\.? (\d{1,2})(?:st|nd|rd|th)?,? (\d{4}),? (\d{1,2}):(\d{2})\s*([AaPp][Mm])")
RESET_MAX_S = 8 * 86400       # a named reset further off than a weekly window is not believed
PROBE_GAP_S = 120
USAGE_RE = re.compile(r"usage limit|hit your .{0,40}limit|limit reached|rate.?limit|too many requests|(^|[^0-9])429([^0-9]|$)|"
                      r"quota|try again (at|in) ", re.I)


def claims(token):
    """The claims of a JWT, unverified; {} when it is not one."""
    try:
        body = str(token).split(".")[1]
        found = json.loads(base64.urlsafe_b64decode(body + "=" * (-len(body) % 4)))
        return found if isinstance(found, dict) else {}
    except (IndexError, ValueError, TypeError):
        return {}


def read(path=AUTH):
    """(access token, expiry epoch seconds, the host's login), or (None, 0, {}) when there is no ChatGPT login."""
    try:
        host = json.loads(Path(path).expanduser().read_text())
        token = host["tokens"]["access_token"]
    except (OSError, ValueError, KeyError, TypeError):
        return None, 0.0, {}
    if not token:
        return None, 0.0, {}
    return token, float(claims(token).get("exp") or 0), host


def sandbox_auth(host):
    """The sandbox's auth.json: the access token and the account id, no refresh token, and an identity token of our own
    making with the plan and the account id only. The CLI reads the identity token without checking its signature."""
    tokens = host.get("tokens") or {}
    part = lambda d: base64.urlsafe_b64encode(json.dumps(d).encode()).rstrip(b"=").decode()
    lent = {k: v for k, v in (claims(tokens.get("id_token")).get(CLAIM) or {}).items() if k in LENT_CLAIMS}
    identity = ".".join([part({"alg": "RS256", "typ": "JWT"}), part({CLAIM: lent, "email": "agent@sandbox.invalid"}), "c2ln"])
    return json.dumps({"auth_mode": host.get("auth_mode") or "chatgpt", "OPENAI_API_KEY": None,
                       "tokens": {"id_token": identity, "access_token": tokens.get("access_token"), "refresh_token": "",
                                  "account_id": tokens.get("account_id")},
                       "last_refresh": time.strftime("%Y-%m-%dT%H:%M:%S.000000000Z", time.gmtime())}).encode()


def fingerprint(token):
    import hashlib
    return hashlib.sha256(token.encode()).hexdigest()[:12] if token else "none"


def host_session(model="", timeout=240):
    """One one-word session of the host's own CLI, as the host is logged in: (exit code, its JSON events as text). It
    renews a lapsed token on the way. Runs in a clean environment using only the host account's CLI and config."""
    STATE.mkdir(parents=True, exist_ok=True)
    env = {k: os.environ[k] for k in ("HOME", "USER", "LOGNAME", "LANG", "PATH") if k in os.environ}
    cmd = ["codex", "exec", "--json", "--skip-git-repo-check", "-c", 'model_reasoning_effort="low"']
    cmd += ["-m", model] if model else []
    try:
        r = subprocess.run([*cmd, "Reply with the single word ok"], cwd=STATE, env=env, stdin=subprocess.DEVNULL,
                           capture_output=True, text=True, timeout=timeout)
        return r.returncode, r.stdout
    except (OSError, subprocess.SubprocessError) as e:
        return None, type(e).__name__


_last_try = 0.0


def refresh_if_due(log=print, path=AUTH, model=""):
    """Have the host's own CLI renew the login when its token has lapsed or is about to. One process at a time."""
    global _last_try
    token, expires, _ = read(path)
    if token and expires - time.time() > RENEW_BEFORE_S:
        return token
    if time.time() - _last_try < RETRY_S:
        return token
    _last_try = time.time()
    STATE.mkdir(parents=True, exist_ok=True)
    with open(STATE / "refresh.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        token, expires, _ = read(path)
        if token and expires - time.time() > RENEW_BEFORE_S:
            return token
        before = fingerprint(token)
        if expires - time.time() > 0:
            # The CLI renews a token only once it has lapsed: wait out the last minutes rather than hand over a token
            # that dies inside the first session.
            time.sleep(max(0.0, min(RENEW_BEFORE_S, expires - time.time())) + 5)
        code, _ = host_session(model)
        token, expires, _ = read(path)
        if fingerprint(token) != before:
            log(f"codex login: renewed on the host; valid for {(expires - time.time()) / 3600:.0f} h")
        else:
            log(f"codex login: the host's session (exit {code}) did not renew the token; it expires in "
                f"{(expires - time.time()) / 60:.0f} min; retrying in {RETRY_S} s")
        return token


def token_for_start(log=print, path=AUTH, model=""):
    token = refresh_if_due(log, path, model)
    if not token:
        raise RuntimeError(f"no Codex ChatGPT login on this host ({path}); log the host's Codex CLI in first")
    return token


def reset_at(text, now=None):
    """When a refusal says the account serves again ("... or try again at Nov 23rd, 2026 12:08 AM."), as a time; None
    when it names no date. The CLI prints it in its own machine's zone, UTC in a sandbox and local on the host, and the
    text does not say which: the earlier reading still ahead is taken, and if the account is still out then, the next
    refusal leaves only the later one. Without parsing the reset timestamp, polling every RETRY_USAGE_S would repeatedly
    resume paused sandboxes before a multi-day usage window resets."""
    now = time.time() if now is None else now
    found = []
    for mon, day, year, hour, minute, half in RESET_RE.findall(str(text)):
        try:
            when = datetime.datetime.strptime(f"{mon[:3].title()} {day} {year} {hour}:{minute} {half.upper()}", "%b %d %Y %I:%M %p")
        except ValueError:
            continue
        found += [t for t in (time.mktime(when.timetuple()), calendar.timegm(when.timetuple())) if now < t < now + RESET_MAX_S]
    return min(found) if found else None


def refused_in(events):
    """Whether a session's JSON events say the account refused it for usage; None when they say nothing."""
    said, seen = False, False
    for line in str(events).splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if not isinstance(event, dict):
            continue
        kind = event.get("type")
        if kind in ("turn.completed", "item.completed"):
            seen = True
        elif kind in ("turn.failed", "error"):
            seen = True
            text = (event.get("error") or {}).get("message") if kind == "turn.failed" else event.get("message")
            said = said or bool(USAGE_RE.search(str(text or "")))
    return said if seen else None


class Relay:
    """Keeps one sandbox's Codex login current, with the interface of claude_login.Relay."""

    def __init__(self, sb, log=print, path=AUTH, model=""):
        self.sb, self.log, self.path, self.model = sb, log, path, model
        self.sent, self.asked = None, 0.0
        self.lock = threading.Lock()

    def tick(self):
        refresh_if_due(self.log, self.path, self.model)
        token, _, host = read(self.path)
        return self.push(token, host)

    def push(self, token, host):
        with self.lock:
            if not token or token == self.sent:
                return False
            d = os.path.dirname(SANDBOX_AUTH)
            script = f"umask 077; mkdir -p {d} && cat > {SANDBOX_AUTH}.new && mv -f {SANDBOX_AUTH}.new {SANDBOX_AUTH}"
            r = self.sb.exec(script, stdin=sandbox_auth(host), timeout=60)
            if r.returncode == 0:
                first, self.sent = self.sent is None, token
                if not first:
                    self.log(f"codex login: the sandbox has the new token ({fingerprint(token)})")
                return True
            self.log(f"codex login: could not write the login into the sandbox (exit {r.returncode})")
            return False

    def refused(self, sign=""):
        """A session in the sandbox was refused for usage, or so `sign` says. Asks the account with one session on the
        host: None when it serves (the sign was stale), else when to try again."""
        now = time.time()
        if now - self.asked < PROBE_GAP_S:
            return None
        self.asked = now
        code, events = host_session(self.model)
        if code is None or not refused_in(events):
            return None
        named = reset_at(f"{sign}\n{events}", now)
        if named:
            self.log(f"codex login: the account is out of usage ({' '.join(str(sign).split())[:120]}); asked again at "
                     f"{time.strftime('%m-%d %H:%M', time.localtime(named + 120))}, when the refusal says it resets")
            return named + 120
        self.log(f"codex login: the account is out of usage ({' '.join(str(sign).split())[:120]}); asked again in "
                 f"{RETRY_USAGE_S // 60} min")
        return now + RETRY_USAGE_S

    def watch(self, every_s=1.0):
        return None                     # a token lives ten days: the drive loop's tick is often enough

    def stop(self):
        return None
