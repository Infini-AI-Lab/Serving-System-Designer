"""runner/codex_login.py without a real login or a real CLI: python3 runner/test_codex_login.py"""
import base64
import json
import subprocess
import tempfile
import time
import types
import unittest
from pathlib import Path

import codex_login as cx


def jwt(claims):
    part = lambda d: base64.urlsafe_b64encode(json.dumps(d).encode()).rstrip(b"=").decode()
    return ".".join([part({"alg": "RS256"}), part(claims), "sig"])


def login(path, name, expires_in_s):
    access = jwt({"exp": int(time.time() + expires_in_s), "marker": name})
    identity = jwt({"email": "person@example.com", "name": "A Person",
                    cx.CLAIM: {"chatgpt_plan_type": "pro", "chatgpt_account_id": "acct-1", "chatgpt_user_id": "user-1"}})
    path.write_text(json.dumps({"auth_mode": "chatgpt", "OPENAI_API_KEY": None, "last_refresh": "2026-01-01T00:00:00Z",
                                "tokens": {"id_token": identity, "access_token": access, "refresh_token": "refresh-secret", "account_id": "acct-1"}}))
    return access


class FakeSandbox:
    def __init__(self, root):
        self.root, self.calls = Path(root), []

    def exec(self, cmd, stdin=None, timeout=60):
        self.calls.append(cmd)
        local = cmd.replace("/run/agent-login", str(self.root / "run" / "agent-login"))
        r = subprocess.run(["bash", "-c", local], input=stdin, capture_output=True)
        return types.SimpleNamespace(returncode=r.returncode, text=r.stdout.decode())


class CodexLogin(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.auth = self.tmp / "auth.json"
        cx.STATE = self.tmp / "state"
        cx._last_try = 0.0
        self.said, self.sessions = [], []
        self.addCleanup(setattr, cx, "host_session", cx.host_session)

    def test_the_sandbox_gets_the_access_token_and_nothing_of_the_person(self):
        access = login(self.auth, "a", 5 * 86400)
        sb = FakeSandbox(self.tmp / "sb")
        relay = cx.Relay(sb, self.said.append, self.auth, model="gpt-x")
        self.assertTrue(relay.tick())
        lent = json.loads((self.tmp / "sb/run/agent-login/codex-auth.json").read_text())
        self.assertEqual(lent["tokens"]["access_token"], access)
        self.assertEqual(lent["tokens"]["refresh_token"], "")
        self.assertEqual(lent["tokens"]["account_id"], "acct-1")
        self.assertEqual(lent["auth_mode"], "chatgpt")
        text = json.dumps(lent) + json.dumps(cx.claims(lent["tokens"]["id_token"]))
        for private in ("refresh-secret", "person@example.com", "A Person", "user-1"):
            self.assertNotIn(private, text)
        self.assertEqual(cx.claims(lent["tokens"]["id_token"])[cx.CLAIM], {"chatgpt_plan_type": "pro", "chatgpt_account_id": "acct-1"})
        self.assertFalse(relay.tick())                                # unchanged: not written again
        self.assertEqual(len(sb.calls), 1)
        self.assertFalse(any(access in c for c in sb.calls))          # never on a command line
        self.assertFalse(any(access in s for s in self.said))

    def test_a_lapsed_token_is_renewed_by_the_hosts_cli_first(self):
        login(self.auth, "old", -60)

        def host_session(model="", timeout=240):
            self.sessions.append(model)
            self.new = login(self.auth, "new", 10 * 86400)
            return 0, '{"type":"turn.completed"}'
        cx.host_session = host_session
        self.assertEqual(cx.token_for_start(self.said.append, self.auth, "gpt-x"), self.new)
        self.assertEqual(self.sessions, ["gpt-x"])
        self.assertTrue(any("renewed" in s for s in self.said))

    def test_no_login_says_so(self):
        cx.host_session = lambda model="", timeout=240: (1, "")
        with self.assertRaises(RuntimeError):
            cx.token_for_start(self.said.append, self.tmp / "missing.json")

    def test_a_refusal_is_checked_with_the_account_before_the_run_is_paused(self):
        login(self.auth, "a", 5 * 86400)
        relay = cx.Relay(FakeSandbox(self.tmp / "sb"), self.said.append, self.auth, model="gpt-x")
        cx.host_session = lambda model="", timeout=240: (0, '{"type":"turn.completed"}')
        self.assertIsNone(relay.refused("usage limit"))               # a stale sign: the account serves
        relay.asked = 0.0
        cx.host_session = lambda model="", timeout=240: (1, json.dumps({"type": "turn.failed", "error": {"message": "You've hit your usage limit. Try again at 3:05 PM."}}))
        back = relay.refused("usage limit")
        self.assertAlmostEqual(back, time.time() + cx.RETRY_USAGE_S, delta=5)
        self.assertIsNone(relay.refused("usage limit"))               # asked at most every PROBE_GAP_S

    def test_a_named_reset_time_is_when_the_account_is_asked_again(self):
        # When a refusal message specifies a reset timestamp, wait until that reset rather than polling at RETRY_USAGE_S.
        login(self.auth, "a", 5 * 86400)
        relay = cx.Relay(FakeSandbox(self.tmp / "sb"), self.said.append, self.auth, model="gpt-x")
        text = "You\u2019ve hit your usage limit. Visit https://chatgpt.com/settings/usage to purchase more credits or try again at Nov 23rd, 2026 12:08 AM."
        cx.host_session = lambda model="", timeout=240: (1, json.dumps({"type": "turn.failed", "error": {"message": text}}))
        now = time.mktime((2026, 11, 21, 17, 0, 0, 0, 0, -1))
        named = time.mktime((2026, 11, 23, 0, 8, 0, 0, 0, -1))
        utc = cx.calendar.timegm((2026, 11, 23, 0, 8, 0, 0, 0, 0))
        self.assertEqual(cx.reset_at(text, now), min(named, utc))     # the earlier of the sandbox's and the host's zone
        self.assertEqual(cx.reset_at(text, max(named, utc) - 60), max(named, utc))   # still out then: the later one
        self.assertIsNone(cx.reset_at("try again at 3:05 PM.", now))  # no date: the fixed pace
        self.assertIsNone(cx.reset_at("try again at Nov 23rd, 2027 12:08 AM.", now))  # beyond a weekly window
        self.assertEqual(cx.reset_at("try again on Nov 23, 2026 12:08 am", now), min(named, utc))
        ahead = time.localtime(time.time() + 2 * 86400)
        cx.host_session = lambda model="", timeout=240: (1, json.dumps({"type": "turn.failed", "error": {"message": text.replace(
            "Nov 23rd, 2026 12:08 AM", time.strftime("%b %d, %Y %I:%M %p", ahead))}}))
        back = relay.refused("usage limit")
        self.assertGreater(back, time.time() + cx.RETRY_USAGE_S)
        self.assertTrue(any("when the refusal says it resets" in s for s in self.said))


if __name__ == "__main__":
    unittest.main(verbosity=1)
