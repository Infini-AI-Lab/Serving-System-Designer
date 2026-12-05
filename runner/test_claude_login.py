"""runner/claude_login.py without a real login or a real CLI: python3 runner/test_claude_login.py"""
import json
import subprocess
import tempfile
import time
import types
import unittest
from pathlib import Path

import claude_login as cl

METER = cl.meter


def creds(path, token, expires_in_s):
    path.write_text(json.dumps({"claudeAiOauth": {"accessToken": token, "refreshToken": "refresh-secret",
                                                  "expiresAt": int((time.time() + expires_in_s) * 1000),
                                                  "scopes": ["user:inference", "user:profile"],
                                                  "subscriptionType": "max"}}))


class FakeSandbox:
    """exec() runs the script locally with LOGIN_FILE moved under a temp root, as the sandbox would."""

    def __init__(self, root):
        self.root, self.calls = Path(root), []

    def exec(self, cmd, stdin=None, timeout=60):
        self.calls.append(cmd)
        local = cmd.replace("/run/agent-login", str(self.root / "run" / "agent-login"))
        r = subprocess.run(["bash", "-c", local], input=stdin, capture_output=True)
        return types.SimpleNamespace(returncode=r.returncode, text=r.stdout.decode())


class ClaudeLogin(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.cred = self.tmp / "credentials.json"
        cl.STATE = self.tmp / "state"
        self.addCleanup(setattr, cl, "CREDENTIALS", cl.CREDENTIALS)
        cl.CREDENTIALS = self.cred                       # the host's login, for the marks that are checked against it
        cl._last_try = 0.0
        self.addCleanup(setattr, cl, "probe", cl.probe)
        self.addCleanup(setattr, cl, "meter", METER)
        cl.meter = lambda *a, **k: None                  # the usage meter's own tests turn it on
        self.said = []
        self.refreshes = []
        real_run = subprocess.run

        def fake_run(args, **kw):            # the host CLI: refreshes the file, as Claude Code does near expiry
            if args and args[0] == "claude":
                self.refreshes.append(kw.get("env", {}))
                creds(self.cred, f"sk-ant-oat01-refreshed-{len(self.refreshes)}", 8 * 3600)
                return types.SimpleNamespace(returncode=0, stdout="ok", stderr="")
            return real_run(args, **kw)
        cl.subprocess = types.SimpleNamespace(run=fake_run, TimeoutExpired=subprocess.TimeoutExpired,
                                              DEVNULL=subprocess.DEVNULL)

    def test_a_fresh_login_is_used_as_it_is(self):
        creds(self.cred, "sk-ant-oat01-a", 3 * 3600)
        self.assertEqual(cl.token_for_start(self.said.append, self.cred), "sk-ant-oat01-a")
        self.assertEqual(self.refreshes, [])

    def test_a_login_about_to_expire_is_refreshed_on_the_host_first(self):
        creds(self.cred, "sk-ant-oat01-a", 60)
        self.assertEqual(cl.token_for_start(self.said.append, self.cred), "sk-ant-oat01-refreshed-1")
        env = self.refreshes[0]
        self.assertTrue(set(env) <= {"HOME", "USER", "LOGNAME", "LANG", "PATH"}, env)   # a clean environment
        self.assertFalse(any("sk-ant" in s for s in self.said), self.said)               # no token in the log

    def test_no_login_says_so(self):
        with self.assertRaises(RuntimeError):
            cl.token_for_start(self.said.append, self.tmp / "missing.json")

    def test_the_relay_writes_the_access_token_only_and_again_on_change(self):
        creds(self.cred, "sk-ant-oat01-a", 3 * 3600)
        sb = FakeSandbox(self.tmp / "sb")
        relay = cl.Relay(sb, self.said.append, self.cred)
        self.assertTrue(relay.tick())
        f = self.tmp / "sb" / "run" / "agent-login" / "token"
        self.assertEqual(f.read_text(), "sk-ant-oat01-a")
        self.assertEqual(f.stat().st_mode & 0o777, 0o600)
        self.assertFalse(relay.tick())                       # nothing new: no write
        self.assertEqual(len(sb.calls), 1)
        self.assertFalse(any("sk-ant" in c for c in sb.calls))   # the token goes through stdin, never the command
        creds(self.cred, "sk-ant-oat01-b", 60)                 # about to expire: refreshed, then handed over
        self.assertTrue(relay.tick())
        self.assertEqual(f.read_text(), "sk-ant-oat01-refreshed-1")
        self.assertNotIn("refresh-secret", f.read_text())
        self.assertFalse(any("sk-ant" in s for s in self.said), self.said)

    def test_the_sandbox_credentials_file_holds_the_access_token_alone(self):
        creds(self.cred, "sk-ant-oat01-a", 3 * 3600)
        sb = FakeSandbox(self.tmp / "sb")
        cl.Relay(sb, self.said.append, self.cred).tick()
        f = self.tmp / "sb" / "run" / "agent-login" / "credentials.json"
        self.assertEqual(f.stat().st_mode & 0o777, 0o600)
        oauth = json.loads(f.read_text())["claudeAiOauth"]
        # No refresh token, and no expiry: Claude Code never tries a refresh it cannot do; the file changes instead.
        self.assertEqual(oauth, {"accessToken": "sk-ant-oat01-a", "expiresAt": None,
                                 "scopes": ["user:inference", "user:profile"], "subscriptionType": "max"})
        self.assertNotIn("refresh-secret", f.read_text())

    def test_the_watcher_hands_over_a_renewal_within_seconds_without_a_tick(self):
        creds(self.cred, "sk-ant-oat01-a", 3 * 3600)
        sb = FakeSandbox(self.tmp / "sb")
        relay = cl.Relay(sb, self.said.append, self.cred)
        relay.tick()
        relay.watch(every_s=0.1)
        relay.watch(every_s=0.1)                              # a second call does not start a second watcher
        creds(self.cred, "sk-ant-oat01-b", 8 * 3600)          # renewed by another Claude Code on the host
        f = self.tmp / "sb" / "run" / "agent-login" / "credentials.json"
        deadline = time.time() + 5
        while time.time() < deadline and "sk-ant-oat01-b" not in f.read_text():
            time.sleep(0.05)
        self.assertIn("sk-ant-oat01-b", f.read_text())
        self.assertEqual((self.tmp / "sb" / "run" / "agent-login" / "token").read_text(), "sk-ant-oat01-b")
        relay.stop()
        time.sleep(0.3)
        creds(self.cred, "sk-ant-oat01-c", 8 * 3600)          # stopped: nothing more is written
        time.sleep(0.4)
        self.assertIn("sk-ant-oat01-b", f.read_text())
        self.assertEqual(len(sb.calls), 2)
        self.assertFalse(any("sk-ant" in s for s in self.said), self.said)

    def test_a_write_that_fails_is_left_to_the_tick_not_retried_every_second(self):
        creds(self.cred, "sk-ant-oat01-a", 3 * 3600)
        sb = FakeSandbox(self.tmp / "sb")
        relay = cl.Relay(sb, self.said.append, self.cred)
        relay.tick()
        sb.exec = lambda *a, **k: (sb.calls.append(a[0]), types.SimpleNamespace(returncode=1, text=""))[1]
        relay.watch(every_s=0.05)
        creds(self.cred, "sk-ant-oat01-b", 8 * 3600)
        time.sleep(0.6)
        relay.stop()
        self.assertEqual(len(sb.calls), 2)                    # one try by the watcher, then quiet
        self.assertEqual(len([s for s in self.said if "could not write" in s]), 1)

    def test_a_refresh_that_changes_nothing_is_retried_at_a_pace(self):
        creds(self.cred, "sk-ant-oat01-a", 60)
        cl.subprocess = types.SimpleNamespace(run=lambda *a, **k: types.SimpleNamespace(returncode=1),
                                              TimeoutExpired=subprocess.TimeoutExpired, DEVNULL=subprocess.DEVNULL)
        cl.refresh_if_due(self.said.append, self.cred)
        cl.refresh_if_due(self.said.append, self.cred)        # within RETRY_S: not asked again
        self.assertEqual(len([s for s in self.said if "did not change" in s]), 1)

    # --- usage limit handling: fallback spare login, then pause ---

    def spare(self, *tokens):
        import os
        path = self.tmp / "spare.txt"
        path.write_text("\n".join(tokens) + "\n")
        os.environ[cl.FALLBACK_ENV] = str(path)
        self.addCleanup(os.environ.pop, cl.FALLBACK_ENV, None)

    def answers(self, by_account):
        """probe() answers from this table instead of starting a session: account -> reading."""
        asked = []

        def probe(account=cl.HOST, token=None, model="haiku", timeout=180):
            asked.append((account, model))
            return by_account.get(account)
        cl.probe = probe
        return asked

    def test_a_refused_meter_event_is_read_with_its_reset(self):
        event = {"type": "rate_limit_event", "rate_limit_info": {
            "status": "rejected", "resetsAt": 2000, "rateLimitType": "seven_day", "utilization": 1.0, "overageStatus": "rejected",
            "unifiedWindows": {"seven_day": {"utilization": 1.0, "resetsAt": 2000, "status": "rejected"},
                               "five_hour": {"utilization": 0.4, "resetsAt": 900, "status": "allowed"}}}}
        self.assertEqual(cl.reading([json.dumps(event)], now=100), {"refused": True, "until": 2000.0, "window": "seven_day", "used": 1.0})
        allowed = {"type": "rate_limit_event", "rate_limit_info": {"status": "allowed_warning", "rateLimitType": "seven_day",
                                                                   "utilization": 0.86, "overageStatus": "rejected"}}
        self.assertFalse(cl.reading([json.dumps(allowed)])["refused"])        # overage refused is not the account refused
        said = {"type": "result", "is_error": True, "result": "You've hit your weekly limit"}
        self.assertEqual(cl.reading([json.dumps(said)], now=100)["until"], 100 + cl.UNKNOWN_RESET_S)
        self.assertIsNone(cl.reading(["not json", ""]))

    def test_a_stale_sign_changes_nothing(self):
        creds(self.cred, "sk-ant-oat01-a", 3 * 3600)
        self.spare("sk-ant-oat01-spare")
        asked = self.answers({cl.HOST: {"refused": False, "until": None, "window": "", "used": 0.5}})
        sb = FakeSandbox(self.tmp / "sb")
        relay = cl.Relay(sb, self.said.append, self.cred, model="claude-sonnet-5-5")
        relay.tick()
        self.assertIsNone(relay.refused("hit your weekly limit"))
        self.assertEqual(asked, [(cl.HOST, "claude-sonnet-5-5")])               # the account is asked on the run's model
        self.assertIsNone(relay.refused("again"))                                # and not again within PROBE_GAP_S
        self.assertEqual(len(asked), 1)
        self.assertEqual((self.tmp / "sb/run/agent-login/token").read_text(), "sk-ant-oat01-a")
        self.assertEqual(cl.out_until(cl.HOST), 0.0)

    def test_an_account_out_of_usage_gives_way_to_the_spare_login(self):
        creds(self.cred, "sk-ant-oat01-a", 3 * 3600)
        self.spare("sk-ant-oat01-spare")
        back = time.time() + 5000
        self.answers({cl.HOST: {"refused": True, "until": back, "window": "seven_day", "used": 1.0},
                      "spare-1": {"refused": False, "until": None, "window": "", "used": 0.8}})
        sb = FakeSandbox(self.tmp / "sb")
        relay = cl.Relay(sb, self.said.append, self.cred)
        relay.tick()
        self.assertIsNone(relay.refused("hit your weekly limit"))               # the sandbox goes on, on the spare login
        self.assertEqual((self.tmp / "sb/run/agent-login/token").read_text(), "sk-ant-oat01-spare")
        lent = json.loads((self.tmp / "sb/run/agent-login/credentials.json").read_text())["claudeAiOauth"]
        self.assertEqual(lent, {"accessToken": "sk-ant-oat01-spare", "expiresAt": None, "scopes": ["user:inference"]})
        self.assertEqual(relay.account, "spare-1")
        self.assertEqual(cl.out_until(cl.HOST), back)
        self.assertFalse(any("sk-ant" in s for s in self.said), self.said)
        # The host's renewals are not the sandbox's while it is on the spare login, and a new run starts on the spare one.
        relay.watch(every_s=0.05)
        creds(self.cred, "sk-ant-oat01-b", 8 * 3600)
        time.sleep(0.4)
        relay.stop()
        relay.tick()
        self.assertEqual((self.tmp / "sb/run/agent-login/token").read_text(), "sk-ant-oat01-spare")
        self.assertEqual(cl.token_for_start(self.said.append, self.cred), "sk-ant-oat01-spare")
        # Its window reset: the host's login is taken up again at the next tick.
        cl.mark_out(cl.HOST, time.time() - 1)
        relay.tick()
        self.assertEqual((self.tmp / "sb/run/agent-login/token").read_text(), "sk-ant-oat01-b")
        self.assertEqual(relay.account, cl.HOST)

    def test_every_login_out_says_when_the_first_comes_back(self):
        creds(self.cred, "sk-ant-oat01-a", 3 * 3600)
        self.spare("sk-ant-oat01-spare")
        now = time.time()
        self.answers({cl.HOST: {"refused": True, "until": now + 9000, "window": "seven_day", "used": 1.0},
                      "spare-1": {"refused": True, "until": now + 4000, "window": "seven_day", "used": 1.0}})
        sb = FakeSandbox(self.tmp / "sb")
        relay = cl.Relay(sb, self.said.append, self.cred)
        relay.tick()
        self.assertAlmostEqual(relay.refused("hit your weekly limit"), now + 4000, delta=1)
        self.assertEqual((self.tmp / "sb/run/agent-login/token").read_text(), "sk-ant-oat01-a")   # nothing better to hand over
        self.assertFalse(relay.tick())
        with_no_spare = cl.Relay(FakeSandbox(self.tmp / "sb2"), self.said.append, self.cred)
        self.assertAlmostEqual(with_no_spare.refused("x"), now + 4000, delta=1)                    # known already: nobody is asked

    def test_a_host_mark_older_than_its_login_is_asked_again_once(self):
        """If the host login changes after a usage-limit mark was recorded, re-probe once per credential change
        so switching to an account with available quota immediately unblocks paused runs."""
        now = time.time()
        creds(self.cred, "sk-ant-oat01-a", 3 * 3600)
        cl.mark_out(cl.HOST, now + 3 * 86400, "seven_day")
        asked = self.answers({cl.HOST: {"refused": True, "until": now + 3 * 86400, "window": "seven_day", "used": 1.0}})
        self.assertGreater(cl.out_until(cl.HOST, now), now)        # the login is older than the mark: nobody is asked
        self.assertEqual(asked, [])
        time.sleep(0.01)
        creds(self.cred, "sk-ant-oat01-renewed", 3 * 3600)        # a renewal of the same account, still out
        self.assertGreater(cl.out_until(cl.HOST, now), now)
        self.assertEqual(len(asked), 1)
        self.assertGreater(cl.out_until(cl.HOST, now), now)        # asked once for that change, not at every call
        self.assertEqual(len(asked), 1)
        time.sleep(0.01)
        creds(self.cred, "sk-ant-oat01-other-account", 3 * 3600)  # a re-login to an account with room
        asked = self.answers({cl.HOST: {"refused": False, "until": None, "window": "", "used": 0.3}})
        self.assertEqual(cl.out_until(cl.HOST, now), 0.0)
        self.assertEqual(len(asked), 1)
        self.assertEqual(cl.back_at(now), now)

    def test_a_soft_mark_older_than_the_hosts_login_is_not_believed(self):
        now = time.time()
        creds(self.cred, "sk-ant-oat01-a", 3 * 3600)
        cl.mark_soft(now + 86400, "seven_day at 91%")
        self.assertGreater(cl.soft_until(now), now)
        time.sleep(0.01)
        creds(self.cred, "sk-ant-oat01-other-account", 3 * 3600)
        self.assertEqual(cl.soft_until(now), 0.0)

    def test_without_a_spare_login_the_run_waits_for_the_host_account(self):
        creds(self.cred, "sk-ant-oat01-a", 3 * 3600)
        now = time.time()
        self.answers({cl.HOST: {"refused": True, "until": now + 9000, "window": "five_hour", "used": 1.0}})
        relay = cl.Relay(FakeSandbox(self.tmp / "sb"), self.said.append, self.cred)
        relay.tick()
        self.assertAlmostEqual(relay.refused("limit reached"), now + 9000, delta=1)

    def test_the_host_past_90_percent_moves_runs_to_the_spare_login_until_its_window_resets(self):
        cl.meter = METER
        creds(self.cred, "sk-ant-oat01-a", 3 * 3600)
        now = time.time()
        reading = {"refused": False, "until": None, "window": "", "used": 0.5,
                   "windows": {"five_hour": {"used": 0.5, "resets": now + 900}, "seven_day": {"used": 0.5, "resets": now + 9000}}}
        asked = self.answers({cl.HOST: reading})
        sb = FakeSandbox(self.tmp / "sb")
        relay = cl.Relay(sb, self.said.append, self.cred)
        relay.tick()
        self.assertEqual(asked, [])                                            # no spare login: nothing to move to, nobody asked
        self.spare("sk-ant-oat01-spare")
        relay.tick()
        self.assertEqual(asked, [(cl.HOST, "haiku")])
        self.assertEqual(relay.account, cl.HOST)                               # at 50% the host's login stays
        reading["used"], reading["windows"]["seven_day"]["used"] = 0.92, 0.92
        relay.tick()
        self.assertEqual(len(asked), 1)                                        # read again only after METER_EVERY_S, host-wide
        (cl.STATE / cl.METER).write_text(json.dumps({"at": now - cl.METER_EVERY_S - 1}))
        relay.tick()
        self.assertEqual(len(asked), 2)
        self.assertEqual(relay.account, "spare-1")
        self.assertEqual((self.tmp / "sb/run/agent-login/token").read_text(), "sk-ant-oat01-spare")
        self.assertAlmostEqual(cl.soft_until(), now + 9000, delta=1)
        self.assertEqual(cl.out_until(cl.HOST), 0.0)                           # not out: the grid still starts Claude jobs
        self.assertAlmostEqual(cl.back_at(), time.time(), delta=5)
        self.assertEqual(cl.token_for_start(self.said.append, self.cred), "sk-ant-oat01-spare")
        self.assertFalse(any("sk-ant" in s for s in self.said), self.said)
        # The spare login runs out: the host's last share serves rather than a pause.
        cl.mark_out("spare-1", now + 4000)
        self.assertEqual(cl.current(self.said.append, self.cred)[0], cl.HOST)
        # The window resets: the host's login is taken up again.
        cl.mark_out("spare-1", now - 1)
        cl.mark_soft(now - 1)
        relay.tick()
        self.assertEqual(relay.account, cl.HOST)

    def test_a_meter_reading_lists_each_window_with_its_reset(self):
        event = {"type": "rate_limit_event", "rate_limit_info": {
            "status": "allowed_warning", "rateLimitType": "seven_day", "utilization": 0.91, "resetsAt": 2000,
            "unifiedWindows": {"seven_day": {"utilization": 0.91, "resetsAt": 2000, "status": "allowed_warning"},
                               "five_hour": {"utilization": 0.3, "resetsAt": 900, "status": "allowed"}}}}
        self.assertEqual(cl.windows([json.dumps(event)]), {"seven_day": {"used": 0.91, "resets": 2000.0},
                                                           "five_hour": {"used": 0.3, "resets": 900.0}})

    def test_a_probe_of_a_spare_login_leaves_no_token_behind(self):
        seen = {}

        def fake_run(args, **kw):
            home = Path(kw["env"]["CLAUDE_CONFIG_DIR"])
            seen["file"] = json.loads((home / ".credentials.json").read_text())
            seen["mode"] = oct((home / ".credentials.json").stat().st_mode & 0o777)
            seen["args"] = args
            seen["home"] = home
            return types.SimpleNamespace(returncode=0, stderr="", stdout=json.dumps({"type": "result", "is_error": False, "result": "ok"}))
        cl.subprocess = types.SimpleNamespace(run=fake_run, TimeoutExpired=subprocess.TimeoutExpired, DEVNULL=subprocess.DEVNULL,
                                              SubprocessError=subprocess.SubprocessError)
        found = cl.probe("spare-1", "sk-ant-oat01-spare", "claude-sonnet-5-5")
        self.assertEqual(found["refused"], False)
        self.assertEqual(seen["file"]["claudeAiOauth"]["accessToken"], "sk-ant-oat01-spare")
        self.assertEqual(seen["mode"], "0o600")
        self.assertFalse(any("sk-ant" in str(a) for a in seen["args"]))          # never on a command line
        self.assertFalse(seen["home"].exists())


if __name__ == "__main__":
    unittest.main(verbosity=1)
