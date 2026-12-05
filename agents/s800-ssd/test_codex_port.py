#!/usr/bin/env python3
"""The self-improving process on a Codex engagement (hermit/trajectory.py, builder.py, stream.py, revise.py). No model.

    python3 agents/s800-ssd/test_codex_port.py

What it reads of the agent and what it starts are the CLI's own: Claude Code's session logs and `claude -p --agent`, or
Codex's rollout files and `codex exec` (matching Codex 0.164.0 rollout event schemas).
"""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "hermit"))
import builder  # noqa: E402
import engsim  # noqa: E402
import revise  # noqa: E402
import trajectory  # noqa: E402


def line(t, payload, kind="response_item"):
    return json.dumps({"timestamp": t, "type": kind, "payload": payload})


def rollout(path, meta, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join([line(meta.get("timestamp", "2026-11-20T00:00:00.000Z"), meta, "session_meta"), *rows]) + "\n")


class CodexEngagement(unittest.TestCase):
    def setUp(self):
        self.logs = Path(tempfile.mkdtemp())
        day = self.logs / "codex" / "sessions" / "2026" / "11" / "20"
        script = 'const r = await tools.exec_command({cmd:"wait-for file /workspace/runs/x.done --max 600; sweep --status"}); text(r.output);'
        main = [
            line("2026-11-20T00:01:00.000Z", {"type": "custom_tool_call", "name": "exec", "call_id": "c1", "input": script}),
            line("2026-11-20T00:11:00.000Z", {"type": "custom_tool_call_output", "call_id": "c1", "output": "Script completed"}),
            line("2026-11-20T00:11:05.000Z", {"type": "function_call", "name": "spawn_agent", "call_id": "c2",
                                             "arguments": json.dumps({"agent_type": "sglang-engineer", "message": "x"})}),
            line("2026-11-20T00:11:06.000Z", {"type": "function_call_output", "call_id": "c2", "output": "{}"}),
            line("2026-11-20T00:12:00.000Z", {"type": "custom_tool_call", "name": "apply_patch", "call_id": "c3",
                                             "input": "*** Begin Patch\n*** Update File: /ref/sglang/python/sglang/x.py\n@@\n-a\n+b\n*** End Patch"}),
            line("2026-11-20T00:12:01.000Z", {"type": "custom_tool_call_output", "call_id": "c3", "output": "Done"}),
            line("2026-11-20T00:13:00.000Z", {"type": "function_call", "name": "exec_command", "call_id": "c4",
                                             "arguments": json.dumps({"cmd": "explore next"})}),
            line("2026-11-20T00:13:02.000Z", {"type": "function_call_output", "call_id": "c4", "output": "Process exited with code 2"}),
        ]
        rollout(day / "rollout-2026-11-20T00-00-00-main.jsonl", {"id": "main", "thread_source": "user"}, main)
        # A resumed thread's file repeats the history: the same calls, the same ids.
        rollout(day / "rollout-2026-11-20T00-20-00-main2.jsonl", {"id": "main", "thread_source": "user"}, main[:2])
        rollout(day / "rollout-2026-11-20T00-11-05-sub.jsonl",
                {"id": "sub", "thread_source": "subagent", "parent_thread_id": "main", "timestamp": "2026-11-20T00:11:05.000Z"},
                [line("2026-11-20T00:01:00.000Z", {"type": "message"}),                      # its parent's history: not its work
                 line("2026-11-20T00:11:10.000Z", {"type": "message"}), line("2026-11-20T00:14:10.000Z", {"type": "message"})])

    def test_the_agents_calls_are_read_from_codex_as_from_claude_code(self):
        rows = trajectory.calls(self.logs)
        self.assertEqual([r["tool"] for r in rows], ["Bash", "Agent", "Edit", "Bash"])       # each once, the repeat not counted
        wait = rows[0]
        self.assertEqual(wait["s"], 600.0)
        self.assertTrue(trajectory.waits(wait))
        self.assertEqual(trajectory.family(wait), "wait-for")
        self.assertEqual(rows[1]["text"], "sglang-engineer")
        self.assertTrue(trajectory.edits_engine(rows[2]))
        self.assertTrue(rows[3]["error"])
        self.assertEqual(trajectory.uses(rows, ["sweep", "explore"])["explore"]["uses"], 1)
        self.assertEqual(len(trajectory.session_logs(self.logs)), 2)

    def test_a_subagents_span_is_its_own_work_not_its_parents_history(self):
        spans = trajectory.helpers(self.logs)
        self.assertEqual(len(spans), 1)
        self.assertAlmostEqual(spans[0][1] - spans[0][0], 185.0, delta=1)

    def test_a_builder_on_codex_is_a_codex_session_with_its_role_page(self):
        home = self.logs / "codex"
        (home / "agents").mkdir(parents=True, exist_ok=True)
        (home / "agents" / "sglang-engineer.toml").write_text('name = "sglang-engineer"\ndescription = "d"\ndeveloper_instructions = "Build in the worktree."\n')
        (home / "config.toml").write_text('model = "m"\n[features]\nhooks = true\nmulti_agent = true\n')
        login = self.logs / "lent-auth.json"
        login.write_text("{}")
        (home / "auth.json").symlink_to(login)
        out = self.logs / "hermit"
        params = {"backend": "codex", "logs": str(self.logs), "model": "gpt-x", "effort": "max", "workspace": "/workspace"}
        cmd, env = builder.role_session(params, out, "sglang-engineer", 25.0, "P7", "You build P7.")
        self.assertEqual(cmd[:2], ["codex", "exec"])
        self.assertNotIn("claude", " ".join(cmd))
        self.assertIn('developer_instructions="Build in the worktree."', cmd)
        self.assertIn('model_reasoning_effort="max"', cmd)
        self.assertEqual(cmd[-1], "You build P7.")
        self.assertEqual((env["EXPLORE_BY"], env["S800_BUILDER"]), ("sglang-engineer", "P7"))
        made = Path(env["CODEX_HOME"])
        self.assertEqual(os.readlink(made / "auth.json"), str(login))                     # the lent login's own file
        self.assertNotIn("hooks = true", (made / "config.toml").read_text())               # the hooks are the main session's
        self.assertIn("multi_agent = true", (made / "config.toml").read_text())
        claude, cenv = builder.role_session({**params, "backend": "claude"}, out, "designer", 25.0, "designer-1", "x")
        self.assertEqual(claude[:4], ["claude", "-p", "--agent", "designer"])
        self.assertIn("CLAUDE_CONFIG_DIR", cenv)

    def test_what_a_session_left_is_read_in_either_form(self):
        a, b = self.logs / "a.json", self.logs / "b.json"
        a.write_text(json.dumps({"type": "result", "result": "VERDICT: delivered", "total_cost_usd": 3.5, "num_turns": 9}))
        b.write_text("\n".join(json.dumps(x) for x in (
            {"type": "thread.started", "thread_id": "t"}, {"type": "item.completed", "item": {"type": "agent_message", "text": "working"}},
            {"type": "item.completed", "item": {"type": "agent_message", "text": "VERDICT: delivered\nNEXT: run it"}},
            {"type": "turn.completed", "usage": {"input_tokens": 5}})))
        self.assertEqual(builder.result_of(a)["total_cost_usd"], 3.5)
        self.assertEqual(builder.result_of(b), {"result": "VERDICT: delivered\nNEXT: run it", "total_cost_usd": 0.0, "num_turns": 1})
        self.assertEqual(builder.result_of(self.logs / "missing.json"), {})

    def test_a_knob_the_cli_cannot_act_on_is_not_moved(self):
        pri = engsim.priors()
        policy = dict(revise.DEFAULT)
        _, ranked = revise.choose(pri, None, policy, 10.0, n=20, held=("wait",))
        self.assertTrue(ranked)
        self.assertNotIn("wait", {r["knob"] for r in ranked})
        _, ranked = revise.choose(pri, None, policy, 10.0, n=20)
        self.assertIn("wait", {r["knob"] for r in ranked})


    def test_verification_backlog_blocks_builder_increase_and_new_builds(self):
        from unittest.mock import patch

        with patch.object(builder, "BLOCK_WAITING", True), patch.object(builder, "line", return_value={"waiting": ["P7"]}), \
                patch.object(builder, "start") as start:
            made, reason = builder.keep({}, self.logs, 3, "test", 0)
        self.assertEqual(made, [])
        self.assertIn("verification", reason)
        start.assert_not_called()
        # With `BLOCK_WAITING = False` (default), a delivered patch awaits the next GPU window while the build line continues building.
        with patch.object(builder, "BLOCK_WAITING", False), patch.object(builder, "line", return_value={"waiting": ["P7"]}), \
                patch.object(builder, "start", return_value=(None, "nothing to build")) as start:
            builder.keep({}, self.logs, 3, "test", 0)
        start.assert_called()

        policy = {**revise.DEFAULT, "build": 1}
        with patch.object(engsim, "worth", return_value={"end": 0.1, "end_se": 0.01, "avg": 0.0, "builders": 0}):
            _, ranked = revise.choose(engsim.priors(), {"queue": ["P7"]}, policy, 10.0)
        self.assertFalse(any(r["knob"] == "build" and r["to"] > 1 for r in ranked))
        self.assertTrue(any(r["knob"] == "build" and r["to"] < 1 for r in ranked))


if __name__ == "__main__":
    unittest.main(verbosity=1)
