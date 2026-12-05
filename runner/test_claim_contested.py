#!/usr/bin/env python3
"""A sandbox whose GPU another job took as it was claimed is released (runner/run.py create_sandbox).

create_sandbox monitors newly claimed GPUs for CLAIM_CHECK_S and, if a foreign process appears on one during the claim
window, terminates the sandbox and waits for uncontested GPUs.

    python3 runner/test_claim_contested.py
"""
import sys
import types
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run  # noqa: E402


class FakeSandbox:
    def __init__(self, n, foreign):
        self.id, self.foreign, self.terminated = f"sb{n}", foreign, False

    def exec(self, cmd, timeout=600):
        return types.SimpleNamespace(returncode=0, text="GPU 0: test")

    def foreign_gpu_use(self):
        return list(self.foreign)

    def terminate(self):
        self.terminated = True


class FakeBackend:
    name = "fake"

    def __init__(self, foreign_per_create):
        self.plan, self.made = list(foreign_per_create), []

    def create(self, image, **kw):
        sb = FakeSandbox(len(self.made), self.plan.pop(0))
        self.made.append(sb)
        return sb


class ClaimContested(unittest.TestCase):
    def setUp(self):
        self.saved = run.CLAIM_CHECK_S, run.GPU_POLL_S
        run.CLAIM_CHECK_S, run.GPU_POLL_S = 0.02, 0.01

    def tearDown(self):
        run.CLAIM_CHECK_S, run.GPU_POLL_S = self.saved

    def test_a_taken_gpu_is_let_go_and_a_clean_one_kept(self):
        backend = FakeBackend([["pid 7 (130000 MiB): VLLM::EngineCore"], []])
        env = types.SimpleNamespace(sandbox={"gpu_type": "H200 NVL", "gpus": 2})
        sb = run.create_sandbox(env, "image", 60, backend=backend)
        self.assertEqual(sb.id, "sb1")
        self.assertTrue(backend.made[0].terminated)
        self.assertFalse(sb.terminated)

    def test_a_clean_claim_is_kept_at_once(self):
        backend = FakeBackend([[]])
        env = types.SimpleNamespace(sandbox={"gpu_type": "H200 NVL", "gpus": 1})
        self.assertEqual(run.create_sandbox(env, "image", 60, backend=backend).id, "sb0")
        self.assertEqual(len(backend.made), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
