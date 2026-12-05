#!/usr/bin/env python3
"""The replay simulator (serving-plan/simulate) on synthetic sessions and a synthetic filed run. No GPU, model or network.

A run is made by the simulator itself from known costs, filed the way explore files one (memory.json, a gzipped trace,
result.json), and calibrated back: the fit must reproduce that run, more lanes must buy throughput until the costs
saturate, and a cheaper prefill must raise the predicted income."""
import gzip
import importlib.machinery
import importlib.util
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "skills/serving-plan/simulate"


def module(path, name):
    spec = importlib.util.spec_from_loader(name, importlib.machinery.SourceFileLoader(name, str(path)))
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def synthetic_sessions(n=40, seed=3):
    """Sessions shaped like agentic traces: a main stream whose context grows turn by turn, a subagent it waits for."""
    rng = random.Random(seed)
    out = []
    for s in range(n):
        streams = [{"parent": None, "kind": "main", "background": False},
                   {"parent": 0, "kind": "subagent", "background": False}]
        reqs, t, last_main = [], 0.0, None
        turns = rng.randint(8, 20)
        sub_at = rng.randint(3, turns - 2)
        for i in range(turns):
            if i == sub_at:
                reqs.append({"stream": 1, "base": None, "keep": 0, "add": rng.randint(10, 40), "out": rng.randint(40, 300),
                             "after": last_main, "gap_s": 0.5, "start_s": t, "waits_for": []})
                continue
            base = last_main
            keep = 0 if base is None else reqs[base]["keep"] + reqs[base]["add"]
            waits = [1] if i == sub_at + 1 else []
            reqs.append({"stream": 0, "base": base, "keep": keep, "add": rng.randint(4, 30) if base is not None else
                         rng.randint(30, 120), "out": rng.randint(20, 400), "after": base,
                         "gap_s": round(rng.uniform(0.5, 4.0), 2), "start_s": t, "waits_for": waits})
            last_main = len(reqs) - 1
            t += rng.uniform(2, 10)
        out.append({"id": f"s{s}", "block_tokens": 64, "streams": streams, "requests": reqs})
    return out


TRUTH = {
    "name": "truth",
    "source": {"id": "truth", "seed": 5, "load": 6, "window_s": 400.0},
    "run": {"drain_s": 200, "max_gap_s": 60, "system_idle_cap_s": 10, "start_max_fraction": 0.9,
            "max_output_tokens": 8192, "context_limit": 262144, "duration_s": 400, "abort_grace_s": 200, "seed": 5},
    "prices": {"input": 0.2, "cached_input": 0.2, "output": 1.0}, "gpus": 1, "overhead_tokens": 24,
    "slo": {"ttft_s": {"percentile": 90, "max": 5.0}, "stream_tokens_per_s": {"percentile": 10, "min": 10.0}},
    "prefill": {"alpha": 4e-5, "beta": 2e-10, "gamma": 0.02, "delta": 0.0, "chunk": 2048, "policy": "fcfs"},
    "decode": {"d0": 0.012, "d1": 0.003, "share": 0.25},
    "cache": {"capacity_tokens": 120000, "infinite_hit": 1.0, "kv_tokens": None, "max_running": None},
}


class Simulate(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        cls.root = root
        traffic = root / "traffic" / "replay"
        (traffic / "data").mkdir(parents=True)
        cls.sessions_file = traffic / "data" / "sessions.jsonl.gz"
        sessions = synthetic_sessions()
        with gzip.open(cls.sessions_file, "wt") as f:
            f.writelines(json.dumps(s) + "\n" for s in sessions)
        (traffic / "reference.json").write_text(json.dumps({
            "pricing_usd_per_million_tokens": TRUTH["prices"], "scoring": {"abort_grace_s": 200}}))
        cls.sim = module(SOURCE, "simulate_test")
        cls.sim.SESSIONS = str(cls.sessions_file)
        cls.sessions = sessions
        # The "measured" run: the simulator on known costs, filed as explore files a traffic result.
        res = cls.sim.simulate(TRUTH, sessions, TRUTH["source"]["load"], keep_records=True)
        cls.truth = res
        ws = root / "workspace"
        (ws / "explore" / "traces").mkdir(parents=True)
        (ws / "runs" / "r1").mkdir(parents=True)
        with gzip.open(ws / "explore" / "traces" / "M1.json.gz", "wt") as f:
            json.dump({"records": res["records"], "run": TRUTH["run"], "slo": TRUTH["slo"]}, f)
        usd = res["income"] * 400 / 3600
        metrics = {"income_per_gpu_hour": res["income"], "income_usd": usd, "gpus": 1, "concurrency": 6,
                   "window_seconds": 400, "duration_s": 400, "seed": 5, "requests_completed": res["completed"]}
        (ws / "runs" / "r1" / "result.json").write_text(json.dumps({"gate": 1, "metrics": metrics}))
        by_batch = [{"batch": b, "samples": 5, "step_ms": (TRUTH["decode"]["d0"] + TRUTH["decode"]["d1"] * b) * 1000}
                    for b in range(1, 13)]
        mem = {"measurements": [{"id": "M1", "seed": 5, "load": 6, "window_s": 400, "income": res["income"],
                                 "engine": "e1", "serve": "s1", "trace": "/workspace/explore/traces/M1.json.gz",
                                 "path": "/workspace/runs/r1/result.json", "changed": ["--chunked-prefill-size 2048"],
                                 "hw": {"decode_by_batch": by_batch, "cache": {"pool_tokens": None}}}],
               "snapshots": [{"serve": "s1", "command": "python3 -m sglang.launch_server --chunked-prefill-size 2048"}]}
        (ws / "explore" / "memory.json").write_text(json.dumps(mem))
        cls.ws = ws
        cls.env = {**os.environ, "TASK_WORKDIR": str(ws), "SE_SESSIONS": str(cls.sessions_file)}
        out = subprocess.run([sys.executable, str(SOURCE), "calibrate", "M1"], env=cls.env, capture_output=True,
                             text=True, timeout=600)
        cls.calibrate_out = out
        cls.cal = json.loads((ws / "explore" / "sim" / "M1.json").read_text()) if out.returncode == 0 else None

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_calibration_reproduces_the_run(self):
        self.assertEqual(self.calibrate_out.returncode, 0, self.calibrate_out.stderr)
        self.assertGreater(self.truth["completed"], 50)
        err = self.cal["error"]
        for key in ("income", "completed", "cache_hit"):
            self.assertLess(abs(err[key]), 0.04, (key, err))
        for key in ("ttft_p90_s", "decode_p10_tps"):
            self.assertLess(abs(err[key]), 0.15, (key, err))
        self.assertIn("calibration error on M1", self.calibrate_out.stdout)
        self.assertIn("never tests one", self.calibrate_out.stdout)
        self.assertEqual(self.cal["prefill"]["chunk"], 2048)

    def test_more_lanes_raise_throughput_until_saturation(self):
        incomes = [self.sim.simulate(self.cal, self.sessions, n)["income"] for n in (1, 2, 4, 8, 16, 32)]
        for a, b in zip(incomes, incomes[1:]):
            self.assertGreater(b, 0.97 * a, incomes)
        self.assertGreater(incomes[2] / incomes[0], incomes[5] / incomes[3], incomes)   # the gains shrink

    def test_cheaper_prefill_raises_income(self):
        base = self.sim.simulate(self.cal, self.sessions, 12)
        cheaper = self.sim.simulate(self.cal, self.sessions, 12, prefill_scale=0.6)
        self.assertGreater(cheaper["income"], base["income"])
        self.assertLess(cheaper["gpu_prefill_s"], base["gpu_prefill_s"])

    def test_price_turns_what_a_micro_benchmark_measured_into_income(self):
        ask = lambda moves, *more: subprocess.run([sys.executable, str(SOURCE), "price", "--from", "M1", "--moves", moves, *more], env=self.env,  # noqa: E731
                                                  capture_output=True, text=True, timeout=300)
        out = ask("decode=0.8,prefill=0.8", "--json")
        self.assertEqual(out.returncode, 0, out.stderr)
        got = json.loads(out.stdout)
        self.assertGreater(got["gain"], 0.01, got)
        self.assertEqual((got["from"], got["moves"]), ("M1", {"decode_scale": 0.8, "prefill_scale": 0.8}))
        self.assertIsNotNone(got["calibration_error"])
        same = json.loads(ask("decode=1.0", "--json").stdout)
        self.assertLess(abs(same["gain"]), 0.005, same)                       # nothing moved: nothing gained
        worse = json.loads(ask("decode=1.3", "--json").stdout)
        self.assertLess(worse["gain"], 0.0, worse)
        text = ask("hit=0.99")
        self.assertIn("priced on M1", text.stdout)
        self.assertIn("never tests one", text.stdout)
        bad = ask("speed=2")
        self.assertNotEqual(bad.returncode, 0)
        self.assertIn("is not something the simulator can move", bad.stderr + bad.stdout)

    def test_a_scheduling_design_is_priced_at_the_load_step(self):
        # Scheduling designs primarily improve tail latency under contention, raising the maximum SLO-compliant load:
        # price them by comparing the highest safe load with and without the change.
        ask = lambda moves, *more: subprocess.run([sys.executable, str(SOURCE), "price", "--from", "M1", "--moves", moves, *more], env=self.env,  # noqa: E731
                                                  capture_output=True, text=True, timeout=600)
        out = ask("share=0.6,order=spf,chunk=4096,cap=64", "--json")
        self.assertEqual(out.returncode, 0, out.stderr)
        got = json.loads(out.stdout)
        self.assertEqual(got["moves"], {"share_override": 0.6, "policy_override": "spf", "chunk_override": 4096, "cap_override": 64})
        step = got.get("load_step")
        self.assertIsNotNone(step, got)
        self.assertEqual(len(step["at_each_load"]), len(step["loads"]))
        self.assertIn("at_the_same_load", got)
        if step["gain"] is not None:
            self.assertEqual(got["gain"], step["gain"], "a scheduling design's price is its load step")
        same = json.loads(ask("order=fcfs", "--json").stdout)
        self.assertIsNotNone(same.get("load_step"))
        text = ask("share=0.6", "--loads", "2,4,6")
        self.assertEqual(text.returncode, 0, text.stderr)
        self.assertIn("the load step", text.stdout)
        self.assertIn("c=2", text.stdout)
        # a cost move alone is priced at the run's load, as before, unless loads are asked for
        cost = json.loads(ask("decode=0.9", "--json").stdout)
        self.assertNotIn("load_step", cost)
        bad = ask("order=random")
        self.assertNotEqual(bad.returncode, 0)
        self.assertIn("queue orders", bad.stderr + bad.stdout)

    def test_diff_attributes_a_change_to_the_part_that_moved(self):
        """Two calibrations that differ in one part: the change is put on that part, and the others stay at zero."""
        slower = json.loads(json.dumps(self.cal))
        slower["source"] = {**slower["source"], "id": "M2"}
        slower["decode"] = {**slower["decode"], "d0": slower["decode"]["d0"] * 1.4, "d1": slower["decode"]["d1"] * 1.4}
        path = self.ws / "explore" / "sim" / "M2.json"
        path.write_text(json.dumps(slower))
        out = subprocess.run([sys.executable, str(SOURCE), "diff", "M1", "M2", "--json"], env=self.env, capture_output=True, text=True, timeout=300)
        self.assertEqual(out.returncode, 0, out.stderr)
        d = json.loads(out.stdout)
        self.assertLess(d["parts"]["decode"], -0.02, d)
        self.assertEqual((d["parts"]["prefill"], d["parts"]["cache"]), (0.0, 0.0), d)
        self.assertAlmostEqual(d["modelled_change"], d["parts"]["decode"], places=3)
        self.assertGreater(d["after"]["decode_ms_per_step"], d["before"]["decode_ms_per_step"])
        text = subprocess.run([sys.executable, str(SOURCE), "diff", "M1", "M2"], env=self.env, capture_output=True, text=True, timeout=300).stdout
        self.assertIn("decode   alone:", text)
        self.assertIn("never tests one", text)

    def test_a_result_file_another_run_overwrote_is_not_read_as_this_runs(self):
        """Verify that when two runs of a variant share a directory, post-mortem attribution uses the recorded run metrics
        rather than pairing an earlier trace with a later run's income."""
        path = self.ws / "explore" / "memory.json"
        kept = path.read_text()
        mem = json.loads(kept)
        earlier = {**mem["measurements"][0], "id": "M7", "income": round(self.truth["income"] * 0.9, 4)}
        mem["measurements"].append(earlier)
        path.write_text(json.dumps(mem))
        with gzip.open(self.ws / "explore" / "traces" / "M7.json.gz", "wt") as f:
            json.dump({"records": self.truth["records"], "run": TRUTH["run"], "slo": TRUTH["slo"]}, f)
        try:
            out = subprocess.run([sys.executable, str(SOURCE), "calibrate", "M7"], env=self.env, capture_output=True, text=True, timeout=600)
            self.assertEqual(out.returncode, 0, out.stderr)
            cal = json.loads((self.ws / "explore" / "sim" / "M7.json").read_text())
            self.assertAlmostEqual(cal["source"]["measured"]["income"], earlier["income"], places=2)
            self.assertEqual((cal["source"]["seed"], cal["source"]["load"], cal["source"]["window_s"]), (5, 6, 400))
        finally:
            path.write_text(kept)
            (self.ws / "explore" / "sim" / "M7.json").unlink(missing_ok=True)

    def test_cli_run_and_ladder_print_the_error_and_the_caveat(self):
        run = subprocess.run([sys.executable, str(SOURCE), "run", "--from", "M1", "--load", "8", "--prefill-scale", "0.8",
                              "--against", "M1"], env=self.env, capture_output=True, text=True, timeout=300)
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertIn("calibration error on M1", run.stdout)
        self.assertIn("never tests one", run.stdout)
        self.assertIn("the change is worth", run.stdout)
        ladder = subprocess.run([sys.executable, str(SOURCE), "ladder", "--from", "M1", "--loads", "2,6,24"],
                                env=self.env, capture_output=True, text=True, timeout=300)
        self.assertEqual(ladder.returncode, 0, ladder.stderr)
        self.assertIn("SLO", ladder.stdout)
        self.assertIn("calibration error on M1", ladder.stdout)

    def test_mismatched_sessions_are_refused(self):
        other = self.root / "other.jsonl.gz"
        with gzip.open(other, "wt") as f:
            f.writelines(json.dumps(s) + "\n" for s in synthetic_sessions(seed=11))
        out = subprocess.run([sys.executable, str(SOURCE), "calibrate", "M1"], capture_output=True, text=True,
                             env={**self.env, "SE_SESSIONS": str(other)}, timeout=300)
        self.assertNotEqual(out.returncode, 0)
        self.assertIn("SE_SESSIONS", out.stderr)

    # ---------------------------------------------------------------- the engine build a calibration prices

    def workspace(self, disk=None, served=None, more=()):
        """A copy of the filed workspace (M1 and its calibration, build e1) whose design manager reads the engine now as
        `disk` (the tree) and `served` (the last server's build), with `more` runs filed beside M1."""
        ws = Path(tempfile.mkdtemp(dir=self.root)) / "workspace"
        shutil.copytree(self.ws, ws)
        mem = json.loads((ws / "explore" / "memory.json").read_text())
        if disk:
            mem["engine_now"] = {"digest": disk}
        if served:
            mem["snapshots"][-1]["engine"] = served
        mem["measurements"] += list(more)
        (ws / "explore" / "memory.json").write_text(json.dumps(mem))
        return {**self.env, "TASK_WORKDIR": str(ws)}, ws

    def cli(self, env, *args):
        return subprocess.run([sys.executable, str(SOURCE), *args], env=env, capture_output=True, text=True, timeout=300)

    def test_pricing_across_engine_builds_is_refused(self):
        env, _ = self.workspace(disk="e2", served="e2")
        for args in (["run", "--from", "M1", "--load", "6"], ["ladder", "--from", "M1", "--loads", "2,6"]):
            out = self.cli(env, *args)
            self.assertNotEqual(out.returncode, 0, out.stdout)
            self.assertIn("M1 was calibrated on engine build e1, and the engine now is build e2", out.stderr)
            self.assertIn("Calibrate on a run of the build being priced", out.stderr)
            self.assertIn("a run of that build is what tests it", out.stderr)
            self.assertNotIn("income", out.stdout)                  # nothing priced was printed
        shown = self.cli(env, "show", "M1")
        self.assertEqual(shown.returncode, 0, shown.stderr)
        self.assertIn("stale", shown.stdout)

    def test_against_a_run_of_another_build_is_refused(self):
        m1 = json.loads((self.ws / "explore" / "memory.json").read_text())["measurements"][0]
        env, _ = self.workspace(disk="e1", served="e1", more=[{**m1, "id": "M2", "engine": "e2"}])
        out = self.cli(env, "run", "--from", "M1", "--against", "M2")
        self.assertNotEqual(out.returncode, 0, out.stdout)
        self.assertIn("M1 was calibrated on engine build e1, and M2 ran build e2", out.stderr)

    def test_a_calibration_with_no_build_is_refused_where_the_build_is_filed(self):
        env, ws = self.workspace(disk="e1", served="e1")
        path = ws / "explore" / "sim" / "nobuild.json"
        path.write_text(json.dumps({**self.cal, "source": {**self.cal["source"], "id": "nobuild", "engine": None}}))
        out = self.cli(env, "run", "--from", str(path), "--load", "6")
        self.assertNotEqual(out.returncode, 0, out.stdout)
        self.assertIn("nobuild records no engine build", out.stderr)

    def test_the_same_build_prices(self):
        # The tree on disk and the last server's build (the tree with its tuned kernel configs) both name the build.
        for disk, served in (("e1", "e1"), ("t1", "e1"), (None, "e1")):
            env, _ = self.workspace(disk=disk, served=served)
            out = self.cli(env, "run", "--from", "M1", "--load", "6", "--against", "M1")
            self.assertEqual(out.returncode, 0, out.stderr)
            self.assertIn("calibration error on M1", out.stdout)
            self.assertNotIn("engine build", out.stderr + out.stdout)
        ladder = self.cli(env, "ladder", "--from", "M1", "--loads", "2,6")
        self.assertEqual(ladder.returncode, 0, ladder.stderr)
        # A calibration from --details of a filed run records that run's build, and so prices it too.
        cal = self.cli(env, "calibrate", "--details", str(Path(env["TASK_WORKDIR"]) / "explore/traces/M1.json.gz"),
                       "--metrics", str(Path(env["TASK_WORKDIR"]) / "runs/r1/result.json"), "--name", "D1")
        self.assertEqual(cal.returncode, 0, cal.stderr)
        made = json.loads((Path(env["TASK_WORKDIR"]) / "explore/sim/D1.json").read_text())
        self.assertEqual(made["source"]["engine"], "e1")
        self.assertEqual(self.cli(env, "run", "--from", "D1", "--load", "6").returncode, 0)

    # ---------------------------------------------------------------- the load band: TTFT p90 at most half the SLO

    def test_safe_band_is_half_the_slo(self):
        def res(p90):
            return {"ttft_p90_s": p90, "ttft_p90_s_corrected": p90, "decode_p10_tps": 50.0,
                    "decode_p10_tps_corrected": 50.0}
        verdict = self.sim.slo_verdict
        self.assertEqual(verdict(res(2.5), 5.0, 10.0), "safe")
        self.assertEqual(verdict(res(3.0), 5.0, 10.0), "at risk")             # 0.6 x the SLO
        self.assertEqual(verdict(res(5.5), 5.0, 10.0), "missed")
        self.assertEqual(verdict(res(3.0), None, 10.0), "safe")               # no TTFT SLO: no margin to keep
        self.assertIsNone(verdict(res(3.0), None, None))                      # no SLO: as before
        ladder = [(2, res(1.0)), (4, res(2.4)), (6, res(3.0)), (8, res(5.5))]
        self.assertEqual(self.sim.safe_band(ladder, 5.0, 10.0), ([2, 4], [6], 4))
        # A safe load above one at risk is the model's noise, not headroom: it is not recommended.
        self.assertEqual(self.sim.safe_band(ladder + [(10, res(2.0))], 5.0, 10.0)[2], 4)

    def test_cli_reports_a_load_at_06_slo_at_risk_and_does_not_recommend_it(self):
        p90 = {n: self.sim.corrected(self.cal, self.sim.simulate(self.cal, self.sessions, n))["ttft_p90_s_corrected"]
               for n in (2, 6, 12)}
        slo = p90[12] / 0.6                                                   # c=12 sits at 0.6 x the SLO
        for n in (2, 6):
            self.assertLessEqual(p90[n], 0.5 * slo, p90)                      # the fixture: two loads in the safe band
        ladder = self.cli(self.env, "ladder", "--from", "M1", "--loads", "2,6,12", "--ttft-p90", repr(slo),
                          "--decode-p10", "0")
        self.assertEqual(ladder.returncode, 0, ladder.stderr)
        lines = ladder.stdout.splitlines()
        risk = next(l for l in lines if l.strip().startswith("at risk"))
        self.assertIn("c=12", risk)
        self.assertIn("safe band (TTFT p90 <=", ladder.stdout)
        self.assertIn("recommended load: c=6, the highest in the safe band", ladder.stdout)
        self.assertNotIn("recommended load: c=12", ladder.stdout)
        run = self.cli(self.env, "run", "--from", "M1", "--load", "12", "--ttft-p90", repr(slo), "--decode-p10", "0")
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertIn("error: at risk", run.stdout)
        self.assertIn("above half of it", run.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
