#!/usr/bin/env python3
"""Run s800-ssd's test suites in parallel, each in a scratch TMPDIR of its own, and print each one's result and time.

    python3 agents/s800-ssd/run_tests.py              # every suite, in parallel
    python3 agents/s800-ssd/run_tests.py --changed    # only the suites that cover the files changed since HEAD (and staged)
    python3 agents/s800-ssd/run_tests.py --since REV  # only the suites that cover the files changed since REV
    python3 agents/s800-ssd/run_tests.py --quick      # every suite but the slow end-to-end one (the stream)
    python3 agents/s800-ssd/run_tests.py -j 4 NAME..  # the named suites, four at a time

The suites are independent: each copies what it needs into its own temporary directory, so they run side by side and
total wall time is bounded by the slowest suite. `--changed` runs only the suites covering modified files, including
end-to-end suites only when a tool they drive changed.
"""
import argparse
import concurrent.futures
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
HERMIT = Path(os.environ.get("S800_HERMIT_PATH") or (REPO / "third_party" / "hermit"))
VENV = REPO / ".venv" / "bin" / "python"
PY = str(VENV) if VENV.exists() else sys.executable

# name: (command, what it covers: path patterns relative to the repo, slow)
SUITES = {
    "per_dollar": ([PY, "-W", "ignore", "test_per_dollar.py"], [r"skills/serving-plan/explore", r"skills/serving-measurement/", r"hooks\.py",
                                                                  r"adapter/skills/serving-plan/", r"adapter/records/", r"test_per_dollar"], False),
    "two_loops": ([PY, "-W", "ignore", "test_two_loops.py"], [r"skills/serving-plan/explore", r"hermit/", r"adapter/skills/serving-plan/offers",
                                                                r"test_two_loops"], False),
    "lifecycle": ([sys.executable, "test_explore_lifecycle.py"], [r"skills/serving-plan/", r"adapter/records/", r"test_explore_lifecycle"], False),
    "policy_adapter": ([PY, "-W", "ignore", "test_policy_adapter.py"], [r"hermit/", r"adapter/skills/serving-plan/policy", r"test_policy_adapter"], False),
    "build_line": ([PY, "-W", "ignore", "test_build_line.py"], [r"hermit/builder", r"skills/serving-plan/explore", r"test_build_line"], False),
    "revise": ([PY, "-W", "ignore", "test_revise.py"], [r"hermit/", r"test_revise"], False),
    "hooks_state": ([PY, "-W", "ignore", "test_hooks_state.py"], [r"hooks\.py", r"test_hooks_state"], False),
    "roofline": (["bash", "test_roofline_traces.sh"], [r"skills/serving-measurement/roofline", r"test_roofline_traces"], False),
    "gpu_holder": ([sys.executable, "-W", "ignore", "test_gpu_holder.py"], [r"_lib/gpu_holder", r"runner/run\.py", r"test_gpu_holder"], False),
    "outer_liveness": ([PY, "-W", "ignore", "test_outer_liveness.py"], [r"hermit/", r"adapter/\.hermit/", r"s800-ssd/run\.sh", r"test_outer_liveness"], False),
    "outer_loop": ([PY, "-W", "ignore", "test_outer_loop.py"], [r"hermit/", r"skills/serving-plan/search_policy", r"test_outer_loop"], False),
    "bench": ([PY, "-W", "ignore", "test_bench.py"], [r"hermit/bench", r"hermit/builder", r"skills/serving-plan/explore", r"test_bench"], False),
    "codex_port": ([PY, "-W", "ignore", "test_codex_port.py"], [r"_lib/cli/", r"hermit/builder", r"test_codex_port"], False),
    "sweep": (["bash", "test_sweep.sh"], [r"skills/serving-measurement/sweep", r"skills/serving-measurement/levers", r"skills/serving-plan/explore",
                                          r"s800-ssd/run\.sh", r"test_sweep"], False),
    "adapter": (["bash", "test_adapter.sh"], [r"adapter/", r"hermit/", r"test_adapter"], False),
    "discoveries": ([PY, "-W", "ignore", "test_discoveries.py"], [r"skills/serving-plan/(explore|loops)", r"skills/serving-research/techniques",
                                                                   r"harvest_discoveries", r"adapter/skills/[^/]+/discovered", r"hermit/make_copy", r"adapter/\.hermit/adapter\.yaml", r"adapter/agents/designer", r"page_mode",
                                                                   r"s800-ssd/CLAUDE\.md", r"s800-ssd/method\.json", r"hermit/builder",
                                                                   r"_lib/cli/(render|install_method)", r"skill_lint", r"harvest_negatives",
                                                                   r"^runner/run\.py", r"test_discoveries"], False),
    "lint": ([sys.executable, "skill_lint.py"], [r"\.md$", r"skills/", r"adapter/", r"skill_lint"], False),
    "runner": ([sys.executable, str(REPO / "runner" / "selftest.py")], [r"^runner/"], False),
    "cli": (["bash", str(REPO / "agents" / "_lib" / "cli" / "selftest.sh")], [r"_lib/cli/", r"run_comparison", r"^runner/run\.py"], False),
    "arms": (["bash", "-c", f"python3 {REPO}/evaluation_results/ablation_arms.py > /dev/null && bash {REPO}/evaluation_results/ablation/test_arms.sh"],
             [r"agents/s800-ssd/skills/", r"agents/s800-ssd/adapter/skills/", r"agents/s800-ssd/adapter/records/", r"ablation"], False),
    "stream": (["bash", "test_hermit_stream.sh"], [r"hermit/", r"skills/serving-plan/explore", r"adapter/records/", r"test_hermit_stream"], True),
    # Fast host-side smoke check for the finish gate and default harness installation
    "selftest": (["bash", "selftest.sh"], [r"hooks\.py", r"run\.sh", r"install\.sh", r"selftest\.sh", r"CLAUDE\.md", r"process_safety",
                                            r"subagents/", r"adapter/(skills|agents)/", r"skills/[^/]+/(explore|machine|roofline|workload\.py)$"], False),
}


def changed(since):
    names = set()
    for args in (["diff", "--name-only", since], ["diff", "--name-only", "--cached"], ["ls-files", "--others", "--exclude-standard"]):
        out = subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True).stdout
        names |= {x for x in out.split() if x}
    return sorted(names)


def pick(files):
    return [n for n, (_, covers, _) in SUITES.items() if any(re.search(p, f) for p in covers for f in files)]


def run(name):
    cmd, _, _ = SUITES[name]
    scratch = tempfile.mkdtemp(prefix=f"s800-test-{name}-")
    env = {**os.environ, "TMPDIR": scratch, "PYTHONPATH": str(HERMIT), "S800_HERMIT_PATH": str(HERMIT), "S800_HERMIT_PYTHON": PY}
    t0 = time.time()
    try:
        r = subprocess.run(cmd, cwd=HERE, env=env, capture_output=True, text=True, timeout=3600)
        out = (r.stdout + r.stderr).strip().splitlines()
        code = r.returncode
    except subprocess.TimeoutExpired:
        out, code = ["timed out after 60 min"], 124
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    tail = next((x for x in reversed(out) if x.strip()), "")
    fails = [x for x in out if re.match(r"^(FAIL|ERROR)\b", x)]
    ok = code == 0 and not fails
    return name, ok, time.time() - t0, (fails[0] if fails else tail)[:220]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="*")
    ap.add_argument("--changed", action="store_true")
    ap.add_argument("--since")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("-j", "--jobs", type=int, default=min(8, os.cpu_count() or 4))
    a = ap.parse_args()
    names = a.names or [n for n in SUITES if n != "arms" or (REPO / "evaluation_results" / "ablation_arms.py").is_file()]
    if a.changed or a.since:
        files = changed(a.since or "HEAD")
        names = [n for n in pick(files) if n != "arms" or (REPO / "evaluation_results" / "ablation_arms.py").is_file()]
        print(f"{len(files)} changed file(s); suites that cover them: {', '.join(names) or 'none'}")
    if a.quick:
        names = [n for n in names if not SUITES[n][2]]
    unknown = [n for n in names if n not in SUITES]
    if unknown:
        sys.exit(f"no suite {', '.join(unknown)}; the suites: {', '.join(SUITES)}")
    t0, bad = time.time(), []
    # the slow ones first, so the wall time is the slowest one's
    order = sorted(names, key=lambda n: not SUITES[n][2])
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, a.jobs)) as pool:
        for done in concurrent.futures.as_completed([pool.submit(run, n) for n in order]):
            name, ok, took, line = done.result()
            print(f"{'ok  ' if ok else 'FAIL'} {name:15} {took / 60:5.1f} min  {line}", flush=True)
            if not ok:
                bad.append(name)
    print(f"{len(names) - len(bad)}/{len(names)} passed in {(time.time() - t0) / 60:.1f} min" + (f"; failed: {', '.join(bad)}" if bad else ""))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
