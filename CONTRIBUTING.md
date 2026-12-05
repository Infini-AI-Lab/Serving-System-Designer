# Contributing to SSD

Contributions can add traffic or test plugins, execution backends, agent harnesses, skills and tools for SSD's agent,
or documentation. Read [runner/ARCHITECTURE.md](runner/ARCHITECTURE.md) first and choose the part your change belongs to:
the parts know nothing about each other, so most changes touch one.

| change | where | contract |
|---|---|---|
| a traffic or test plugin | `envs/serving/components/traffic/` or `tests/` | [envs/serving/DESIGN.md](envs/serving/DESIGN.md) |
| a deployment (task) | `envs/serving/tasks/<task>/task.toml` | [envs/serving/TASK_STORE_README.md](envs/serving/TASK_STORE_README.md) |
| an agent harness | `agents/<name>/`, copied from `agents/_template` | [agents/CONTRACT.md](agents/CONTRACT.md) |
| SSD's skills, tools, hooks or outer loop | `agents/s800-ssd/` | [agents/s800-ssd/README.md](agents/s800-ssd/README.md) |
| an execution backend | `backends/` | [runner/ARCHITECTURE.md §7](runner/ARCHITECTURE.md) |

## Set Up

```bash
git clone --recurse-submodules https://github.com/Infini-AI-Lab/Serving-System-Designer.git
cd Serving-System-Designer
./setup.sh
```

## Verify a Change

Run the checks for the part you changed. None of them needs a GPU or model credentials.

```bash
.venv/bin/python agents/s800-ssd/run_tests.py --changed   # SSD: the suites that cover the files you changed
.venv/bin/python agents/s800-ssd/run_tests.py --quick     # SSD: every suite except slow end-to-end replays
.venv/bin/python agents/check_parity.py                   # Parity across SSD and ablation/baseline harnesses
.venv/bin/python runner/selftest.py                       # The runner
.venv/bin/python backends/selftest.py                     # The execution backends
bash agents/_lib/cli/selftest.sh                          # The agent CLI drivers
```

When you have a GPU host ready, verify an engagement end to end with the `oracle` agent, which serves the environment's
reference launch configuration with zero LLM API calls:

```bash
.venv/bin/python runner/run.py --backend local --env serving \
  --task qwen3.8-27b-fp8-h200nvl0522-agentx-v2 --agent oracle
```

## Pull Requests

- Keep one change per pull request, and say what it changes, why, and how it was checked.
- A change to the grader, a gate or a plugin's scoring states what a dishonest server could do with it, and how the
  gate still rejects that server.
- Never commit credentials, model weights, run records (`runs/`) or engine checkouts.

Report a reproduction or integration problem in the
[issue tracker](https://github.com/Infini-AI-Lab/Serving-System-Designer/issues).
