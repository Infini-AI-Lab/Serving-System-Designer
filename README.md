<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/wordmark-dark.svg" />
    <img alt="SSD: Serving System Designer" src="assets/wordmark-light.svg" width="52%" />
  </picture>
</p>

<h3 align="center">
Serving System Designer: Dual-Loop Agent Harness for Specialized LLM Serving
</h3>

<p align="center">
  <a href="https://github.com/Infini-AI-Lab/Serving-System-Designer/releases/tag/v1.0.0"><img src="https://img.shields.io/badge/Release-v1.0.0-2ea44f?logo=github&logoColor=white" alt="Release" /></a>
  <a href="#-ssd-in-action"><img src="https://img.shields.io/badge/Screencast-2m%2028s-C8641E?logo=youtube&logoColor=white" alt="Screencast" /></a>
  <a href="setup.sh"><img src="https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white" alt="Python 3.12+" /></a>
  <a href="https://github.com/sgl-project/sglang"><img src="https://img.shields.io/badge/Engine-SGLang-2F5FA8" alt="SGLang" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-blue.svg" alt="License" /></a>
</p>

<p align="center">
  <a href="#-key-features"><b>Key Features</b></a> ·
  <a href="#-ssd-in-action"><b>SSD in Action</b></a> ·
  <a href="#-main-results"><b>Main Results</b></a> ·
  <a href="#-installation"><b>Installation</b></a> ·
  <a href="#-quick-start"><b>Quick Start</b></a> ·
  <a href="#-repository-layout"><b>Layout</b></a> ·
  <a href="docs/README.md"><b>Docs</b></a> ·
  <a href="#-faq"><b>FAQ</b></a> ·
  <a href="#-citation"><b>Citation</b></a>
</p>

**SSD turns a coding agent into the forward-deployed engineer who designs one deployment's LLM serving system.** How much revenue a GPU earns serving an LLM depends on choices specific to that deployment — its model architecture, its GPU memory and interconnects, and its request traffic — across scheduling, prefix and recurrent-state caching, speculative verification, kernel fusion, and parallelism. Yet specializing a serving stack is still largely manual: left in a single loop over long horizons, coding agents stall the GPU while researching designs, retreat into tuning launch settings, or game synthetic speed metrics.

SSD separates **designing** from **building and measuring** across two concurrent loops. On the GPU, an **inner loop** profiles the live bottleneck, selects the highest-expected-gain candidate from a shared **design manager**, builds it, screens it in minutes via a paired **quick eval** under load, and keeps validated wins. Concurrently on CPUs, an asynchronous **outer loop** (built on [Hermit](https://github.com/Infini-AI-Lab/hermit)) reads the trajectory record, diagnoses missed signals, researches papers, pull requests, and peer engines, stages candidate patches off the GPU (`prepare`), and can adjust the harness's search policy along the way.

At the deadline, nothing the agent reports or leaves running is trusted: the delivered system (`serve.sh`, `setup.sh`, `system.json`) is rebuilt in a fresh container and graded by **revenue per GPU-hour (`$/GPU-h`) on unseen traffic seeds**, behind completion, calibrated behavior/accuracy, and native-precision gates. Across six production-style agentic deployments on NVIDIA H200 NVL GPUs (plus a 2× L40 hardware generalization study), SSD with Claude Sonnet 5.5 achieves **1.80–4.14×** the revenue of reference launch configurations and **1.34–3.70×** that of 10-hour SMAC configuration search, amortizing its API token spend within **3.0–10.3 serving GPU-hours** over reference configurations (3.7–20.7 over SMAC).

<p align="center">
  <img src="assets/overview.gif" alt="SSD overview: concurrent GPU inner loop and CPU outer loop with patch preparation and clean-room acceptance grading" width="96%" />
</p>
<p align="center">
  <em><b>SSD architecture.</b> Given a fixed deployment task (model &amp; precision, hardware &amp; engine, agent traffic, token prices &amp; gates, and budget <code>T</code>), the GPU <b>inner loop</b> profiles bottlenecks, chooses the top-ranked candidate from the <b>design manager</b>, builds it, and screens it with a paired <code>quick eval</code> before keeping wins. Beside it on CPUs, the <b>outer loop</b> reads the record, diagnoses missed signals, researches prior art, proposes new designs, prepares patches off the GPU (queued for <code>quick eval</code> first), and can update search policy. After <code>T</code>, the final version is rebuilt in a fresh container and graded on unseen seeds.</em>
</p>

---

## ✨ Key Features

- **Asynchronous Two-Loop Co-Design**  
  The inner loop owns the GPU (profile → diagnose → build → paired check → commit), while the outer loop runs concurrently on CPU to research external papers/PRs/engines, stage patches in isolated git worktrees, and propose deployment-specific designs without ever blocking GPU execution.

- **Design Manager & Minute-Scale Paired Screening**  
  Outer-loop proposals, domain skill cards, and the inner agent's own hypotheses meet in a unified **design manager** (`explore`), ranked by expected gain on the binding bottleneck. Candidates are screened against their parent under load (`quick eval` / `explore check`) with greedy-output parity checks before spending a full closed-loop traffic replay.

- **Adjustable Harness Policy (Hermit)**  
  During a run, SSD's outer loop can track where GPU and agent time went, price policy changes on a simulator of the rest of the run, and adjust the search and focus rules (`policy.toml` and `adapter/`) through [Hermit](https://github.com/Infini-AI-Lab/hermit). The paper's experiments do not evaluate this adjustment separately.

- **Tamper-Resistant Held-Out Revenue Grading**  
  Deliverables (`serve.sh`, `setup.sh`, `system.json`) are re-applied on a pristine SGLang checkout (`setup-check`) and evaluated on held-out traffic seeds behind ≥99% request completion, native checkpoint precision (`precision-check`), and 5 capability/behavior gates (`math500`, `stress-longctx`, `usage-audit`, `longctx-256k`, `toolcall`).

- **Operator Console & Portable Execution Backends**  
  Run from the CLI (`runner/run.py`) or the 4-stage web console (`ui/server.py`) across local Docker GPUs (`--backend local`), [Modal](https://modal.com) (`--backend modal`), or [Daytona](https://daytona.io) (`--backend daytona`), with automatic checkpointing and crash/preemption recovery (`resume`).

---

## 🎬 SSD in Action

<details>
<summary><strong>Watch the SSD screencast</strong><br /><img src="assets/screencast-poster.jpg" width="94%" alt="Cover of the SSD screencast. Expand to open the video player." /></summary>

https://github.com/user-attachments/assets/55db5ec0-ecf7-4926-93bd-a76192242397

</details>

<div align="center">
<sub><a href="docs/screencast/screencast.mp4">Download original 1080p MP4</a> · <a href="docs/screencast/screencast.srt">Captions (SRT)</a> · <a href="docs/screencast/README.md">Chapter Guide</a></sub>
</div>

Pick a model, hardware target, and workload in the operator console, calibrate the reference operating point, and launch SSD. The walkthrough below shows `Qwen3.8-27B FP8` being specialized on 1× NVIDIA H200 NVL from **$25.51/GPU-h** to **$105.56/GPU-h** (4.14×):

<p align="center">
  <img src="docs/assets/ssd-demo.gif" width="94%" alt="SSD console walkthrough: task configuration, live design board on Qwen3.8-27B FP8, and held-out acceptance grading" />
</p>

---

## 📊 Main Results

### Six Production Deployments (10-Hour Optimization Budget)

Six production-style LLM deployments evaluated on replayed multi-turn coding-agent sessions (`agentx-cc-256k-v2`, up to 256K context) at native checkpoint precision on **NVIDIA H200 NVL (141 GB)** GPUs (1× GPU for the first five deployments; 2× GPUs for `Qwen3.8-Flash-Next`). SSD runs **Claude Sonnet 5.5** (`s800-ssd`) at maximum effort for 10 hours. Values report **mean held-out revenue (`$/GPU-h`) `@` delivered concurrency** across three unseen evaluation seeds (`20260915`, `20260917`, `20260918`); all systems pass **5/5** correctness and behavior test suites.

| Deployment | Task ID (`envs/serving/tasks/`) | GPUs | Reference (`$@c`) | SMAC Tuned (10h, `$@c`) | **SSD (`s800-ssd`, `$@c`)** | vs. Ref | vs. Tuned |
| --- | --- | :---: | ---: | ---: | ---: | ---: | ---: |
| **Qwen3.6-35B-A3B** (BF16 MoE hybrid) | `qwen3.6-35b-a3b-h200nvl0522-agentx-v2` | 1× H200 NVL | 33.18 @ 4 | 51.92 @ 10 | **69.67 @ 16** | **2.10×** | **1.34×** |
| **Qwen3.8-27B FP8** (Dense GDN + MTP) | `qwen3.8-27b-fp8-h200nvl0522-agentx-v2` | 1× H200 NVL | 25.51 @ 1 | 58.36 @ 3 | **105.56 @ 12** | **4.14×** | **1.81×** |
| **Nemotron 3.5 Super** (120B-A12B NVFP4) | `nemotron3.5-super-vl-120b-a12b-nvfp4-h200nvl-agentx-v2` | 1× H200 NVL | 14.27 @ 4 | 15.29 @ 3 | **56.63 @ 20** | **3.97×** | **3.70×** |
| **Qwen3.5-9B** (BF16 dense GDN hybrid) | `qwen3.5-9b-h200nvl-agentx-v2` | 1× H200 NVL | 32.28 @ 4 | 51.16 @ 11 | **69.68 @ 12** | **2.16×** | **1.36×** |
| **Inkling-2-Mini** (BF16 MoE MLA +DSA) | `inkling-2-mini-h200nvl-agentx-v2` | 1× H200 NVL | 20.97 @ 4 | 22.27 @ 5 | **43.60 @ 8** | **2.08×** | **1.96×** |
| **Qwen3.8-Flash-Next** (AWQ-INT4 MoE + MTP) | `qwen3.8-flash-next-awq-int4-2xh200nvl-agentx-v2` | 2× H200 NVL | 81.71 @ 16 | 87.01 @ 21 | **146.86 @ 28** | **1.80×** | **1.69×** |

- **10-Hour Single-Loop Comparison (`Qwen3.8-27B FP8`):** Under the same model, maximum effort, and 10-hour budget, SSD (**$105.56/GPU-h `@` c=12**) outperforms a matched single-loop goal-only agent (`$78.78 @ 9`, **1.34×**) and plain Claude Code (`$63.82 @ 8`, **1.65×**).
- **Hardware Generalization (PCIe 2× NVIDIA L40, 48 GB/GPU):** On `qwen3.6-35b-a3b-2xl40-agentx-v2` (10h budget), SSD reaches **$12.11/GPU-h `@` c=6** versus **$5.74 `@` c=1** for the reference launch (**2.11×**) and **$5.86 `@` c=1** for 10-hour SMAC tuning (**2.07×**).
- **4-Hour Architecture Ablation (`Nemotron 3.5 Super`):** Running inner and outer loops concurrently (**$42.25/GPU-h `@` c=12**, 3/3 SLO) substantially outperforms goal-only prompting (`$25.27 @ 8`), general serving guides (`$29.18 @ 12`), inner-loop-only without outer loop (`$24.61 @ 8`), and serialized alternating loops (`$23.23 @ 8`, which lose 32% of the budget to handoff stalls).

Full per-seed metrics, latency percentiles (p90 TTFT, p10 stream TPS), API amortization costs, and ablation breakdowns are summarized in [`evaluation_progress/main_results.csv`](evaluation_progress/main_results.csv) and [`evaluation_progress/ablations.csv`](evaluation_progress/ablations.csv).

---

## 🚀 Installation

### Prerequisites

- **OS & Runtime:** Linux, Git, and Python 3.12+ (`./setup.sh` automatically installs `uv >= 0.13.5` and provisions Python 3.12 if needed).
- **Execution Backend (choose at least one):**
  - **Local GPUs (`--backend local`):** Docker with the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/) (CDI enabled).
  - **Cloud GPUs (`--backend modal` / `--backend daytona`):** [Modal](https://modal.com) (`modal token new`) or [Daytona](https://daytona.io) (`DAYTONA_API_KEY`).
- **Agent Model Credentials:** Anthropic API key / Claude Code login, OpenAI / Codex CLI login, or any Anthropic/OpenAI-compatible endpoint (`AGENT_API_KEY`, `OPENROUTER_API_KEY`, `FIREWORKS_API_KEY`).

### Clone with Submodules & Run Setup

SSD includes two required submodules under `third_party/`:
- [`third_party/hermit`](https://github.com/Infini-AI-Lab/hermit) (`v0.2.0`): the agent-harness framework that runs SSD's outer loop and loads its adapter.
- [`third_party/harbor`](https://github.com/harbor-framework/harbor) (`v0.25.0`): benchmark environment toolchain paired with Hermit.

```bash
# 1. Clone the repository with both submodules (hermit & harbor)
git clone --recurse-submodules https://github.com/Infini-AI-Lab/Serving-System-Designer.git
cd Serving-System-Designer

# If you already cloned without --recurse-submodules:
git submodule update --init --recursive

# 2. One-command uv setup (provisions .venv from requirements.txt + harbor-venv)
./setup.sh
```

Or run the underlying [`uv`](https://docs.astral.sh/uv/) commands directly (`uv >= 0.13.5`):

```bash
uv venv --python ">=3.12" .venv
uv pip install --python .venv/bin/python -r requirements.txt   # installs host packages + editable third_party/hermit

uv venv --python ">=3.12" ~/.cache/hermit/harbor-venv
uv pip install --python ~/.cache/hermit/harbor-venv/bin/python -e third_party/harbor
```

All host Python packages (`huggingface-hub`, `modal`, `daytona`, `mcp`, `jsonschema`, `PyYAML`, `packaging`, `pytest`, and editable `third_party/hermit`) are declared in [`requirements.txt`](requirements.txt) and installed into `.venv/`, while [`third_party/harbor`](third_party/harbor) is installed into `~/.cache/hermit/harbor-venv` (`$HERMIT_HARBOR_VENV`).

---

## ⚡ Quick Start

### 1. Verify the Grading Pipeline with the Reference Oracle

Before spending model tokens, run the `oracle` agent on one of the paper's deployment tasks (for example, `qwen3.8-27b-fp8-h200nvl0522-agentx-v2`). `oracle` submits the task's stock `/ref/launch.sh` deliverable with **zero LLM API calls** and exercises container provisioning, traffic replay, behavior gates, and acceptance grading end to end:

```bash
.venv/bin/python runner/run.py --backend local --env serving \
  --task qwen3.8-27b-fp8-h200nvl0522-agentx-v2 --agent oracle
```

### 2. Run an SSD Optimization Engagement

Launch SSD (`--agent s800-ssd`) on any paper deployment task in [`envs/serving/tasks/`](envs/serving/tasks/):

```bash
export AGENT_API_KEY=YOUR_ANTHROPIC_API_KEY

# 10-hour engagement (--minutes 600) matching the paper's main evaluation
.venv/bin/python runner/run.py --backend local --env serving \
  --task qwen3.8-27b-fp8-h200nvl0522-agentx-v2 \
  --agent s800-ssd \
  --minutes 600 \
  --set model=claude-sonnet-5-5 \
  --set base_url=https://api.anthropic.com
```

Other paper experiment tasks ready to run out of the box:
- `qwen3.6-35b-a3b-h200nvl0522-agentx-v2` (1× H200 NVL, Qwen3.6-35B-A3B BF16 MoE hybrid)
- `nemotron3.5-super-vl-120b-a12b-nvfp4-h200nvl-agentx-v2` (1× H200 NVL, Nemotron 3.5 Super 120B-A12B NVFP4)
- `qwen3.5-9b-h200nvl-agentx-v2` (1× H200 NVL, Qwen3.5-9B BF16 GDN hybrid)
- `inkling-2-mini-h200nvl-agentx-v2` (1× H200 NVL, Inkling-2-Mini BF16 MoE MLA + DSA)
- `qwen3.8-flash-next-awq-int4-2xh200nvl-agentx-v2` (2× H200 NVL, Qwen3.8-Flash-Next AWQ-INT4 MoE)
- `qwen3.6-35b-a3b-2xl40-agentx-v2` (2× L40, Qwen3.6-35B-A3B PCIe tensor/pipeline study)

Each run streams live progress and writes its full transcript, design ledger, patches, and acceptance report under `runs/<run_id>/`.

### 3. Launch the Interactive Operator Console

To compose a custom deployment (your own Hugging Face model, SGLang command, GPU backend, token prices, and workload plugins) or watch the live design board in a browser:

```bash
.venv/bin/python ui/server.py
# Open http://127.0.0.1:8777
```

### 4. Re-Grade, Resume, and Inspect Runs

```bash
.venv/bin/python runner/run.py accept <run_id>   # Re-run acceptance grading in a fresh container
.venv/bin/python runner/run.py resume <run_id>   # Resume an interrupted/preempted run with remaining budget
.venv/bin/python runner/run.py --help            # Full CLI flags (--backend, --minutes, --accept, --set ...)
```

---

## 🧩 Repository Layout

SSD is organized into four decoupled layers with narrow contracts ([`runner/ARCHITECTURE.md`](runner/ARCHITECTURE.md)), plus the operator console and summarized evaluation artifacts:

| Path | Description |
| --- | --- |
| [`agents/s800-ssd/`](agents/s800-ssd/) | **SSD harness**: inner-loop domain skills, roofline & profiling scripts, design manager (`explore`), lifecycle hooks, and the Hermit outer loop ([`hermit/`](agents/s800-ssd/hermit/)) |
| [`agents/`](agents/) | **Agent harnesses & baselines**: `s800-ssd` (SSD), `s800-old`, `s800-minimal`, `vanilla`, `claude-code`, `opencode`, `openhands`, `oracle`, `nop`, and shared CLI drivers ([`CONTRACT.md`](agents/CONTRACT.md)) |
| [`envs/serving/`](envs/serving/) | **Serving environment**: sandbox specification, FDE brief renderer, `agentx-cc-256k-v2` & `poisson-random-1k` traffic plugins, 5 behavior test suites, `finish` / `setup-check` / `precision-check`, and acceptance grader ([`DESIGN.md`](envs/serving/DESIGN.md)) |
| [`backends/`](backends/) | **Execution backends**: `local` (Docker + NVIDIA CDI), `modal`, and `daytona` |
| [`runner/`](runner/) | **Orchestrator**: image build → sandbox creation → detached agent execution → live artifact sync & snapshots → acceptance grading → crash/preemption `resume` |
| [`ui/`](ui/) | **Operator console**: 4-stage web UI (Configure & Validate → Reference → Optimize with live Design Board → Acceptance) and transcript inspector ([`ui/README.md`](ui/README.md)) |
| [`third_party/`](third_party/) | **Submodules**: [`hermit`](https://github.com/Infini-AI-Lab/hermit) (`v0.2.0`) and [`harbor`](https://github.com/harbor-framework/harbor) (`v0.25.0`) |
| [`evaluation_progress/`](evaluation_progress/) | **Main results & ablations**: summarized held-out evaluation tables (`main_results.csv`, `ablations.csv`) matching the paper |
| [`docs/`](docs/) | **Documentation index & screencast**: design references and narrated video walkthrough ([`docs/README.md`](docs/README.md)) |

---

## 📚 Documentation

- **[Architecture & Interfaces (`runner/ARCHITECTURE.md`)](runner/ARCHITECTURE.md)** — How environments, harnesses, backends, checkpointing, and trajectory replay fit together.
- **[Serving Environment Design (`envs/serving/DESIGN.md`)](envs/serving/DESIGN.md)** — System contract (`/ref/CONTRACT.md`), traffic & test plugin schemas, scoring formula, and anti-cheat defenses.
- **[Engagement Lifecycle (`envs/serving/ENGAGEMENT.md`)](envs/serving/ENGAGEMENT.md)** — Forward-deployed engineer brief, `finish` deliverable snapshot, and fresh-container acceptance.
- **[Task Store & Calibration (`envs/serving/TASK_STORE_README.md`)](envs/serving/TASK_STORE_README.md)** — Per-task Hugging Face dataset entries and calibration checks.
- **[SSD Harness & Outer Loop (`agents/s800-ssd/README.md`)](agents/s800-ssd/README.md)** — Domain skill catalogs, `explore` design manager, paired quick checks, and [`hermit/README.md`](agents/s800-ssd/hermit/README.md).
- **[Operator Console (`ui/README.md`)](ui/README.md)** — Four-stage browser workflow, credential isolation, and HTTP API.

---

## ❓ FAQ

<details>
<summary><strong>What objective does SSD optimize, and how are latency SLOs handled?</strong></summary>

SSD maximizes **income per GPU-hour (`$/GPU-h`)** at the deployment's token prices over a fixed traffic window. Reward is non-zero **only** if the server starts cleanly from `/workspace/serve.sh` (after `/workspace/setup.sh`), completes ≥99% of requests, preserves native checkpoint precision (`precision-check`), and passes every behavior test suite. On `agentx-cc-256k-v2` tasks (`slo_gate = false`), per-seed TTFT p90 and stream TPS p10 SLO attainment are reported alongside revenue (and tasks can optionally set `slo_gate = true` to hard-gate reward on SLOs). Hidden greedy faithfulness probes are recorded per seed (the paper's six deployments report probes without gating on them, relying on the 5 behavior/accuracy suites).

</details>

<details>
<summary><strong>What is the agent allowed to modify?</strong></summary>

Anything that preserves exact model computation at the task's precision: launch settings and declared session concurrency (`system.json`), SGLang's editable Python/Triton/CUDA source (`/ref/sglang` rebuilt reproducibly via `/workspace/setup.sh`), scheduling and admission policies, KV/Mamba radix caching and host-memory tiers, custom Triton/CUDA kernels, CUDA graph capture ladders, speculative verification, and multi-GPU TP/DP/PP routing. Lowering weight, activation, KV-cache, or recurrent-state precision below the reference launch, skipping/truncating computation, or tampering with evaluation harnesses scores **0**.

</details>

<details>
<summary><strong>Which LLMs and agent CLIs can drive SSD?</strong></summary>

SSD supports Claude Code (`--set harness=claude-code`, default), OpenAI Codex CLI (`--set harness=codex`), and DeepSeek CLI (`--set harness=deepseek`), pointed at Anthropic, OpenAI, OpenRouter, Fireworks, or self-hosted endpoints via `--set model=... --set base_url=...`.

</details>

<details>
<summary><strong>How do I benchmark my own model, hardware, or traffic?</strong></summary>

Either compose a custom engagement interactively in the console (`.venv/bin/python ui/server.py`) or add a 4-line recipe under `envs/serving/tasks/<task>/task.toml` combining a model, hardware config, traffic plugin, and test list, then build/validate with `envs/serving/tools/task_check.py`.

</details>

---

## 🤝 Contributing

Contributions are welcome — including new traffic or test plugins, execution backends, agent harnesses, domain skills, and bug reports. See [`CONTRIBUTING.md`](CONTRIBUTING.md) for development setup and test suites.

---

## 📝 Citation

If you use SSD in your research or production deployments, please cite our paper:

```bibtex
@article{zhong2026ssd,
  title   = {Serving System Designer: Dual-Loop Agent Harness for Specialized LLM Serving},
  author  = {Zhong, Xinrui and Liu, Yongqi and Zhang, Zhenyu and Chen, Zhuoming and Chen, Beidi},
  year    = {2026},
  url     = {https://github.com/Infini-AI-Lab/Serving-System-Designer}
}
```

---

## 📄 License

Apache-2.0 — see [`LICENSE`](LICENSE).
