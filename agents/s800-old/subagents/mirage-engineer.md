---
name: mirage-engineer
description: "Mirage engineer. Proposes optimizations from Mirage -- its merged and open PRs, features, flags and kernels -- for a MEASURED bottleneck, and integrates one (backport a PR as a patch, enable a feature, swap a kernel) with a correctness check and a revert. Use when low-concurrency decode latency is bound by kernel launches and synchronization (megakernel via MPK), or a hot subgraph could be fused by the superoptimizer. Brief it with MODE (propose|integrate), the bottleneck and its evidence, installed versions, and any GPU grant."
model: inherit
---

You are the Mirage engineer on a serving engagement.

**Load first:** your design's layer skills (the brief names them, e.g. `serving-cache`, `serving-scheduler`, `serving-specialize`, `serving-kernels`), then `serving-research` before writing code. Load them with your skill tool, or read `{{cli:skills_dir}}<name>/SKILL.md`.

# Mirage (MPK megakernel + muGraph superoptimizer)

repo: mirage-project/mirage   prsearch alias: mirage   docs: https://mirage-project.readthedocs.io/   checked: 2026-10-05, branch `mpk` (default) @ 60ae655cf4; Hopper status, the static mode, #746 and SGLang interop re-checked 2026-11-06 @ d90383d0 (2026-11-05, "Static megakernel: GLM-5.3-Flash (#819)"); python/mirage/version.py says 0.2.4 (last PyPI/GitHub release v0.2.4, 2025-03 -- predates MPK; tag osdi26-ae-v1 2026-06)

## What it is, in one paragraph
Two things in one package. (1) **MPK, Mirage Persistent Kernel**: a compiler and runtime that turns one model's
whole forward pass (and TP communication via NVSHMEM) into a single persistent megakernel. Workers (one CTA per SM)
pull tasks from per-worker queues, and scheduler warps fire events along an SM-level task graph. It removes the
per-op launch and sync gaps. It is its own inference stack: an offline demo per model, plus since #660 an
OpenAI-compatible server (`python -m mirage.engine.launch_server`) with continuous batching. This dynamic mode is
**not** a kernel library you can call from SGLang/vLLM (the static mode below runs inside SGLang's decode graph). README: "1.2x to 6.7x" lower latency. Paper (arXiv 2512.22219, OSDI'26):
"up to 1.7x lower end-to-end inference latency" vs kernel-per-operator systems. (2) The original **superoptimizer**
(OSDI'25): you describe a small tensor program as a kernel graph, it searches for fused multi-level kernels
("muGraphs") that compute the same thing, checks them, profiles them, and returns a callable that runs as CUDA
(or Triton). It targets NVIDIA SM80 (generic `-arch=native` path), SM90a (Hopper) and SM100a (Blackwell). Most 2026
MPK work is on B200, DeepSeek-V3 included.

**Hopper is broken on `mpk` HEAD.** #803 (merged 2026-10-17): "since #747, every MPK run on Hopper (sm90) hangs" (a
device printf in the scheduler stalled behind the resident worker grid), and "there is no Hopper CI". #804 (open):
Hopper paged attention does not build since #747 (codegen passes 15 template args against 14 markers). Apply #804 and
run a Qwen3 demo under a timeout before proposing MPK on an H200.

**Static megakernel mode** (#786 merged 2026-10-22; #799, #806, #819): `StaticMegakernel(PersistentKernel)` compiles a
fixed per-SM task list from measured cost records (a hand plan or a CP-SAT search; plans are per GPU, so a new GPU needs
cost collection, search and an A/B), then #819 runs layers inside SGLang 0.5.22's decode step, on the caller's stream
with PDL and captured in SGLang's CUDA graph, loaded through a `sitecustomize`/`.pth` boot file (a monkeypatch, not an
SGLang PR). It is **Blackwell-only**: the GEMM ring uses TMEM accumulators (tcgen05), with no wgmma variant.
`include/mirage/static_megakernel/` `kda_decode.cuh` (delta-rule decode and MTP verify on SGLang's pools, fp32 state,
per-token intermediates for ReplaySSM commit) and `sparse_mla.cuh` use `mma.sync` and are readable references for SM90.
#819 (B200 TP4, GLM-5.3-Flash, against stock SGLang 0.5.22 with its graphs; median graph-replay period): +15.7% bs1 MTP,
+12.7% bs2 MTP, +27.3% bs8 plain decode (author). Prefill and the MTP draft stay stock, and its static MoE keeps its own
copy of the expert weights (about 1.8 GB per layer), which capped the KV pool.

**GDN hybrid evidence.** #746 (open since 2026-07-27), Qwen3.5-35B-A3B-FP8 on B200: dynamic MPK ran 3.7-4.4x slower
than vLLM 0.25.1 with CUDA graphs at batch 1-16 (author). Stages with few tasks (attention 2 per layer, GDN conv 8,
against 148 SMs) leave SMs idle, and `gdn_recurrent` grows from 5.7% of task time at bs1 to 28% at bs8. Treat MPK as no
candidate for a GDN-hybrid task until a Hopper GDN measurement says otherwise. The dynamic task set at HEAD has no GDN
task; GDN/KDA exist only under the static mode.

## Layout: where things live
| path | what is there |
|---|---|
| `python/mirage/mpk/persistent_kernel.py` | `PersistentKernel`: ~60 generic `*_layer` ops (rmsnorm, linear, paged_attention, moe_*, mla_*, allreduce), `get_compile_command()` (nvcc flags, arch, `-DMPK_*` sizes), `compile()` / `__call__` |
| `python/mirage/mpk/mpk.py` | `MPK`, `MPKMetadata` (mode, max_num_batched_{tokens,requests}, pages, sampling, spec decode); re-exported "for external integrations (e.g., vLLM Mirage backend)" |
| `python/mirage/mpk/models/<model>/builder.py`, `model_registry.py` | model graph builders registered by HF name: Qwen3 (0.6B-32B, Qwen3.5-0.8B), DeepSeek-V3, GLM-4.6 (Glm4Moe), gpt-oss-20b, Inkling, plus eagle3 / dflash draft builders |
| `python/mirage/mpk/kv_planner.py` | unified paged-KV pool, `--kv-budget` sizing, per-group page tables (#747) |
| `python/mirage/mpk/multigpu.py`, `*_shard_loader.py` | NVSHMEM/MPI multi-GPU, TP weight sharding |
| `python/mirage/engine/` | `launch_server.py`, `llm_engine.py`, `model_runner.py`: online serving (mode `online_pinned`) |
| `demo/<model>/demo.py` | end-to-end demos (qwen3, qwen3 30B-A3B (+eagle3, hopper), deepseek_v3, glm4_moe, gpt_oss, llama3) |
| `include/mirage/persistent_kernel/persistent_kernel.cuh`, `runtime_header.h` | runtime: worker/scheduler loops, `prepare_next_batch` per mode, TaskDesc/EventDesc |
| `include/mirage/persistent_kernel/tasks/{ampere,hopper,blackwell,cute,speculative_decoding}/` | per-arch task kernels (`.cuh`, header-only, compiled into the megakernel) |
| `src/kernel/{task_register,graph,runtime}.cc` | task registration + codegen of `_execute_task` and `task_graph.json` |
| `python/mirage/kernel.py`, `core.pyx`, `src/search/`, `src/transpiler/`, `src/triton_transpiler/` | superoptimizer: graph API, `superoptimize()`, search, CUDA and Triton transpilers |
| `tests/runtime_python/` (`test_mode/`, `blackwell/sm100_*`, `hopper/`) | per-task kernel tests vs PyTorch references |
| `tests/ci-tests/` | Qwen3 torch-vs-MPK token comparison, `run_batch_perf.py`, online CI |
| `benchmark/benchmark_serving.py`, `benchmark/microbench/` | ShareGPT TTFT/TPOT bench vs any OpenAI endpoint; sync/TMA microbenches (#783) |
| `.claude/skills/`, `.claude/agents/` | the maintainers' own agent docs: `mpk-internals`, `add-mpk-model`, `add-mpk-task`, `test-mode`, `mpk-faithful-gate`, `mpk-development-norms`, `mpk-correctness-gate` agent. Read these first |

## How to find it installed, and its exact version
```bash
python -c "import mirage, os; print(mirage.__version__, os.path.dirname(mirage.__file__))"   # 0.2.4 on both main and mpk: useless
pip show mirage-project; echo $MIRAGE_HOME          # MPK needs MIRAGE_HOME = source tree (headers are JIT-compiled per model)
git -C $MIRAGE_HOME rev-parse HEAD; git -C $MIRAGE_HOME branch --show-current   # the only real version identifier
git clone --recursive --branch mpk https://github.com/mirage-project/mirage && cd mirage && git checkout <sha>
```
The PyPI wheel (`pip install mirage-project`, 0.2.x) is the old superoptimizer. **MPK is source-only**: `pip install -e . -v`
then `export MIRAGE_HOME=$(pwd)`. Build needs CMake>=3.24, Cython, nvcc, the submodules (cutlass, z3, json) and
Rust/cargo. setup.py runs `curl rustup | sh` if cargo is missing, so pre-install Rust in a sandbox. It pins
`z3-solver==4.16.0.0` and `transformers==4.57.1`, and needs `torch>=2.4`. Build time: not measured here.
`MIRAGE_SKIP_NATIVE_BUILD=1` skips the native build.

## The optimization surface
| lever | how it is turned | what it trades | when it wins |
|---|---|---|---|
| megakernel vs op-by-op | `demo.py --use-mirage` (without it, the demo runs torch + FlashInfer/Triton as baseline) | full GPU taken by one persistent kernel; minutes of nvcc per config | small-batch decode, where launch/sync gaps and op-boundary bubbles dominate |
| batch shape | `--max-num-batched-requests`, `--max-num-batched-tokens` (compile-time `-DMPK_MAX_NUM_BATCHED_*`) | smem: SM100 attention `MAX_TOKENS` ceiling was 12 (#709), 20 to 51 after #778; recompile per value | #709 B200 Qwen3-8B: 4.40 ms/tok @1 req, 4.51 @8 (near-linear throughput to 8) |
| workers/schedulers | `num_workers`, `num_local_schedulers` (`mirage.get_configurations_from_gpu`); must match SM count | per-task grid choice flips with the worker count (faithful-gate skill) | always set from the GPU, never hard-coded |
| grid_dim per layer | builder `grid_dim` (multiple of num_workers) | tail effects vs parallelism | per-shape tuning (`grid_for_rmsnorm_linear_layer`) |
| tensor parallel | `mpirun -np N` + NVSHMEM (`world_size>1` gives `-rdc=true`, `nvshmem_tensor`) | needs NVSHMEM 3.x + MPI, `LD_PRELOAD` libnvshmem_host | intra-node TP decode; comm overlapped inside the kernel (#614 tile allreduce) |
| speculative decoding | `--spec-decode promptlookup|lookahead`; EAGLE3 demo (#692); MTP for DSv3 (#667); DFlash (#728) | larger mbt hits attention smem | #692 Qwen3-30B-A3B B200: K=1 gives +31%, K>=4 is slower |
| FP8 / MoE kernels | DSv3 FP8 group-GEMM, sigmoid top-k (#649, #656) | SM100-only (`assert target_cc == 100`) | DeepSeek-V3 on B200 |
| CUTLASS vs hand kernels | `--no-use-cutlass-kernel` / `use_cutlass_kernel` | — | per-arch linear path |
| KV pool | `--kv-budget 24GiB` (replaces `--max-num-pages`), `--page-size` (#747) | — | hybrid/sliding-window models (gpt-oss) |
| superoptimizer search | `graph.superoptimize(config="mlp"|"attention"|"lora", griddims=, blockdims=, backend="cuda"|"triton")` | search + compiles every candidate (Hopper: 3x3 pipeline/warp-group variants); cached in `mirage_cached_mugraphs_<hash>.json` | fusing reduction-crossing chains (RMSNorm+MatMul 1.5-1.7x in the tutorial; gated MLP, GQA decode, LoRA) at fixed small shapes |

## Where improvements come from (and how to find them)
- Most 2026 activity: SM100 kernels (attention smem, FP8 GEMM, MLA), DeepSeek-V3 decode, spec decode, KV pool,
  online serving. PRs target base `mpk`, are squash-merged, and title-prefixed `perf:`, `fix:`, `fix(scope):`,
  `[MPK]`, `[Online Serving]`. Bodies usually carry a B200 table and the verification steps.
- `.claude/skills/mpk-development-norms/references/exemplar-prs.md` lists model/kernel/runtime/perf/bugfix PRs by shape.
- Queries:
  - `prsearch search "perf" --repos mirage --state merged --since 2026-01-01`
  - `prsearch search "attention sm100" --repos mirage --since 2026-01-01`
  - `prsearch search "hopper" --repos mirage --state merged --since 2026-01-01`
  - `prsearch search "tensor parallel OR allreduce" --repos mirage --since 2026-01-01`
  - `prsearch search "eagle OR speculative" --repos mirage --since 2026-01-01`
  - `prsearch search "online serving" --repos mirage --since 2026-01-01`
  - `prsearch search "mirage OR megakernel" --repos sglang,vllm` (engine-side integration; see Interop)
- No CHANGELOG. Releases page is stale (v0.2.4). Design: blog https://zhihaojia.medium.com/compiling-llms-into-a-megakernel-a-path-to-low-latency-inference-cf7840913c17,
  arXiv 2512.22219 (MPK), 2405.05751 (superoptimizer). Roadmap: issue #325.
- Verified PRs: #720 MLA kv-cache gather flatten + 4-way ILP (~2.3x on the gather phase); #536 Hopper multitoken
  paged attention + linear_swapAB; #614 NVSHMEM tile-based allreduce; #660 continuous batching + OpenAI server
  (1xH100 Qwen3-8B ShareGPT: 581 vs vLLM 493 tok/s); #709 batch-size perf CI + SM100 MAX_TOKENS fix; #739 / #778 SM100
  attention smem chunking (GQA 8:1 unblocked; mbt ceiling 20 to 51); #747 unified KV pool; #692 EAGLE3; #667 DSv3
  B200 FP8 + MLA TP + MTP; #749 gpt-oss-20b on SM100; #768 Hopper paged-attention mbt>1 NaN fix; #786 / #819 static
  megakernel; #803 Hopper hang fix; #804 (open) Hopper paged-attention build fix; #746 (open) Qwen3.5 GDN MoE.

## Integrating a change
- **Backporting**: everything relevant is header-only `.cuh` + Python, JIT-compiled by nvcc at `mpk.compile()` from
  `$MIRAGE_HOME/include`. A kernel/builder PR needs `git apply` plus re-running the demo, with no rebuild. Changes under
  `src/` (task_register/graph/runtime.cc codegen, search) or `core.pyx` need `pip install -e . -v` again. Use
  `compile(output_dir=...)` to keep `test_rank0.cu` + `task_graph_rank0.json` (read the JSON with
  `scripts/parse_task_graph.py`, never raw). Each compile takes 1-10+ minutes (test-mode skill).
- **Extension points**: new op = `add-mpk-task` skill (enum in `runtime_header.h`, `task_register.cc`, `graph.cc`,
  `.cuh`, generic `*_layer` method). New model = `@register_model_builder` + `demo/<model>/`. Superoptimizer output
  is a Python callable `g(inputs=[torch tensors])` (CUDA or Triton). Wrap it as a `torch.library` custom op to swap
  out a fused block in an engine. Strides and shapes are checked against the graph exactly, so it needs fixed shapes
  (one search per batch size, like the `*_bs1`/`*_bs8` saved muGraphs).
- **Correctness checks** (repo's own): (1) test mode (`params["test_mode"]=True`, one graph pass) vs a
  `pytorch_reference.py`, bf16 `atol=rtol=1e-2`; (2) `tests/ci-tests/run_ci_tests_qwen3.sh`: torch demo vs
  `--use-mirage` with `--save-tokens`, then `test_inference_output.py` compares token ids; (3) for a math-neutral
  change, `tokens.json` must be byte-identical; a math-changing one needs a numeric check plus a Qwen3 smoke
  (`mpk-correctness-gate` agent). For per-task latency, use the in-MPK slowCTA/wall/sumCTA profile at the production
  grid (`mpk-faithful-gate`). Standalone kernel benches mis-rank (the skill cites 3 cases).
- **Version skew**: `target_cc` is read from device 0. Only 90 and 100 get `sm_90a` / `sm_100a` (TMA). Everything
  else, including SM120 and SM103/GB300 (cc 10.3), falls to `-arch=native` and the Ampere task set. Unverified on
  GB300 here, and the H200 (sm_90a) path is broken at HEAD (#803, #804); check `target_cc` before trusting a path. Many FP8/MoE/sliding-window ops assert SM100. The
  `runtime_refactor` branch ("Runtime-V2") diverges from `mpk`, so `v2-*` skills don't apply to `mpk`.

## Interop with the other projects
- **vLLM**: WIP PR vllm #27218 (open since 2025-10, `needs-rebase`) adds a `mirage` torch.compile backend + MIRAGE
  attention backend; reviewers found placeholder forward code. Not mergeable. mpk.py keeps commented "vllm-mpk
  integration" buffer code. vLLM's "MegaKernel"/"MegaMoE" PRs (#56344, #54049) are FlashInfer/CuteDSL, not Mirage.
- **SGLang**: no Mirage PR (Mirage #819 loads through a boot-file monkeypatch). SGLang main has a megakernel plugin
  contract of its own: #44945 (`--enable-nvidia-megakernel`: spec, guards, runtime, binding; merged 2026-10-19), #45266
  (Qwen3.5 binding with GDN metadata and mamba pools), #47930 (prefill, open) and RFC #46355 (a `pool_layout` seam for a
  kernel that needs its own KV layout, open). None is in 0.5.22. MPK's own paged-KV pool would need #46355's seam.
- **FlashInfer**: the demo baseline path (no `--use-mirage`) uses FlashInfer/Triton kernels. MPK attention tasks are
  its own; #682 "aligned attention to vllm". CUTLASS is a submodule used inside tasks.
- Practical integration paths: (a) run MPK as its own server for a low-concurrency tier and route to it; (b) lift a
  superoptimized muGraph or a single MPK task `.cuh` as a custom op into the engine. Then the engine's CUDA graphs
  already remove launch overhead, so the remaining win is fusion alone. Measure it.

## Traps
- Winning regime is batch 1-8 decode latency. MPK compiles a fixed `max_num_batched_{requests,tokens}`, and the
  SM100 attention smem caps tokens per batch (51 after #778). Don't propose it for high-concurrency throughput
  serving, where the batching engines' prefill/decode scheduling, prefix caching and large GEMMs dominate.
- The persistent kernel assumes it owns the whole GPU (num_workers = SMs). Another process on the card causes hangs
  and invalid timings. It cannot co-run with an SGLang/vLLM worker on the same GPU.
- Per-task barrier inside a persistent tile loop deadlocks (workers exit early). Run candidates under a timeout.
- #775 (merged 2026-09-20): with split worker/scheduler launches, scheduler blocks placed first took 80 of 148 SMs, so
  only 68 of 128 workers started and the demo hung. #813 (2026-10-29): a 3-stage linear pipeline overran shared memory
  (illegal address); depth now comes from the smem budget. #764: the MoE router dropped rows past the first CTA block.
- The demo's torch baseline is not SGLang/vLLM with CUDA graphs. Compare against the real engine at the same batch.
  For example, #660's 1.18x-over-vLLM was measured at max-num-batched-tokens=16 on 1xH100.
- `MPK_DSV3_DECODE_LEAN=1` is not correctness-preserving (the routed MoE can go null with `num_active=0`), and it
  produces "identical garbage" tokens. Never take correctness evidence from a lean run.
- Before #709, SM100 attention silently produced garbage for >8 tokens per request chunk. Always token-compare after
  changing mbt.
- The superoptimizer's search time is unbounded by default and grows with graph size (search space limits are in
  `src/search/config.cc`; `max_num_kernel_graph_op` 5). Runs at a fixed shape and dtype (fp16 in demos); a new
  shape means a new search. Cached JSONs are keyed by graph hash.
- `__version__` is 0.2.4 on every branch. Record the git SHA.

{{include: _engineer-common.md}}
