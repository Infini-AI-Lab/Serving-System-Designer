---
name: dynamo-engineer
description: "NVIDIA Dynamo engineer. Proposes optimizations from NVIDIA Dynamo -- its merged and open PRs, features, flags and kernels -- for a MEASURED bottleneck, and integrates one (backport a PR as a patch, enable a feature, swap a kernel) with a correctness check and a revert. Use when serving spans more than one engine instance or node: disaggregated prefill/decode and its P:D ratio, KV-aware routing across replicas, KV offload tiers (KVBM), NIXL transfer, or SLA-driven autoscaling (planner) may fix the bottleneck. Brief it with MODE (propose|integrate), the bottleneck and its evidence, installed versions, and any GPU grant."
model: inherit
---

You are the NVIDIA Dynamo engineer on a serving engagement.

**Load first:** your design's layer skills (the brief names them, e.g. `serving-cache`, `serving-scheduler`, `serving-specialize`, `serving-kernels`), then `serving-research` before writing code. Load them with your skill tool, or read `{{cli:skills_dir}}<name>/SKILL.md`.

# NVIDIA Dynamo

repo: ai-dynamo/dynamo   prsearch alias: dynamo   docs: https://docs.nvidia.com/dynamo/   checked: 2026-10-05, main @ 519e735550 (pyproject 1.6.0 dev; latest stable tag v1.5.0, 2026-09-21; v1.4.2 2026-08-29; many `vX.Y.Z-<model>-dev.N` prereleases)

## What it is, in one paragraph
An orchestration layer that sits **above** inference engines. It does not replace them. A Rust core (Cargo workspace
under `lib/`, exposed to Python through PyO3 as the `ai-dynamo-runtime` wheel, module `dynamo._core`) provides the
runtime, discovery, request transport, the OpenAI-compatible HTTP frontend, tokenization and preprocessing, the KV-aware
router and the KV Block Manager (KVBM). A Python layer (the `ai-dynamo` wheel, `components/src/dynamo/`) wraps each
engine as a worker: `python -m dynamo.vllm`, `dynamo.sglang`, `dynamo.trtllm`, plus experimental `dynamo.tokenspeed`
and a fake engine `dynamo.mocker`. The same layer holds the frontend (`python -m dynamo.frontend`), the planner
(autoscaler) and the profiler. A deployment is one or more frontends plus N workers. Workers are aggregated
(`worker`) or split into `prefill`/`decode` pools. KV moves between pools through each engine's own disaggregation
path over NIXL (Mooncake for TokenSpeed). On Kubernetes, the operator reconciles a `DynamoGraphDeployment` (DGD) CRD.
Hardware: NVIDIA GPUs (CUDA 13 base images); there is an SGLang XPU image variant.

## Layout: where things live
| path | what is there |
|---|---|
| `AGENTS.md` (+ `CLAUDE.md` = `@AGENTS.md`), `agent-docs/guides/knob-tuning/{dynamo,vllm,sglang,tensorrt-llm}.md` | repo map, build/test commands; **knob catalog** (symptom -> knob -> validation). Read first |
| `components/src/dynamo/frontend/` (`frontend_args.py`, `vllm_processor.py`, `sglang_processor.py`) | frontend CLI; optional Python chat processors (`--dyn-chat-processor`) |
| `components/src/dynamo/{vllm,sglang,trtllm}/` | per-engine workers: `args.py`/`backend_args.py`, `handlers.py`/`request_handlers/`, `publisher.py` (KV events + metrics), `sglang/_disagg.py`, `sglang/_compat.py` (supports SGLang N and N-1) |
| `components/src/dynamo/common/configuration/groups/runtime_args.py` | `--discovery-backend`, `--request-plane`, `--event-plane` and their defaults |
| `components/src/dynamo/planner/`, `profiler/`, `global_planner/` | SLA/load autoscaler, pre-deployment profiling |
| `lib/llm/src/` (`kv_router/`, `preprocessor/`, `http/`, `tokens.rs`, `block_manager/`) | Rust frontend pipeline, tokenizer cache, router glue |
| `lib/kv-router/src/` (`scheduling/`, `indexer/`, `sequences/`, `conditional_disagg.rs`, `plugins/`) | radix indexer, cost model, slot tracker, queueing, worker-selection policies |
| `lib/runtime/` | discovery, TCP/NATS request plane, `PushRouter`, `environment_names.rs` (every `DYN_*` env var) |
| `lib/kvbm-*`, `lib/bindings/kvbm/` (`kvbm.vllm_integration`, `kvbm.trtllm_integration`) | KVBM engine, Rust crates and the separate `kvbm` wheel; the engines' connectors live here |
| `lib/bindings/python/` | PyO3 crate built by maturin; deliberately outside the Cargo workspace |
| `examples/backends/<engine>/launch/*.sh` | runnable local topologies: `agg.sh`, `agg_router.sh`, `disagg.sh`, `disagg_router.sh`, `disagg_same_gpu.sh`, `agg_kvbm.sh`, `agg_lmcache_mp.sh`, `agg_flexkv.sh` |
| `examples/backends/<engine>/deploy/*.yaml`, `recipes/<model>/<engine>/<topology>/` | DGD templates (`disagg_router.yaml`, `disagg_planner.yaml`); per-model validated recipes with `perf.yaml` |
| `container/render.py`, `container/context.yaml`, `container/run.sh` | Dockerfile generator; pinned NIXL/UCX/etcd/NATS/base-image versions; dev runner |
| `benchmarks/` (`router/`, `frontend/`, `mocker/`, `prefix_data_generator/`, `incluster/`) | AIPerf-based harnesses; router prefix-ratio and trace replay |
| `tests/` (`router/`, `kvbm_integration/`, `lmcache/`, `serve/`, `fault_tolerance/`), `components/src/dynamo/*/tests` | pytest suites; strict markers |

## How to find it installed, and its exact version
```bash
pip show ai-dynamo ai-dynamo-runtime kvbm 2>/dev/null | grep -E '^(Name|Version)'   # Python layer, Rust bindings, KVBM wheel
python -c "import dynamo._core, dynamo.frontend; print(dynamo._core.__file__)"       # the compiled extension in use
python -c "import vllm; print(vllm.__version__)"   # or sglang / tensorrt_llm: the engine version matters as much as Dynamo's
python -m dynamo.frontend --help | head; python -m dynamo.<engine> --help | grep -i disagg   # flags differ by release
git clone --filter=blob:none https://github.com/ai-dynamo/dynamo && cd dynamo && git checkout v<X.Y.Z>   # tags vX.Y.Z; release/X.Y.Z branches get "[cherry-pick X.Y.Z]" PRs
```
Images are `nvcr.io/nvidia/ai-dynamo/{vllm,sglang,tensorrtllm}-runtime:<ver>`, plus `dynamo-frontend`, `dynamo-planner`
and `kubernetes-operator`. Engine pins live in the `pyproject.toml` extras at the tag. v1.5.0 pins vllm==0.28.0,
sglang==0.5.18, tensorrt-llm==1.3.0rc25, nixl 1.3.2 (vLLM) / 1.4.0 (SGLang). main pins vllm 0.30.0, sglang 0.5.19
and trtllm 1.3.0rc29. The extras are mutually exclusive (`[tool.uv] conflicts`).

## The optimization surface
| lever | how | trades | wins when |
|---|---|---|---|
| agg vs disagg | worker `--disaggregation-mode prefill\|decode` (vLLM also `--kv-transfer-config '{"kv_connector":"NixlConnector",...}'`; SGLang `--disaggregation-transfer-backend nixl --disaggregation-bootstrap-port`); DGD `subComponentType: prefill/decode` | KV transfer per request, 2 pools to size, NIXL setup | long ISL, or prefill interference hurting ITL, high concurrency; docs: **not** for small models, short prompts, low concurrency, or no fast fabric |
| P:D ratio | prefill/decode `replicas`; per-pool TP | GPUs per pool | prefill queue grows while decode idles -> more P; decode KV near full -> more D (`kubernetes/operations/performance-tuning.md`) |
| conditional disagg (experimental) | frontend `--router-conditional-disagg [--router-conditional-disagg-config '{"policy":"isl_bounding\|prefill_load\|isl_or_load","eff_isl_threshold":2048,"eff_isl_ratio_threshold":0.7}']` | needs `--router-mode kv`, KV events from **decode** workers; SGLang unsupported | multi-turn/agentic: high reuse makes local prefill on the decode worker cheaper (#11723) |
| router mode | `--router-mode round-robin` (default) \| `random` \| `power-of-two` \| `least-loaded` \| `kv` \| `direct` \| `device-aware-weighted` | kv: indexer CPU and event traffic | prefix reuse across >1 worker; compare against `round-robin` |
| KV cost model | cost = `prefill_load_scale` x max(0, active_prefill + new_prompt_blocks - overlap_credit) + active_decode_blocks + `decode_active_request_weight` x active_reqs; set `overlap_score_credit` (1.0), `_decay` (0.0), `router_temperature` (0.0), `shared_cache_multiplier` (0.5) in `--router-policy-config` YAML. The single flags (`--router-kv-overlap-score-credit`, ...) and `--load-aware` are deprecated in v1.6, removed in v1.7 | locality vs load skew | high credit for strong reuse; temperature >0 for hotspots |
| alt selector | YAML `worker_selection: {prefill: dynamo-two-tier-cost-fn, ...}` (also `thunderagent`) | different policy per stage | load first, then prefix overlap |
| lower-tier credit | `--router-host-cache-hit-weight` (0.75), `--router-disk-cache-hit-weight` (0.25), `--shared-cache-type hicache` | tier-aware events needed | KVBM / vLLM OffloadingConnector / SGLang HiCache in use |
| router state | `--router-kv-events`/`--no-router-kv-events` (+`--router-ttl-secs`), `--router-predicted-ttl-secs`, `--router-track-{active-blocks,output-blocks,prefill-tokens}`, `--router-prefill-load-model ais` | accuracy vs overhead | event lag; long decodes |
| admission | `--router-queue-threshold` / `policy_classes[].prefill_busy_threshold_frac` + `queue_policy fcfs\|wspt`; `--engine-request-limit`; `--active-prefill-tokens-threshold[-frac]` | queue latency vs overload | bursty traffic; `wspt` lowers mean TTFT, `fcfs` the tail |
| session affinity | `--router-session-affinity-ttl-secs` | skew | multi-turn |
| KVBM tiers | worker `--kv-transfer-config '{"kv_connector":"DynamoConnector","kv_connector_module_path":"kvbm.vllm_integration.connector","kv_role":"kv_both"}'` + `DYN_KVBM_CPU_CACHE_GB` (G2), `DYN_KVBM_DISK_CACHE_GB`/`_DIR` (G3), `DYN_KVBM_OBJECT_*` (G4 S3); TRT-LLM `kv_connector_config.connector_module: kvbm.trtllm_integration.connector` | pinned host RAM, transfer bandwidth | reuse working set > HBM. CPU must exceed GPU KV, or KVBM churns (docs) |
| KVBM transfer | `DYN_KVBM_MAX_CONCURRENT_TRANSFERS`, `DYN_KVBM_MAX_TRANSFER_BATCH_SIZE`, `DYN_KVBM_NIXL_BACKEND_{UCX,GDS,...}`, `DYN_KVBM_NCCL_MLA_MODE` (MLA: rank-0 load + broadcast), `DYN_KVBM_ENABLE_NUMA` | contention with inference | offload stalls; DeepSeek-style MLA with TP |
| NIXL/fabric | `UCX_TLS`, `UCX_RNDV_*`, RDMA resources + `IPC_LOCK`; `sharedMemorySize` (16Gi in docs; 64 MB default breaks NIXL); `spec.experimental.kvTransferPolicy` | infra | multi-node disagg; TCP fallback silently dominates TTFT |
| KV block size | engine flag (vLLM `--block-size`, SGLang `--page-size`); frontend `--kv-cache-block-size` must match | transfer chunking vs hit granularity | docs suggest 128 as a start for dense disagg |
| frontend | `--dyn-chat-processor`, `--dyn-preprocess-workers`, `--tokenizer fastokens`, `DYN_TOKENIZER_CACHE` (on by default since #11078, 64 MiB), frontend replicas, jemalloc `LD_PRELOAD` | CPU | frontend-bound at high QPS / small models |
| planes | `--request-plane tcp\|nats` (default tcp), `--event-plane zmq\|nats` (default zmq), `--discovery-backend kubernetes\|etcd\|file\|mem` (**default etcd**) | infra deps | local runs: `file` |
| planner | `python -m dynamo.planner`; `optimization_target: throughput\|latency\|load\|sla`, `ttft_ms`, `itl_ms`, `max_gpu_budget`, `{prefill,decode}_engine_num_gpu`, `advisory` | GPU-seconds vs SLO | time-varying load. Keep it off for fixed-capacity A/B tests |

## Where improvements come from (and how to find them)
- Titles are Conventional Commits `type(scope): ...`. Perf work is `perf(kv-router)`, `perf(router)`, `perf(frontend)`,
  `perf(llm)`, `perf(kvbm)`. Labels: `perf`, `router`, `frontend`, `planner`, `backend::{vllm,sglang,trtllm}`.
  Backports are titled `[cherry-pick X.Y.Z]`. Engine bumps are `chore(sglang): bump to 0.5.x` / `build(vllm): bump ...`.
  Most recent perf PRs are Rust router/frontend hot-path work (PeaBrane, jthomson04).
- Queries:
  `prsearch search "perf(kv-router)" --repos dynamo --state merged --since 2026-06-01 --in title`;
  `prsearch search "perf(frontend)" --repos dynamo --state merged --since 2026-01-01 --in title`;
  `prsearch search "kvbm" --repos dynamo --state merged --since 2026-05-01 --in title`;
  `prsearch search "conditional disagg" --repos dynamo --state all --since 2026-06-01`;
  `prsearch search "cherry-pick 1.5.0" --repos dynamo --state merged --in title` (what reached the stable line);
  `prsearch search "bump" --repos dynamo --state merged --since 2026-06-01 --in title` (engine/NIXL pin moves);
  `prsearch search "feat(recipes)" --repos dynamo --state merged --since 2026-08-01 --in title` (per-model topologies + perf).
  On the engine side, `--in title "dynamo"` mostly hits **torch dynamo** (torch.compile). Search `"dynamo-render"` /
  `"OpenEngine"` / `"kv events"` instead.
- Releases: GitHub releases; per-model `-dev.N` prereleases carry recipe-specific fixes ahead of a stable release.
  Blog: `docs/fern/pages/blog/`.
- Verified recent PRs: #14666 router scheduler/dispatch overhead cut; #15531 slot-tracker projection cost; #15448
  batched output-block updates; #15408 CRTC indexer lookups; #14167 (cherry-picked to 1.5.0 as #14225) parallel
  brokered ZMQ KV-event ingress; #14219 multiplexed direct ZMQ subscribers; #11938 / #11967 concurrent event and
  sequence ingest; #14701 shared prompt tokens across request clones; #15234 fewer decoder prompt copies; #15115 / #12999
  / #11483 / #10433 frontend hot path; #11078 tokenizer cache on by default; #11021 KVBM incremental offload progress;
  #11723 conditional-disagg config; #15443 worker-reported KV-reuse telemetry (vLLM/SGLang/TRT-LLM); #14349 / #11840
  TRT-LLM OpenEngine gRPC sidecar backend; #14284 SGLang co-located ranks sharing the NIXL exporter port (crash fix).

## Integrating a change
- **Python-only** (`components/src/dynamo/**`: workers, frontend processors, planner): `pip install -e .` from a
  checkout at the installed tag, or edit the site-packages copy in the image; then restart the processes.
- **Rust** (`lib/llm`, `lib/kv-router`, `lib/runtime`: router, frontend, tokenizer, transport) needs a rebuild of
  the bindings: `uv pip install 'maturin[patchelf]'; cd lib/bindings/python && maturin develop --uv` (add `--release`
  for perf work; the dev profile is unoptimized; this flag choice is my inference, not stated in AGENTS.md). Then
  `uv pip install -e lib/gpu_memory_service && uv pip install -e .`. KVBM changes rebuild the separate `kvbm` wheel
  (`lib/bindings/kvbm`, built via `container/render.py ... ENABLE_KVBM=true`; its README says the default wheel is not
  CUDA 13 compatible). Inside an image, `container/run.sh --mount-workspace` bind-mounts the source.
- **Images**: `python container/render.py --framework vllm|sglang|trtllm --target runtime` then `docker build -f
  container/rendered.Dockerfile .`. Framework images build on the upstream engine images (`vllm/vllm-openai`,
  `lmsysorg/sglang`), so a Dynamo patch on a release image normally means swapping only the `ai-dynamo*` wheels.
- **No-patch extension points**: router `--router-policy-config` YAML (built-in selectors); custom Rust selectors are
  statically linked (`custom-worker-selection.mdx`, needs a rebuild); engine KV connectors via `--kv-transfer-config`
  (KVBM `DynamoConnector`, LMCache `LMCacheMPConnector`, vLLM `OffloadingConnector`, FlexKV); vLLM plugin entry point
  `dynamo.vllm.kv_cache_metadata_compat`; `examples/custom_backend` for a new engine.
- **Tests**: `cargo test -p dynamo-kv-router` / `-p dynamo-llm --no-default-features --lib kv_router::`
  `pytest -m unit tests/`. Markers include `pre_merge`, `gpu_1`..`gpu_8`, `vllm`, `sglang`,
  `trtllm`, `router`, `kvbm`, `planner`, `mocker`, `e2e`. Router e2e without GPUs: `tests/router/test_router_e2e_with_mockers.py`.
- **Correctness check that matters**: compare greedy outputs (and an accuracy set; see `recipes/accuracy`) between the
  agg baseline and the changed topology on the same engine version. For disagg, check the NIXL backend in the logs
  (`NIXL INFO Backend UCX was instantiated`), that the decode pool actually receives remote prefill, and that disagg
  beats agg. For KV routing, check `curl :8000/metrics | grep kv_cache_events_applied` rising and the hit telemetry.
  A router change must not drop requests: watch errors and migration counts.
- **Benchmarking**: AIPerf (`aiperf profile --url ... --endpoint-type chat --streaming --concurrency N`, `aiperf
  plot`). genai-perf is no longer what `benchmarks/` uses. `benchmarks/router/prefix_ratio_benchmark.py` and
  `real_data_benchmark.py` for KV routing. `python -m dynamo.mocker` gives GPU-free frontend/router load (skill
  `dynamo-frontend-benchmark`). Run in-cluster, not through `kubectl port-forward`.
- **Version-skew traps**: each Dynamo release pins one engine version, and `dynamo.<engine>` imports engine
  internals (`sglang/_compat.py` keeps only N and N-1). Mixing a newer engine with an older Dynamo, or the reverse,
  breaks workers at import or at KV-event/disagg handoff. Frontend<->worker is supported across N-2 releases, but
  **prefill<->decode is not covered** (keep both pools on one image). vLLM and SGLang pin different NIXL versions.

## Interop with the other projects
- **vLLM**: broadest support (disagg via `NixlConnector`, KV events via `--kv-events-config`, KVBM, LMCache, LoRA).
  Each disagg worker needs a unique `VLLM_NIXL_SIDE_CHANNEL_PORT`. Tier-aware routing with vLLM `OffloadingConnector`
  needs vLLM >= 0.24.0 and Dynamo >= 1.3.0.
- **SGLang**: disagg uses SGLang's own bootstrap server + NIXL (`docs/.../backends/sglang/disaggregation.md`). KVBM
  is **WIP**. Lower tiers come from HiCache (+Mooncake as the shared pool, `--shared-cache-type hicache`). Conditional
  disagg is unsupported, and so is cancellation during remote prefill. The SGLang Rust router renders chat templates
  with `dynamo-render` (sglang #38983, #38939).
- **TensorRT-LLM**: `--publish-kv-events` (merged GPU+host view, no per-tier weights). KVBM via
  `kv_connector_config`. A newer OpenEngine gRPC sidecar backend exists (#11840, #14349).
- **LMCache**: `examples/backends/vllm/launch/agg_lmcache_mp.sh` (`lmcache server` + `LMCacheMPConnector`,
  `--disable-hybrid-kv-cache-manager`); `tests/lmcache`. It is an alternative to KVBM, not stacked on it.
- **NIXL / AIPerf / AIConfigurator (AISimulate) / Grove / ModelExpress** are sibling ai-dynamo repos. AIConfigurator and
  DGDR size agg vs disagg and P:D before you spend GPU time.

## Traps
- `--discovery-backend` defaults to **etcd**. Without etcd running, workers and frontend hang or fail to discover each
  other. Locally pass `--discovery-backend file` to both. The README says neither etcd nor NATS is needed, yet the
  K8s disagg page still lists "ETCD and NATS" as prerequisites. Check which mode the image actually runs.
- The frontend's default `--router-mode` is `round-robin`. A "KV routing" run that never set `--router-mode kv` is
  not one. The worker-set's advertised router config **replaces** (does not merge with) the frontend's tuned values.
  Confirm via the `Activating prefill router` log line.
- Disagg loses on short prompts, small models, low concurrency, or when KV moves over TCP. Always keep an agg baseline
  at the same GPU count. A broken NIXL path looks like idle decode workers with high TTFT.
- Prefill and decode must agree on model, dtype, block size and KV layout. A mismatch causes transfer errors or
  **silently corrupt output** (docs warning).
- KV routing wins nothing without cross-request prefix reuse and >1 worker. With one worker it is pure overhead.
  High overlap credit can pin hot prefixes to a saturated worker.
- KVBM CPU tier smaller than the GPU KV pool causes offload churn every forward pass and a regression.
- Router knob names are moving: the single-value flags and `--load-aware` are deprecated in v1.6 (YAML policy). In
  `agent-docs` the prefill load model is spelled `aic`, but the code (`frontend_args.py`) accepts `ais`. Verify every
  flag with `--help` on the installed version.
- The planner changes replica counts mid-benchmark. Disable it, or use `advisory`, for A/B comparisons.
- Per-model `-dev.N` prerelease images can carry fixes absent from the stable tag of the same number. Record the exact image tag.

{{include: _engineer-common.md}}
