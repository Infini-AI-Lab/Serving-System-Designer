# MoE inference on one GPU: where the time goes, what to try

Part of the serving-specialize skill ([SKILL.md](SKILL.md)). Before building anything here, find the code
(`refs grep ... --repos sglang,vllm,deepgemm,flashinfer`) and record it with `explore code ... --design P<k>`.

Code facts were checked against SGLang **v0.5.22** (tag commit baa9bef; paths below are relative to `python/sglang/srt/`), vLLM main **1ab4476** (2026-11-04), and DeepGEMM main **5081f85** (2026-10-20). v0.5.22 pins `torch==2.14.1` (which ships Triton 3.8.0), `flashinfer_python==0.7.1`, `sgl-deep-gemm==0.2.2` and `sglang-kernel==0.4.9` (`python/pyproject.toml`).
Anything marked *unverified* is a lead to check. Do not cite it as a fact. Numbers marked "e.g." are from earlier
engagements' models (dev): they show the arithmetic; redo it for yours.

**Does this page apply?** Read from `config.json`: routed experts E (`num_experts` / `n_routed_experts`), top-k
(`num_experts_per_tok`), `moe_intermediate_size` I, `hidden_size` H, layers L, shared experts and their size and gate,
the scoring function and top-k method, and each part's dtype (BF16, FP8 blocks, FP4 experts). A dense model: nothing
here applies apart from the spec-decode note (§2.7). Two shapes recur: a fine-grained BF16 MoE that fits one GPU (e.g.
256 experts, top-8, I 512, H 2048, one gated shared expert of 512), and a large MoE whose FP4 experts with FP8 linears
exceed device memory (for example DeepSeek V4.1 Flash: H 5120, 40 layers, 384 experts, top-6, I 2304, `sqrtsoftplus`,
`noaux_tc`, UE8M0 scales on 32-blocks, `activation_scheme: dynamic`).

## 1. Where an MoE step's time goes, and the arithmetic to redo

- **Expert weight bytes.** One expert is 3·H·I parameters (gate, up and down), times the expert dtype's bytes.
  - BF16: 3·H·I·2 B, e.g. 3·2048·512·2 B = 6.29 MB.
  - MXFP4: 0.5 B plus 1/32 B of scale per parameter, e.g. 3·5120·2304 = 35.4 M parameters ≈ 18.8 MB; an FP8 shared expert of that size ≈ 35 MB. (the checkpoint's own expert precision, not below the task's)
- **Distinct experts one forward touches.** With B tokens, top-k and E experts, under uniform routing the expected count is `D(B) = E·(1-(1-k/E)^B)`.
  - e.g. E=256, k=8: D(1)=8, D(4)=30.5, D(8)=57, D(16)=102, D(64)=222, D(128)=252.
  - Real routing is correlated: draft tokens of one request share experts, as do tokens of one turn. So measure it (see below). Uniform routing is the upper bound.
- **Decode is HBM-bound.** Bytes per step ≈ L·(D(B)+shared)·bytes_per_expert; divide by the read bandwidth `roofline` measured (not the datasheet peak; e.g. an H200 NVL: 4.8 TB/s datasheet, about 4.13 TB/s measured).
  - e.g. L=40, 6.29 MB experts: B=1: 40·9·6.29 MB ≈ 2.3 GB, ≥0.47 ms at 4.8 TB/s; B=16 without spec: 40·(102+1)·6.29 MB ≈ 26 GB, ≥5.4 ms; 16 lanes × 4 verify tokens (64 tokens): ≈ 56 GB, ≥11.7 ms (uniform bound).
  - **Consequence:** while D(B) is far below E, MoE bytes grow almost linearly with tokens per step, so per-token MoE cost barely falls as you batch, unlike a dense model. Redo this with your own lanes × draft tokens.
- **When MoE GEMMs become compute-bound.** Per-expert tokens m ≈ T·k/E. A BF16 GEMM does about m FLOP per weight byte. The ridge is the dense rate at the served dtype ÷ bandwidth, both from `roofline` (e.g. ≈170 FLOP/B if the dense peak is ≈835 TFLOPS on 4.8 TB/s; *check the datasheet value*).
  - The MoE stays bandwidth-bound until T ≳ (E/k)·ridge tokens in one forward (e.g. 32·170 ≈ 5.5k for E/k = 32).
  - With high prefix reuse most per-turn extends are shorter than that. **The extend's MoE is then also weight-read-bound, so co-scheduling extend tokens with decode tokens shares the same expert reads.**
- **Fit check before anything else.** Routed experts = E·L·bytes_per_expert; add the rest of the checkpoint (sum its safetensors from the HF API) and compare with device memory from `machine`.
  - e.g. 384·40·18.8 MB ≈ **289 GB** of routed experts in a ~510 GB repo: more than one GPU holds. The ~204 G F8_E4M3 parameters there look like Engram tables (my arithmetic from `engram_num_embeddings`; *unverified*); they can move to host with `SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE` (environ.py, `layers/engram.py`).
  - If it does not fit at TP=1, the target needs host- or SSD-resident experts (§2.8), or more GPUs. **Settle this before any kernel work.**
- **How to tell whether MoE is the binding cost.**
  - (a) Run the torch profiler (`/start_profile` and `/stop_profile`) on a steady-state decode window. Add up `fused_moe_kernel` (Triton), `moe_align_block_size`, `topk_softmax` / `moe_fused_gate` and the act/sum kernels, and compare that with the step time.
  - (b) Get the real D(B) with `--expert-distribution-recorder-mode stat` plus `/start_expert_distribution_record`, `/stop_expert_distribution_record` and `/dump_expert_distribution_record` (http_server.py). The output directory is `SGLANG_EXPERT_DISTRIBUTION_RECORDER_DIR`, default `/tmp`; point it at your workdir.
  - (c) Achieved bandwidth = L·D·bytes ÷ measured MoE kernel time. If that is ≳70% of measured copy bandwidth, only fewer bytes per step help: fusion, batching that shares experts, or speculation trade-offs. If it is well below, the kernel config is the lever.

## 2. Techniques

### 2.1 Kernels

- **Tuned Triton fused_moe configs for your GPU's exact name** — the BF16 default runner on SM90. In `layers/quantization/unquant.py`, `create_moe_runner` falls to `MoeRunnerBackend.TRITON`.
  - **SGLang:** `layers/moe/moe_runner/triton_utils/fused_moe_triton_config.py` looks up `configs/triton_<ver>/E=<E>,N=<N>,device_name=<name with _>[,dtype=..][,block_shape=..][_down].json`. N is `w2.shape[2]`, the per-partition intermediate size. It tries the exact Triton version, then older Triton dirs, then a heuristic default. The config dir can be overridden with `SGLANG_MOE_CONFIG_DIR`.
  - **Check:** list the files for your (E, N, device_name) under the image's Triton version; the server logs "Using default MoE kernel config" when none matches. e.g. in v0.5.22, `E=256,N=512,device_name=NVIDIA_H200.json` exists only under `triton_3_6_0`/`triton_3_7_1`, and no `NVIDIA_H200_NVL` file matched, so that model ran the heuristic default.
  - **Tuner:** `benchmark/kernels/fused_moe_triton/tuning_fused_moe_triton.py --model <path> --tune`. Its `--tp-size` **defaults to 2**, so pass your TP (1 on one GPU). Check that your model class is supported in `common_utils.py`. `tuning_fused_moe_triton_sep.py` tunes the separate `_down` (TMA) config from dumped `topk_ids`.
  - **vLLM:** `vllm/model_executor/layers/fused_moe/configs/`, `benchmarks/kernels/benchmark_moe.py --tune`, `VLLM_TUNED_CONFIG_FOLDER`.
  - **Reported gain:** sglang#47070 (H20, a 30B-A3B FP8 MoE, TP1, Triton 3.8.0). The config-less heuristic was 28–49% slower at M≤256. Re-verified tuned picks gave +2.2% median and +28% at M=256 over a stale-version fallback.
  - **Applies:** whenever the default config runs and §1(c) shows the kernel below the bandwidth roofline. Shared-expert fusion changes E to E+1.
  - **Smallest test:** copy a sibling GPU's file (same die, different clocks; e.g. H200 for H200 NVL) to your device name in `SGLANG_MOE_CONFIG_DIR`. Then tune `M ∈ {lanes·(1..draft_tokens)}` plus your extend sizes. Then run a kernel microbench, then a decode ITL A/B.
  - **Precision:** unchanged (tile shapes only).
- **Separate down-proj config / TMA** — `USE_TMA` in the config enables `down_moe_use_tma` (fused_moe.py). A missing `_down` file reuses the up config and logs that it did (config.py).
  - **Applies:** BF16 experts on SM90 (TMA). Gain on H200 is *unverified*.
  - **Test:** sep tuner, then microbench. Precision unchanged.
- **`--moe-runner-backend` alternatives for BF16 on SM90** (choices in `arg_groups/choices.py`):
  - `triton_kernel` (OpenAI `triton_kernels` matmul_ogs; selected via `use_triton_kernels`). Whether it works for your model class is *unverified*.
  - `flashinfer_cutlass` (BF16 CUTLASS grouped GEMM). vLLM's oracle says: "On Hopper (SM90), the FlashInfer unquantized MoE kernels are slower than Triton, so prefer Triton by default" (`vllm/model_executor/layers/fused_moe/oracle/unquantized.py`).
  - `flashinfer_trtllm` is SM100-only (`arg_groups/model_overrides/qwen3_moe.py` gates it on `is_sm100`), so it is **moot on SM90**.
  - **Test:** one A/B each with the decode microbench at your batch sizes. Precision unchanged.
- **DeepGEMM grouped GEMM** (contiguous for prefill, masked for CUDA-graph decode). The README says SM90 supports NT layout only and FP32 scales.
  - The `--moe-runner-backend deep_gemm` runner (`layers/moe/moe_runner/deep_gemm.py`) is FP8-only. `UnquantizedFusedMoEMethod.use_deep_gemm` is never set True in v0.5.22.
  - DeepGEMM itself exports `m_grouped_bf16_gemm_nt_masked` / `_contiguous` (`deep_gemm/__init__.py`).
  - **Patch candidate for BF16 experts:** wire the BF16 masked grouped GEMM into the unquant runner. Gain *unverified*, so microbench it against tuned Triton at M=lanes first.
  - FP8 grouped GEMM on a BF16 checkpoint: forbidden.
- **DeepGEMM Mega MoE** — one kernel for dispatch, L1, SwiGLU, L2 and combine (README; benchmarks in DeepGEMM#316). Upstream DeepGEMM builds it for SM100 only (`arch_major == 10`); the SM90 kernel is `sm90_fp8_mega_moe` in SGLang's own fork, `sgl-deep-gemm` (0.2.2 in the image). In SGLang it is `--moe-a2a-backend megamoe`, `layers/moe/mega_moe_sm90.py`, `SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK`.
  - On SM90 it is all-FP8: an FP4-expert checkpoint needs its experts as FP8 (`SGLANG_DSV4_FP4_EXPERTS=0` and an FP8-converted checkpoint, per the V4 cookbook page under `docs/cookbook/autoregressive/DeepSeek/`). It is symmetric-memory, multi-process.
  - **At EP=1:** whether it runs with one rank is *unverified*. Its point (overlapping communication) is moot, and FP8 experts double FP4 bytes, which may not fit (§1). **Low priority.**
- **MXFP4 expert runners on SM90** (`layers/quantization/fp8.py` `get_quant_method`):
  - `--moe-runner-backend marlin`: `Mxfp4MarlinMoEMethod`, W4A16. (the checkpoint's own expert precision, not below the task's)
  - `humming`: `Mxfp4HummingMoEMethod`; `SGLANG_HUMMING_MOE_GEMM_TYPE`. (the checkpoint's own expert precision, not below the task's)
  - `flashinfer_mxfp4`: on SM90 this is `Mxfp4FlashinferCutlassMoEMethod`, W4A16. `--flashinfer-mxfp4-moe-precision {default,bf16,fp8}` sets the activation precision; `fp8` (W4A8, FlashInfer ≥0.6.18) is forbidden unless the checkpoint's FP8 activation scheme is accepted (see Precision below).
  - The cookbook's Hopper note says low-latency Hopper cells now generate the W4A8 form. All of these keep the checkpoint's FP4 weights (the checkpoint's own expert precision, not below the task's).
  - **Precision (operator rule, 2026-11-05):** W4A16 is allowed. W4A8 depends on the activation precision the checkpoint's own inference runs the MXFP4 experts at: read the model's reference inference code (the inference code shipped with the checkpoint; DeepInfer makes FP8 MoE activations a config option, `fp8_mlp` -> `use_fp8_act`, `deepinfer/model_executor/models/v4_modules/mlp.py:177`, so read which value the shipped config sets). If the experts take FP8 inputs there, W4A8 is the checkpoint's precision and allowed; if they take BF16, W4A8 is forbidden. Record what you read with `explore fact ... --from <path:line>` before using it.
  - `SGLANG_DSV4_FP4_DEQUANT=1` upcasts the FP4 experts to FP8. It is allowed but doubles the bytes.
  - `--enable-w4a4-mxfp4-megamoe` (FP4 activations) is forbidden, and it is Blackwell-only anyway.
- **Marlin MoE in general** (`layers/moe/fused_moe_triton/fused_marlin_moe.py`, vLLM `experts/marlin_moe.py`) — weight-only INT4/INT8/FP8/FP4 kernels. They apply only when the checkpoint already ships that weight format. Converting BF16 experts to one is forbidden.
- **Representative kernel work** (reading for patches, none drop-in): MegaBlocks (block-sparse; arXiv 2211.15841,
  databricks/megablocks), ScatterMoE (scatter+GEMM without padding copies; arXiv 2403.08245, shawntan/scattermoe),
  SonicMoE (IO- and tile-aware CuTe-DSL, Hopper/Blackwell; 1.86× over ScatterMoE BF16 on Hopper, training; arXiv
  2512.14080, Dao-AILab), Tutel (adaptive parallelism; arXiv 2206.03382, microsoft/tutel), CUTLASS grouped GEMM
  examples, TensorRT-LLM MoE plugins and trtllm-gen (SM100).

### 2.2 Routing, top-k and permutation

- **Fused gate softmax top-k (softmax scoring, `norm_topk_prob`)** — `layers/moe/topk.py` `fused_topk`. It uses either the sgl-kernel `topk_softmax` or the unified Triton router `kernels/ops/moe/moe_fused_gate` (JIT, `SGLANG_OPT_USE_TOPK_V2`, default True). It is already fused.
  - **Remaining lever:** fuse the tiny router GEMM (H×E) with top-k at decode M.
  - Prior art: SGLang `SGLANG_OPT_GATE_GEMV_MODE` (Inkling-only expert-per-block GEMV), vLLM `router/bf16x3_router_gemm_sm90.py`. Gain a few µs × L layers (*unverified*); the router must keep BF16/FP32 logits.
- **Biased grouped top-k / noaux_tc / sqrtsoftplus** — `topk.py` `biased_topk_jit_kernel_impl` with `sqrtsoftplus_log1p` (its comment names the V4.1 routing), and flashinfer `fused_topk_deepseek`. `SGLANG_OPT_USE_JIT_KERNEL_GROUPED_TOPK` is opt-in; its environ comment says "bit-exact on DeepSeek-V3.2 e2e and benchmarks at parity". Hash-routed layers use `layers/moe/hash_topk.py` (`SGLANG_OPT_USE_FUSED_HASH_TOPK`). **Applies:** biased or hash routing in config. Test: profile the top-k share first.
- **`moe_align_block_size` (sort and pad token→expert)** — `layers/moe/moe_runner/triton_utils/moe_align_block_size.py` (sgl-kernel op). It has a tiny-batch single-CTA fast path for bs=1 decode. Its padding was fused into the kernel in sglang#7437. vLLM has `fused_moe/moe_align_block_size.py` and `moe_permute_unpermute.py`. It is usually <5% of MoE time at decode (*my expectation, measure it*). Under CUDA graphs it runs on the captured max shape.
- **Combine / finalize fusion** — SGLang `SGLANG_ENABLE_MOE_DEFERRED_FINALIZE` (default True) and `SGLANG_MOE_DEFERRED_FINALIZE_MAX_TOKENS` (192). The comment says the "[M*top_k, hidden] HBM round trip pays only at small M". It is wired through `MoeDeferredFinalize.from_flashinfer` in `models/qwen2_moe.py`.
  - Whether it engages on the SM90 Triton path is *unverified* (likely not).
  - **Patch idea:** fold the top-k weighted sum, the shared-gate scale and the residual add into the down-GEMM epilogue. That is exact apart from summation order.

### 2.3 Shared experts

- **Fuse the shared expert into the routed grouped GEMM as expert E+1.** Its sigmoid gate becomes that slot's top-k weight (`_append_shared_to_topk_output`, `models/qwen2_moe.py`).
  - This requires `shared_expert_intermediate_size == moe_intermediate_size`: check both in config.json.
  - In v0.5.22, `Qwen2MoeSparseMoeBlock` only fuses on CUDA when the caller passes `enable_cuda_shared_expert_fusion=True`. `models/qwen3_next.py` does; **`models/qwen3_5.py` (the newer GDN-hybrid MoE layout) does not**, so on CUDA it is AITER-only there. Check what your model file passes.
  - The weight loader already maps `mlp.shared_expert.*` to `experts.{num_experts}` (`qwen3_5.py` ≈L2087).
  - Flags: `--disable-shared-experts-fusion`, `--enforce-shared-experts-fusion`.
  - **Gain:** saves one GEMM pair per layer (2 launches plus a weight read that would otherwise run unoverlapped). The only published number found is a V4 model on GB200 TP4 via trtllm-gen (TTFT −13 to −21%, P99 ITL −15 to −53% at QPS 1–8; cookbook). That route also requantized the shared expert to MXFP4, which would be forbidden here. The BF16 fusion is exact. Its gain on SM90 is *unverified*.
  - **Smallest test:** a one-line patch in the model file, then tune the `E=<E+1>,N=<N>` config, then check temp-0 output parity and an ITL A/B.
- **Shared expert on a second stream** — `Qwen2MoeSparseMoeBlock.forward_normal_dual_stream` runs only under CUDA-graph capture (`get_is_capture_mode()`). Eager prefill and extend run it serially. vLLM has `VLLM_DISABLE_SHARED_EXPERTS_STREAM` and `VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD` (256).
  - It applies to graph-captured decode today. For extend it is a patch candidate.
  - Gain: at best the shared-expert time (≈1/(k+1) of expert bytes at B=1, much less once D(B) is large).
- **Hash-routed checkpoints** (HashTopK) auto-disable fusion (cookbook); on SM90 an FP8 shared expert stays an FP8 MLP.

### 2.4 Small-batch decode (bandwidth-bound)

- **Reduce bytes, not FLOPs.** The levers that keep the output unchanged are:
  - (1) tuned configs, so the kernel reaches the bandwidth roofline (§2.1);
  - (2) shared-expert fusion (§2.3);
  - (3) more tokens sharing one expert read: co-batched extend and decode, or more lanes per step. MoE bytes rise sublinearly once D(B) approaches E (e.g. D≈222/256 at 64 tokens);
  - (4) no padded tokens routing to experts. SGLang masks padded CUDA-graph rows to expert −1 (`topk.py` `_mask_topk_ids_padded_region`).
  - Lossy levers that drop experts are forbidden (§4).
- **MoE in CUDA graphs.** The Triton runner, top-k and align are all capturable. Decode graph sizes come from `--cuda-graph-bs-decode` / `--cuda-graph-max-bs-decode`. Derive the list from lanes × (1 + draft tokens), so the real batch never pads up to a much larger captured bs: padding doesn't route, but it does pick a larger-M config.
  - The DeepGEMM masked layout exists for this case: the CPU doesn't know per-expert counts.
- **Persistent / megakernel decode.** No reusable SM90 megakernel exists for a GDN MoE with speculative verify: Mirage MPK's Hopper path is broken at its HEAD (#803, #804), its one GDN MoE attempt ran 3.7-4.4x slower than vLLM with CUDA graphs (Mirage #746, B200, author), and upstream DeepGEMM's Mega MoE is SM100-only. The staged path (host work between replays, PDL, one fused region per layer type, a persistent kernel per layer) is the serving-fusion skill; where the expert GEMMs are at the HBM floor (§1(c)), the MoE work to fuse is the router, top-k, align and combine.

### 2.5 Prefill and long extend

- **Chunk size vs MoE efficiency.** Compute-bound only above roughly T ≈ ridge·E/k tokens per forward (§1). Choose `--chunked-prefill-size` from the measured MoE time per token vs T curve (microbench T ∈ {512..16k}), not from a default.
- **Chunked / streamed MoE inside one forward.** SGLang's Triton path does not chunk internally. Its intermediate cache is T·k·2N elements (BF16, e.g. 16k·8·1024·2 B ≈ 268 MB). vLLM main no longer has a `VLLM_FUSED_MOE_CHUNK_SIZE` env (absent in `vllm/envs.py` at 1ab4476). Only consider this if activation memory limits the chunk size.
- **Prefill CUDA graphs** — `--cuda-graph-backend-prefill` and `--cuda-graph-max-bs-prefill`. The V4 hook sets the prefill graph `max_seq_len` to 16384 (`arg_groups/deepseek_v4_hook.py`).

### 2.6 Parallelism (moot at EP=1, TP=1, one GPU)

**Mostly moot:** `--ep-size`, `--moe-a2a-backend` (`deepep`, `deepep_v2`, `mooncake`, `nixl`, `mori`, `pplx`, `flashinfer`, `megamoe`), DeepEP normal/low-latency (`--deepep-mode`), EPLB (`--enable-eplb`, `--ep-num-redundant-experts`, `--init-expert-location`), Waterfill (`--enable-waterfill`, needs EP ≥2), DWDP (`layers/moe/dwdp`, NVLink peers), two-batch overlap (`--enable-two-batch-overlap`, `--tbo-token-distribution-threshold`), single-batch overlap, and vLLM `--enable-expert-parallel` / `--enable-eplb` / `--enable-dbo`.
- They balance experts across ranks or hide all-to-all: with one rank there is nothing to hide or rebalance, and imbalance only affects tile occupancy, not bytes.
- The DeepSeek-V3 report (arXiv 2412.19437 §3.4) is the multi-node reference design (EP32 prefill, EP320 decode, two overlapped micro-batches). **What carries over to one GPU:** the shared expert treated as routed (§2.3), and decode MoE being memory-bound with ≤256 tokens per expert.
- Separately, SGLang's V4 hook rejects two-batch overlap (`deepseek_v4_hook.py`).
- Repos (all multi-GPU): DeepEP, DeepSeek EPLB, Lina (ATC'23), ExFlow (arXiv 2401.08383).

### 2.7 Speculative decoding × MoE

- **The cost.** Verify runs lanes × (draft+1) tokens through every MoE layer. Compare D(lanes·(d+1)) with D(lanes) for the accept-length × the tokens: e.g. E=256, k=8: 16 lanes × 4 tokens touch D=222 experts vs 102 for plain decode (≈2.2× the bytes); at 4 lanes D(16)=102 vs D(4)=30.5 (≈3.3×).
  - Correlation inside a request lowers this; measure D with the recorder in TARGET_VERIFY.
- **The paper.** MoESD (arXiv 2505.19645, NeurIPS 2025) finds that speculation helps MoE *most* at moderate batch, once all experts are already active, because extra draft tokens then add no expert loads. It reports a peak of 2.29× on a 57B-A14B MoE. Below that batch, each draft token adds expert reads.
- **So re-derive the number of draft tokens per lane count** from the measured D(lanes×(d+1)) and the acceptance length, rather than copying the reference `--speculative-num-draft-tokens`.
- An NEXTN/MTP draft layer can itself be an MoE layer (read `mtp_num_hidden_layers` and the draft's layer type), costing one more layer of expert reads per draft step.
- SGLang `--speculative-moe-runner-backend` and `--speculative-moe-a2a-backend` (`arg_groups/fields/spec.py`) let the draft use a different runner. The V4 family accepts only DSpark speculation (`deepseek_v4_hook.py`).
- A dense model: the cost is the dense verify GEMMs, not expert reads (serving-speculative-decoding).

### 2.8 Expert offloading to host or SSD

- **Why it rarely pays when the model fits.** Compare the host link (`machine`; PCIe Gen5 x16 is ≈64 GB/s per direction by spec) with HBM: about 75× slower on an H200-class part. e.g. a 2.3 GB B=1 expert set takes about 35 ms over PCIe vs 0.47 ms from HBM. **If the model fits device memory with room for KV, do not offload it.**
- **Where the experts do not fit (§1) it is forced.** The options in v0.5.22:
  - **KTransformers CPU experts** — `layers/moe/kt_ep_wrapper.py`; `--kt-weight-path`, `--kt-method` (default `AMXINT4`, which would be forbidden: INT4 CPU weights below the checkpoint's expert format; whether a native MXFP4/BF16 method exists is *unverified*), `--kt-num-gpu-experts`, `--kt-cpuinfer`, `--kt-threadpool-count`, `--kt-max-deferred-experts-per-token` (deferring experts changes the math; check that it is exact before use).
    - KTransformers: SOSP'25, prefill 4.62–19.74× over its baselines; LMSYS blog 2025-10-22: decode up to ~4×.
  - **`--load-format expert_pack`** — an SSD expert pack with a VRAM cache (`layers/moe/expert_pack.py`, `arg_groups/expert_pack_hook.py`, `SGLANG_EXPERT_PACK_PATH`). It is validated only for MXFP4 V4-Flash-0731 and K3 checkpoints, requires TP/DP/EP=1, and **requires CUDA graphs disabled**. Whether it works for your checkpoint is *unverified*. (the checkpoint's own expert precision, not below the task's)
  - **Layer offload** — `--cpu-offload-gb`, `--offload-group-size`, `--offload-num-in-group`, `--offload-prefetch-step`, `--offload-mode`: it streams whole layers, the worst case for MoE.
  - **Compute-at-CPU beats transfer** for decode-size batches: Fiddler (arXiv 2402.07033; 8.2× / 10.1× vs Mixtral-offloading on RTX 6000 / L4) and MoE-Lightning (arXiv 2411.11217; up to 10.3× on a T4, CGOPipe), both on low-memory GPUs.
  - Even with high prefix reuse the routed set per turn is dynamic. Cache hot experts in HBM using the recorder's `stat` counts. That is legal, because which experts reside on the GPU does not change outputs.

### 2.9 Order to try them, by shape

Order by expected payoff ÷ cost. Each step is gated on the §1 profile showing that MoE binds.
- **A BF16 MoE that fits one GPU:**
  1. Profile achieved MoE bandwidth vs a copy kernel (§1(c)); earlier engagements found 92-97% of HBM (§3).
  2. Only if it is well below: confirm the "default MoE kernel config" log line, then tune `E,N` for your device name at your real M values.
  3. Shared-expert fusion patch, then retune for E+1.
  4. Re-derive the MTP draft-token count from the measured D(lanes·(d+1)).
  5. Co-schedule short extends with decode so they share expert reads.
  6. A/B `triton_kernel` and `flashinfer_cutlass`.
  7. BF16 DeepGEMM masked grouped GEMM patch.
  8. Router GEMM + top-k fusion and an epilogue-finalize patch.
- **A dense model:** this page does not apply.
- **FP4 experts beyond device memory:**
  1. Resolve the fit (§1): host-resident experts or more GPUs.
  2. Choose a W4A16 runner (`marlin`, `humming` or `flashinfer_mxfp4`) by microbench at M = lanes×(draft block). (the checkpoint's own expert precision, not below the task's)
  3. Fuse the biased/hash top-k.
  4. Cache hot experts in HBM using recorder stats.

## 3. Measured in earlier engagements (dev)

Dev measurements on other tasks (run records under `runs/`): a reason to look, not a number to expect:
- **Tuned Triton MoE configs were 1.4-1.9x faster in isolation and flat end to end, in three engagements on a BF16
  fine-grained MoE:** decode MoE already ran at 92-97% of HBM bandwidth with the default config. So §2.1's first item is
  cheap but may not move income; check §1(c) before spending GPU time on the tuner. What can still move income is fewer
  bytes per token: shared-expert fusion (§2.3), more tokens per expert read (§2.4), and the draft depth (§2.7).
- **Deeper NEXTN cost state slots before it cost expert bytes** on a GDN-hybrid MoE: depth 5-6 shrank the state pool
  e.g. from 216 to 176 slots; after the verify scratch was freed (ReplaySSM), depth 7-8 accepted 5.0 tokens for +3%.
- **Chunk size on a larger MoE hybrid (2 GPUs):** 8192-token chunks beat 2048 and 4096 by about 2x, from MoE GEMM
  efficiency at larger T (§2.5): measure the curve rather than keeping a small chunk for latency.

## 4. Forbidden

- **Lowering expert or linear weight precision** below what the checkpoint ships is forbidden. That rules out:
  - for BF16 experts: FP8 (`fp8_w8a8`, `--quantization fp8`, `hpc_ops`, `cutlass` FP8, `deep_gemm` FP8), INT8, INT4/AWQ/GPTQ/Marlin-INT4, MXFP4/NVFP4, or KTransformers `AMXINT4` CPU experts; BF16 weights stay BF16. All forbidden.
  - FP4 or INT4 for a checkpoint's FP8 parts (linears, a shared expert); forbidden.
  - requantizing an FP8 shared expert to MXFP4 (the cookbook's Blackwell fusion recipe). All forbidden.
- **Lowering activation precision** below the checkpoint's scheme is forbidden: FP8 activations on a BF16 checkpoint, W4A4 / `--enable-w4a4-mxfp4-megamoe`, `--flashinfer-a2a-dispatch-type nvfp4`/`mxfp8`, and `--deepep-dispatcher-output-dtype` lower than the checkpoint. W4A8 on MXFP4 experts is forbidden unless the checkpoint's own inference feeds the experts FP8 activations (§2.1).
- **Lossy routing is forbidden:** expert skipping or pruning, dynamic or adaptive top-k reduction, top-p routing, token dropping or capacity factors, merging experts, approximate or predicted routing that replaces the real router (as in Pre-gated MoE-style prediction used to *skip* experts), using a cheaper model's router, and deferring routed experts if that changes the sum. Predicting experts for *prefetch only* is fine.
- **Load-balancing or simulation knobs that change routing in serving are forbidden:** `SGLANG_SIMULATE_UNIFORM_EXPERTS`, `SGLANG_SIMULATE_ROUND_ROBIN_EXPERTS`, and the "fake" `--ep-dispatch-algorithm`. They exist for benchmarking only.

**Could not verify:** datasheet peak FLOPs (used only to locate the ridge; prefer `roofline`); gains of BF16 DeepGEMM, `triton_kernel` and shared-expert fusion on SM90; Mega MoE with one rank; expert_pack and kt-kernel on FP4-expert checkpoints; how a ~510 GB checkpoint splits between Engram tables and experts.
