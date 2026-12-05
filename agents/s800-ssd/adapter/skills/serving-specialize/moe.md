# MoE on one GPU: where the time goes, and what this model and traffic allow

Part of the serving-specialize skill ([SKILL.md](SKILL.md)); the buildable cards are in `techniques.md`, the MoE
kernels themselves (tuned Triton tables, routing and combine kernels, grouped GEMM backends) in serving-kernels, the
fusion of the MoE front in serving-fusion. Code facts are from SGLang v0.5.22 (`baa9bef`; paths relative to
`python/sglang/srt/`). "e.g." numbers show the arithmetic; redo it with your config.

**Does this page apply?** From config.json: routed experts E (`num_experts`, `n_routed_experts`), top-k
(`num_experts_per_tok`), `moe_intermediate_size` I, `hidden_size` H, which layers are MoE (`first_k_dense_replace`,
`mlp_only_layers`, `decoder_sparse_step`), shared experts and their size, the scoring and top-k method, and each
part's format (BF16, FP8 blocks, FP4 experts). `scripts/layer_cost.py config.json --batch B --draft D` prints the
routed, shared and router rows; with `--weights DIR` the checkpoint's real bytes per component. A dense model: only
section 4's last line applies.

## 1. Where an MoE step's time goes

- **Expert bytes.** One expert is 3·H·I parameters times the expert format's bytes: e.g. BF16 3·2048·512·2 B = 6.3 MB;
  an MXFP4 expert is 0.5 B plus 1/32 B of scale per parameter (the checkpoint's own format, never lowered below the
  task's), e.g. 3·5120·2304 parameters is about 18.8 MB.
- **Distinct experts a forward reads.** T rows with top-k of E touch `D(T) = E·(1-(1-k/E)^T)` under uniform routing:
  e.g. E=256, k=8: D(1)=8, D(4)=30.5, D(16)=102, D(64)=222, D(128)=252. Routing correlates (one request's draft rows,
  one turn's tokens), so the real union is smaller: `scripts/expert_skew.py` measures it from the stat recorder.
- **Decode is weight-read-bound.** Bytes per step are about MoE layers x (D(T) + shared) x expert bytes, plus the
  dense parts; divide by the read bandwidth `roofline` measured, not the datasheet. While D(T) is far below E, MoE
  bytes grow almost linearly with rows, so per-token MoE cost barely falls with batch, unlike a dense model; near E
  extra rows are almost free.
- **Compute-bound only at large T.** Each expert sees m = T·k/E rows; a BF16 GEMM does about m FLOP per weight byte,
  so the MoE stays bandwidth-bound until T is near (E/k) x ridge (dense rate over bandwidth, both from `roofline`),
  thousands of rows. Most agentic extends are shorter, so an extend's MoE is also weight-read-bound.
- **Fit check before anything else.** Routed experts = MoE layers x E x expert bytes; add the rest (`layer_cost.py
  --weights`) and compare with device memory (`machine`) less the KV the load needs. If it does not fit at TP=1,
  the experts go to host memory (section 5) or the task brings more GPUs. Settle this before kernel work.
- **Is MoE what binds?** `scripts/layer_share.py TRACE --cost cost.json` prints the MoE experts' ms per decode step
  beside their byte floor. At the floor (records: `explore examples --signal kernel.moe_experts`), only fewer bytes
  per step help: shared-expert fusion, more rows per expert read, the draft depth that fits the
  union. Well above it, the kernel table is the lever (serving-kernels).

## 2. Kernels, briefly (serving-kernels owns them)

- **Triton fused MoE** is the BF16 default on SM90 (`create_moe_runner` in layers/quantization/unquant.py). Its tile
  table is looked up by `E=,N=,device_name=` (and dtype, block shape) under the Triton version
  (`get_config_file_name`, `try_get_optimal_moe_config` in layers/moe/moe_runner/triton_utils/fused_moe_triton_config.py;
  `SGLANG_MOE_CONFIG_DIR`); no match logs "Using default MoE kernel config". The tuner
  benchmark/kernels/fused_moe_triton/tuning_fused_moe_triton.py defaults `--tp-size` to 2: pass 1 on one GPU.
  Shared-expert fusion makes it E+1. Tune at the rungs the traffic runs (techniques.md "One shape ladder").
- **Other runners** (`--moe-runner-backend`, choices in arg_groups/choices.py): `triton_kernel`, `flashinfer_cutlass`;
  the DeepGEMM runner is FP8-only; DeepGEMM's BF16 masked grouped GEMM (`m_grouped_bf16_gemm_nt_masked`) is not wired
  into the unquantised runner: a patch, microbenchmark it at M = the served batch first. Mega MoE (`--moe-a2a-backend megamoe`,
  layers/moe/mega_moe_sm90.py) is FP8 and built for expert parallelism.
- **FP4-expert checkpoints on SM90**: W4A16 runners `marlin`, `humming` (`SGLANG_HUMMING_MOE_GEMM_TYPE`) and
  `flashinfer_mxfp4` keep the checkpoint's FP4 weights. `--flashinfer-mxfp4-moe-precision fp8` (W4A8) is allowed only
  if the checkpoint's own inference feeds its experts FP8 activations: read its reference inference code and record
  it with `explore fact ... --from <path:line>` (operator rule, 2026-11-05). `SGLANG_DSV4_FP4_DEQUANT=1` upcasts to FP8:
  allowed, double the bytes.

## 3. Routing, shared experts, combine

- **Top-k.** Softmax top-k is already fused (`fused_topk` in layers/moe/topk.py; the Triton router
  `kernels/ops/moe/moe_fused_gate.py` under `SGLANG_OPT_USE_TOPK_V2`). Biased grouped top-k (`biased_topk_jit_kernel_impl`,
  `sqrtsoftplus_log1p`) and `SGLANG_OPT_USE_JIT_KERNEL_GROUPED_TOPK` (opt-in); hash-routed layers
  (layers/moe/hash_topk.py, `SGLANG_OPT_USE_FUSED_HASH_TOPK`). The router must keep its BF16 or FP32 logits.
- **Padding rows** of a captured graph are masked to expert -1 (`_mask_topk_ids_padded_region`, topk.py): they route
  nowhere but still select the larger-M tile.
- **Shared expert as expert E+1** (techniques.md): `can_fuse_shared_expert` requires
  `shared_expert_intermediate_size == moe_intermediate_size`; on CUDA only model files that pass
  `enable_cuda_shared_expert_fusion=True` fuse (grep which). Otherwise `forward_normal_dual_stream` runs the shared
  expert on a second stream, but only under graph capture (`get_is_capture_mode()`); eager extend runs it serially.
  The only published gain found used a Blackwell path that also requantised the shared expert (forbidden here); the
  BF16 fusion is exact apart from summation order.
- **Combine.** `SGLANG_ENABLE_MOE_DEFERRED_FINALIZE` with `SGLANG_MOE_DEFERRED_FINALIZE_MAX_TOKENS` defers the weighted
  sum on the flashinfer path; whether it engages on the SM90 Triton path is unverified. Folding the top-k sum, shared
  gate and residual add into the down GEMM's epilogue is a patch (exact up to summation order).

## 4. Batch and speculation on an MoE

- **Rows share expert reads.** Verify runs `B x V` rows (`V = 1 + steps = --speculative-num-draft-tokens`) through every MoE layer: e.g. E=256, k=8, 16 requests x 4
  rows touch D=222 experts against 102 for plain decode (about 2.2x the bytes), at 4 requests 102 against 30.5 (3.3x),
  under uniform routing. MoESD finds speculation helps an MoE most at moderate batch, once most experts are active
  anyway. So re-derive the draft-token count per load (c=N) from the measured union (expert_skew.py) and the accept
  length, not from the reference launch (techniques.md "Rows per step and draft depth").
- **Short extends with decode.** An extend in its own forward reads its experts again; inside the decode forward it
  adds rows to reads already paid. `--enable-mixed-chunk` does this, but its outputs can be batch-dependent and it
  drops the hybrid state's tracking fields (the records' failures.md W1): parity at batch 1 and full batch first.
- **A draft layer that is itself MoE** adds a layer of expert reads per draft step; `--speculative-moe-runner-backend`
  lets the draft use another runner.
- A dense model: the verify cost is its dense GEMMs (serving-speculative-decoding).

## 5. Experts in host memory

- **Rarely pays when the model fits.** The host link is tens of times slower than HBM (`machine` measures both):
  e.g. a 2.3 GB batch-1 expert set takes about 35 ms over a 64 GB/s link against under 1 ms from HBM.
- **Forced when it does not fit** (techniques.md "Hot experts in device memory"): KTransformers CPU experts
  (layers/moe/kt_ep_wrapper.py; `--kt-method` defaults to `AMXINT4`, forbidden below a BF16 or FP8 checkpoint's
  format), `--load-format expert_pack` (an SSD pack with a device cache; CUDA graphs off; validated for few
  checkpoints), `--cpu-offload-gb` (whole layers: the worst case). Computing a missed expert on the CPU beats copying
  it at decode batch sizes (Fiddler; MoE-Lightning for throughput on small GPUs). Keep the hot set on the device from
  the recorder's counts, fitted on one traffic run and judged on another.

## 6. Parallelism: moot on one GPU

`--ep-size`, `--moe-a2a-backend` (DeepEP and others), EPLB (`--enable-eplb`), two-batch overlap: they balance
experts across ranks or hide all-to-all. With one rank there is nothing to hide; imbalance affects tile occupancy,
not bytes. What carries over from the multi-node designs: the shared expert treated as routed, and decode MoE being
memory-bound at a few hundred rows per expert.

**On more than one GPU it is not moot.** Expert parallelism then pays a dispatch and a combine across the GPU link at
every MoE layer, and each rank waits for the busiest; tensor parallelism pays all-reduces instead, and replicas pay
neither but hold every expert on each GPU. Which wins is decided by three readings, not by the model's size alone: the
GPU links (`roofline` prints them on more than one GPU: the link, peer access and a timed copy), the pool one replica
gets after the whole weights (its boot log), and the routing skew per rank (`scripts/expert_skew.py` on the recorder's
counts gives the tokens per expert; summed over each rank's experts, the busiest rank's tokens over the mean). The pattern and the measurement for each layout are serving-engagement's
"Parallel layout across GPUs" (techniques.md); the layout is screened in the config sprint before the memory levers.

## Forbidden

- Expert or linear weights below the checkpoint's format (FP8, INT8, INT4, FP4 of BF16 experts; FP4 of FP8 parts;
  requantising an FP8 shared expert), and KTransformers `AMXINT4` CPU experts for such checkpoints.
- Activations below the checkpoint's scheme: FP8 activations on a BF16 checkpoint, W4A4
  (`--enable-w4a4-mxfp4-megamoe`, forbidden), lower dispatch dtypes; W4A8 unless the checkpoint's own inference does it (section 2).
- Lossy routing: skipping, pruning or merging experts, reduced or adaptive top-k, token dropping, capacity factors, a
  predicted router in place of the real one, deferring experts in a way that changes the sum. Predicting experts only
  to prefetch them is fine.
- Routing simulation knobs in serving: `SGLANG_SIMULATE_UNIFORM_EXPERTS`, `SGLANG_SIMULATE_ROUND_ROBIN_EXPERTS`, the
  fake `--ep-dispatch-algorithm`.

**Unverified:** gains of BF16 DeepGEMM, `triton_kernel` and shared-expert fusion on SM90; Mega MoE with one rank;
expert_pack and the CPU-expert path on FP4-expert checkpoints.
