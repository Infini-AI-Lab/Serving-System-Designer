# serving-kernels: reference cards

Each entry is one kernel-level mechanism at the model's served precision, a reference looked up when a measurement
matches it, not the space of kernel designs: a kernel no entry holds is as valid. Look entries up by the loss your profile
names: `techniques --signal kernel.attention`, `techniques --skill serving-kernels`. Price one before building it
(SKILL.md, "Price it before you write it"): `skills/serving-kernels/scripts/kernel_rank.py` gives the family's share of
the step, `skills/serving-kernels/scripts/kernel_roofline.py` its floor at the served shape. Every bound below is a
ceiling from the profile, not an expected gain. Paths are under `/ref/sglang/python/sglang/srt/`, except `kernels/...`
(under `/ref/sglang/python/sglang/`) and `benchmark/...` (the repository root). Neighbouring catalogs own these, so they are not repeated here: shared-prefix (cascade) attention, the
fused-MoE tile table and router fusion (serving-specialize); norm, rope, quant and residual fusion, persistent and
megakernels (serving-fusion); ReplaySSM verify state (serving-specialize, serving-speculative-decoding).

## Split-KV decode attention and its split count
- signals: kernel.attention, ncu.occupancy, map.decode, hw.decode_hbm, run.decode_p10
- stage: decode
- mechanism: A decode attention kernel that parallelises only over (request, KV head) launches batch x kv_heads CTAs; at small batch and long context that is fewer than the SMs, so KV is read at a fraction of the sustained bandwidth. Splitting each request's KV range over several CTAs and merging the partial results exactly with their log-sum-exp (flash-decoding) fills the machine. FA3 sizes the splits itself when `num_splits` is 0; the Triton backend takes `--triton-attention-num-kv-splits` as its maximum (`get_num_kv_splits`); FlashInfer plans splits per batch (`fixed_split_size`). Under CUDA graphs the plan must come from device-side lengths, not from the capture-time lengths.
- where: `refs grep "num_kv_splits|decode_num_splits|fixed_split_size" --repos sglang,vllm,flashinfer`; layers/attention/flashattention_backend.py (`num_splits`), layers/attention/triton_backend.py (`get_num_kv_splits`), kernels/ops/attention/decode_attention.py, kernels/ops/attention/metadata.py (`get_num_kv_splits_triton`)
- measure: `roofline kernel --ncu` on the decode attention kernel at the served batch and context: DRAM GB/s against `roofline`'s sustained read, grid size against the SM count; `kernel_roofline.py attn-decode ... --us` gives the same ratio from a trace's us/call.
- bound: (attention share of the decode step) x (1 - achieved / sustained bandwidth), at the batches `roofline run` shows; a long-context lane at batch 1-4 is where it is largest.
- fails: at the served batch the grid already fills the SMs (more splits only add a merge pass); the split count that varies with batch size changes the reduction order, so greedy output at batch 1 and in a full batch can differ (the records' failures.md W1): a fixed split size, not a fixed count, keeps it batch-invariant; a plan baked at capture time is wrong for other lengths.
- sources: https://pytorch.org/blog/flash-decoding/ ; https://arxiv.org/abs/2501.01005 ; https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/

```bash
# floor of one decode attention call at the served shape, against the trace's us/call (machine.json gives the ceilings)
python3 skills/serving-kernels/scripts/kernel_roofline.py attn-decode --batch 4 --ctx 90000 \
  --q-heads 32 --kv-heads 4 --head-dim 128 --kv-dtype bf16 --us 410 --calls 12
```

## GQA head packing in decode attention
- signals: kernel.attention, hw.decode_hbm, ncu.tensor_pipe, map.decode
- stage: decode
- mechanism: With G query heads per KV head, a kernel that loads each KV tile once and computes all G heads from it, folding the heads into the MMA's row dimension, reads KV once per KV head and runs on tensor cores; a kernel that walks query heads separately re-reads each tile G times (from L2 at best) and runs on CUDA-core FMAs. FA3 decides `pack_gqa` itself; FlashInfer's decode takes the tensor-core path when the group is at least 4 or the KV is FP8 (`should_use_tensor_core`, override `SGLANG_FLASHINFER_USE_TENSOR_CORE`); TRT-LLM's XQA kernel is the same idea for MQA/GQA.
- where: `refs grep "pack_gqa|should_use_tensor_core|use_tensor_cores" --repos sglang,flashinfer,flashattention`; layers/attention/flashinfer_backend.py (`should_use_tensor_core`), kernels/ops/attention/flash_attention_v3.py (`pack_gqa`)
- measure: ncu's DRAM bytes read by the decode attention kernel against `kernel_roofline.py attn-decode` bytes for the same call; a ratio near G (or L2 hit rate far above zero with long context) says KV is read per query head.
- bound: (attention share of the decode step) x (1 - floor / measured time of the kernel).
- fails: G = 1 (multi-head attention: nothing to pack); short contexts whose KV stays in L2; the packed path is a different tiling, so check greedy parity; a backend switch that gains here can lose speculative or page-size support (SKILL.md, the attention table).
- sources: https://arxiv.org/abs/2407.08608 ; https://arxiv.org/abs/2501.01005 ; https://nvidia.github.io/TensorRT-LLM/latest/legacy/advanced/gpt-attention.html

## Work-centric decode attention for ragged batches
- signals: kernel.attention, ncu.occupancy, run.decode_p10, map.decode
- stage: decode
- mechanism: Agentic batches mix a main stream at 100k tokens with subagents at a few thousand. Splits sized per request leave a tail in which the longest request's CTAs run alone. A persistent grid of one CTA per SM, each taking an equal share of the batch's total (request, KV block) work and merging partial softmax states across CTA boundaries (Lean Attention, Stream-K applied to attention), finishes when the total KV is read, whatever the length mix. 0.5.22's Triton backend carries such a kernel (`enable_lean_attention`, `lean_capture_policy`), validated and enabled on ROCm only: CUDA runs the standard kernel, so this is a port (block sizes for SM90, the fixed persistent grid under graph capture).
- where: `refs grep "lean_decode|_lean_capture_policy|enable_lean_attention" --repos sglang`; layers/attention/triton_backend.py (`_lean_decode_seqlen_gate`), kernels/ops/attention/decode_attention.py (Lean section); FlashInfer's load-balanced decode scheduler is the CUDA reference
- measure: the batch's length mix from the step log or `explore map` (max context over mean context per decode step), and the decode attention time per step against the total KV bytes / sustained bandwidth; the script below gives the tail a fixed split leaves.
- bound: (attention share of the decode step) x (1 - (total KV bytes / sustained bandwidth) / measured attention time).
- fails: lengths in one batch are similar; the backend in use already balances (FlashInfer plans across requests): measure it first; cross-CTA merging with atomics or locks makes the reduction order run-dependent: keep a deterministic merge or prove parity on the probe set.
- sources: https://arxiv.org/abs/2405.10480 ; https://arxiv.org/abs/2301.03598 ; https://arxiv.org/abs/2501.01005

```python
# tail of a per-request fixed-split decode on a ragged batch, against a perfectly balanced one (work in KV blocks)
import math
ctx, sms, splits, blk = [100000, 3000, 3000, 2500, 2000, 1500], 132, 8, 256   # FILL: the batch's lengths, SM count
kv_heads = 4
work = [math.ceil(c / blk / splits) for c in ctx for _ in range(splits * kv_heads)]   # blocks per CTA
loads = [0] * sms
for w in sorted(work, reverse=True):
    loads[loads.index(min(loads))] += w
print(f"fixed splits: {max(loads)} blocks on the busiest SM; balanced: {math.ceil(sum(work) / sms)}; "
      f"tail factor {max(loads) / math.ceil(sum(work) / sms):.2f}")
```

## Verify-width attention for speculative decoding
- signals: kernel.attention, kernel.spec, log.accept_len, map.decode
- stage: decode
- mechanism: A verify step runs attention for `batch x V` query rows (`V = steps + 1 = --speculative-num-draft-tokens`) against each request's KV, with a causal or tree mask. A kernel that keeps all of a request's verify rows in one tile reads the KV once, costing about one decode attention; a kernel built for prefill or that loops per row reads it per row, and at long context its grid is again too small. 0.5.22 ships a split-KV verify kernel (`verify_splitkv_fwd`) gated to one AMD architecture; on CUDA the verify goes through the extend path. Porting it, or a split-KV verify built on FA3's or FlashInfer's decode, is the build.
- where: `refs grep "verify_splitkv|target_verify|custom_mask" --repos sglang,vllm`; kernels/ops/attention/verify_splitkv.py, layers/attention/triton_backend.py (`verify_splitkv_fwd`), benchmark/kernels/verify_splitkv_triton/bench_verify_splitkv.py
- measure: in a trace of a speculative run, the attention time of a verify step against a plain decode step at the same batch and context; a ratio near V (`steps + 1`) means KV is read per row. `kernel_roofline.py attn-decode --q-len K` gives the floor at verify width.
- bound: (attention share of the verify step) x (1 - 1 / that ratio), times the verify step's share of map.decode.
- fails: the backend in use already reads KV once per request (the ratio is near 1); the mask must match the stock tree exactly or acceptance changes; the AMD kernel's tile hints do not carry to SM90: retune and re-check parity.
- sources: https://arxiv.org/abs/2305.09781 ; https://pytorch.org/blog/flash-decoding/ ; https://docs.sglang.io/advanced_features/attention_backend.html

## Extend attention over a deep cached prefix, by backend per phase
- signals: map.cold_prefill, kernel.attention, hw.prefill_tensor, step.prefill_ms, run.ttft_p90
- stage: prefill
- mechanism: Multi-turn traffic prefills a short suffix over a long cached prefix, and first turns prefill long prompts: attention costs 4 x q_heads x head_dim x new x (prefix + new/2) FLOPs, compute-bound once a chunk holds a few hundred tokens. A warp-specialised kernel that overlaps the matmuls with softmax and TMA loads (FA3 on SM90, FA4 on SM100) reaches a larger share of the tensor pipe than one written for the previous generation. `--prefill-attention-backend` and `--decode-attention-backend` choose per phase, so the prefill kernel can change without losing the decode kernel's speculative or page-size support.
- where: `refs grep "prefill_attention_backend|forward_extend" --repos sglang`; layers/attention/flashattention_backend.py (`forward_extend`), flashinfer_backend.py, triton_backend.py, trtllm_mha_backend.py; arg_groups/attention_hook.py (what each backend needs)
- measure: `kernel_roofline.py attn-prefill --tokens T --prefix P ... --us` for the trace's extend attention call: TFLOP/s against the measured BF16 rate; `roofline kernel --ncu` for ncu.tensor_pipe. Then one paired single-request run per backend with the same prompts.
- bound: (attention share of prefill GPU time) x (1 - utilisation now / utilisation of the best backend at this shape), times map.cold_prefill's share of request time.
- fails: GEMMs or MoE dominate prefill at the served prompt lengths; a backend that lacks the page size, head dim or speculative mode silently falls back (the boot log says so); with an fp8 KV cache in the reference launch, FA3 casts Q to the KV dtype: accepted as shipped (operator ruling), and the exact alternative is the next entry; outputs differ by accumulation order: diff greedy output on a frozen prompt set.
- sources: https://arxiv.org/abs/2407.08608 ; https://arxiv.org/abs/2603.05451 ; https://docs.sglang.io/advanced_features/attention_backend.html

## Exact extend attention over an fp8 KV cache: dequantise, then a BF16 kernel
- signals: map.cold_prefill, hw.prefill_tensor, kernel.attention, step.prefill_ms, hw.prefill_hbm
- stage: prefill
- mechanism: Only where the reference launch itself stores KV as fp8. The stock FA3 extend casts Q to the KV dtype and runs fp8 MMAs with descales (accepted as shipped). The exact alternative dequantises the KV pages one extend reads into a BF16 scratch with the layer's `k_scale`/`v_scale`, then runs BF16 varlen attention with Q unrounded: the same stored KV values, the kernel at its BF16 rate, one layer's scratch reused across layers. serving-plan's designs.md (family K5) records two earlier builds of it.
- where: `refs grep "k_descale|kv_cache_dtype|dequant" --repos sglang,flashattention`; layers/attention/flashattention_backend.py (`q = q.to(self.kv_cache_dtype)`, `k_descale`); layers/attention/flashinfer_backend.py (`prefill_uses_dequant_workspace`: the FP4 workspace pattern to copy)
- measure: the extend attention kernel's TFLOP/s against the BF16 rate at long prefixes (`kernel_roofline.py attn-prefill --kv-dtype fp8 --us`); the dequant cost is prefix x kv_heads x head_dim x 2 x (1 read + 2 write + 2 read) bytes per layer at the sustained bandwidth.
- bound: (extend attention share of prefill time) x (1 - (t_bf16_attention + t_dequant) / t_now), times map.cold_prefill.
- fails: the reference runs BF16 KV (nothing to do: an fp8 KV cache it does not use is forbidden); scratch for a very long prefix (size it per layer, not per model); short extends where dequant costs more than it saves; outputs differ from stock FA3 (Q is no longer rounded), so check against the reference outputs, not bit equality with stock.
- sources: https://arxiv.org/abs/2407.08608 ; https://github.com/Dao-AILab/flash-attention

## Mixed prefill and decode attention in one kernel
- signals: run.decode_p10, step.prefill_ms, kernel.attention, map.decode
- stage: decode
- mechanism: When chunked prefill rides in decode steps (`--enable-mixed-chunk`), the step runs a compute-bound prefill attention and a bandwidth-bound decode attention one after the other. A kernel that schedules CTAs of both onto each SM at once (POD-Attention) overlaps them, so the decode rows wait less behind the chunk. 0.5.22 has no such path for these backends: it is a build on FlashInfer's or FA3's two kernels.
- where: `refs grep "POD|pod_with_paged|mixed_chunk" --repos flashinfer,sglang,vllm`; managers/schedule_batch.py and layers/attention/flashinfer_backend.py (where mixed batches reach attention)
- measure: in a trace of mixed steps, the prefill-attention and decode-attention kernel times of one step; overlap can return at most the smaller of the two.
- bound: min(t_prefill_attention, t_decode_attention) / step time, times the share of decode steps that are mixed.
- fails: mixed chunking off, so no step is mixed; mixed chunking can make greedy outputs batch-dependent (the records' failures.md W1): run the behaviour tests on a loaded server; attention is a small part of a mixed step when GEMMs dominate.
- sources: https://arxiv.org/abs/2410.18038 ; https://arxiv.org/abs/2501.01005

## KV page size and layout for the attention kernels
- signals: kernel.attention, kernel.kv_metadata, run.cache_hit, map.thrash
- stage: decode
- mechanism: With a page of one token every KV token is its own index: prefix reuse at token granularity, but the kernel gathers token by token through the index array and the per-step metadata grows with total tokens. Pages of 16-128 tokens let the kernel move contiguous tiles (TMA, `cp.async`) and shrink the indices by the page size; some kernels need a native size (TRT-LLM MHA 16/32/64, FA4 non-MLA 128 on SM100, HPC-Ops 64). The cost is reuse: a prefix matches only whole pages, so each turn re-prefills up to page - 1 cached tokens.
- where: `refs grep "page_size" --repos sglang --glob '*attention*'`; arg_groups/attention_hook.py (`trtllm_mha` checks), arg_groups/overrides.py (`_fa4_page_constraint`), layers/attention/flashattention_backend.py (`self.page_size`)
- measure: decode attention and kernel.kv_metadata time per step at page 1 against page P on the same prompts (a paired single-request run); lost reuse is about (P - 1) / 2 tokens a turn x turns (`workload.py`).
- bound: (attention + metadata share of the decode step) x (1 - t_P / t_1), minus (P - 1) / 2 x turns x prefill cost per token.
- fails: the backend already loads page-1 KV at its floor (`kernel_roofline.py`); a hybrid model's state checkpoints and the host tier have their own page rules; changing the page size is a cache change: run `echo-check` and the behaviour tests.
- sources: https://arxiv.org/abs/2309.06180 ; https://docs.sglang.io/advanced_features/attention_backend.html

```bash
grep -n "page_size\|is_sm90" /ref/sglang/python/sglang/srt/arg_groups/attention_hook.py | head -20
grep -n "def _fa4_page_constraint" -A24 /ref/sglang/python/sglang/srt/arg_groups/overrides.py | grep -n "page_size"
```

## Small-M dense GEMM: GEMV, split-K and the backend per shape
- signals: kernel.gemm_bf16, hw.decode_hbm, map.decode, kernel.gemm_other, ncu.occupancy
- stage: decode
- mechanism: A decode GEMM has M = batch rows: it reads the weight once and does little arithmetic, so its floor is weight bytes / sustained bandwidth. cuBLAS picks a tile by heuristic; at small M some N and K shapes underfill the SMs or pipeline too shallowly. The levers: a GEMV kernel (0.5.22 has `--bf16-gemm-backend gemv`, SM90, M = 1 only, chosen per shape by `use_hopper_bf16_gemv`; its source comment reports cuBLAS at 3.2-3.9 TB/s against a 4.3 TB/s copy ceiling on an H200), split-K or Stream-K decomposition so every SM shares the K loop, and cuBLASLt algorithm choice per shape. The LM head (N = vocabulary) is the largest single read of a decode step.
- where: `refs grep "hopper_bf16_gemv|bf16_gemm_backend|splitk" --repos sglang,vllm`; layers/quantization/unquant.py (`get_bf16_gemm_backend`, `_use_hopper_bf16_gemv`), kernels/ops/gemm/hopper_bf16_gemv.py, kernels/ops/gemm/small_gemm_bf16.py, layers/logits_processor.py
- measure: `kernel_roofline.py gemm --m B --n N --k K --us U --calls C` for each projection shape of a layer and the LM head, U from the trace's us/call (`kernel_rank.py` top kernels): room = (U - floor) x calls.
- bound: the sum over shapes of (U - floor) x calls per step, as a share of step.decode_ms.
- fails: a GEMM at 80% or more of its floor; a kernel that serves only M = 1 makes numerics depend on batch size (a request alone and in a batch take different kernels): greedy parity at batch 1 and loaded, and the behaviour tests on a loaded server (W1); split-K adds a reduction kernel and changes the summation order; a Triton GEMM written for decode shapes can return little and diverge on a greedy probe (records: `explore examples --signal kernel.gemm_bf16`).
- sources: https://arxiv.org/abs/2301.03598 ; https://github.com/NVIDIA/cutlass/blob/main/media/docs/cpp/efficient_gemm.md ; https://arxiv.org/abs/2311.01282 ; https://docs.flashinfer.ai/api/gemm.html

```bash
# which shapes the M=1 GEMV takes over, and where the dispatch happens
grep -n "def use_hopper_bf16_gemv" -A13 /ref/sglang/python/sglang/kernels/ops/gemm/hopper_bf16_gemv.py
grep -n "_use_hopper_bf16_gemv(" /ref/sglang/python/sglang/srt/layers/quantization/unquant.py
```

## Block-scaled FP8 dense GEMM backend
- signals: kernel.gemm_fp8, kernel.fp8_quant, map.decode, map.cold_prefill
- stage: any
- mechanism: Only when the checkpoint ships FP8 weights with block scales. `--fp8-gemm-backend` chooses the kernel: `deep_gemm` (JIT-compiled per shape; the SM90 default when DeepGEMM is installed), `flashinfer_deepgemm` (SM90; swaps A and B for M < 32 so the small batch sits in the MMA's N dimension), `cutlass`, or `triton` (`w8a8_block_fp8_matmul` with a tile table per device, which logs "Using default W8A8 Block FP8 kernel config" when none matches). The per-token-group activation quantisation stays where the checkpoint's recipe puts it.
- where: `refs grep "fp8_gemm_runner_backend|w8a8_block_fp8|swapAB" --repos sglang,vllm,deepgemm`; layers/quantization/fp8_utils.py (`dispatch_w8a8_block_fp8_linear`, `flashinfer_deepgemm_w8a8_block_fp8_linear_with_fallback`), layers/deep_gemm_wrapper/, kernels/ops/gemm/fp8_kernel.py (`get_w8a8_block_fp8_configs`); benchmark/kernels/quantization/tuning_block_wise_kernel.py
- measure: `kernel_backends.py --log $SERVER_LOG` for the backend and any default-config line; `kernel_rank.py` for the GEMM (FP8) and FP8 quant shares; `kernel_roofline.py gemm --dtype fp8 --block 128 --us U` per shape.
- bound: (FP8 GEMM share of the step) x (1 - floor / measured), summed over shapes; at decode the floor is weight bytes plus scales.
- fails: a BF16 checkpoint (nothing applies: casting weights to FP8 is forbidden); a path that converts the checkpoint's fp32 block scales to power-of-two (ue8m0) scales rounds them: allowed only if the checkpoint ships ue8m0 scales; JIT compiles on a new M stall a step unless every width is warmed at load (`SGLANG_JIT_DEEPGEMM_PRECOMPILE`, default on) and count against the start-up limit; backends round accumulations differently: parity.
- sources: https://github.com/deepseek-ai/DeepGEMM ; https://docs.flashinfer.ai/api/gemm.html

## MoE grouped GEMM: backend and kernel shape
- signals: kernel.moe_experts, map.decode, hw.decode_hbm, ncu.tensor_pipe, map.cold_prefill
- stage: decode
- mechanism: The expert GEMMs run as one grouped GEMM over the tokens routed to each expert. At decode an expert gets a few tokens, so the floor is the weights of the experts touched (about E x (1 - (1 - k/E)^T) of them for T tokens, top-k of E, under uniform routing) read once. `--moe-runner-backend` picks the kernel: `triton` (`fused_moe_kernel` with a tile table per experts, width, dtype and device), `triton_kernel`, `deep_gemm` (FP8: a contiguous layout for prefill, a masked layout for graph-captured decode), `cutlass`, `flashinfer_cutlass`; an FP8 checkpoint on SM90 can also take DeepGEMM's fused Mega-MoE (`mega_moe_sm90.py`). Gate-up and down kernels can be tuned apart (`tuning_fused_moe_triton_sep.py`, the `_down` table).
- where: `refs grep "moe_runner_backend|fused_moe_kernel|m_grouped" --repos sglang,vllm,deepgemm`; layers/moe/moe_runner/ (triton.py, deep_gemm.py, triton_kernels.py), layers/moe/moe_runner/triton_utils/fused_moe_triton_config.py (`get_config_file_name`), kernels/ops/moe/fused_moe_triton_kernels.py, layers/moe/mega_moe_sm90.py; benchmark/kernels/fused_moe_triton/
- measure: `kernel_backends.py` for "Using default MoE kernel config"; `kernel_roofline.py moe --tokens B --experts E --topk k --hidden H --inter I --us U` per decode batch; ncu.tensor_pipe at prefill chunks.
- bound: (MoE share of the step) x (1 - floor / measured expert-kernel time), per batch the run decodes at.
- fails: the kernel is already at 90%+ of its byte floor (the records' failures.md W16); tuned at batches the run never decodes at; the tuner's `--tp-size` defaults to 2 (pass the served one); a backend that needs FP8 weights on a BF16 checkpoint is a precision change; summation order across experts changes greedy tokens: parity.
- sources: https://arxiv.org/abs/2211.15841 ; https://github.com/deepseek-ai/DeepGEMM ; https://github.com/sgl-project/sglang/tree/main/benchmark/kernels/fused_moe_triton

```bash
# tuned MoE tables this engine ships for this GPU name (an empty list means the default config runs)
dev=$(python3 -c "import torch; print(torch.cuda.get_device_name().replace(' ', '_'))" 2>/dev/null || echo NO_GPU)
ls /ref/sglang/python/sglang/srt/layers/moe/moe_runner/triton_utils/configs/*/ | grep -c "device_name=$dev" || true
grep -n "Using default MoE kernel config" "${SERVER_LOG:-/dev/null}" | head -2
```

## Linear-attention recurrence kernels: decode and verify launch shape
- signals: kernel.gdn_recurrent, kernel.gdn_verify_state, map.decode, step.decode_ms, ncu.occupancy
- stage: decode
- mechanism: A gated-delta or state-space layer in decode reads a fixed-size state per request (heads x dk x dv in fp32), applies a rank-one update and writes it back: bound by state bytes. The grid is batch x heads x (dv / value tile) CTAs, so at small batch a wide value tile leaves SMs idle. 0.5.22 already narrows the SM90 verify tile for batches up to 64 (#41486, bit-identical on SM90 per its source comment); the same narrowing for the packed decode kernel is open upstream (#47137); vLLM splits a value head across a thread-block cluster at small batch (#65874). Backends per phase: `--linear-attn-decode-backend`, `--linear-attn-verify-backend` (triton, cutedsl, flashinfer).
- where: `refs grep "fused_sigmoid_gating_delta_rule|target_verify|linear_attn_decode_backend" --repos sglang,vllm,fla`; kernels/ops/attention/fla/fused_sigmoid_gating_recurrent.py (`fused_sigmoid_gating_delta_rule_update`), kernels/ops/attention/fla/fused_recurrent.py, layers/attention/linear/gdn_backend.py (`GDNKernelDispatcher`), layers/attention/linear/kernels/gdn_cutedsl.py, gdn_flashinfer.py
- measure: `kernel_roofline.py recurrent --batch B --heads H --dk K --dv V --us U` (add `--q-len` for verify) against the trace's us/call; the grid arithmetic below against the SM count.
- bound: (recurrence share of the step) x (1 - state floor / measured time).
- fails: the kernel is already near its state-byte floor; the state stays at the checkpoint's dtype (a lower state dtype is forbidden); a retiled kernel can drift over a long generation: check greedy parity over hundreds of tokens, not only the first; the source notes narrow tiles are not bit-identical on SM100.
- sources: https://arxiv.org/abs/2412.06464 ; https://github.com/fla-org/flash-linear-attention ; https://github.com/sgl-project/sglang/pull/41486 ; https://github.com/sgl-project/sglang/pull/47137 ; https://github.com/vllm-project/vllm/pull/65874

```python
# CTAs the recurrent decode launches per layer, against the SMs, for each value-tile width
batch, heads, dv, sms = 1, 16, 128, 132     # FILL: served batch, value heads per GPU, value head dim, SM count
for bv in (32, 16, 8, 4):
    ctas = batch * heads * (dv // bv)
    print(f"BV={bv:>2}: {ctas:>5} CTAs = {ctas / sms:.2f} waves")
```

## Chunked linear-attention and state-space prefill kernels
- signals: kernel.gdn_prefill, kernel.ssm, map.cold_prefill, hw.prefill_tensor, map.thrash
- stage: prefill
- mechanism: A gated-delta layer prefills chunk by chunk: matmuls inside a chunk (tensor cores) and a sequential state hand-off between chunks; Mamba2 layers do the same with the SSD chunk scan. The levers are fused intra-chunk steps, chunk size, tensor-core use and parallelism across chunks for one long prompt. Options: `--linear-attn-prefill-backend` (triton, cutedsl, flashinfer), `--mamba-backend` (triton, flashinfer); FlashQLA (TileLang, `chunk_gated_delta_rule`) reports 2-3x forward over FLA's Triton on SM90 and SM100 in its README and is not in 0.5.22.
- where: `refs grep "chunk_gated_delta_rule|chunk_fwd|mamba_chunk_scan_combined" --repos sglang,fla,vllm`; kernels/ops/attention/fla/chunk.py (`chunk_gated_delta_rule`), chunk_delta_h.py, wy_fast.py, kernels/ops/mamba/triton_ops/ssd_combined.py, layers/attention/linear/gdn_backend.py (`flashinfer_gdn_prefill_default`)
- measure: `kernel_rank.py PREFILL_TRACE --stage prefill`: the GDN prefill (chunk) or SSM family against all prefill kernels; `roofline kernel --ncu` for ncu.tensor_pipe on the chunk kernels.
- bound: (chunk-kernel share of prefill GPU time) x (1 - utilisation now / achievable), times map.cold_prefill (and map.thrash: re-prefilled turns run the same kernels).
- fails: most prompt tokens are prefix-cache hits so the path barely runs; an intermediate dtype change makes the state differ; a library that parallelises inside one prompt must compute the same recurrence (FlashQLA's context parallelism leans on the gate's decay: confirm no term is dropped, with parity on long prompts).
- sources: https://arxiv.org/abs/2412.06464 ; https://arxiv.org/abs/2405.21060 ; https://github.com/QwenLM/FlashQLA ; https://github.com/fla-org/flash-linear-attention

## Sorting-free sampling kernels
- signals: kernel.sampling, step.small_kernels, step.decode_ms
- stage: decode
- mechanism: Top-k and top-p sampling by a full sort of the vocabulary is slow; rejection sampling with pivots finds the threshold in a few passes over the probabilities and samples without a sort, from the same distribution (FlashInfer's dual-pivot kernels: `top_k_top_p_sampling_from_probs`, `top_k_renorm_prob`). `--sampling-backend flashinfer|pytorch` chooses. The same kernels serve draft sampling and verify acceptance.
- where: `refs grep "top_k_top_p_sampling_from_probs|sampling_backend|top_p_renorm" --repos sglang,flashinfer`; layers/sampler.py, kernels/ops/sampling/
- measure: the sampling family's time per step in `kernel_rank.py` (sort, softmax, cumulative sum, multinomial kernels), and the traffic's sampling parameters (temperature 0 means argmax).
- bound: the sampling family's share of the step; with greedy requests it is an argmax and the bound is near zero.
- fails: the traffic samples greedily; the backend is already the sorting-free one; a different random stream or tie-break changes sampled tokens (fine in distribution, but the probe set must be greedy).
- sources: https://flashinfer.ai/2025/03/10/sampling.html ; https://docs.sglang.io/advanced_features/server_arguments.html
