---
name: serving-kernels
description: "Load when a profile names a kernel family (kernel.attention, kernel.moe_experts, kernel.gemm_bf16/gemm_fp8, kernel.gdn_recurrent/gdn_prefill/ssm, kernel.sampling) as a real share of the decode or prefill step, or ncu says memory-bound, low occupancy or low tensor-pipe use: ranking families from a trace (kernel_rank.py), pricing one against its roofline at the served shape (kernel_roofline.py), the backends 0.5.22 and the field have per family, exact parity at the served shapes, and the `kbench` microbenchmark. Ask `kda` first; KernelWiki and ncu-report-skill go with it."
---

# Kernels: pricing one, choosing one, writing one

Reference cards: `techniques.md` beside this page holds kernel techniques the field has worked out, one card a
technique. Look one up with `techniques --skill serving-kernels` or `techniques --signal <id>` (for example
`kernel.attention`, `kernel.moe_experts`) when a profile names a kernel family as a share of the step; each card gives
how to measure that it applies and the most it can give. A kernel no card holds, written for this model's shapes, is
as valid.

cost: about 4k tokens to read; pricing needs one profiled step trace; each `kbench` case is minutes in a GPU window.
skip when: no kernel family is a large share of the step, or the step is mostly gaps and sub-20 us kernels (serving-fusion).

## How a kernel reaches income

A decode step is the sum of its kernels plus the gaps between them. At the served batch most decode kernels are
bandwidth-bound: the step must read the weights it uses (all dense weights, the experts the batch touches), each
running request's KV for full-attention layers and its recurrent state for linear-attention layers. Its floor is those
bytes over the sustained HBM read rate (`roofline` measured it). Prefill is mostly compute-bound: its floor is FLOPs over
the measured tensor rate. So a kernel change pays in three ways, each read from a different signal:

- **A faster decode step at the same batch** raises every lane's tokens per second: a step made a fraction f shorter
  streams 1 / (1 - f) times faster (map.decode, step.decode_ms, run.decode_p10).
- **More batch at the same SLO**: when the step grows slowly with batch, the load step after the change fits a higher load
  (c=N; `explore` re-plans the load once a kernel lands; the kernel alone does not).
- **Shorter prefill** cuts TTFT for cold turns and the stall co-batched decode rows see (map.cold_prefill,
  run.ttft_p90). Prefix-cache hits skip prefill kernels: multiply a prefill-kernel gain by the share of prompt tokens
  that are actually prefilled (map.uncached_tokens), not by the prompt length.

A family's share of the step is the most any change to it can return (Amdahl): 12% made 2x faster is 6%.

## Price it before you write it

1. **Which families hold the step.** `kernel_rank.py` ranks families by ms/step from a torch trace (or an nsys
   `cuda_gpu_kern_sum` CSV), split by stage, with each family's codebook id and the catalog entries that act on it:
   ```bash
   python3 skills/serving-kernels/scripts/kernel_rank.py $TRACE --stage decode          # or --stage prefill
   python3 skills/serving-kernels/scripts/kernel_rank.py $BASE --against $NEW --stage decode   # after a change
   ```
   It uses `roofline step`'s kernel registry, so names agree with every other tool; `roofline step` adds the gaps,
   launches per step and graph share.
2. **How far the kernel is from its floor at the served shape.** `kernel_roofline.py` turns shapes into bytes, FLOPs,
   a floor on this GPU (`machine.json`) and, given the trace's us/call, the achieved fraction and the room per step:
   ```bash
   python3 skills/serving-kernels/scripts/kernel_roofline.py shapes --config $MODEL_DIR/config.json
   python3 skills/serving-kernels/scripts/kernel_roofline.py attn-decode --batch 4 --ctx 90000 --q-heads 32 \
     --kv-heads 4 --head-dim 128 --us 410 --calls 12
   ```
   Then `roofline kernel --ncu NAME -- python3 repro.py` in a GPU window reads the kernel's own counters (memory vs
   SM throughput, occupancy, tensor pipe). A kernel at its floor can still go: fewer bytes (fusion, reuse across
   rows), fewer launches, or a different step. A measured time **below** the floor means the shapes are wrong or the
   operands sat in L2: fix the inputs before trusting any number.
3. **What runs today.** `kernel_backends.py --log $SERVER_LOG` prints the resolved backend of each family beside the
   engine's choices, and the boot-log lines where a kernel fell back to a default (no tuned MoE or block-FP8 table for
   this device, DeepGEMM JIT, a backend overridden).
4. **Has someone written it.** 0.5.22 already carries kernels that are off on this hardware (a ROCm-only Lean decode
   kernel, an AMD-gated split-KV verify kernel, an SM90 M = 1 GEMV behind a flag); upstream and vLLM carry more
   (`refs`, `prsearch` below). A tuned kernel you can call, or port, beats one you write.

## Worked pricing

Examples with round ceilings (4 TB/s sustained read, 700 TFLOP/s BF16); use your `machine.json`.

- **Decode attention at long context.** Batch 4, mean context 90k, 4 KV heads of 128, BF16 KV, 12 full-attention
  layers. Bytes per call = 4 x 90,000 x 4 x 128 x 2 (K, V) x 2 B = 737 MB, floor 184 us. The trace shows 410 us/call:
  45% of the read rate, 2.2x the floor; room (410 - 184) x 12 = 2.7 ms a step. On a 20 ms step that is a 13.6%
  ceiling, 1.16x streaming speed for these lanes if all of it came back. ncu then says why: a grid of 4 x 4 = 16 CTAs
  (requests x KV heads, no splits) on a machine of over a hundred SMs is split-KV's case; a ragged batch is the work-centric entry's.
- **MoE experts at decode.** 16 tokens, top-8 of 128 experts, hidden 2048, expert width 768, BF16: about 82 experts
  touched (uniform-routing estimate), 779 MB, floor 195 us. Measured 230 us/call is 85% of the read rate: 35 us x 48
  layers = 1.7 ms is all a faster kernel can return. Near the floor the lever is fewer bytes per token (more tokens per
  touched expert, i.e. batch), not the kernel (the records' failures.md W16).
- **A decode GEMM below its floor.** M = 1, 4096 x 4096 BF16: 33.6 MB, floor 8.4 us. A trace of 6.0 us means the weight
  was L2-resident in the measurement, not that the kernel beats HBM: re-measure with `kbench` (it flushes L2).

## From signal to technique

| measured | read it with | entry (techniques.md unless named) |
|---|---|---|
| kernel.attention large in decode, ncu.occupancy low, few long requests | `roofline kernel --ncu`, grid vs SMs | Split-KV decode attention |
| decode attention bytes about G x the KV bytes (G query heads per KV head) | ncu DRAM bytes vs `kernel_roofline.py attn-decode` | GQA head packing |
| attention time follows the longest request, not the total KV | length mix per step, script in the entry | Work-centric decode attention |
| verify-step attention near V x a decode step (`V = steps + 1 = --speculative-num-draft-tokens`) | trace of a speculative run | Verify-width attention |
| map.cold_prefill high, attention dominant in extend, hw.prefill_tensor low | `kernel_roofline.py attn-prefill` | Extend attention by backend per phase |
| the same, with an fp8 KV cache in the reference launch | extend TFLOP/s against the BF16 rate | Exact extend over fp8 KV (dequantise) |
| run.decode_p10 low in steps that carry a prefill chunk | mixed-step trace | Mixed prefill and decode attention (and serving-prefill, serving-decode first) |
| kernel.kv_metadata plus attention high at a page of one token | paired runs at two page sizes | KV page size and layout |
| kernel.gemm_bf16 projections or LM head far above the weight-read floor | `kernel_roofline.py gemm` per shape | Small-M dense GEMM |
| kernel.gemm_fp8 or kernel.fp8_quant (FP8 checkpoint) | `kernel_backends.py`, default-config log | Block-scaled FP8 dense GEMM |
| kernel.moe_experts above its touched-expert floor | `kernel_roofline.py moe` | MoE grouped GEMM; the tile table is serving-specialize's |
| kernel.gdn_recurrent, kernel.gdn_verify_state | `kernel_roofline.py recurrent`, CTA count | Recurrence decode and verify launch shape |
| kernel.gdn_prefill, kernel.ssm in prefill | `kernel_rank.py --stage prefill` | Chunked linear-attention prefill |
| kernel.sampling with non-greedy traffic | sampling family time | Sorting-free sampling |
| kernel.moe_routing, moe_combine, norm, activation, *_glue; step.small_kernels | `roofline step` launches per step | serving-fusion, serving-specialize |

## The field, by family

Read these before writing a kernel; each says what exists and where it runs.

- **Attention.** FA3 is SGLang's default on SM90 for MHA models; it uses warp specialisation, TMA and asynchronous
  softmax, and its paper reports 740 TFLOP/s BF16 forward, 75% of an H100 ([2407.08608](https://arxiv.org/abs/2407.08608)).
  FA4 is the SM100 kernel, in CuTe DSL; its paper reports 1613 TFLOP/s, 71% of a B200 ([2603.05451](https://arxiv.org/abs/2603.05451)).
  FlashInfer stores KV as block-sparse rows, JIT-compiles variants, and plans decode with a load-balanced scheduler
  that stays CUDA-graph compatible ([2501.01005](https://arxiv.org/abs/2501.01005)); it also carries TRT-LLM's
  trtllm-gen kernels. TRT-LLM's own XQA kernel and multi-block mode are GQA packing and split-KV for generation
  ([docs](https://nvidia.github.io/TensorRT-LLM/latest/legacy/advanced/gpt-attention.html)). vLLM picks FA3 on SM90 and
  FA4 on SM100+ by default ([docs](https://docs.vllm.ai/en/stable/design/attention_backends/)). FlashMLA serves MLA
  models; its README says the 2026-09-30 release dropped Hopper, so an SM90 build pins an older one
  ([repo](https://github.com/deepseek-ai/FlashMLA)). SGLang's support matrix (page sizes, speculative top-k, fp8 KV per
  backend) is the [attention backend page](https://docs.sglang.io/advanced_features/attention_backend.html).
  Decode-side ideas: flash-decoding ([blog](https://pytorch.org/blog/flash-decoding/)), Lean Attention's stream-K
  decode ([2405.10480](https://arxiv.org/abs/2405.10480)), POD-Attention for mixed batches ([2410.18038](https://arxiv.org/abs/2410.18038)).
- **Dense GEMMs.** cuBLASLt chooses a kernel per shape by heuristic; CUTLASS exposes split-K, sliced-K and Hopper warp
  specialisation ([efficient_gemm](https://github.com/NVIDIA/cutlass/blob/main/media/docs/cpp/efficient_gemm.md));
  Stream-K balances the K loop across SMs for any tile fit ([2301.03598](https://arxiv.org/abs/2301.03598));
  FlashDecoding++ treats decode's flat GEMMs separately ([2311.01282](https://arxiv.org/abs/2311.01282)). DeepGEMM is
  JIT-compiled FP8 and BF16 GEMMs and grouped GEMMs (contiguous for prefill, masked for graph-captured decode), SM90
  and SM100, NT layout only on SM90 ([repo](https://github.com/deepseek-ai/DeepGEMM)). FlashInfer's GEMM API has the
  SM90 block-scale FP8 GEMM SGLang's `flashinfer_deepgemm` calls, small-M BF16 kernels and grouped FP8 GEMMs
  ([docs](https://docs.flashinfer.ai/api/gemm.html)).
- **MoE.** The Triton `fused_moe_kernel` (tables per experts, width, dtype, device), DeepGEMM's grouped kernels, CUTLASS
  and FlashInfer grouped GEMMs; MegaBlocks frames experts as block-sparse GEMMs without padding or dropping
  ([2211.15841](https://arxiv.org/abs/2211.15841)); DeepGEMM's Mega MoE fuses dispatch, both GEMMs and combine, and
  0.5.22 has an SM90 FP8 path for it (`mega_moe_sm90.py`).
- **Linear attention and state spaces.** fla's Triton chunk and recurrent kernels are SGLang's default
  ([repo](https://github.com/fla-org/flash-linear-attention)); CuTe DSL and FlashInfer GDN backends are selectable per
  phase; FlashQLA (TileLang) reports 2-3x forward over fla's Triton on GDN chunked prefill on SM90 and SM100
  ([repo](https://github.com/QwenLM/FlashQLA)); Mamba2's SSD chunk scan ([2405.21060](https://arxiv.org/abs/2405.21060)).
  Small-batch decode and verify are a launch-shape problem: #41486 (in 0.5.22), #47137 (open), vLLM #65874 (catalog).
- **Sampling.** FlashInfer's sorting-free rejection sampling is exact in distribution ([blog](https://flashinfer.ai/2025/03/10/sampling.html)).
- **Persistent kernels and megakernels** remove launches and gaps, not bytes: MPK compiles a whole model into one
  kernel and reports up to 1.7x lower latency ([2512.22219](https://arxiv.org/abs/2512.22219)). serving-fusion prices
  them from a trace; take them when step.small_kernels and gaps, not one family, hold the step.
- **Autotuning.** Triton's `autotune` re-benchmarks its configs whenever a `key` argument changes, and runs the kernel
  once per config: an in-place kernel (a recurrent state, a KV write) needs `reset_to_zero` or `restore_value`, or
  tuning itself corrupts the state ([docs](https://triton-lang.org/main/python-api/generated/triton.autotune.html)).
  Tune before CUDA-graph capture, on the served shapes plus one held-out shape, and install tables where the engine
  reads them (`get_config_file_name`: experts, width, device name, dtype).

## Correctness is the gate

A kernel is the easiest way to break the model silently.

- **Reference first.** A float32 torch version of exactly what the kernel computes, compared on the served shapes, the
  ragged tail, batch 1, the longest context and an empty batch (`kbench --check` does this on three input draws).
- **Freeze greedy outputs** on a fixed prompt set with the stock path, and diff after every kernel change
  (`parity-check`); then the behaviour tests on a server that has just served a traffic run, because split counts,
  split-K, M = 1 kernels and mixed batches make numerics depend on batch size: idle and loaded servers can differ
  (the records' failures.md W1; [batch invariance](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/)).
- **Precision is fixed.** Weights as shipped, KV as the reference launch sets it, recurrent state at the checkpoint's
  dtype, activations at the precision the reference computes them in. Only accumulation order, tiling, kernel choice
  and batch composition may differ. FA3's cast of Q to the KV cache's fp8 dtype, where the reference stores fp8 KV, is
  accepted as shipped (operator ruling); a kernel you write stays at the task's precision. Forbidden whatever the
  tests say: a lower weight, KV or state dtype, skipped or approximate softmax (0.5.22's
  `SGLANG_SKIP_SOFTMAX_PREFILL_THRESHOLD_SCALE_FACTOR` and its decode twin skip blocks: never set them), sparse or
  windowed attention the checkpoint does not define, rounding the checkpoint's FP8 block scales to power-of-two scales.
- **A kernel that quietly drops a mask, a ragged tail or a padded row is wrong**, however fast.

## Microbenchmark a kernel: `kbench`

One file per kernel question, at the exact served shapes, with the engine's current kernel as the baseline.

```bash
kbench new proj_gemm --op "q/k/v projection at decode batch"      # writes /workspace/bench/proj_gemm.py
python3 /workspace/bench/proj_gemm.py --dry --config $MODEL_DIR/config.json     # the shapes, no CUDA
kbench run --by kda --design P3 proj_gemm                          # --check --bench in a GPU window (explore gpu --wait)
explore gpu --wait --by kda --design P3 --minutes 10 -- roofline kernel --ncu '<winner regex>' -- \
  python3 /workspace/bench/proj_gemm.py --bench --only candidate --warmup 3 --iters 5 --trials 1
```

The slots for that file, filled for one BF16 projection (batches from `roofline run`):

```python
DECODE_BATCHES = [1, 4, 16]
def shapes(cfg):
    h, heads = cfg["hidden_size"], cfg["num_attention_heads"]
    n = heads * cfg.get("head_dim", h // heads)
    return ([{"name": f"decode bs={b}", "m": b, "n": n, "k": h} for b in DECODE_BATCHES]
            + [{"name": "held-out bs=64", "m": 64, "n": n, "k": h, "held_out": True}])
def make_inputs(s, device, dtype):
    import torch
    return torch.randn(s["m"], s["k"], device=device, dtype=dtype), torch.randn(s["n"], s["k"], device=device, dtype=dtype) / s["k"] ** 0.5
def reference(x, w): return x.float() @ w.float().t()
def baseline(x, w):
    import torch.nn.functional as F
    return F.linear(x, w)                 # what unquant.py calls today; the trace names the kernel
```

`--check` exits 1 on a parity miss and a miss gets no timing; `--bench` prints one JSON line per shape and variant
(median, p90, spread, speedup) and a FILTER line naming survivors: exact everywhere, stable, faster at every served
shape. Three or more variants side by side make a filter; a lone candidate is no contrast. The table filters
candidates; the step and traffic runs price them. Feed the median to `kernel_roofline.py --us` to see how much is left.

## The loop, once you are in it

1. Reproduce standalone with `kbench` at the served shapes; never iterate on a running server.
2. Get it correct slowly: a naive version that passes the reference.
3. Profile it (`roofline kernel --ncu`): Speed-of-Light says memory or compute; read the report with ncu-report-skill.
4. Change one thing: tiling, vectorised loads, `cp.async` or TMA staging, shared-memory layout, a fused epilogue,
   the grid against the SM count (the last wave matters).
5. Re-measure correctness and speed together and record the pair (`explore fact ... --from M12`).
6. Judge it in the engine: its registered paired check against the parent, stock kernel against yours (a quick check:
   a kernel is local to a request), with `kernel_rank.py --against` on the two traces to show the family moved and
   nothing else grew; the stack it joins is then validated on full traffic.

**Integrating it.** As a builder, write it in your worktree and deliver the patch; the main agent applies it to
/ref/sglang, relaunches and captures it (CLAUDE.md). See it fire on the live server (the log or a trace names the new
kernel) before trusting a measurement. A kernel that changes the model path invalidates earlier parity results.

## Failure modes

- **Wins alone, flat in traffic**: the kernel was already near its floor in the step (W16), the path runs on a small
  share of tokens (cache hits skip prefill kernels), or the gain moved into a gap the next kernel waits on.
- **Diverges under load only**: batch-dependent reduction order (W1). Test at batch 1 and loaded, and after traffic.
- **Silent fallback**: a backend that lacks a page size, head dim, dtype or speculative mode falls back without failing;
  read `kernel_backends.py` and the boot log after every backend change.
- **JIT or autotune inside the serving path**: a first call on a new shape compiles or tunes and stalls a step; warm
  every captured batch size at load.
- **Wrong shapes in the benchmark**: placeholders instead of the served config, or one batch size; `kbench --dry`
  prints what will run.

## Retrieve more

```bash
techniques --skill serving-kernels; techniques --signal kernel.attention; techniques --signal kernel.moe_experts
techniques --signal kernel.gdn_recurrent; techniques show "Split-KV decode attention and its split count"
refs grep "num_kv_splits|decode_num_splits|fixed_split_size" --repos sglang,vllm,flashinfer
refs grep "pack_gqa|should_use_tensor_core" --repos sglang,flashinfer,flashattention
refs grep "lean_decode|verify_splitkv" --repos sglang
refs grep "fp8_blockscale_gemm_sm90|m_grouped_fp8_gemm_nt_masked" --repos sglang,flashinfer,deepgemm
refs grep "fused_sigmoid_gating_delta_rule|chunk_gated_delta_rule" --repos sglang,vllm,fla
prsearch search "split kv decode attention" --repos sglang,vllm,flashinfer --state all
prsearch search "GDN decode SM90" --repos sglang,vllm --state all
prsearch search "fused moe triton config" --repos sglang --state merged
grep -n "num_splits\|q = q.to(self.kv_cache_dtype)" /ref/sglang/python/sglang/srt/layers/attention/flashattention_backend.py | head
grep -n "def should_use_tensor_core\|def get_num_kv_splits\|enable_lean_attention" -r /ref/sglang/python/sglang/srt/layers/attention/
grep -n "def _dispatch_auto_backend\|def dispatch_w8a8_block_fp8_linear" /ref/sglang/python/sglang/srt/layers/quantization/fp8_utils.py
grep -n "def get_config_file_name" -A15 /ref/sglang/python/sglang/srt/layers/moe/moe_runner/triton_utils/fused_moe_triton_config.py
grep -n "target_verify" /ref/sglang/python/sglang/kernels/ops/attention/fla/fused_sigmoid_gating_recurrent.py | head -5
ls /ref/sglang/benchmark/kernels/          # the engine's own kernel benchmarks and tuners
```

Verified against SGLang 0.5.22 (baa9bef) on 2026-11-20: the backend flags and choices (`arg_groups/fields/exec_.py`,
`arg_groups/choices.py`), FA3 `num_splits` and the Q cast, the Triton backend's split count and its ROCm-only Lean
kernel, the AMD-gated `verify_splitkv_fwd`, `should_use_tensor_core`, `--bf16-gemm-backend gemv` (SM90, M = 1), the
FP8 GEMM dispatch, the MoE and block-FP8 default-config warnings, `mega_moe_sm90.py`, the SM90 verify tile from #41486,
the skip-softmax environment variables, the tuners under `benchmark/kernels/`.
