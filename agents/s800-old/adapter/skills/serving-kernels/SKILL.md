---
name: serving-kernels
description: "Load when a profile points at a kernel or a kernel design is taken up: pricing a kernel from a trace and its roofline, the kernels the newest SGLang and the field have for this model on SM90, correctness at the served shapes, the `kbench` microbenchmark (served shapes, baseline, --check then --bench), and integrating it. Ask `kda` first; KernelWiki and ncu-report-skill go with it."
---

# Writing a kernel

cost: about 2.6k tokens to read; pricing needs a trace; each `kbench` case is minutes in a GPU window.
skip when: no kernel family is a large share of the step in the profile, or the design changes a scheduler, cache or flag.

A kernel is settled by measuring it, not by arguing about it. This is how to price one with `roofline`
(serving-measurement), and how to write it properly. A small prototype on the real shapes is usually the cheapest way
to get the price. A measurement that says it pays is the reason to build it.

## Price it before you write it

Ask four questions, in order. A "no" says where the work should go, not that the work is over:

1. **Does this kernel dominate the step?** From the trace (`roofline step`, and profiling.md in serving-measurement),
   what fraction of GPU-busy time is it? 30% of the step made twice as fast is a 15% step win, and only if the step
   was GPU-bound at all. Also ask how often real traffic runs the path: a cache hit skips the prefill kernels.
2. **How far is it from its roofline?** `explore gpu --wait --by <you> --design P<k> --minutes 10 -- roofline kernel
   --ncu NAME -- python3 repro.py` reads one kernel from the GPU's counters (the main agent: `explore gpu --by main --
   ...` after stopping its server). A kernel at its roofline at this shape can still go: fewer launches, fewer bytes
   per step, or a different step. That is the question to answer, not a reason to stop.
3. **What does the measurement price it at?** Prototype the smallest kernel that does real work on the real shapes,
   price it in the step, and build it when the number says it pays. A cheaper change that moves the same number is a
   separate design in `explore`; it does not replace this one.
4. **Has someone already written it?** [flashinfer](https://github.com/flashinfer-ai/flashinfer) is the kernel
   library underneath much of this ecosystem, and [vllm](https://github.com/vllm-project/vllm) has its own
   implementations of most of the same paths. A tuned kernel you can call, or read, beats one you write.

One engagement wrote a Triton GEMM for decode shapes and got **0-2%**, and it diverged on one greedy probe in ten.
That says the attempt failed, not that the shape is closed: find why it diverged, or fuse a neighbouring op. Risk is a cost to manage with the reference test below, not evidence.

**Shapes worth attacking** are the ones vendors do not tune for: tall-thin GEMMs at decode batch sizes, fused
epilogues that save a round trip to HBM, and anything that materializes a large intermediate you could stream.

## What the newest engines offer for this model

Verify each in the installed `/ref/sglang` (`pip show sglang`); a flag or kernel from a newer release may be missing
there: backport it as a patch.

- **GDN kernels (the linear-attention layers).** `--linear-attn-backend triton|cutedsl|flashinfer`, with
  `--linear-attn-decode-backend` and `--linear-attn-prefill-backend` overrides (SGLang server arguments docs; check
  `--help`; default `triton`). SM90 GDN recurrent verify launch tuned for small batches: #41486 (unverified on 0.5.22). A narrower value tile for
  packed GDN decode on SM90 is open: #47137. No source measured these on SM90, so benchmark the backends on this
  model's shapes. Choosing a backend is a probe; a patched or new kernel is the design.
- **Fused MoE Triton config for this exact GPU.** Tuned configs are keyed by expert count, shard size, dtype and
  device name (`layers/moe/moe_runner/triton_utils/configs/`). If the boot log says "Using default MoE kernel config
  ... Config file not found at <path>", none matches your GPU name and shape. Tuning one
  (`benchmark/kernels/fused_moe_triton/tuning_fused_moe_triton.py`) is a kernel build; e.g. an earlier engagement
  measured 1.56x in isolation, +25% cold prefill, 2-3% in traffic (cache hits skip the path). Price it in a step.
- **FlashQLA**, Alibaba/Qwen's GDN kernel library, reportedly SM90 only. Not confirmed: no serving figure found, and
  whether SGLang calls it is unknown. Look in `/ref/sglang` and flashinfer before building on it.
- **Fusing the decode step, and megakernels: load serving-fusion.** It prices fusion from a step trace and climbs
  one measured stage at a time, from host work between graph replays to a persistent kernel. In short: DeepInfer
  (DeepSeek, Oct 2026) fuses MoE into one "Mega MoE" kernel, but upstream DeepGEMM builds every mega kernel for SM100
  only; the SM90 ones are forks (SGLang's `sgl-deep-gemm`, FP8; vLLM #64061) and FlashInfer's #6243 (BF16, built for
  expert parallelism). Every 2026 production megakernel (NVIDIA's SGLang plugin, vLLM specialized decode, TRT-LLM,
  Mirage's static mode) targets SM100 or later. Mirage MPK reports 1.0-1.7x over SGLang/vLLM (paper numbers,
  baselines unstated), but its one GDN MoE attempt ran 3.7-4.4x slower than vLLM with CUDA graphs (Mirage #746). Cohere's: 1.25-1.41x vs vLLM on
  a 3.3B-active MoE, H100, batch 1-8, BF16 (vendor numbers); the gain falls with batch, and prefill is not fused.

## Correctness is the gate, not the goal

A kernel is the easiest way to break the model silently.

- **Write the reference first.** A torch implementation of exactly what the kernel must compute, and a test that
  compares against it on the real shapes, including the ragged tail, batch 1, the longest sequence, an empty batch.
- **Freeze greedy outputs before touching numerics.** Capture the greedy output on a fixed prompt set with the stock
  path, then diff after every kernel change. This separates "different tokens, same answer" from "wrong".
- **Precision is fixed.** The kernel computes at the precision the task gives: weights as shipped, KV as the reference
  launch command sets it, recurrent state at the checkpoint's dtype, activations unchanged. Lower precision is never fair, even when
  every behaviour test passes (CLAUDE.md, precision rule). Only accumulation order, kernel choice and batch
  composition may differ. A kernel that quietly drops a mask is wrong.
- **Lossless means identical computation.** Speculative decoding with exact verification is lossless in distribution,
  and for greedy it gives the same tokens up to kernel numerics, so check parity on your probe set
  (serving-speculative-decoding).

## The loop, once you are in it

1. **Reproduce standalone** with `kbench new NAME --op ...` (below), at the decode shapes; never iterate on a server.
2. **Get it correct, slowly.** Naive version, passing the reference test.
3. **Profile it** (`roofline kernel --ncu` in a GPU window, as in question 2): Speed-of-Light says memory or compute.
4. **Change one thing.** Tiling, vectorised loads, `cp.async` staging, shared-memory layout, registers, a fused epilogue.
5. **Re-measure correctness and speed together**, and record the pair with `explore fact ... --from M12`.
6. **Keep going while the step-level number moves.** A kernel near its roofline moves the design question up a level.
7. **Judge it in the engine.** A traffic run on one paired seed, the stock kernel against yours; a new best is hedged
   once on the heaviest seed; the finish phase confirms finalists.

## Microbenchmark a kernel

One file per kernel question, at the exact served shapes, with the engine's current kernel as the baseline.

```bash
kbench new moe_gate --op "router top-k at the decode batch"     # writes /workspace/bench/moe_gate.py
python3 /workspace/bench/moe_gate.py --dry --config <served model dir>/config.json   # the shapes, no CUDA
kbench run --by kda --design P3 moe_gate         # --check --bench in a GPU window: explore gpu --wait, 10 min
kbench run --by kda moe_gate -- --shape decode --iters 500
explore gpu --wait --by <you> --design P3 --minutes 10 -- \
  roofline kernel --ncu '<winner regex>' -- python3 /workspace/bench/moe_gate.py --bench --only candidate --iters 5
```

- **Fill the slots:** SHAPES from the served config.json and the decode batches `roofline run` shows; `reference()` in
  float32 torch; `baseline()` imports the kernel the engine calls today (the trace names it); `candidate()` is yours.
- **Check, then bench.** `--check` gives max abs/rel error at the dtype's tolerance and exits 1 on a miss; a miss gets
  no timing. `--bench` prints one JSON line per shape and variant: median and p90 us, speedup against the baseline.
- **ncu on the winner only**, and read the report with `ncu-report-skill`. Record the pair with `explore fact ... --from`.
- A microbenchmark compares two kernels; the step and traffic runs price them (the loop above).

## Things that are usually true

- **Memory-bound kernels are won by moving fewer bytes**: fuse, keep intermediates in registers or shared memory,
  read weights once.
- **Coalescing first.** The profiler's sectors-per-request says so directly.
- **Occupancy is a means, not an end.** Raise it only when the profiler says you are latency-bound on memory.
- **Tensor cores need their layout.** `ldmatrix` / `mma` fragments, `cp.async`, a swizzled shared-memory layout. Repack
  once, not per call.
- **The last wave matters.** Shape the grid to the SM count.
- **Triton gets you 80% for 20% of the effort**, and its autotuner is worth a pass before hand-written CUDA. Raw CUDA
  is for a layout or fusion Triton will not express.

## Integrating it

A kernel that only exists in your scratch directory is worth nothing. As a builder, write it in your worktree and
deliver the patch (your brief); the main agent applies it to /ref/sglang, relaunches and captures it. Working as the
main agent: edit /ref/sglang, measure, capture (CLAUDE.md). Verify from a clean state that the server comes up and the
tests pass. A kernel that changes the model path invalidates every earlier measurement.

Verified against SGLang 0.5.22 (baa9bef) on 2026-11-07: `--linear-attn-*-backend` (`fields/exec_.py`), the MoE config lookup and log (`fused_moe_triton_config.py`), the tuning script.
