---
name: serving-fusion
description: "Load when a trace shows small kernels, gaps or host time between graph replays as a real share of the decode or verify step at the served batch: pricing fusion from that trace, the staged path (host work, PDL, one fused region per layer type, a persistent kernel), the SM90 code to start from, and keeping each region bit-identical under graph capture and verify."
---

# Fusing the decode step

cost: about 3.1k tokens to read; pricing needs one profiled step trace (`profile-traffic` on a repeat run); a first fused region is hours of builder work.
skip when: small kernels, gaps and host time between kernels are a small share of the decode step at the served batch.

A decode step on these models is a thousand-odd small kernels inside a CUDA graph. The graph removed most of the launch
cost already; what is left is the work between the kernels: each small op reading and writing HBM for a few
microseconds, tail waves of kernels that cannot fill 132 SMs, and host work between graph replays. Fusion attacks
exactly that, and nothing else. It does not make the MoE expert stream or the KV reads cheaper; those are bytes.

## Price it from the step, at the batch you decode at

From a decode trace at the committed load (`roofline step trace.json.gz`, serving-measurement), write down:

- **T**: the step time, and the batch and verify rows (batch x (draft tokens + 1)) it ran at;
- **F**: the byte floor: weight bytes + KV and state bytes read per step / the sustained HBM bandwidth `roofline` measured;
- **S**: the time in kernels shorter than about 20 us (norms, elementwise, quant, router, top-k, conv, GDN gating);
- **G**: GPU idle inside the graph, and **H**: idle between graph replays (host work: input staging, sampling, accept,
  state commit);
- **E**: GEMM time above its own byte floor.

The fusion ceiling is about S + G + H + E. It shrinks as batch and context grow, because they add bytes, not
launches. Then ask how a faster step reaches income: the decode p10 floor at the next load you would commit, or lane
turnover in the traffic's closed loop (`workload.py`, serving-fundamentals). Record them: `explore fact ... --from M<k>`.

Earlier engagements on these tasks measured (dev seeds, older engine states; measure yours, the engine has moved since):

- the BF16 MoE hybrid, loaded at B about 11 and about 100k context: a 28.5 ms step, 97% GPU-busy, gaps inside the
  graph 1% in total, 6.3 ms in sub-20 us kernels (979 launches a step), the MoE at 95-96% of HBM; at B=1 the host
  between replays was 0.5-1.5 ms a cycle (6-17%), 2-6% at B=12;
- the dense FP8 hybrid with an 8-token block draft, at c=4: about 17 ms a step, 80-96% busy, "the fusable non-GEMM
  part is only 4.4 ms of 13.3 ms", the FP8 GEMMs at 79% of HBM.

One engagement's only fusion attempt, `--enable-torch-compile`, cut the step about 9% and raised decode p10 54%, yet
income fell 5.5% at full length on the same seed: closed-loop lanes sat in their own think gaps, so the faster step
mostly left the server idle. That is one flag, not a fused region; it says to price the channel to income first.

## What the field has measured (author and vendor numbers, none re-measured)

- **Per-op fusions inside CUDA graphs: 0-1% end to end each** on this model family. SGLang #32645 (GDN decode split +
  causal conv: the op 44-45% faster, +0.45-0.76% req/s; its successor #35758 is in 0.5.22), #44812 (RMSNorm + FP8 input
  quant: "neutral end to end"). Fuse a whole region, not one op.
- **Host work and fusion multiply.** NVIDIA's SGLang plugin on its own model (GB300, TP8, batch 1): its kernels alone
  +8.4%, the host-work PR alone (#45474) +6.6%, both +82.8%. "Without #45474, the round becomes host-bound, so [the
  plugin's] GPU savings mostly do not show."
- **PDL alone on a GDN hybrid on an H200 NVL** (vLLM #64846, open): TPOT -3.2% at c=1 and -1.1% at c=8 on the FP8 MoE
  hybrid, -0.5% on the dense one; GPU idle was 7.5% of the c=1 step.
- **The gain shrinks with batch everywhere**: Cohere 1.58x at batch 1 to 1.14-1.32x at 8; vLLM specialized decode
  1.85x to 1.36x; AMD's mono decode +34% at c=4 to +21% at c=8.
- **Every 2026 production megakernel targets SM100 or later**: the SGLang plugin (`sgl-project/sgl-nvidia-mega`, SM103
  only), vLLM specialized decode (RFC #60904), TRT-LLM `modeling_v2`, Mirage's static mode (TMEM). Mirage's dynamic MPK
  on a GDN MoE ran 3.7-4.4x *slower* than vLLM with CUDA graphs at batch 1-16 (Mirage #746, B200): small stages left
  most SMs idle.

## The stages, smallest first

Each stage is a changed engine, judged by a traffic run on paired seeds. Each one's measurement says whether the next
is where the time now is.

0. **Host work between replays (H).** At batch 1-4 the host is often what is left. Upstream SGLang #45474 (merged
   2026-10-27, not in 0.5.22) captured the EAGLE v2 worker's post-verify work (sampling, acceptance, commits) in CUDA
   graphs (`SGLANG_ENABLE_EAGLE_POST_VERIFY_CUDA_GRAPH`), staged small verify inputs in one launch (`small_field_copy`),
   reused verify-input staging, sampled top-k on its support, and ran GDN extend inside breakable prefill graphs. Those
   parts look arch-neutral (read from its file list, not tested on SM90); its chain-tree verify is `trtllm_mha` only and
   its shared-memory TP sync is for TP>1. `prsearch show sglang 45474 --files --diff` and backport the parts your
   worker runs. The DFLASH worker is separate: the same idea, your code.
1. **PDL on the stock decode kernels (G).** A Triton kernel launched with `launch_pdl=True` and a `gdc_wait()` before its
   first dependent load starts while its predecessor drains, with bitwise-identical outputs. vLLM #64846 did this for the
   GDN packed decode, gated RMSNorm, sigmoid gate and fused_moe on an H200 NVL (#64846). Check which SGLang kernels already do it
   (`grep -rn "launch_pdl\|gdc_wait" /ref/sglang/python`).
2. **One fused region per layer type (S).** Fuse a whole chain. Candidates, by step share on your trace:
   - GDN decode or verify: projection split, conv update, gated delta rule (or ReplaySSM verify), gated RMSNorm, into
     `out_proj`'s input. Starting points: `fused_qkvzba_causal_conv1d_update_contiguous` (already in 0.5.22,
     `triton_gdn_fused_proj.py`); the Triton `qwen3_5/gdn/replayssm.py` and `qwen3_5/gdn/conv.py` in
     `sgl-project/sgl-nvidia-mega` (outside its `sm103/` tree, arch-neutral by their imports, untested on SM90); vLLM
     #65874 (split-V over a 2-4 CTA cluster at small batch, SM90+: the GDN MTP kernel 26.2 -> 14.4 us on an H100).
   - MoE front: router GEMM, top-k, align and the shared-expert gate in one launch. The plugin's router+MoE slot is
     the design; its kernels are SM103.
   - Boundary: residual add, RMSNorm and the next layer's input quant, where stock quantizes (per-token FP8 on an FP8
     checkpoint).

   Write it in Triton first; keep it inside the decode graph, launched with PDL.
3. **A persistent kernel per layer.** One launch for the GDN mixer and one for the FFN, sized for the verify rows you
   run. The structure is AMD's K1/K2 split (SGLang #43558, closed; vLLM #61573, open; AMD-only kernels): K1 is the whole
   GDN mixer (norm, in_proj, conv update, gated delta rule, gated norm), K2 the out_proj, residual, norm and FFN, each
   bit-checked against stock at load. Mirage's `kda_decode.cuh` (`include/mirage/static_megakernel/`, `mma.sync`, so
   readable for SM90) is a delta-rule decode and verify on SGLang's pools with fp32 state. The grid must not exceed the
   CTAs that can be resident at once, or a spin-wait never ends.
4. **The whole step.** When stage 3 shows the layer boundaries are what is left. Cohere's published H100 MoE megakernel
   (`cohere-ai/cohere-megakernel`, ThunderKittens, BF16, batch 1-8, no GDN and no speculative decoding) is the closest
   SM90 template. Mirage MPK's dynamic mode is broken on Hopper at its HEAD (#803, #804): ask `mirage-engineer` before
   relying on it.

## Build it the way the NVIDIA plugin does

`sgl-project/sgl-nvidia-mega` (SM103 only) is a 2026 production example of this inside SGLang: a chain of fused slots
launched with PDL and mailbox handoffs, captured in SGLang's graphs. Copy its discipline, not its kernels:

- **A stock implementation of each region first**, through the same entry, that reproduces the engine's output bit for
  bit. Then replace one slot at a time behind a switch (an env var listing slots, empty meaning all stock, as the upstream
  megakernel PR's `SGLANG_NVIDIA_MEGAKERNEL_SLOTS`), so a wrong token bisects to one slot.
- **Built at load, never in a step**: compile and allocate every covered width before the KV pool is sized. Count the
  startup against acceptance: one engagement's `--enable-torch-compile` took 29 minutes to start (compile plus 28 graph
  captures), against the 40 that acceptance allows.
- **Coverage decided by host state only** (forward mode, row count), so a captured graph replays the decision made at
  capture. Refuse at startup, loudly, any setup the fused path does not cover; never fall back silently per step.
- **No new allocation and no eager region inside the graph.** A fused op that ended up in the eager part of a breakable
  graph made serving 4% slower although its kernel chain was 1.9x faster (vLLM #56344).
- **No weight copies.** A repacked copy of the weights takes memory from the KV and state pools, which is what caps
  concurrency here (Mirage's static MoE kept about 1.8 GB a layer; AMD's mono decode 10.8 GiB).

## Correctness and precision

- Each tensor stays in its task dtype: fp32 GDN state, bf16 activations, the KV dtype of the reference command, FP8 quant
  exactly where stock quantizes. Reordering a reduction is allowed; a lower dtype never is (CLAUDE.md). Default to the
  bitwise path; a kernel that changes rounding without lowering a dtype (quantizing the fp32 normed value instead of the
  bf16-rounded one, as #44812 did) is an order change: record it as such.
- Test each slot against stock at every captured batch size and verify width: batch 1, the padding slot, the largest
  verify width, a ragged tail, page boundaries, slot reuse, and graph replay. Freeze greedy outputs before the first slot
  and diff after each.
- Speculative verify: the fused verify must write the same per-token states or intermediates the commit reads
  (ReplaySSM or snapshots), and rejected tokens must leave the state as stock does. A verify step has
  batch x (draft tokens + 1) rows; every megakernel with verify so far has a fixed row cap, so size yours from the
  largest batch and draft you commit.
- Pin autotuned tactics per row count, or the same request can change bits between launches (the plugin pins one
  FlashInfer tactic per row count after split-K variants summed in different orders).

## How it fails

Spin-waits that never end (grid larger than resident CTAs, a barrier that counts arrivals without tracking who arrived,
a device printf behind the resident grid); scheduler blocks crowding out workers; small stages that leave most SMs idle;
shared-memory overrun at a new width; a router that drops rows past the first CTA block; a row cap below
`batch x (k+1)`; MoE kernels tested only on uniform routing; a capture that silently runs the stock path. Run every
candidate under a timeout, and check the boot log names your path on the live server.

## Integrating

As a builder, write it in your worktree and deliver the patch (your brief); the main agent applies it to /ref/sglang,
relaunches and captures it. Working as the main agent: edit /ref/sglang, measure, capture (CLAUDE.md). The plugin
framework (`--enable-nvidia-megakernel`, #44945, with the #45266 binding for this model family) is not in the pinned
0.5.22; patching the model's forward behind your own switch is the smaller change. `kda` prices a region from the trace;
`prior-art` finds the newest kernel for it; serving-kernels has the kernel-writing loop.

Verified against SGLang 0.5.22 (baa9bef) on 2026-11-07: every flag and SGLANG_* variable named here, by `skill_flags.py`.
