---
name: serving-fusion
description: "Load when the decode, verify or short-prefill step loses time between kernels rather than inside them: `step.small_kernels` high, `step.busy` under 1 inside the decode window, `log.graph_share` under 1 (decode or prefill lines with `cuda graph: False`), padded graph rows, a host seam between graph replays at batch 1-8 with speculation, or `kernel.torch_glue` / `kernel.gdn_glue` / `kernel.norm` / `kernel.fp8_quant` as a family on the step. Covers CUDA graph ladders and padding, breakable and full prefill graphs, torch.compile, PDL, fused boundary/RoPE/KV-write/epilogue/GDN/MoE-front regions, post-verify capture, persistent per-layer kernels and megakernels; two scripts that price them from a trace and a server log."
---

# Fusing the decode step

Catalog: `techniques.md` beside this page, one entry a buildable mechanism (`techniques --skill serving-fusion`,
`techniques --signal step.small_kernels`). Scripts, in `skills/serving-fusion/scripts/`, read files and need no GPU:
`fusion_price.py TRACE` (a cycle split into S, G, H and the fusable chains) and `graph_padding.py SERVER_LOG` (what the
captured ladders cost in padded rows, eager steps, boot seconds and graph memory).

cost: about 4.1k tokens to read; pricing needs the boot log and one profiled repeat run (`profile-traffic`); a first fused region is hours of builder work.
skip when: `fusion_price.py` shows S, G and H together a small share of the cycle at the served batch, and `roofline run` puts the step near its byte floor.

## What this layer is, and how it reaches the reward

A decode step is one replay of a captured graph of several hundred to a few thousand kernels. Its time is the byte
floor F (weights, plus KV and recurrent state read for every row, over the bandwidth `roofline` measured) plus what each
kernel boundary adds: the launch gap and the drain of the previous kernel's last wave (tail), the next kernel's
pipeline fill before its first bytes arrive, idle SMs while a narrow kernel runs, and the host seam between replays.
Fusion and graph work remove the boundary costs and nothing else; they do not make the expert stream or the KV reads
cheaper, which are bytes (serving-kernels, serving-speculative-decoding, serving-cache).

- **Per-token latency** (`run.decode_p10`) is where it shows first: at batch 1-8 the boundaries are a large part of a
  small step.
- **Throughput at load** moves only by the step time at the batch you serve. Bytes grow with batch and context and
  boundaries do not, so the share fusion can act on falls as load grows: measure it at the committed load, not at c=1.
- **TTFT** moves through the short extend steps of agentic turns (a few hundred new tokens on a cached context), which
  are launch-bound like decode: prefill graphs and the same fusions act there (`run.ttft_p90`).
- **Income** moves only if a faster step lets more load fit or more requests pay: a closed-loop lane sitting in its own
  think gap gains nothing from a faster step, so a faster step and a better decode p10 can come with lower income. Price
  the channel (`workload.py`, serving-fundamentals) before building (records: `explore examples --layer fusion --signal
  run.income`).

## Price it: one boot log, one trace, one roofline

1. `graph_padding.py SERVER_LOG --step-ms A,B --add 4` (A, B from `decode_split.py curve` on `roofline run M<k> --json`):
   the share of logged decode steps outside a graph, padded verify/decode rows, prefill batches outside a graph, the
   capture sizes that remove most padding, and each runner's boot seconds and GB.
2. `fusion_price.py TRACE --bs B` on a repeat run's trace at the served batch: per cycle T, busy, S (kernels under
   20 us), G (idle between kernels of one replay), H (idle at a replay seam or around eager launches), eager kernels,
   the chains of small kernels by family with their fused bound, and the time in launches narrower than the SM count.
3. `roofline run M<k>`: F and the GEMMs' distance from their own floor (E). `roofline step TRACE` gives the families.

The ceiling for everything here is about G + H + (chain bounds) + E. Worked example, with made-up numbers to show the
arithmetic (measure yours): a verify cycle at B = 8 with 4 draft steps (V = 5 verify tokens = `--speculative-num-draft-tokens`, 40 verify rows), T = 20.0 ms, F = 14.0 ms.

- fusion_price prints G 0.6 ms, H 1.4 ms, chains bounded at 2.1 ms (`norm > FP8 activation quant` 0.5 ms,
  `GDN glue > GDN conv` 1.2 ms, `attention glue > KV write` 0.4 ms). Ceiling 4.1 ms of 20.0, 20.5%; T - F = 6.0 ms, so
  1.9 ms sits in GEMMs above their floor and kernels the chains do not cover.
- PDL acts on G: at most 0.6 ms (3%). The GDN chain is the largest single region: 1.2 ms (6%). H at 1.4 ms (7%) is the
  host seam: post-verify capture and staging, not a kernel.
- To the run: with decode 65% of GPU time (`explore map`, `map.decode`), the 4.1 ms ceiling is at most
  0.65 x 20.5% = 13% of GPU time, and only the part that becomes admitted load or shorter tokens pays. A region whose
  bound is under about 1% of T is not worth a builder; per-op fusions measured 0-1% end to end each upstream.
- Padding, from graph_padding: 12% padded rows with B = 0.06 ms a row at 40 rows is 0.12 x 40 / 0.88 x 0.06 = 0.33 ms a
  step (1.6%), before any kernel work: capture the batches the lanes produce.

Record each number: `explore fact "..." --from M<k>`. What these shares came to on other engines and models, as
development measurements, is in the records (`explore examples --layer fusion --signal step.small_kernels`); measure yours.

## From the measurement to the entry

| what the scripts show | entry (techniques.md) | first check |
|---|---|---|
| decode lines `cuda graph: False`, or padded rows x B a few % of the step | Decode and verify graph ladders | draft runners' ladders too; boot GB against the pools |
| prefill lines `cuda graph: False`, H at the breaks of extend steps, short-turn TTFT | Prefill and extend steps replayed in graphs | `eager_on_graph(` sites on your layer types |
| H large, speculation on, batch 1-8 | Post-verify and draft work captured; Host syncs and input staging; Attention metadata in one graph launch | is overlap on (boot log): if not, serving-runtime first |
| H large, no speculation | serving-runtime (the loop, overlap) | `step.schedule_cpu`, the scheduler thread's core |
| G a few % of T | Programmatic dependent launch | which top kernels lack `gdc_wait` |
| chain `norm > FP8 activation quant` | Residual, norm and next-GEMM input quant | does stock quantise here |
| chain `attention glue > KV write` | QK-norm, RoPE and KV-cache write | which fused kernels your model file calls |
| `activation` kernels between GEMMs | Gated activation and residual add in the GEMM epilogue | the GEMM's own floor first |
| chains of `GDN glue / conv / recurrent`; narrow launches at 1-4 requests | Linear-attention decode and verify region fused | `GDN kernel dispatcher:` in the boot log |
| `MoE routing` chain, shared expert serial | MoE front | `forward_normal_dual_stream` in your MoE block |
| `torch glue (eager)` family | torch.compile over the decode step | boot time against the start limit |
| S + G spread over all families at B <= 8, T/F well above 1 | Persistent kernel per layer, then Whole-step megakernel | the row cap your verify needs |
| T/F near 1 | nothing here: the step is bytes | serving-kernels, serving-speculative-decoding |

## What the field has measured (author and vendor numbers, none re-measured)

- **One op at a time: 0-1% end to end each.** SGLang #32645 (GDN split + conv: the op 44-45% faster, +0.45-0.76%
  req/s); #44812 (norm + FP8 input quant: 2.33 to 1.68 us a call, closed as neutral). Fuse a region, not an op.
- **Host seam and GPU fusion multiply.** #45474 (merged after 0.5.22): post-verify capture and staging +6.6% alone; a
  megakernel plugin +8.4% alone; both +82.8%. Its in-graph linear-attention extend halved 256-token TTFT on its setup.
- **PDL**, vLLM #64846 (open, a GDN MoE hybrid): TPOT -3.2% at c=1, -1.1% at c=8, none at c=32; about 0.45 us of
  launch gap a kernel without it.
- **Split-V GDN verify**, vLLM #65874 (merged; an H100 at 1 request): 26.2 to 14.3 us a kernel, +12.7% output tokens/s,
  no change from 8 requests.
- **Graphs for prefill**: SGLang's breakable graphs (default for prefill in 0.5.22) report 1.70x over eager prefill and
  full capture 1.93x on the authors' model; vLLM's default mode is full graphs for uniform decode and piecewise graphs
  (attention eager) for the rest; TensorRT-LLM captures prefill piecewise or breakable and fuses AllReduce + RMSNorm
  (+ quant) on the graph.
- **Compiler fusion**: vLLM's torch.compile passes fuse RMSNorm+quant, SiLU-mul+quant and attention+quant (the last two
  up to 8% and 7% on its authors' setups); gpt-fast showed compile + graphs taking batch-1 decode from overhead-bound to 72% of
  bandwidth. llama.cpp's fused norm, top-k MoE and gate/up GEMV gave 17-43% token generation together, no single PR
  over 10%, less at long context.
- **Megakernels, and the gain shrinks with batch everywhere**: Hazy Research's 1B-model megakernel at batch 1 (under 1 ms a
  forward on an H100 per their blog, 78% of bandwidth against at most 50% for the engines; their model of the cost:
  7 kernels a layer x 16 layers x 5 us of stall turns a memory-limited 1,350 forwards/s into 770); Cohere's published
  H100 BF16 MoE megakernel, 1.58x vLLM at batch 1 and 1.14-1.32x at batch 8; vLLM RFC #60904 (AMD mono-kernels):
  2,459 launches a step to 210, 2.31x at batch 1, 1.51x at batch 8; AMD's per-layer K1/K2 (SGLang #43558): -37.6% to -41.4%
  TPOT at c=1-4, nothing above its row cap; MPK (Mirage, OSDI'26) up to 1.7x lower latency; Event Tensor compiles
  dynamic-shape megakernels. Mirage's draft PR #746 for a GDN MoE hybrid still had a realized step 1.41-1.88x its own
  critical path at batch 1-16. The sgl-nvidia-mega plugin's README lists only Blackwell-class and newer GPUs: none of
  its kernels serve an SM90 part. FlashInfer's persistent `BatchAttention` (#1137) runs prefill and decode rows in one
  launch that one graph captures for all lengths.

## The stages, smallest first

Each stage is a changed engine judged by its registered paired check against the parent (a quick check: a fused step is
local to a request; the stack it joins is then validated on full traffic); its measurement says whether the next is where
the time now is. 0) The host seam (H): post-verify capture, one-launch staging, metadata glue graph. 1) Coverage:
ladders fitted to the traffic's batches, prefill and extend in graphs. 2) PDL on the stock kernels (G). 3) One fused
region per layer type, the largest chain first: GDN decode/verify, the boundary norm+quant, QK-norm+RoPE+KV write, the
MoE front. Write it in Triton, inside the decode graph, launched with PDL. 4) A persistent kernel per layer, sized for
the verify rows you run. 5) The whole step, when 4 shows the layer boundaries are what is left. Never drop a stage
because it looks long: build its smallest part (one layer type, one batch width) and measure it.

## Build it the way the megakernel plugins do

SGLang's megakernel plugin layer (#44945, after 0.5.22) and the AMD K1/K2 port show the discipline; copy it, not the
kernels:

- **A stock implementation of each region first**, through the same entry, reproducing the engine bit for bit; then
  replace one region at a time behind a switch (an env var listing the regions, empty meaning all stock), so a wrong
  token bisects to one region.
- **Built at load, never in a step**: compile and allocate every covered width before the KV pool is sized, and count
  the boot against acceptance's start limit (a torch.compile boot can take a large share of it: time yours).
- **Coverage decided by host state only** (forward mode, row count), so a captured graph replays the decision made at
  capture; refuse at startup, listing every unmet reason, any setup the path does not cover (#44945 does both); never
  fall back silently per step.
- **No allocation and no new eager region inside the graph**: a fused op that landed in a breakable graph's eager part
  made vLLM #56344's step 4% slower while its kernel was faster.
- **No weight copies**: a repacked copy takes memory from the KV and state pools, which cap concurrency.

## Correctness and precision

- Each tensor stays in its task dtype: fp32 recurrent state, bf16 activations, the reference launch's KV dtype, FP8
  quant exactly where stock quantises. Reordering a reduction is allowed; a lower dtype never is. Default to the
  bitwise path; a kernel that changes rounding without lowering a dtype (quantising the fp32 normed value instead of
  the bf16-rounded one) is an order change: record it as such.
- Test each region against stock at every captured batch and verify width: batch 1, a padding slot, the largest verify
  width, a ragged tail, page boundaries, slot reuse, and graph replay. Freeze greedy outputs before the first region and
  diff after each; `parity-check` against the parent before any traffic run, `echo-check` after a cache or state change.
- Speculative verify: the fused verify writes the per-token states or replay window the commit reads, and rejected
  tokens leave the state as stock does; test forced rejections and all-accept. A verify step has `batch x V` rows
  (`V = steps + 1 = --speculative-num-draft-tokens`); size any row cap from the largest batch and verify width you commit.
- Pin autotuned tactics per row count, or the same request changes bits between launches.

## How it fails

Spin-waits that never end (a grid larger than the resident CTAs, counters that count arrivals without identity, a
device printf behind the resident grid); small stages that leave most SMs idle; shared-memory overrun at a new width; a
router that drops rows past the first CTA block; a row cap below batch x (k + 1); MoE kernels tested only on uniform
routing; a host value read inside a captured region (frozen at capture: acceptance collapses with correct-looking
output); a capture that silently runs the stock path. Run every candidate under a timeout, and see the boot log name
your path on the live server (an `ARMED:` line of your own) before trusting a measurement.

## Integrating

As a builder, write it in your worktree and deliver the patch (your brief); the main agent applies it to /ref/sglang,
relaunches and captures it. As the main agent: edit /ref/sglang, measure, capture (CLAUDE.md). The plugin framework
(`--enable-nvidia-megakernel`) is not in the pinned 0.5.22; patching the model's forward behind your own switch is the
smaller change. `kda` prices and prototypes a region from the trace; `prior-art` (the outer loop's scout, where one runs) finds the
newest kernel for it;
`mirage-engineer` knows MPK; serving-kernels has the kernel-writing loop.

## Retrieve more

```bash
techniques --skill serving-fusion; techniques --signal step.small_kernels; techniques --signal log.graph_share
techniques show "Post-verify and draft work captured with the verify"
python3 skills/serving-fusion/scripts/fusion_price.py TRACE.json.gz --bs 8 --top 15
python3 skills/serving-fusion/scripts/graph_padding.py "$SERVER_LOG" --step-ms A,B --add 4
refs grep "gdc_wait|launch_pdl|griddepcontrol" --repos sglang,vllm,fla
refs grep "eager_on_graph|BreakableCUDAGraph|cudagraph_mode|FULL_AND_PIECEWISE" --repos sglang,vllm
refs grep "fused_add_rmsnorm|rms_norm.*quant|silu_and_mul.*quant|fused_qk_norm_rope" --repos sglang,vllm,deepinfer
refs grep "megakernel|persistent|mailbox|task_graph" --repos sglang,vllm,deepinfer
prsearch search "post verify cuda graph"; prsearch search "programmatic dependent launch"; prsearch search "megakernel"
prsearch show sglang 45474 --files --diff
cd /ref/sglang/python/sglang
grep -n "def generate_decode_cuda_graph_batch_sizes\|def generate_prefill_cuda_graph_batch_sizes" srt/arg_groups/cuda_graph_hook.py
grep -rn "eager_on_graph(" srt/layers | head                      # what breaks the prefill graph
grep -n "SGLANG_ENABLE_METADATA_GLUE_GRAPH\|SGLANG_ENABLE_SINGLE_CG_DRAFT" srt/environ.py
grep -rln "gdc_wait\|launch_pdl" kernels/ops | wc -l                # Triton kernels already on PDL
grep -n "Capture .* graph end\|cuda graph: False" "$SERVER_LOG" | head
```

Verified against SGLang 0.5.22 (baa9bef) on 2026-11-20: every flag, SGLANG_* variable, function and file named here
and in techniques.md, by grep over the tagged source.
