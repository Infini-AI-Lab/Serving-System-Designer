# Techniques: the decode step over time

Decode techniques that belong to a layer are in that layer's catalog (speculative decoding, kernels, fusion, the
scheduler, the cache, the engine's host path) and are found by signal: `techniques --signal map.decode`,
`techniques --stage decode`. The entries here are the ones whose subject is the step itself over time and over the
device: how often it runs against prefill, how it shares the SMs with prefill, how often it returns to the host, what
it knows about its own cost, and what its spare compute or the host can carry. All keep the output of plain greedy or
sampled decoding. `skills/serving-decode/scripts/decode_split.py` (beside this page) prices most of them from one
filed run: `split` gives the stall, gap, draft, small-kernel and floor parts, `curve` gives a and b of C(B).

## Decode rounds between prefill batches
- signals: map.decode, run.decode_p10, step.prefill_ms, run.ttft_p90, log.pending_tokens
- stage: decode
- mechanism: after each prefill batch the scheduler runs k decode steps before it may start another prefill batch, so a
  streaming request waits at most one chunk in every k + 1 steps and the stall part of its stream time is about
  T_chunk / (T_chunk + k x C). A fixed k trades stream speed against prefill throughput at every load; an adaptive k
  (scaled by running over running plus waiting requests, armed only by long chunked prefills, or set from the margin
  to the stream-speed gate) gives the time back to prefill when the queue grows.
- where: `prefill_decode_interval`, `_should_defer_prefill` and `_arm_prefill_decode_interval` in managers/scheduler.py;
  model-specific defaults under arg_groups/model_overrides/ (read the boot log for the resolved value). An open
  upstream pull request scales k by running over running plus waiting. Another engine's router does the same with a
  ratio of waiting to running requests and a cap on tokens waited.
- measure: `decode_split.py split RESULT_DIR roofline.json`: the stall row (measured inter-token time against C / E at
  each request's batch) and the p10 stream speed with and without it; the prefill step p50 (`step.prefill_ms`). The
  numbers that must move: `run.decode_p10` up, with `run.ttft_p90` and prefill tokens/s read in the same run.
- bound: the decode share times the stall part of stream time times the part k removes (the measured stall part
  against T_chunk / (T_chunk + k x C)); subtract the prefill seconds it defers, which come back as first-token wait.
- fails: with closed-loop lanes a deferred prefill delays that lane's own next request, the running batch shrinks and
  prompt throughput falls (the records' failures.md W10 has the measured case); a fixed k set at one load caps admission
  at a higher one, so the queue grows while the batch stays small; it does nothing where decode rows already ride the
  prefill chunks; a default set for another kind of traffic can already be armed (an upstream issue reports one such
  default costing prompt throughput on uncached prompts).
- sources: https://github.com/sgl-project/sglang/blob/v0.5.22/python/sglang/srt/managers/scheduler.py;
  https://github.com/sgl-project/sglang/pull/51508; https://github.com/sgl-project/sglang/issues/50103;
  https://huggingface.co/docs/text-generation-inference/en/reference/launcher

```bash
# the interval this build resolves, and who sets a default for it
grep -n "prefill_decode_interval" /ref/sglang/python/sglang/srt/managers/scheduler.py | head -5
grep -rn "prefill_decode_interval" /ref/sglang/python/sglang/srt/arg_groups/model_overrides/
```

## Several decode steps per host pass
- signals: map.decode, step.busy, step.schedule_cpu, thread.scheduler, hw.cpu_thread
- stage: decode
- mechanism: run k forward steps back to back, feeding each step's chosen token to the next on the device, and return
  to the host for result processing, finish checks and admission once per k steps. Host work per token falls by k and
  the GPU does not wait between the k steps. Overlap scheduling hides host work behind the next forward; this removes
  the work that overlap cannot hide because it is longer than a step.
- where: the decode path of managers/scheduler.py (`run_batch`, `process_batch_result`) and managers/tp_worker.py; the
  input ids of the next step already stay on the device under overlap. The field is `num_continuous_decode_steps`:
  check that the build reads it (script), otherwise it is a patch: a loop over the captured decode graph with KV slots
  allocated k tokens ahead for every row.
- measure: the host-gap row of `decode_split.py split` (from a trace of a repeat run) and gap ms a step at the served
  batch with overlap on (`roofline step`, `step.busy`); the scheduler's exposed seconds by stage
  (`sglang:scheduler_stage_seconds_total`, serving-runtime). It applies when the gap repeats every step and is host
  work, not one synchronisation inside the step. The number that must move: gap ms per token.
- bound: the decode share times (1 - busy) times (1 - 1/k).
- fails: a row past its end runs up to k - 1 wasted steps unless the finish check also runs on the device; new requests
  and prefill chunks wait up to k steps, which is first-token tail; tokens reach the client in groups of k; the KV pool
  must hold k tokens ahead per row; it does not compose with speculative verify unless acceptance also runs on the
  device. One engine shipped it (the authors' post reports 28% throughput on a 70B model) and removed it when it
  retired the engine core that carried it.
- sources: https://vllm.ai/blog/2024-09-05-perf-update; https://github.com/vllm-project/vllm/pull/7000;
  https://github.com/vllm-project/vllm/pull/22138;
  https://github.com/sgl-project/sglang/blob/v0.5.22/python/sglang/srt/arg_groups/fields/schedule.py

```bash
# every file that names the field: if all are under arg_groups/ (where arguments are declared), nothing reads it
grep -rln "num_continuous_decode_steps" /ref/sglang/python/sglang
```

## Step-time table measured at boot
- signals: run.decode_p10, step.decode_ms, hw.decode_step, log.accept_len, step.prefill_ms
- stage: decode
- mechanism: time the captured decode and verify graphs once at startup, at each captured batch and width, and keep the
  table where the scheduler can read it. Policies that use fixed thresholds can then read a measured cost: the draft
  depth or verify width with the most tokens per ms, the largest batch under the stream-speed gate, the prefill chunk
  that fits a time budget. One table serves all three, and it is refreshed from live step times as contexts deepen.
- where: after graph capture in model_executor/ (the captured sizes are known there). Readers: the speculative depth
  policy (speculative/adaptive_spec_params.py), admission (`PrefillAdder` in managers/schedule_policy.py), and the chunk
  sizer, which already fits a prefill cost model the same way (managers/scheduler_components/dynamic_chunk_sizer.py,
  pipeline-parallel only). A one-model engine does this in `profile_decode_perf` (graph replays per captured batch,
  trimmed mean, cached by configuration).
- measure: `grep -rn "profile_and_fit\|profile_decode_perf" /ref/sglang/python` shows which policies already read a
  measured time; the table must agree with `decode_split.py curve` on the run's decode table at the batches it reached.
- bound: none of its own. It is the input of the policy that reads it: price that policy from its own entry
  (`techniques --signal log.accept_len`, `techniques --signal run.decode_p10`).
- fails: a table taken at empty context underestimates steps at served contexts, because the per-row cost b grows with
  context: add a context term or correct it from live steps; startup grows by captured sizes times repeats; a table
  taken before the pools fill misses the bandwidth the prefill takes.
- sources: https://github.com/deepseek-ai/DeepInfer/blob/main/deepinfer/worker/model_runner.py;
  https://github.com/sgl-project/sglang/blob/v0.5.22/python/sglang/srt/managers/scheduler_components/dynamic_chunk_sizer.py;
  https://arxiv.org/abs/2406.14066

## Prefill split by layers between decode steps
- signals: run.decode_p10, step.prefill_ms, map.decode, run.ttft_p90, kernel.moe_experts
- stage: decode
- mechanism: instead of cutting a prompt into token chunks, run the whole prompt through a group of contiguous layers
  per iteration and a full decode step between groups. Each decode stall is bounded by one group's prefill time, and
  each layer's weights are read once for the whole prompt rather than once per chunk; in a routed-expert model every
  chunk re-reads the union of experts its tokens touch, which a layer split does not repeat. Every layer still sees
  the whole prompt, so the output is that of an unsplit prefill.
- where: the forward exists: `ForwardMode.SPLIT_PREFILL` (model_executor/forward_batch_info.py),
  `ModelRunner.forward_split_prefill(forward_batch, forward_count=...)` (model_executor/model_runner.py), and each
  model's `forward_split_prefill(..., split_interval)` over `self.model.layers[start:end]`. Only the PD-multiplexing
  loop drives it today (`event_loop_pdmux` in multiplex/multiplexing_mixin.py: layers per call =
  `split_forward_token_budget // extend_num_tokens`, the batch's `split_index` advanced each call). The time-domain
  version is a patch to the normal loop: hold one split batch, run `forward_count` layers of it, then the decode
  batch, until `split_index` reaches the last layer; the attention metadata is built at `split_index == 0`.
- measure: the stall row of `decode_split.py split`; prefill step p50 and chunks per prompt (`step.prefill_ms`, the
  prefill lines' new tokens); for a routed-expert model, GB a prefill step in `roofline run` against the expert bytes
  one chunk touches. Numbers that must move: `run.decode_p10` at no worse `run.ttft_p90`, and prefill GB per token.
- bound: stall part of stream time times (1 - T_group / T_chunk), T_group = T_prompt / groups; plus, for routed
  experts, (chunks - 1) times the expert bytes a chunk reads over sustained bandwidth, per prompt, as prefill time.
- fails: only the model classes that define `forward_split_prefill` can do it (script); in this build no class with
  recurrent-state layers does, and a GDN or SSM layer would need its state carried between calls; the whole prompt's
  hidden states stay live between groups, so a long prompt needs a token cap per split; the prompt's own first token
  waits for the decode steps interleaved (groups x C); the PD-multiplexing path asserts chunked prefill off.
- sources: https://arxiv.org/abs/2510.08055;
  https://github.com/sgl-project/sglang/blob/v0.5.22/python/sglang/srt/multiplex/multiplexing_mixin.py;
  https://github.com/sgl-project/sglang/blob/v0.5.22/python/sglang/srt/model_executor/model_runner.py

```bash
# which model classes can run a prefill a few layers at a time
grep -rln "def forward_split_prefill" /ref/sglang/python/sglang/srt/models/ | xargs -n1 basename | sort | tr '\n' ' '
```

## Prefill and decode on SM partitions of one GPU
- signals: run.decode_p10, step.prefill_ms, map.decode, run.ttft_p90, hw.prefill_tensor
- stage: decode
- mechanism: prefill and decode run at the same time on two CUDA green-context streams that each own a share of the
  SMs. The decode partition is sized from the decode batch, so a decode step never waits for a prefill to finish; the
  prefill is fed in layer groups (entry above) so the split can be re-chosen between groups. SMs are partitioned and
  memory bandwidth is not: a decode step on its partition while prefill runs is slower than alone, but it does not
  stall. The published policy gives decode just enough SMs for the per-token gate and the rest to prefill.
- where: `--enable-pdmux`, `--pdmux-config-path` (YAML: `sm_group_num`, `manual_divisions` as [prefill_sm, decode_sm,
  decode_bs_threshold], `split_forward_token_budget`, `decode_bs_divisor`), `--sm-group-num`; multiplex/pdmux_context.py
  (`divide_sm`, `get_arch_constraints`), multiplex/multiplexing_mixin.py (`adjust_stream_groups`, `event_loop_pdmux`),
  `update_decode_attn_backend` (one decode attention backend per stream group); checks in
  arg_groups/validation_hook.py. The code calls the group policy a temporary demo, and the authors' post calls the
  integration a proof of concept.
- measure: the stall row of `decode_split.py split` (what it can remove) and its host-gap row (what it gives back,
  since the multiplexing loop runs without overlap); a profile with it on: decode step ms at the served batch on the
  decode partition against C(B), and prefill tokens/s on the prefill partition. Numbers that must move:
  `run.decode_p10` and `run.ttft_p90` together at the same load.
- bound: per token, at most the stall part's ms a token, minus (C_partition(B) - C(B)) / E for the slower step, minus
  the host gap that returns without overlap; prefill throughput scales with its SM share, which bounds TTFT.
- fails: validation requires chunked prefill off, the overlap schedule off, one pipeline stage and no disaggregation;
  the boot log warns of CUDA-graph slowdowns on newer torch; `get_arch_constraints` raises for compute capabilities
  outside 6.x to 9.x; the model class must define `forward_split_prefill`; the UNO speculative tree mode refuses it;
  with closed-loop lanes and a warm cache, prefill is short and the partition idles.
- sources: https://lmsys.org/blog/2025-09-28-pdmux; https://arxiv.org/abs/2504.14489;
  https://github.com/sgl-project/sglang/blob/v0.5.22/python/sglang/srt/multiplex/pdmux_context.py

```bash
# what turning it on turns off, and the SM split rules of this build
grep -n -A16 "Check pdmux" /ref/sglang/python/sglang/srt/arg_groups/validation_hook.py | grep assert
grep -n -A14 "def get_arch_constraints" /ref/sglang/python/sglang/srt/multiplex/pdmux_context.py
```

## Nano-batch overlap of compute-bound and bandwidth-bound work in one step
- signals: step.decode_ms, hw.decode_hbm, kernel.attention, kernel.gemm_bf16, ncu.tensor_pipe
- stage: decode
- mechanism: split the decode batch into two nano-batches and run them through each layer on two streams, offset so
  one nano-batch's attention (bound by KV bandwidth) runs while the other's dense projections (bound by compute once
  the rows are many) run. The step costs about the larger of the two resources instead of their sum. Each nano-batch
  reads the weights again, so it pays only where the projections are compute bound at the served batch.
- where: not in the engine for one GPU. The batch split exists for expert-parallel overlap:
  batch_overlap/two_batch_overlap.py (`TboForwardBatchPreparer`, `model_forward_stages`) and
  batch_overlap/operations_strategy.py, used by the model classes that define the operation stages; its flag needs
  attention DP (records: W15). A one-GPU version needs two child
  batches, a graph captured per child and stream, and attention and projections on different streams; NanoFlow's
  repository is the reference implementation (it also forms the next batch on the host ahead of the step).
- measure: `roofline step` on a decode trace at the served batch: attention and GEMM family ms a step both large;
  `roofline kernel --ncu` on the projection GEMM: tensor pipe high and DRAM moderate, and the attention kernel the
  reverse. `decode_split.py curve`: b x B large against a (the per-row work the attention adds). The number that must
  move: step ms at the served batch in the decode table.
- bound: min(T_attention, T_projections) a step times the part that overlaps, minus the second weight read (weight
  bytes over sustained bandwidth) and the doubled launches; zero when the projections are bandwidth bound.
- fails: at the batches a stream-speed gate allows, decode projections are often bandwidth bound, and then both
  nano-batches fight for HBM and the extra weight read is pure loss; routed experts are bandwidth bound at decode;
  two-stream graph capture and per-child metadata are new code; interference makes the overlap less than the min.
- sources: https://arxiv.org/abs/2408.12757; https://github.com/efeslab/Nanoflow;
  https://github.com/sgl-project/sglang/blob/v0.5.22/python/sglang/srt/batch_overlap/two_batch_overlap.py

## Decode attention of some rows on the host CPU
- signals: log.kv_pool, log.queue, map.decode, hw.cpu_thread, hw.pcie
- stage: decode
- mechanism: keep the KV of some running rows in host memory and compute those rows' decode attention on the CPU,
  while the GPU runs the projections, experts and output head for every row and attention for the rest. The batch
  grows past what the device KV pool holds, and each weight read is shared by more rows. The batch is split in two so
  the CPU's attention for one part overlaps the GPU's work for the other; a load-aware policy picks how many rows go
  to the host each step. The attention is exact; its result must match the device kernel's within the parity check.
- where: not in the engine. Host KV pools exist for prefix caching (mem_cache/memory_pool_host.py, serving-cache)
  without an attention path; NEO's repository (CPU attention kernels, the two-part pipeline) is the reference.
- measure: the batch held below the knee of the curve by KV (`decode_split.py curve`: served B under a / b) with a
  queue and a full KV pool (`log.queue`, `log.kv_pool`); spare host cores and memory bandwidth (`machine`). A host row
  costs its context times KV bytes a token, over host memory bandwidth, every step: that must fit inside C.
- bound: tokens/s from E x B / C(B) to E x (B + B_h) / C(B + B_h), with B_h at most C x host bandwidth / (KV bytes per
  row), and q, k, v and the attention output over PCIe each layer within the step; times the decode share.
- fails: long agentic contexts make a host row's KV large, so host bandwidth carries few rows; a CPU quota on the
  container caps it; a model whose per-row cost is recurrent state, not KV, gains little; per-layer PCIe round trips
  add to every step; the authors' gains are largest on small GPUs with a large host (they report 14% on their largest
  GPU).
- sources: https://arxiv.org/abs/2411.01142; https://github.com/NEO-MLSys25/NEO

## Lookahead decoding from the model's own guesses
- signals: map.decode, log.accept_len, hw.decode_hbm, step.decode_ms
- stage: decode
- mechanism: with no draft model, each step also runs a window of guessed future positions (a parallel fixed-point
  refinement) and keeps the n-grams those guesses form. A verify branch in the same forward checks the candidate
  n-grams that start at the current token, and the longest one equal to the model's own greedy choices is committed.
  A bandwidth-bound step has compute to spare, so the extra rows ride the weight read; the output is that of greedy
  decoding.
- where: not in the engine. The nearest machinery is the tree-verify attention mask and accept path of the speculative
  workers (speculative/eagle_utils.py) and the n-gram draft path; the authors' code is a reference for the two-branch
  mask.
- measure: SM activity and tensor use of the decode phase in `roofline run` (far under the compute ceiling at the
  served batch), no draft head in the checkpoint, and little repeated text in the traffic (where text repeats, lookup
  drafts cost less). `decode_split.py curve` gives the price of the extra rows: b per row at the served batch. The
  number that must move: tokens committed per step over step ms, at the served batch.
- bound: as for any speculation: E / C at the served batch against 1 / C of plain decoding, with the extra rows per
  request (window times n-gram length, plus the verify branch) priced by the per-row term of the step curve.
- fails: rows per request multiply, so at a filled batch the step turns compute bound and the gain goes; a model with
  recurrent state needs a state per guessed position; it needs a per-row attention mask the plain decode graph does
  not capture; the authors' gains are for single streams.
- sources: https://arxiv.org/abs/2402.02057; https://github.com/hao-ai-lab/LookaheadDecoding
