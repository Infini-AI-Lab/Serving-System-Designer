# Techniques: the prefill step and its share of the GPU

This catalog is short on purpose. Prefill techniques that belong to a layer are in that layer's catalog (ordering and
admission in serving-scheduler, prefix reuse in serving-cache, attention and GEMM kernels in
serving-kernels, launch flags in serving-engagement, ingest in serving-runtime) and are found by signal:
`techniques --stage prefill`, `techniques --signal map.cold_prefill`, `techniques --signal map.warm_wait`. The entries
here are the ones whose subject is the prefill step itself: how large it is at a given depth, how much of a step's
budget one long prompt may take, how it is cut so decode does not wait behind it, and what a small extend pays in
fixed cost. All keep what the model computes; parity is checked as for any change of batch composition.

## Chunk sized to a time budget at the request's depth
- signals: step.prefill_ms, run.decode_p10, run.ttft_p90, map.cold_prefill
- stage: prefill
- mechanism: a chunk of c tokens at depth L costs about t0 + a x c + b x c x (L + c/2), so a fixed chunk's step time,
  which every streaming request waits through, grows along a long prompt, and a warm turn's first chunk already starts
  deep. Choose each chunk as the root of T(c, L) = budget: shallow chunks grow (fewer steps and fewer decode rounds
  between them, so an earlier first token), deep ones shrink (a bounded decode stall). The budget is set in ms from the
  stream-speed margin, not from the size of the first chunk.
- where: managers/scheduler_components/dynamic_chunk_sizer.py: `DynamicChunkSizer` profiles prefills at startup
  (`_profile_prefill_latency`), `ChunkSizePredictor` fits f(L) = aL^2 + bL + c and solves f(L + x) - f(L) = target,
  smoothed by `SGLANG_DYNAMIC_CHUNKING_SMOOTH_FACTOR`, at least a quarter of the base chunk. `maybe_init_dynamic_chunk_sizer`
  in managers/scheduler.py builds it only when `enable_dynamic_chunking` and pp_size > 1, and `_get_new_batch_prefill_raw`
  applies it only to a request already being chunked. On one GPU it is a patch: lift the gate, set the target in ms,
  size the first chunk of every request from its matched prefix, and let shallow chunks exceed the base up to
  `max_prefill_tokens` (the activation reserve and the prefill graph buckets must cover the largest).
- measure: `prefill_curve.py fit` (skills/serving-prefill/scripts) on probe samples: the chunk table shows step ms of
  one chunk size at depth 0 and at the deep end of the traffic's prompts; when they differ several times over, a fixed
  chunk is either stalling decode at depth or wasting steps when shallow. The numbers that must move: `run.decode_p10`
  and cold requests' first-token p50, read in the same run.
- bound: the cold-prompt rows of the chunk table: compute plus between-chunk seconds at the fixed chunk against the
  depth-sized schedule, times the cold requests' count, over request time; plus the stall part of stream time
  (serving-decode) that the deep steps carried.
- fails: the fit is taken at startup on an idle GPU and under-reads steps that share bandwidth with decode; the
  quadratic fit of cumulative time misplaces short extends at deep prefixes, where fixed cost dominates; chunks above the
  captured prefill graph sizes run eager; a model with recurrent state checkpoints at chunk boundaries, so moving the
  boundaries moves where a later turn can resume (serving-cache).
- sources: https://github.com/sgl-project/sglang/blob/v0.5.22/python/sglang/srt/managers/scheduler_components/dynamic_chunk_sizer.py;
  https://lmsys.org/blog/2026-01-15-chunked-pipeline; https://arxiv.org/abs/2403.02310

```bash
# the sizer exists, and the gate that keeps it off on one GPU
grep -n "enable_dynamic_chunking and get_parallel().pp_size > 1" /ref/sglang/python/sglang/srt/managers/scheduler.py
grep -n "def predict_next_chunk_size\|base_chunk_size // 4" /ref/sglang/python/sglang/srt/managers/scheduler_components/dynamic_chunk_sizer.py
```

## Budget kept for short extends while a long prompt is chunked
- signals: map.warm_wait, run.ttft_p90, log.pending_tokens, log.queue
- stage: prefill
- mechanism: the engine chunks one request at a time and gives it the step's budget before the waiting queue; when its
  chunk is the whole budget, a warm turn that arrives during a long cold prompt waits for all of its remaining chunks,
  although its own work is one small extend. Keep part of each step's budget for waiting requests whose remaining
  prefill is short and shrink the active chunk by that much, or allow several partial prefills at once with a cap on
  how many long ones run together. The short ones finish in the next step; the long prompt's first token moves later by
  the share it gave up.
- where: one `chunked_req` in managers/scheduler.py (`_get_new_batch_prefill_raw` calls `add_chunked_req` before the
  queue); `shortest_prefill_chunk_limit` in managers/schedule_policy.py already reserves budget this way, but only
  under `--schedule-policy shortest-prefill-first` and only for waiting requests shorter than the chunked remainder.
  Under another order it is a patch at the same call. Another engine exposes the same idea as `max_num_partial_prefills`,
  `max_long_partial_prefills` and `long_prefill_token_threshold`.
- measure: the share of prefill steps that were one request's full chunk while requests queued (script); warm
  requests' "everything else" seconds in `prefill_curve.py ttft`. It applies when both are large together. The numbers
  that must move: warm first-token p90, with the cold requests' p50 and `run.ttft_p90` read in the same run.
- bound: warm arrivals during chunked steps times half the remaining chunks times the step time, over request time;
  subtract what the reserve adds to the cold prompts (the reserved share of each of their chunks).
- fails: budget reserved for requests that cannot be admitted (KV, a state slot, the running cap) slows the long
  prompt for nothing; cold prompts are often the p90, so `run.ttft_p90` can rise while the mean falls; refusing or
  starving cold work on closed-loop lanes stalls those lanes (the records' failures.md W7); the order of the queue
  still decides which short request gets the reserve (serving-scheduler).
- sources: https://github.com/sgl-project/sglang/blob/v0.5.22/python/sglang/srt/managers/schedule_policy.py;
  https://docs.vllm.ai/en/v0.10.2/api/vllm/config/scheduler.html;
  https://huggingface.co/blog/tngtech/llm-performance-blocked-by-long-prompts

```python
import re, sys     # usage: python3 hol.py /tmp/server.log    head-of-line steps in the engine's prefill log
text = open(sys.argv[1], errors="replace").read()
chunk = int(re.findall(r"'chunked_prefill_size': (\d+)", text)[-1])
steps = hol = 0
for m in re.finditer(r"Prefill batch.*?#new-seq: (\d+), #new-token: (\d+).*?#queue-req: (\d+)", text):
    steps += 1
    seqs, new, queued = map(int, m.groups())
    hol += seqs == 1 and new >= chunk and queued > 0
print(f"{hol} of {steps} prefill steps were one request's full {chunk}-token chunk with requests queued ({hol / max(steps, 1):.0%})")
```

## Prefill run in layer slices between decode steps
- signals: run.decode_p10, step.prefill_ms, hw.prefill_tensor, run.ttft_p90
- stage: prefill
- mechanism: instead of cutting a prompt into smaller token chunks (each pays t0, and below the memory-bound size the
  whole weight read), run one large prefill batch through the layers a group at a time and run a decode step between
  groups. The stall per decode step falls to about T(c, L) / g for g groups while the prefill keeps the large chunk's
  tokens/s; the prefill's own time is unchanged and its first token comes later by g - 1 decode steps.
- where: `forward_split_prefill` in model_executor/model_runner.py and in each model class that implements it
  (`grep -rln "def forward_split_prefill" models/`); `ForwardMode.SPLIT_PREFILL`; `split_index` and
  `split_forward_count` on the batch (managers/schedule_batch.py). Only `event_loop_pdmux` (multiplex/multiplexing_mixin.py)
  drives it today. A plain-loop version is a patch: keep the split batch across scheduler iterations and alternate a
  slice with the running decode batch.
- measure: the chunk table of `prefill_curve.py fit` against the stall budget: it applies when the chunk that meets the
  budget is below the memory-bound size or has a large fixed share, so smaller chunks lose tokens/s; when a chunk above
  that size meets the budget, smaller chunks give the same stall with no build. The numbers that must move:
  `run.decode_p10` at the same chunk, or prefill tokens/s at the same decode tail.
- bound: (tokens/s at the large chunk minus tokens/s at the chunk that meets the same stall) over the latter, times
  the GPU's prefill share (`hw.prefill_share`); plus the stall part of stream time it removes.
- fails: a model class without `forward_split_prefill` (in this build the classes with recurrent layers have none, and
  their state between slices would have to be kept); the slice's activations stay resident across decode steps;
  attention metadata built for the batch must survive the decode step in between; slices run outside captured graphs;
  first-token time of every sliced prompt rises.
- sources: https://github.com/sgl-project/sglang/blob/v0.5.22/python/sglang/srt/multiplex/multiplexing_mixin.py;
  https://arxiv.org/abs/2504.14489; https://lmsys.org/blog/2025-09-28-pdmux

```bash
# which model classes can run a prefill in layer slices
grep -rln "def forward_split_prefill" /ref/sglang/python/sglang/srt/models | xargs -n1 basename
grep -n "def forward_split_prefill" -A12 /ref/sglang/python/sglang/srt/model_executor/model_runner.py
```

## Prefill and decode on separate SM partitions at once
- signals: run.decode_p10, run.ttft_p90, step.prefill_ms, hw.prefill_tensor, hw.decode_hbm
- stage: prefill
- mechanism: decode is bandwidth bound and leaves SMs idle; prefill is compute bound. Green contexts split the GPU's
  SMs into groups on separate streams: decode runs every step on a partition sized by its batch, prefill runs on the
  rest in layer slices, so decode never waits a chunk and prefill uses what decode leaves. The partition is chosen per
  decode batch from a table profiled once for the model and GPU.
- where: `--enable-pdmux`, `--pdmux-config-path` (YAML read by multiplex/pdmux_context.py: `sm_group_num`,
  `manual_divisions` as [prefill_sm, decode_sm, decode_bs_threshold], `decode_bs_divisor`, `split_forward_token_budget`);
  `event_loop_pdmux` and `adjust_stream_groups` in multiplex/multiplexing_mixin.py; green-context streams in
  sgl_kernel (kernels/aot/python/sgl_kernel/spatial.py). arg_groups/validation_hook.py requires pp_size 1, chunked
  prefill off (`--chunked-prefill-size -1`), no disaggregation and `--disable-overlap-schedule`, and warns from torch 2.7.
- measure: first the constraints and the model class (script). Then the stall part of stream time (serving-decode)
  large together with a GPU prefill share that keeps both partitions busy, and SM activity of decode-only windows in
  `roofline run` well under the full device. The numbers that must move: `run.decode_p10` and `run.ttft_p90` together
  at the same load, then income one load step up.
- bound: the stall part of stream time, plus decode-window seconds the prefill partition can fill: at most
  `hw.prefill_share` of the window moved under decode; bandwidth is not partitioned, so a bandwidth-bound decode on
  fewer SMs slows by what the profiled table shows.
- fails: it gives up overlap scheduling (host gaps return) and chunked prefill (a whole prompt's activations at once);
  only classes with `forward_split_prefill`; the tree speculative mode is refused with it; the authors reproduced their
  results on torch 2.6 and report overhead with newer torch; the table is per model and GPU; a decode partition sized
  for one batch is wrong at another.
- sources: https://lmsys.org/blog/2025-09-28-pdmux; https://arxiv.org/abs/2504.14489; https://arxiv.org/abs/2504.19867;
  https://arxiv.org/abs/2507.06608; https://github.com/sgl-project/sglang/blob/v0.5.22/python/sglang/srt/multiplex/pdmux_context.py

```bash
# what PD multiplexing requires in this build, and what refuses it
grep -n "Check pdmux" -A14 /ref/sglang/python/sglang/srt/arg_groups/validation_hook.py
grep -rn "enable_pdmux" /ref/sglang/python/sglang/srt/arg_groups/speculative_hook.py /ref/sglang/python/sglang/srt/arg_groups/parallel_hook.py
```

## Small extends inside the prefill graph
- signals: step.small_kernels, step.prefill_ms, map.warm_wait, kernel.torch_glue
- stage: prefill
- mechanism: most turns of a multi-turn session prefill a short suffix over a deep cached prefix. Below the
  memory-bound size such a step costs launches and host work across every layer, not tokens. A prefill CUDA graph
  replays the transformer body at a padded token count (attention metadata and the logits tail run outside it), so a
  small extend costs its GPU work instead of hundreds of launches.
- where: model_executor/runner/prefill_cuda_graph_runner.py (backends `breakable`, the default on CUDA, `full`,
  `disabled`); `--cuda-graph-backend-prefill`, `--cuda-graph-max-bs-prefill` (token buckets from
  `generate_prefill_cuda_graph_batch_sizes` in arg_groups/cuda_graph_hook.py, up to the chunk size by default),
  `--disable-prefill-cuda-graph`; auto-disable rules in `disable_breakable_cudagraph_if_incompatible` and
  arg_groups/model_hook.py; replay refused in `can_replay_locally` (above the largest bucket, padding over
  `_MAX_PREFILL_CUDA_GRAPH_PADDING_FACTOR`, logprobs, some mixed batches). Each `Prefill batch` log line says which ran.
- measure: the eager share of prefill steps by size (script) and the boot line `Disable prefill CUDA graph because`;
  step ms of the small EXTEND rows in `roofline step` with and without. The numbers that must move: `step.prefill_ms`
  of the small buckets, and the warm requests' own work in `prefill_curve.py ttft`.
- bound: small eager steps in the window times (eager ms minus graph ms), over request time; the seconds land in
  `map.warm_wait` and, for steps that stalled decode, in the stall part of stream time.
- fails: the graph pool and buffers take memory from the KV pool, and a launch may turn the prefill graph off on purpose
  to free it: price both sides with `cache.capacity_loss`; padding to a bucket wastes up to the padding factor; breaks
  around attention leave part of the step eager; a model kind or feature the rules exclude runs eager whatever the
  flag; captures grow with the chunk size (the records' negatives.md N10).
- sources: https://github.com/sgl-project/sglang/blob/v0.5.22/python/sglang/srt/model_executor/runner/prefill_cuda_graph_runner.py;
  https://github.com/sgl-project/sglang/blob/v0.5.22/python/sglang/srt/arg_groups/cuda_graph_hook.py

```python
import re, sys, collections     # usage: python3 eager.py /tmp/server.log    prefill steps by size, and how many ran eager
rows = collections.defaultdict(lambda: [0, 0, 0])            # size bucket -> steps, eager steps, tokens
for line in open(sys.argv[1], errors="replace"):
    m = re.search(r"Prefill batch.*#new-token: (\d+).*cuda graph: (True|False)", line)
    if m:
        n = int(m.group(1)); b = 1 << max(0, n - 1).bit_length()
        rows[b][0] += 1; rows[b][1] += m.group(2) == "False"; rows[b][2] += n
for b, (k, e, t) in sorted(rows.items()):
    print(f"new tokens <= {b:>6}: {k:>6} prefill steps, {e / k:4.0%} eager, {t:>10,} tokens")
```
