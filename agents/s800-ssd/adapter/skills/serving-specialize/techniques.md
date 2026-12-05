# Specialization techniques

Changes that use what is special about one model's structure, one GPU and one kind of traffic: recurrent state,
draft heads, experts, vision towers, MLA, per-layer caches, the fixed shapes a load (c=N) produces. None lowers
precision or approximates attention. The arithmetic per structure is in architectures.md and moe.md; the generic
machinery is elsewhere (state checkpoints and the pool split: serving-cache; recurrence, attention and MoE kernels:
serving-kernels; graphs and fusion: serving-fusion; draft depth in general: serving-speculative-decoding). Confirm a
flag in the pinned engine before planning on it: `grep -rn <field> /ref/sglang/python/sglang/srt/arg_groups/`.

## Verify without a state copy per draft token (recurrent layers)
- signals: log.state_per_request, kernel.gdn_verify_state, log.state_pool, kernel.state_commit, map.decode
- stage: memory
- mechanism: speculation on a gated-delta or SSM layer must be able to return to the state after any accepted
  prefix. The stock path allocates `intermediate_ssm_state_cache` across every Mamba pool slot and verify token —
  `(max_mamba_cache_size + 1) x V` SSM-state slots (`V = speculative_num_draft_tokens = steps + 1`) — and writes `V`
  SSM states per active request each step. ReplaySSM keeps the checkpoint plus a ring of each draft step's inputs,
  computes the verify outputs from both under a causal mask, and folds only the accepted prefix into the fp32
  checkpoint (`intermediate_conv_window_cache` and the ReplaySSM ring buffer remain).
- where: `--enable-linear-replayssm-spec` (arg_groups/fields/exec_.py; guards in arg_groups/attention_hook.py: topk
  None or 1, a triton or flashinfer decode backend, `SGLANG_RAGGED_VERIFY_MODE` static unless the KDA fold family, not
  with `--enable-linear-replayssm`); `intermediate_ssm_state_cache` is then not allocated (mem_cache/memory_pool.py);
  kernels/ops/attention/fla/gdn_replayssm_spec_decode.py. Block drafts (DFLASH, DSPARK) on a gated-delta target are
  upstream #46185, merged after 0.5.22: a backport.
- measure: `scripts/layer_cost.py config.json --batch B --draft D` prints the snapshot GB per step and the slots per
  request; the boot log's `Mamba Cache is allocated` line (its intermediate size) and `max_running_requests is capped to
  N by the mamba state cache`. It applies when that scratch is a large share of the state budget, or log.state_pool
  binds while KV is free.
- bound: memory: `(max_mamba_cache_size + 1) x V x ssm_state_per_request` (minus the ReplaySSM ring buffer) back to the
  pool, as running requests when the state pool binds, else as KV tokens; time: `B x V x ssm_state_bytes / bandwidth`
  per step and kernel.gdn_verify_state's share.
- fails: tree drafts are refused; the fold must keep the checkpoint's fp32 state (a lower state dtype is forbidden);
  accumulation order differs from the snapshot path, so greedy outputs must match token for token on long
  generations at batch 1 and at full batch before anything else; a ring too short for the draft fails at boot.
- sources: https://tridao.me/blog/2026/replayssm/; https://github.com/sgl-project/sglang/pull/46185; https://arxiv.org/abs/2412.06464

```bash
grep -n "Mamba Cache is allocated\|by the mamba state cache\|GDN kernel dispatcher" /workspace/logs/server.log
python3 skills/serving-specialize/scripts/layer_cost.py $MODEL_PATH/config.json --batch 32 --draft 3
```

## Prefill only the rows a draft head reads back
- signals: map.cold_prefill, step.prefill_ms, step.draft, hw.prefill_share
- stage: prefill
- mechanism: after a target prefill, a one-layer MTP or NEXTN draft runs its whole forward over every prompt row to
  fill its KV, but later steps read only its K/V at those rows and its output at each request's last row. Split it: a
  KV-only pass over all but the last row (embedding, the hidden-state projection, norm, K/V projection, cache write)
  and the full layer on the last row. Attention, MLP or MoE, the final norm and logits over the other rows go; the K/V
  written are the same computation on the same inputs.
- where: `_draft_extend_for_prefill` in speculative/eagle_worker_v2.py (it already captures only the LAST hidden
  state); the draft model files (`ls /ref/sglang/python/sglang/srt/models | grep -i "mtp\|nextn"`); upstream #46784
  (open) does this for one family's sparse-attention drafts: read its split rule and its graph bound.
- measure: `scripts/layer_share.py prefill.trace.json.gz --stage prefill` prints the draft forward's kernels apart
  (`prefill (draft forward)`) beside the target's; it applies when that is a visible share of prefill on long
  uncached prompts.
- bound: map.cold_prefill x (draft share of prefill GPU time) x (1 - KV-only cost / full draft cost); the KV-only cost
  is about the K/V projection's FLOPs against the draft layer's (layer_cost.py rows).
- fails: in a draft of several layers only the last can be cut (each layer's output at every row feeds the next
  one's K/V); short or cached prompts leave little to cut; a captured prefill graph must cover the split shapes; K/V
  must be bitwise equal per chunk and accept length unchanged.
- sources: https://github.com/sgl-project/sglang/pull/46784; https://arxiv.org/abs/2404.19737

```bash
python3 skills/serving-specialize/scripts/layer_share.py /workspace/profiles/prefill.trace.json.gz --stage prefill --families
```

## Language-model-only load of a vision-language checkpoint
- signals: log.kv_pool, cache.capacity_loss, map.thrash, thread.tokenizer
- stage: memory
- mechanism: a checkpoint with a vision (or audio) tower keeps the tower's weights, a larger activation reserve and the
  multimodal processor even when every request is text. Building only the language model frees those bytes for KV or
  state and drops the processor's host work; text never reaches the tower, so outputs are unchanged. With multimodal
  rotary positions, a text-only prompt has the same position on every axis, which is ordinary 1-D RoPE.
- where: `--language-model-only` (arg_groups/fields/disagg.py), allowed only for `LANGUAGE_MODEL_ONLY_ARCHITECTURES`
  (server_args.py; `handle_language_model_only` in arg_groups/model_hook.py refuses the rest); model files that read
  `config.language_model_only` and build no tower (`grep -rln language_model_only /ref/sglang/python/sglang/srt/models`);
  configs/model_config.py `is_lm_only` also takes it from the checkpoint config. `--language-only` is the encoder
  disaggregation mode, not this. vLLM: `--language-model-only`.
- measure: `scripts/layer_cost.py config.json --weights $MODEL_PATH` gives the tower's GB; the boot log's weight
  memory and KV pool with and without; the traffic carries no images (`/traffic/<name>/`). It applies when the tower is a
  useful share of the KV pool and log.kv_pool or cache.capacity_loss says the pool binds.
- bound: tower bytes / KV bytes per token = extra pool tokens, worth what serving-cache's reuse_distance.py says
  those tokens add in hits; plus the VLM activation reserve (`is_vlm` in arg_groups/memory_hook.py) not taken.
- fails: for a model off the allow-list it is a patch: check in the boot log that no tower weights load and greedy
  outputs match; a behaviour test that sends an image must get a clean refusal, not a crash; a draft head that reads
  vision embeddings.
- sources: https://docs.vllm.ai/en/latest/api/vllm/config/multimodal/; https://docs.sglang.io/advanced_features/server_arguments.html

```bash
python3 skills/serving-specialize/scripts/layer_cost.py $MODEL_PATH/config.json --weights $MODEL_PATH | tail -14
grep -n "LANGUAGE_MODEL_ONLY_ARCHITECTURES" -A6 /ref/sglang/python/sglang/srt/server_args.py
```

## Shared expert as one more routed expert
- signals: kernel.moe_experts, kernel.moe_combine, step.small_kernels, kernel.gemm_bf16, map.decode
- stage: decode
- mechanism: a shared expert as wide as the routed ones runs as its own gate, up and down GEMMs, activation and gate
  per layer. Appended as expert E+1 with its sigmoid gate as that slot's top-k weight, it rides the grouped GEMM: two
  small-M GEMM launches, an activation and a combine pass per layer go, and its weights stream with the experts'.
- where: `can_fuse_shared_expert` and `_append_shared_to_topk_output` in models/qwen2_moe.py (the MoE block other
  model files reuse); on CUDA it fuses only where the model file passes `enable_cuda_shared_expert_fusion=True`
  (`grep -rn enable_cuda_shared_expert_fusion /ref/sglang/python/sglang/srt/models`); `--disable-shared-experts-fusion`,
  `--enforce-shared-experts-fusion`.
- measure: shared and routed intermediate sizes equal (layer_cost.py notes it); `scripts/layer_share.py --families`
  on a decode trace: the shared-expert GEMMs under dense GEMMs and the gate under MoE routing and combine.
- bound: (shared-expert GEMM time - its bytes at the expert kernel's achieved rate + the removed small kernels) x MoE
  layers, over the step; small where routed experts dominate a step's bytes.
- fails: sizes differ; a second stream (`forward_normal_dual_stream`, graph capture only) already hides it; the E+1
  kernel table is missing (tune it: serving-kernels); summation order changes, so greedy parity on long generations;
  DeepEP and MoRI backends turn it off.
- sources: https://arxiv.org/abs/2401.06066; https://arxiv.org/abs/2403.08245

## Rows per step and draft depth priced by the measured expert union
- signals: kernel.moe_experts, log.accept_len, step.decode_ms, map.decode
- stage: decode
- mechanism: decode MoE reads each distinct expert its rows route to, so its bytes follow the union, not the rows:
  E(1-(1-k/E)^T) under uniform routing, less when one request's rows route alike. While the union is far below E every
  extra request or draft token adds expert reads; near E they are almost free. The batch and draft depth that maximise
  accepted tokens per ms follow the measured union and differ from a dense model's and from the reference launch's.
- where: `--expert-distribution-recorder-mode stat` and the `/start_expert_distribution_record`,
  `/stop_expert_distribution_record`, `/dump_expert_distribution_record` endpoints (entrypoints/http_server.py;
  eplb/expert_distribution.py); `--speculative-num-steps`, `--speculative-num-draft-tokens`;
  speculative/adaptive_spec_params.py.
- measure: `scripts/expert_skew.py DUMP.pt --topk k`: distinct experts by rows per forward against uniform; step time
  at the served batch for depth d and d+1 (serving-decode's decode_split.py curve) and accept length per position.
- bound: depth d+1 pays while E(d+1)/E(d) > S(d+1)/S(d), E the expected tokens per verify and S the step time with the
  MoE bytes of B(1+d) rows taken from the measured union; the gain is map.decode x (1 - S/E at the best depth over
  S/E at the launch's).
- fails: a draft layer that is itself MoE adds one more layer of expert reads per draft step; acceptance on agentic
  traffic is lower than on benchmark prompts; at large batch the union is E already and other parts bind; accept
  length alone rises with depth whatever the cost.
- sources: https://arxiv.org/abs/2505.19645; https://arxiv.org/abs/2412.19437

```bash
# server launched with --expert-distribution-recorder-mode stat and SGLANG_EXPERT_DISTRIBUTION_RECORDER_DIR=/workspace/experts
for op in start stop dump; do curl -s -X POST localhost:8000/${op}_expert_distribution_record; [ $op = start ] && sleep 300; done
python3 skills/serving-specialize/scripts/expert_skew.py /workspace/experts/expert_distribution_recorder_*.pt --config $MODEL_PATH/config.json
```

## Hot experts in device memory, the rest in host memory
- signals: log.kv_pool, hw.pcie, map.decode, kernel.moe_experts
- stage: memory
- mechanism: when the checkpoint does not fit device memory with the KV the traffic needs, the routed experts can live
  in host memory with the experts that serve most tokens kept on the device; a miss runs on the CPU (compute moves to
  the weights) or is copied over the host link. Where an expert resides never changes the output.
- where: layers/moe/kt_ep_wrapper.py (`--kt-weight-path`, `--kt-num-gpu-experts`, `--kt-method`, `--kt-cpuinfer`);
  `--load-format expert_pack` (layers/moe/expert_pack.py, arg_groups/expert_pack_hook.py, `SGLANG_EXPERT_PACK_PATH`;
  CUDA graphs off); `--cpu-offload-gb` streams whole layers, the worst case for MoE.
- measure: `layer_cost.py --weights` for routed-expert GB against device memory (`machine`) less the KV the load
  needs (serving-cache kv_bytes.py); `expert_skew.py` for the experts per layer that hold 90% and 99% of routed tokens
  and how stable that set is between two halves of a traffic run; the host link rate from `machine`.
- bound: per layer, miss share x expert bytes / link rate (copy) or the CPU expert time (compute), added to the
  resident step; against the KV tokens the freed device memory buys (cache.capacity_loss).
- fails: when the model fits, offload loses by the ratio of HBM to link bandwidth (tens of times); the `--kt-method`
  default `AMXINT4` stores weights below a BF16 or FP8 checkpoint's format and is forbidden; deferred experts
  (`--kt-max-deferred-experts-per-token`) must leave the sum exact; a hot set fitted on the graded traffic is overfit.
- sources: https://github.com/kvcache-ai/ktransformers; https://arxiv.org/abs/2402.07033; https://arxiv.org/abs/2401.14361; https://arxiv.org/abs/2411.11217

```bash
python3 skills/serving-specialize/scripts/expert_skew.py DUMP.pt --topk 8 --cover 0.9,0.99   # fit on one seed, judge on another
```

## Lookup-only tables in mapped host memory
- signals: log.kv_pool, cache.capacity_loss, hw.pcie, map.thrash
- stage: memory
- mechanism: some weights are gathered by index, never multiplied whole: an untied input embedding, n-gram hash
  tables. A step reads only the rows its tokens address (rows x row bytes), so the table can sit in pinned host memory
  mapped into the GPU's address space and be gathered over the host link, freeing its whole size for KV. Stock does
  this for one family's n-gram tables; the input embedding is a patch of the same form.
- where: layers/engram.py (`EngramEmbedding`, `_HostTable`: a memfd mapping registered with CUDA, a device pointer),
  `SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE`, `SGLANG_DSV41_ENGRAM_HOST_TABLE_LAYOUT`; `VocabParallelEmbedding.forward`
  in layers/vocab_parallel_embedding.py for the input embedding.
- measure: `layer_cost.py --weights`: the embedding's and any table's GB; `tie_word_embeddings` in the config (a tied
  table is the lm_head, read whole every step: it stays); the host link rate (`machine`).
- bound: freed GB / KV bytes per token = extra pool tokens, worth cache.capacity_loss at that size; the cost per step
  is rows x row bytes / link rate plus link latency, and a prefill chunk gathers its chunk's rows.
- fails: a tied embedding; a table small against the pool; zero-copy reads that share the link with host-tier copies
  (hw.pcie); a gather that reads host memory in small pieces runs far below the link rate: measure it.
- sources: https://github.com/deepseek-ai/Engram; https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__MEMORY.html

## Pools per layer type for windowed, compressed and shared-KV layers
- signals: log.kv_pool, cache.capacity_loss, run.cache_hit, map.thrash
- stage: memory
- mechanism: a sliding-window layer needs only window + page tokens per request, a compressed layer a fraction of the
  tokens, a shared-KV layer none of its own; one pool sized as if every layer were full wastes the rest. A pool per
  layer type, sized from the architecture, holds more cached tokens in the same memory.
- where: `--swa-full-tokens-ratio`, `--disable-hybrid-swa-memory`, `--swa-prefix-tails` (one window plus a page per
  cached prefix tail); mem_cache/swa_memory_pool.py, mem_cache/unified_cache/; shared-KV layers by
  `num_kv_shared_layers` in the model file.
- measure: `layer_cost.py` attention rows (full against window) and serving-cache's kv_bytes.py against the boot
  log's pools; a window pool is sized by live sessions plus fork points to keep, not by tokens.
- bound: pool tokens gained x the marginal hit rate (reuse_distance.py at the larger pool); zero when the pool already
  holds the working set.
- fails: a prefix hit on a window layer needs the window at the prefix end, so evicting out-of-window tokens is exact
  only while that tail is kept; truncating the window of a model trained with full attention is forbidden.
- sources: https://arxiv.org/abs/2503.18292; https://docs.vllm.ai/en/latest/design/hybrid_kv_cache_manager/

## Window-sized KV for a loop's local layers
- signals: log.kv_pool, cache.capacity_loss, run.cache_hit, map.thrash
- stage: memory
- mechanism: a looped model with one global KV in its first loop and a sliding-window local KV in every later loop
  needs only window + page tokens per request for those later loops. A pool that gives each loop's layer ids a
  full-length slot spends `loops - 1` extra KVs on tokens no later loop reads again. Put the later loops' layer ids in
  a window pool, sized from `loop_window_size`, as the hybrid sliding-window pool does for window layers. The cached
  tokens per GB then approach those of the first loop alone, and the computation does not change: the window is the
  model's own.
- where:
  - models/iquest_loopcoder.py: `sliding_window_size` set per loop on each RadixAttention; loop 0 global, later loops
    local; `save_kv_cache=False` on the global read.
  - configs/model_config.py: `num_attention_layers` times `loop_num`; `is_hybrid_swa_model` and
    `get_hybrid_layer_ids` decide which layer ids get a window pool.
  - The pool itself: mem_cache/swa_memory_pool.py.
- measure:
  - `layer_cost.py config.json --batch B --context C` prints the KV per request with the later loops windowed.
  - The boot log's `KV Cache is allocated` and max tokens give what the stock pool holds; their ratio is the waste.
  - It applies when log.kv_pool or cache.capacity_loss says the pool binds at the served load.
- bound: freed bytes / KV bytes per token of the first loop = extra cached tokens, worth what serving-cache's
  reuse_distance.py says those tokens add in hits, and extra running requests when the pool caps the batch.
- fails:
  - A prefix hit must find each later loop's window at the prefix end: keep that tail per cached branch, as for
    window layers.
  - A model whose later loops attend globally gains nothing (Nanbeige keeps a full KV per loop).
  - A window shorter than the config's is approximate attention and forbidden.
  - Check that greedy outputs are token-identical on prompts longer than the window.
- sources:
  - https://arxiv.org/abs/2603.16733
  - https://docs.vllm.ai/en/latest/design/hybrid_kv_cache_manager/

```bash
python3 skills/serving-specialize/scripts/layer_cost.py $MODEL_PATH/config.json --batch 16 --context 60000
grep -n "KV Cache is allocated\|max_total_num_tokens" /workspace/logs/server.log
```

## One pass for the depth mix of attention residuals
- signals: step.small_kernels, kernel.norm, kernel.torch_glue, map.decode, step.prefill_ms
- stage: decode
- mechanism: each layer of an attention-residual model has two aggregation points. Each scores the banked block rows
  and the running prefix, takes a softmax over depth, mixes the rows and applies RMSNorm. One kernel can do all of it
  in one read of the rows: an online softmax over row chunks, with the output norm and the bank write fused. That
  replaces a score kernel, a combine kernel that reads the rows again, and a separate bank copy. Stock has that kernel
  only for newer GPUs and one hidden size, and an eager path that materialises `[tokens, rows, hidden]` for hidden
  sizes that are not a multiple of 1024.
- where:
  - layers/attn_residual.py: `_use_fast` (SM100+ except SM12x, H = 7168), `_mix_fused` / `_score_kernel` /
    `_combine_kernel` (the Triton pair), `aggregate_stream_torch` (eager), `AttnResidual.forward` (the bank write).
  - The fast kernel: `sglang.kernels.ops.attention.attn_res`.
  - The callers: the one model family that has it, models/kimi_k3.py.
- measure:
  - `layer_share.py TRACE --families` on a decode and a prefill trace: the score, combine, norm and copy kernels around
    each layer, and their count per step.
  - `layer_cost.py` prints the rows each aggregation point reads and the bytes per step.
  - It applies when those kernels are a visible share of the step, or launches dominate at small batch.
- bound: the share those kernels hold now, less one read of the rows at the byte floor: rows read x hidden x bytes x
  tokens / bandwidth per aggregation point. At small batch also count the launches saved, two to three per point and
  two points per layer.
- fails:
  - At large hidden sizes the Triton pair is already near its byte floor: profile first.
  - The softmax over depth must accumulate in fp32 like the stock path on the GPU, and outputs must be token-identical
    to the stock path at batch 1 and at full batch.
  - A captured graph must cover the new kernel's shapes.
  - Dropping rows or a top-k over depth is forbidden.
- sources:
  - https://arxiv.org/abs/2603.15031
  - https://github.com/MoonshotAI/Attention-Residuals

```bash
python3 skills/serving-specialize/scripts/layer_share.py /workspace/profiles/decode.trace.json.gz --families
python3 skills/serving-specialize/scripts/layer_cost.py $MODEL_PATH/config.json --batch 16 --chunk 8192
```

## MLA prefix path chosen by the extend's shape
- signals: map.uncached_tokens, step.prefill_ms, kernel.attention, run.ttft_p90
- stage: prefill
- mechanism: an MLA extend runs either the absorbed form (queries against the cached latent: cost about extend x prefix
  x heads x (latent + rope)) or the decompressed form (the prefix latent expanded to per-head K and V first: cost about
  prefix x heads x (nope + v) x latent, then dense attention). Stock switches on the batch's summed prefix length
  alone, so an agentic turn, a long prefix with a short extend, expands a prefix it did not need to. Choosing per batch
  from extend and prefix lengths, at the crossover measured on this GPU, computes the same attention.
- where: `_handle_attention_backend` in models/deepseek_common/attention_backend_handler.py;
  `SGLANG_CHUNKED_PREFIX_CACHE_THRESHOLD` (default 8192) and its "TODO: Design a finer way to determine the threshold"
  in attention_forward_methods/forward_mha.py; `--disable-chunked-prefix-cache`; captured prefill graphs pin the
  absorbed form. Compressed sparse MLA families use their own backend (architectures.md section 3).
- measure: the extend and prefix length pairs of the traffic (`workload.py`; reuse_distance.py); one layer timed in
  both forms at those pairs (`explore gpu`, server stopped); the prefill share of the money map.
- bound: prefill time of the extends on the slower form x (1 - fast / slow at their shapes).
- fails: the forms differ in summation order and in where bf16 rounding happens: greedy parity on long prompts first;
  long cold prompts are faster decompressed (keep them there); a captured prefill graph already pins one form.
- sources: https://arxiv.org/abs/2405.04434; https://lmsys.org/blog/2024-09-04-sglang-v0-3/

## One shape ladder for graphs, kernel tables and plans
- signals: log.graph_share, step.decode_ms, kernel.moe_experts, hw.decode_step
- stage: decode
- mechanism: a general engine prepares for every batch size. A fixed load (c=N) runs a short ladder: rows = running
  requests x V (where V = 1 + draft steps = `--speculative-num-draft-tokens`), running requests between a floor and N. Capture exactly those rungs,
  tune and pin each shape-keyed table at them (fused-MoE `M` keys, GEMM backend and split choice), and compile kernels
  with the model's fixed dimensions (head dim, GQA group, state dims) as constants. Capture mechanics are
  serving-fusion's and tuning is serving-kernels'; this card is deriving the ladder from the traffic and making every
  shape-keyed decision agree with it.
- where: `--cuda-graph-bs-decode`, `--cuda-graph-max-bs-decode`, `--disable-cuda-graph-padding`
  (arg_groups/fields/exec_.py); `try_get_optimal_moe_config` and `get_config_file_name` in
  layers/moe/moe_runner/triton_utils/fused_moe_triton_config.py (`SGLANG_MOE_CONFIG_DIR`);
  benchmark/kernels/fused_moe_triton/tuning_fused_moe_triton.py.
- measure: the running-batch histogram from the decode log lines (serving-scheduler's schedlog.py); the captured sizes
  in the boot log; "Using default MoE kernel config"; log.graph_share.
- bound: (padded rows - real rows) / padded rows x the row-proportional part of the step, plus off-graph steps x their
  eager overhead, plus the tuned/default kernel ratio at those rungs only where layer_share.py shows that kernel above
  its byte floor.
- fails: every graph costs boot time and memory out of the pools (the records' failures.md W5); a ladder read off one seed's
  histogram that the grader's load never hits still pads: derive it from the load and draft count; a table keyed to
  another Triton version is ignored.
- sources: https://arxiv.org/abs/2501.01005; https://developer.nvidia.com/blog/cuda-graphs/

```bash
grep -o "Decode batch.*#running-req: [0-9]*" /workspace/logs/server.log | grep -o "[0-9]*$" | sort -n | uniq -c | sort -k2 -n
grep -n "Capture .* CUDA graph begin\|Capturing batches\|Using default MoE kernel config" /workspace/logs/server.log | head
```

## Removing generality the traffic does not use
- signals: step.schedule_cpu, thread.scheduler, kernel.sampling, kernel.torch_glue, step.busy
- stage: host
- mechanism: the engine carries paths for features this traffic never uses: grammar-constrained sampling, logprob
  return, penalties, custom logit processors, LoRA, hidden-state hooks, per-request checks. Each costs host work per
  step or a GPU pass. Taking a fast path on a check (all requests greedy, no penalties, no logprobs) and leaving the
  general path for the rest keeps every request's output.
- where: layers/sampler.py (`is_all_greedy` branches), sampling/penaltylib/, sampling/sampling_batch_info.py,
  `--grammar-backend`, `--enable-custom-logit-processor`, `--sampling-backend`;
  managers/scheduler_components/batch_result_processor.py `process_batch_result_decode`.
- measure: `py-spy dump` on the scheduler thread (thread.scheduler); sampling and torch-glue share of the step
  (`roofline step`, layer_share.py); what the traffic sends (temperature, logprobs, stop rules) in its records.
- bound: the host time those paths take per step (py-spy) x the part of it the GPU waits for (step.busy below 1),
  plus the kernel time of the passes removed.
- fails: behaviour tests send other shapes (logprobs, sampling parameters): keep the general path correct and take
  the fast path on a check; a deletion is a bet about traffic: record it in `explore` and say it in REPORT.md.
- sources: https://docs.sglang.io/advanced_features/server_arguments.html; https://www.lmsys.org/blog/2024-12-04-sglang-v0-4/

```bash
py-spy dump --pid "$(pgrep -f 'sglang.*scheduler' | head -1)" | head -40
```
