# Config-layer techniques

Every stock launch lever of the engine, grouped by the loss it acts on. Field names below are the declared fields in
`python/sglang/srt/arg_groups/fields/*.py` (v0.5.22); the flag is the field with dashes (`mem_fraction_static` is
`--mem-fraction-static`). Confirm spelling and default on the installed engine with `python3 -m sglang.launch_server
--help`, and confirm the resolved value in the boot log's `server_args=` line: hooks in `arg_groups/*_hook.py` and
`arg_groups/overrides.py` rewrite many fields at boot. A config entry tests no cache, scheduler or speculative design;
it sets a number the engine already exposes, and the number comes from a measurement.

`skills/serving-engagement/scripts/config_sprint.py --log SERVER_LOG [--result RESULT_DIR] [--mem-csv mem.csv]` reads
one boot log and one filed run and prints, per lever below, the measurement and the candidate values for one `sweep`.

## Parallel layout across GPUs: tensor, data, pipeline and expert parallelism
- signals: run.income, log.queue, log.kv_pool, cache.capacity_loss, run.cache_hit, run.decode_p10, run.ttft_p90, map.decode
- stage: any
- mechanism: on a machine with more than one GPU the layout decides what every step pays on the GPU-to-GPU link, how
  much KV each request can get, and how many schedulers split the traffic. Tensor parallelism (TP) splits every layer's
  weights across the GPUs: each GPU reads 1/TP of the weights per step (a lower floor on the decode step) and the KV
  pool is one pool over all of them, but each layer adds all-reduces of the activations, so a step pays the link's
  latency several times per layer; over NVLink with peer access that is small, through the host it can be most of a
  decode step. Data parallelism (replicas: `--dp-size` inside one server, or separate servers behind a router) pays no
  per-step communication, but each replica holds a whole copy of the weights, so its pool is what one GPU has left after
  them, and each scheduler sees only the requests sent to it: imbalance between replicas and prefixes split across them
  (a session's turns landing on a replica that never saw its prefix re-prefill it) are its costs. Pipeline parallelism
  (PP) splits the layers into stages: one activation crosses the link per stage boundary and micro-batch (cheap), each
  GPU holds its stages' weights and KV, but stages idle unless enough micro-batches are in flight, and one request's
  latency does not fall. Expert parallelism (EP) splits a MoE's experts across ranks: each MoE layer dispatches and
  combines tokens all-to-all, and each rank's load follows the routing skew. Attention data parallelism, where the build
  has it, runs attention as replicas and the dense or MoE part tensor- or expert-parallel. Mixed layouts (TP inside a
  replica, replicas across GPU groups) trade the same three costs.
- where: `--tp-size`, `--dp-size`, `--pp-size`, `--ep-size` (and `--moe-a2a-backend`, `--enable-eplb` for EP), the
  attention data-parallel size where the build has one, `--load-balance-method` (how the in-server DP controller picks a
  replica: round robin, or by requests or tokens in flight; none of them follows a prefix:
  `managers/data_parallel_controller.py`), `--base-gpu-id` or `CUDA_VISIBLE_DEVICES` for a replica started as its own
  server, `--disable-custom-all-reduce` (the custom all-reduce needs peer access;
  `distributed/device_communicators/custom_all_reduce.py`), `distributed/parallel_state.py`. Confirm every name with
  `launch_server --help` on the installed engine. Routing replicas by prefix is serving-cache's "Prefix-affine routing between engine
  instances" entry (the router's cache-aware policy: route by the longest prefix each instance holds, balance past a
  load threshold); it applies to replicas on separate GPUs the same way.
- measure: the three readings that decide it, all before a full run of the new layout. (1) The interconnect:
  `roofline machine` prints the GPU links (the link `nvidia-smi topo -m` names, peer access, a timed copy each way);
  price TP's per-step cost as layers x all-reduces per layer x (link latency + batch x hidden x bytes / link rate) and
  set it against the decode step `roofline step` or the decode lines give. (2) The KV room per replica: one replica's
  boot log gives its pool tokens after the whole weights (`max_total_num_tokens`, `avail mem`); set them against the run's
  working set and `cache.capacity_loss` / `map.thrash_tokens` on the current layout, which TP's shared pool may not
  have. (3) The scheduler balance: each replica's decode lines (running and queued requests, cache hit rate) over one
  window; the busiest replica's running count over the mean, and the hit rate per replica against the one-pool run, show
  what the split costs. The numbers that must move: income at the same load, `run.decode_p10`, `run.cache_hit`.
- bound: TP to replicas saves at most the all-reduce share of the step (priced from (1)) and gains the throughput of N
  schedulers, minus the hit rate lost to split prefixes and the pool lost to duplicated weights; replicas to TP is the
  same sum the other way. A layout whose pool per replica does not hold the in-flight working set loses by thrash
  whatever its step time.
- fails: replicas behind a router that ignores prefixes lose the prefix cache on multi-turn traffic; a replica layout at
  a load too low to fill two batches pays two half-empty steps; TP over a host-bridged link pays more in all-reduce than
  the split saves; PP at low concurrency idles its stages; EP with skewed routing waits for the busiest rank. A layout
  change also moves every memory and cap lever below, so the sprint's memory sweep runs again on the new layout.
- sources: https://arxiv.org/abs/1909.08053; https://arxiv.org/abs/1811.06965; https://arxiv.org/abs/2407.00023;
  https://docs.sglang.io/advanced_features/hyperparameter_tuning.html

```bash
roofline                                       # the machine's ceilings, with the GPU links on more than one GPU
nvidia-smi topo -m                             # the link between each pair of GPUs
grep -E "max_total_num_tokens|avail mem|all.?reduce" "$SERVER_LOG" | tail   # pool per replica, the all-reduce chosen
```

## Static memory fraction and the pool budget
- signals: log.kv_pool, cache.capacity_loss, log.retractions, map.thrash, log.state_pool
- stage: memory
- mechanism: the KV (and state) pools get what is free after the weights load, minus a slack of (free memory before
  loading) x (1 - fraction) (`_profile_available_bytes`). That slack must hold activations of the largest prefill chunk,
  graph buffers and allocator fragmentation. The default fraction is the engine's guess: a reserve of about 1.5 MB per
  token of max(chunk, 2048) plus 2 MB per captured decode batch size, with a 10 GB floor on large GPUs
  (`handle_gpu_memory_settings`, `reserve_for_graph_mb`). Memory the run never touches is pool tokens not held.
- where: `mem_fraction_static`, `max_total_tokens` (schedule fields); `arg_groups/memory_hook.py:handle_gpu_memory_settings`;
  `mem_cache/kv_cache_configurator.py:_profile_available_bytes`; `SGLANG_ENABLE_POST_CAPTURE_KV_SIZING` (environ.py,
  off by default) sizes the pool after graph capture instead of reserving for it
- measure: the boot log gives free memory before loading (`Load weight begin. avail mem=`), after the pools (`Memory pool
  end`) and after capture (`available_gpu_mem=` on the `max_total_num_tokens=` line); `nvidia-smi` sampled through a
  full-window run gives the peak. Room = total - peak; the fraction can rise by (room - margin) / (free before loading). The numbers
  that must move: pool tokens on the boot line, `log.kv_pool`, `cache.capacity_loss`, `map.thrash_tokens`.
- bound: the extra pool tokens (`kv_tokens_per_gb` x room) as a share of the working set; the gain is the part of
  `cache.capacity_loss` those tokens cover, times the cost of each re-prefilled token. With `log.kv_pool` p95 well below 1
  and `cache.capacity_loss` near zero, a larger pool gives nothing.
- fails: the peak arrives with the longest chunk under the largest batch, often late in a traffic run, so a screen passes
  and the full-window run dies with an out-of-memory error. On a hybrid model the extra memory is split by the state ratio
  (next entry), so KV may not grow at all. Never lower `kv_cache_dtype` to fit more: it is a precision change.
- sources: https://docs.sglang.io/advanced_features/hyperparameter_tuning.html; https://arxiv.org/abs/2309.06180

```bash
S=skills/serving-engagement/scripts
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits -lms 1000 > mem.csv &  # whole window
python3 $S/config_sprint.py --log "$SERVER_LOG" --mem-csv mem.csv | sed -n '/== memory/,/== cap/p'
```

## Recurrent-state pool and its cache strategy (hybrid models)
- signals: log.state_pool, log.queue, map.warm_wait, cache.other_loss, log.state_per_request
- stage: memory
- mechanism: a model with recurrent layers keeps one state per running request plus checkpoints for cached prefixes,
  in a pool sized as a ratio of the KV memory. When the state pool is the smaller, it caps running requests below what
  KV could hold, and the boot log says so (`max_running_requests is capped to N by the mamba state cache ... K state
  slots per request`; speculative decoding adds slots per request). The cache strategy decides how states are kept for
  prefix reuse: `extra_buffer` keeps a ping-pong buffer and allows overlap and pages above 1; `no_buffer` needs neither
  and turns the overlap scheduler off (`_mamba_radix_cache_resolution` chooses `no_buffer` when the model does not
  support the extra buffer).
- where: `mamba_full_memory_ratio`, `max_mamba_cache_size` (schedule fields); `mamba_radix_cache_strategy`,
  `mamba_track_interval` (exec fields); `kv_cache_configurator.py:resolve_max_num_reqs`; `arg_groups/overrides.py:_mamba_radix_cache_resolution`
- measure: `mamba usage` against `full token usage` on the server's decode lines (`log.state_pool`, `log.kv_pool`), and
  `#queue-req` while `#running-req` sits at the cap. State p95 near 1 with KV far below and a queue at the cap means the
  split is wrong: move memory toward states until both bind together. `config_sprint.py` prints both and the cap message.
- bound: requests that waited at a state-bound cap (`map.warm_wait` share) times the part the extra slots admit; slots x
  state bytes each must come out of KV, so price the `cache.capacity_loss` that costs.
- fails: the engine's cap message also suggests a narrower state dtype; that lowers the state's precision below the
  task's and is forbidden. A strategy without the extra buffer turns overlap off (serving-runtime); compare at the
  same load. A longer track interval keeps fewer checkpoints, so prefix hits land on fewer reusable states.
- sources: https://docs.sglang.io/advanced_features/server_arguments.html; https://arxiv.org/abs/2312.00752

```bash
grep -E "capped to|Mamba Cache is allocated|KV Cache is allocated|max_total_num_tokens=" "$SERVER_LOG" | tail -5
for k in "full token usage" "mamba usage"; do grep "Decode batch" "$SERVER_LOG" | grep -oE "$k: [0-9.]+" \
  | awk -F': ' '{print $2}' | sort -n | awk -v k="$k" '{a[NR]=$1} END{print k, "p95", a[int(NR*0.95)+1]}'; done
```

## Running-request cap and admission reserve
- signals: log.queue, map.warm_wait, log.retractions, log.kv_pool, run.income
- stage: queue
- mechanism: the cap bounds the decode batch; admission also reserves room for every running request's remaining output.
  A request that asks for a fixed length (its end token ignored) reserves its whole remaining output, clipped at
  `SGLANG_CLIP_MAX_NEW_TOKENS_ESTIMATION` tokens (`_get_running_request_total_token_offset`); any other reserves it
  times a decaying ratio that `schedule_conservativeness` scales (`new_token_ratio_tracker.py`), so on fixed-length
  traffic conservativeness does nothing. The engine treats every such request the same way; nothing here reads a
  request's identity. Unset, the cap is min(pool tokens / 2, a clamp of pool tokens x 512 / context length to 2048..4096)
  (`resolve_max_num_reqs`); EAGLE-family speculative decoding sets it to 48 when unset (`_handle_eagle_family`), and the
  default decode graph list stops at the cap.
- where: `max_running_requests`, `max_queued_requests`, `schedule_conservativeness`, `retraction_policy` (schedule
  fields); `schedule_policy.py:PrefillAdder.add_one_req`, `schedule_batch.py:retract_decode`; `arg_groups/speculative_hook.py:_handle_eagle_family`
- measure: from the decode lines, the share of steps at the cap with `#queue-req` above 0, the KV tokens per running
  request (p90 of `#token / #running-req`), and the offered in-flight peak from the run's records (`workload.py`,
  `config_sprint.py --result`). Raise the cap when it binds with the pools free; lower it, or grow the pool, when
  `KV cache pool is full. Retract requests` appears.
- bound: the queued share of request time (`map.warm_wait` plus waiting cold prefill) times the part the extra slots
  absorb; zero when the offered in-flight peak is under the cap, whatever the cap.
- fails: a larger batch raises every step's time; at a stream SLO the batch that pays is the largest whose step still
  meets the per-token budget (`run.decode_p10`). A clip below the outputs the traffic asks for admits more and then
  retracts, redoing their prefill.
- sources: https://docs.sglang.io/advanced_features/hyperparameter_tuning.html; https://nvidia.github.io/TensorRT-LLM/performance/performance-tuning-guide/tuning-max-batch-size-and-max-num-tokens.html

```bash
grep "Decode batch" "$SERVER_LOG" | grep -oE "#running-req: [0-9]+, #(full )?token: [0-9]+" | awk '{n=$2+0; t=$NF+0; if(n) print int(t/n)}' \
  | sort -n | awk '{a[NR]=$1} END{print "KV tokens per running request p50", a[int(NR/2)+1], "p90", a[int(NR*0.9)+1]}'
grep -c "Retract requests" "$SERVER_LOG"
```

## Offered load from the knee of the SLO curve
- signals: run.income, run.ttft_p90, run.decode_p10, log.queue
- stage: queue
- mechanism: income per GPU-hour rises with offered load until the engine saturates; past it request time grows without
  bound while throughput looks steady. Little's law ties in-flight requests to arrival rate times time in system, so the
  in-flight count is what to watch. The load to commit is the highest whose tails still meet the SLO (goodput).
- where: the traffic generator's load parameter (`c=` in a `sweep` variant), not the engine; `workload.py RESULT_DIR`
  reports in-flight demand and which gate binds
- measure: a screen per load step (one `sweep`), doubling until income falls or a tail breaks, then the midpoint, and
  the best load on a full-window run (a screen alone overstates income: fails, below); plot income,
  `run.ttft_p90` and `run.decode_p10` against load. Re-find the knee after every kept design (its load step, `explore loadstep`): each one moves it.
- bound: income at the highest passing load minus income at the current one, measured; the curve bends at the knee, so
  no extrapolation from below it.
- fails: a screen (a short window) overstates income because the queue has not built; a load where every request is equally late
  looks steady. On a closed-loop trace (lanes that wait for their own answers) more lanes add in-flight work only while
  the server keeps up.
- sources: https://en.wikipedia.org/wiki/Little%27s_law; https://arxiv.org/abs/2401.09670

## Chunked prefill size and per-step token budget
- signals: step.prefill_ms, run.decode_p10, run.ttft_p90, map.cold_prefill, hw.prefill_tensor
- stage: prefill
- mechanism: a long prompt is split into chunks of at most `chunked_prefill_size` tokens, one per step, so decode steps
  interleave with it; `max_prefill_tokens` bounds one prefill batch, `prefill_max_requests` its request count. A large
  chunk keeps the tensor units busy and finishes a long prompt in fewer steps; each step then holds every decoding row
  for the chunk's time. The default depends on device memory (`handle_gpu_memory_settings`), not on the traffic.
  `enable_dynamic_chunking` acts only with pipeline parallelism (`maybe_init_dynamic_chunk_sizer` returns unless pp_size
  > 1): on one GPU it does nothing; a per-step chunk from a step-time model is an engine design (serving-scheduler).
- where: `chunked_prefill_size`, `max_prefill_tokens`, `prefill_max_requests` (schedule fields);
  `schedule_policy.py:PrefillAdder.add_chunked_req`, `scheduler.py:init_chunked_prefill`
- measure: from the prefill lines, the share of batches whose `#new-token` fills the chunk; from the run's records the
  uncached prompt sizes (`config_sprint.py --result`); the prefill rate from `roofline run` or `profile-traffic --stage
  prefill`. One chunk stalls decoding rows chunk / rate seconds; against the stream SLO's per-token budget that names the
  largest chunk decode can absorb. Choose from half, current and double, and read `run.decode_p10` and `run.ttft_p90`
  from the same run.
- bound: the share of request time in cold prefill (`map.cold_prefill`) times the gap between the current tensor rate
  and the plateau rate at the larger chunk, minus the decode stall it adds; zero when batches rarely fill the chunk.
- fails: cached multi-turn traffic has short extends, so the chunk binds only on first turns and long new suffixes. A
  larger chunk raises the activation peak (first entry: memory). On a hybrid model with the extra-buffer state
  strategy, a chunk below the state checkpoint size skips state checkpoints at chunk handoffs (a boot warning names
  both sizes).
- sources: https://arxiv.org/abs/2403.02310; https://docs.vllm.ai/en/latest/configuration/optimization/

```bash
C=$(grep -oE "chunked_prefill_size=[0-9]+" "$SERVER_LOG" | tail -1 | cut -d= -f2)
grep -oE "#new-token: [0-9]+" "$SERVER_LOG" | awk -v c="$C" '{n++; if($2>=0.95*c) f++} END{print f/n, "of", n, "prefill batches fill the chunk", c}'
```

## Prefill and decode interleave flags
- signals: run.decode_p10, map.decode, step.prefill_ms, run.ttft_p90
- stage: prefill
- mechanism: three stock rules change when prefill runs beside decode. `enable_mixed_chunk` puts a prefill chunk and the
  running decode rows in one forward, so decoding rows advance during a chunk instead of waiting; `prefill_decode_interval`
  runs N decode rounds after a prefill batch before the next one; the prefill delayer holds prefill for some passes so
  admissions arrive together (`PrefillDelayer`; built on one GPU too, despite its help text naming DP attention).
- where: `enable_mixed_chunk`, `prefill_decode_interval`, `enable_prefill_delayer` and `prefill_delayer_*` (schedule
  fields); `managers/prefill_delayer.py`; `arg_groups/speculative_hook.py` turns mixed chunks off for speculative
  algorithms that do not support them (logged)
- measure: `run.decode_p10` and `run.ttft_p90` together, one launch per flag at the committed load: each rule moves
  one tail against the other. `explore map` gives the shares they trade (`map.decode` against `map.cold_prefill`).
- bound: for mixed chunks, decode rows x chunk steps per window x one decode step each, as a share of `map.decode`; for
  the interval, the decode tail it protects against the TTFT it adds; measure, since both tails move.
- fails: mixed batches change kernel shapes; outputs must be diffed against the greedy reference (parity), and
  speculative decoding turns them off. An interval or a delayer that holds prefill under a queue raises `run.ttft_p90`.
- sources: https://arxiv.org/abs/2403.02310; https://docs.sglang.io/advanced_features/server_arguments.html

## Decode CUDA graph batch list
- signals: log.graph_share, step.decode_ms, step.small_kernels, map.decode, kernel.torch_glue
- stage: decode
- mechanism: decode (or verify) steps replay a graph captured per batch size; a batch between two captured sizes is
  padded up to the next one, and a batch above the largest runs eager. The stock list is 1, 2, 4, 8, 12, then steps of 8
  to 256, 16 to 512, 32 beyond; with speculation 1-8, then steps of 2, 4, 8 and 16; it stops at the max batch size,
  which defaults by device memory and is cut to the cap (`generate_decode_cuda_graph_batch_sizes`). Under speculation a
  captured size counts requests, each with `num_tokens_per_req` tokens (the capture line). `disable_cuda_graph_padding`
  captures every size and runs eager when padding would be needed.
- where: `cuda_graph_bs_decode` (a list), `cuda_graph_max_bs_decode`, `cuda_graph_backend_decode` (full, breakable,
  disabled), `cuda_graph_config` (JSON per phase, wins over the per-phase flags), `disable_cuda_graph_padding`,
  `enable_torch_compile`, `torch_compile_max_bs` (exec fields); `arg_groups/cuda_graph_hook.py`
- measure: the captured list is on the `Capture ... CUDA graph end. bs=[...]` line; the batch each step ran is
  `#running-req` on the decode lines, and `cuda graph: False` marks eager steps (`log.graph_share`). Padding cost is
  step time at the captured size minus step time at the true size (`roofline step`). `config_sprint.py` prints the
  eager share, mean padded rows and a list over the sizes the run reached.
- bound: the share of decode steps padded or eager times the step-time gap; zero when `log.graph_share` is near 100% and
  batches sit on captured sizes. Graph ladders fitted to traffic as an engine design are serving-fusion's.
- fails: each captured size costs boot time and graph memory (2 MB per size in the engine's reserve, more measured on
  the capture line); a list that stops below the cap sends the largest batches eager. Compile makes boots long.
- sources: https://docs.sglang.io/advanced_features/server_arguments.html; https://huggingface.co/docs/text-generation-inference/en/basic_tutorials/launcher

```bash
grep -oE "Capture .* graph end\. bs=\[[0-9, ]*\]" "$SERVER_LOG" | tail -2
grep "Decode batch" "$SERVER_LOG" | grep -oE "#running-req: [0-9]+|cuda graph: (True|False)" | paste - - \
  | awk '{print $2, $NF}' | sort | uniq -c | sort -k2n | tail -30          # count, batch, in a graph
```

## Prefill and extend graphs
- signals: step.small_kernels, step.prefill_ms, map.warm_wait, run.ttft_p90
- stage: prefill
- mechanism: short extends (a warm turn's new suffix) are launch-bound: many small kernels per layer. The prefill phase
  can replay graphs too, by token count: `breakable` (segmented capture, the default on CUDA) or `full`, for batches up to
  `cuda_graph_max_bs_prefill` tokens and `cuda_graph_max_seq_len_prefill` context. Boot hooks disable it for
  incompatible setups, a multimodal model among them (`disable_breakable_cudagraph_if_incompatible`); the log says
  `Breakable CUDA graph is incompatible with ...` or `Disable prefill CUDA graph because ...`.
- where: `cuda_graph_backend_prefill`, `cuda_graph_max_bs_prefill`, `cuda_graph_bs_prefill`, `cuda_graph_max_seq_len_prefill`,
  `disable_prefill_cuda_graph` (exec fields); `language_model_only` (disagg fields) loads a vision-language checkpoint
  without its encoder; `cuda_graph_hook.py:generate_prefill_cuda_graph_batch_sizes`
- measure: the boot lines above; `cuda graph: True|False` on the prefill lines; `#new-token` of warm prefill batches
  against the captured token sizes; step time of a short extend in `profile-traffic --stage prefill` with and without.
- bound: warm extends' share of request time (`map.warm_wait` plus their prefill) times the launch overhead share of a
  short extend step (`step.small_kernels`); zero for long chunks, which are compute-bound.
- fails: a graph captured at a context bound runs eager above it; a full graph forces some backends to fall back, which
  the boot log reports. Engine work on prefill graphs is serving-fusion's ("Prefill and extend steps replayed in graphs").
- sources: https://docs.sglang.io/advanced_features/server_arguments.html; https://docs.pytorch.org/docs/stable/notes/cuda.html

## Attention, linear-attention, MoE and sampling backends per phase
- signals: kernel.attention, map.cold_prefill, kernel.gdn_prefill, kernel.moe_experts, kernel.sampling, hw.prefill_tensor, ncu.tensor_pipe
- stage: any
- mechanism: the engine ships several kernels for each operation and picks a default by hardware and model; prefill and
  decode can differ, and linear-attention and MoE runners have their own choices. One launch per candidate with only that
  flag changed shows which kernel is faster at the served shapes.
- where: `attention_backend`, `prefill_attention_backend`, `decode_attention_backend`, `linear_attn_backend` and its
  `linear_attn_decode_backend`, `linear_attn_prefill_backend`, `linear_attn_verify_backend`, `mamba_backend`,
  `moe_runner_backend`, `sampling_backend` (exec fields); `speculative_draft_attention_backend` (spec fields); the boot
  log names what was chosen (`Linear attention kernel backend:`, `MoE runner backend`)
- measure: `kbench` for the kernel at the served shapes first (cheap), then one traffic run per surviving candidate; the
  number is the kernel family's ms per step in `profile-traffic`, and its share of step time bounds the gain.
- bound: the kernel family's share of its stage's time (`kernel.*` times `map.decode` or `map.cold_prefill`) times the
  speed ratio `kbench` measured.
- fails: backends differ in what they support (KV dtype, head dim, verify, graph capture); one that boots may fall back
  silently, so read the boot line. Never choose one that computes below the task's precision; stock backends as shipped
  are accepted.
- sources: https://docs.sglang.io/advanced_features/server_arguments.html; https://github.com/QwenLM/FlashQLA

```bash
python3 -m sglang.launch_server --help | grep -oE "\-\-[a-z-]*backend[a-z-]*" | sort -u   # names on this version
grep -iE "backend[=:]| backend " "$SERVER_LOG" | head -12                                  # what the engine chose
```

## Scheduling-policy flags
- signals: map.warm_wait, log.queue, run.ttft_p90, log.pending_tokens
- stage: queue
- mechanism: the policy orders the waiting queue. Choices: `fcfs` (default), `lpm` (longest cached prefix first),
  `dfs-weight`, `hrrn` (highest response ratio, aged by prefill tokens processed since arrival, `_sort_by_hrrn`),
  `shortest-prefill-first` (experimental, needs the prefix cache), `lof`, `priority`, `routing-key`, `random`. `lpm` and
  `hrrn` fall back to FCFS when more than 128 requests wait (`WAITING_QUEUE_PREFIX_MATCH_MAX`).
- where: `schedule_policy`, `enable_priority_scheduling` and its `priority_*` fields (schedule fields);
  `schedule_policy.py:SchedulePolicy.calc_priority`, `_determine_active_policy`
- measure: queue wait split by cached and cold requests (`explore map`: `map.warm_wait` against `map.cold_prefill`) and
  `#queue-req` on the server log. A policy helps only when cheap (cached, short) requests wait behind expensive ones;
  read both shares before and after, over a full-window run.
- bound: `map.warm_wait` times the part of that wait spent behind requests that could have gone later; at most the whole
  share. Policies with real cost models (deadline, session, service) are serving-scheduler's designs.
- fails: reordering by cache match does nothing when the queue is short or the hit rate is flat. Shortest-first starves
  long prompts and the tail shows it only late in a traffic run.
- sources: https://docs.sglang.io/advanced_features/server_arguments.html; https://arxiv.org/abs/2502.13965

## Radix cache, page size and eviction policy flags
- signals: run.cache_hit, cache.policy_loss, map.thrash, kernel.kv_metadata
- stage: cache
- mechanism: the cache keeps prefixes in a tree of pages; the eviction policy decides which leaves go when the pool is
  full. Choices: `lru` (default), `lfu`, `slru`, `priority`, `tlru` (tail-optimized: evicts history the next prefill
  cannot use within the TTFT budget). A smaller page matches at finer grain and raises metadata work per step.
- where: `disable_radix_cache`, `radix_eviction_policy`, `radix_eviction_policy_config` (JSON; `slru` takes
  `protected_threshold`, `tlru` takes `threshold` and `next_prompt_estimate`), `enable_page_major_kv_layout` (memory
  fields); `page_size` (schedule fields); `mem_cache/unified_radix_cache.py:_evict`, `match_prefix`
- measure: `roofline run` splits the hit-rate loss into capacity, policy and other (`cache.capacity_loss`,
  `cache.policy_loss`, `cache.other_loss`). Policy flags act only on `cache.policy_loss`; page size acts on
  `cache.other_loss` and on the metadata kernels in `kernel.kv_metadata`.
- bound: `cache.policy_loss` (hit-rate points) x prompt tokens x the cost per prefilled token (`map.uncached_tokens`).
- fails: a larger page lowers metadata cost and wastes the tail of every prefix; any policy is flat when the pool holds
  the working set. On hybrid models a hit also needs a state at its end (serving-cache).
- sources: https://docs.sglang.io/docs/advanced_features/radix_eviction_policy; https://arxiv.org/abs/2510.15152

## Host cache tier flags
- signals: cache.capacity_loss, map.thrash_tokens, map.thrash, hw.pcie
- stage: cache
- mechanism: a host-memory tier holds KV evicted from the device, so a returning session loads pages over the host link
  instead of recomputing them. Size (`hicache_ratio` to the device pool, or `hicache_size`), write policy
  (`write_through` default, `write_back`, `write_through_selective`), transfer backend (`kernel` default, `direct`) and
  host layout decide what the link carries.
- where: `enable_hierarchical_cache`, `hicache_ratio`, `hicache_size`, `hicache_write_policy`, `hicache_io_backend`,
  `hicache_mem_layout` (memory fields); `arg_groups/hicache_hook.py`; the design depth is serving-cache's
- measure: reload time per token = bytes per token / measured host-to-device rate (`machine`); recompute time per token =
  the cold prefill rate. The tier pays where reload is the smaller and `cache.capacity_loss` is large. Size it from the
  container's limit (`/sys/fs/cgroup/memory.max`), not host RAM.
- bound: `cache.capacity_loss` x the prompt tokens it returns x (recompute cost - reload cost) per token.
- fails: write-through copies pages that are never evicted; pinned host memory above the container limit kills the
  server; some speculative and hybrid setups refuse the tier (boot log).
- sources: https://docs.sglang.io/advanced_features/server_arguments.html; https://arxiv.org/abs/2309.06180

## Speculative decoding launch parameters
- signals: log.accept_len, map.decode, step.draft, step.decode_ms
- stage: decode
- mechanism: the draft algorithm, chain depth (`speculative_num_steps`), tree width (`speculative_eagle_topk`) and tokens
  verified per step (`speculative_num_draft_tokens`) set the trade between draft cost, verify cost and tokens accepted per
  step. Depth g pays while E(g+1)/E(g) exceeds T(g+1)/T(g), with E the expected tokens per step at acceptance a and T the
  step time at the served batch. `speculative_adaptive` changes depth from the measured acceptance.
- where: `speculative_algorithm`, `speculative_num_steps`, `speculative_eagle_topk`, `speculative_num_draft_tokens`,
  `speculative_adaptive`, `speculative_adaptive_config` (spec fields); `speculative/adaptive_spec_params.py`; the
  running cap default under EAGLE-family algorithms (above)
- measure: `accept len` and `accept rate` on the decode lines, and step time at each depth from one launch per depth;
  compute E/T at the batch the run holds, never accept length alone (it counts the bonus token).
- bound: `map.decode` times the gain in E/T over the current setting; zero when the best measured depth is the current one.
- fails: verify cost grows with batch, so a depth tuned at one load loses at another; MoE models touch more experts per
  verified token (serving-specialize); width above 1 on a model with recurrent state forces slower verify paths.
  serving-speculative-decoding has the designs.
- sources: https://arxiv.org/abs/2305.09781; https://docs.sglang.io/advanced_features/server_arguments.html

```bash
grep -oE "accept len: [0-9.]+, accept rate: [0-9.]+" "$SERVER_LOG" | awk '{l+=$3; r+=$6; n++} END{print "accept len", l/n, "rate", r/n, "lines", n}'
```

## Tokenizer, detokenizer and stream interval
- signals: thread.tokenizer, hw.cpu_thread, run.decode_p10, step.busy
- stage: host
- mechanism: tokenizing, detokenizing and HTTP streaming run in processes apart from the scheduler; when one of them is
  the busiest thread, requests reach the GPU late or tokens reach the client late. `stream_interval` k sends the first
  token at once, then a message every k tokens, and the rest at finish (`output_streamer.py`, `accept`): k times fewer
  messages through the detokenizer, the frontend and the client socket.
- where: `tokenizer_worker_num`, `detokenizer_worker_num`, `enable_tokenizer_batch_encode`, `disable_tokenizer_batch_decode`,
  `enable_dynamic_batch_tokenizer`, `stream_interval`, `batch_notify_size`, `skip_tokenizer_init` (serving fields);
  `managers/scheduler_components/output_streamer.py`; `managers/tokenizer_manager.py:_handle_batch_output`
- measure: `roofline run` names the busiest server thread (`hw.cpu_thread`); `py-spy dump --pid <it>` shows where. Act
  only if it is the tokenizer or detokenizer process near one core. A client that scores streaming speed as
  (n_out - 1) / (t_last - t_first) sees the same t_first (the first token is sent alone) and the same t_last (the last
  chunk is sent at finish), so k above 1 does not lower that number; it changes only how tokens bunch in between.
- bound: the share of steps where the GPU waits on that thread (`step.busy` below 100% with the scheduler idle), at most
  the idle share; for the stream interval, the frontend's per-message cost x messages removed.
- fails: a client or test that times every token (inter-token gaps) sees bursts; run the behaviour tests on the setting.
  More workers on a CPU-limited container compete with the scheduler thread (serving-runtime: cores and quota).
- sources: https://docs.sglang.io/advanced_features/server_arguments.html; https://docs.vllm.ai/en/latest/configuration/engine_args/

```bash
top -H -b -n 1 | head -20                                           # busiest threads by name
py-spy dump --pid "$(pgrep -f 'sglang::detokenizer|detokenizer' | head -1)" | head -30
```

## Overlap scheduling and the receive interval
- signals: step.busy, step.schedule_cpu, thread.scheduler, map.decode
- stage: host
- mechanism: the overlap loop (`event_loop_overlap`) launches step n before processing step n-1's result, hiding host
  work behind the forward; serving-runtime's page explains what it hides and what stays exposed. Overlap is off with
  `--disable-overlap-schedule`, or when a boot rule forces it: the recurrent-state strategy `no_buffer`
  (`_mamba_radix_cache_resolution`), pipeline parallelism, diffusion decoding; speculative EAGLE-family decoding then logs
  `Non-overlap (synchronous) spec v2 is used`. Per batch, `is_disable_overlap_for_batch` turns it off between two
  prefills when `SGLANG_DISABLE_CONSECUTIVE_PREFILL_OVERLAP` is set and for a grammar row under speculation.
  `scheduler_recv_interval` above 1 polls for new requests less often (`SchedulerRecvSkipper`, weighted per mode by
  `SGLANG_SCHEDULER_RECV_SKIPPER_WEIGHT_*`). The number of decode steps between scheduling decisions is not a lever:
  `num_continuous_decode_steps` is declared and read nowhere in v0.5.22.
- where: `disable_overlap_schedule`, `scheduler_recv_interval` (schedule fields); `managers/scheduler.py:event_loop_overlap`,
  `is_disable_overlap_for_batch`; `managers/scheduler_components/recv_skipper.py`
- measure: grep the boot log for `overlap` first; then `profile-traffic --with-stack` for host time per step, and
  `step.busy` in the decode window. Overlap matters when the GPU is idle between steps with the scheduler thread near
  one core.
- bound: `map.decode` x (1 - `step.busy`) when the gaps are scheduler time; zero when the GPU is already busy.
- fails: a field the build declares but never reads changes nothing (the records' failures.md W15: grep before planning). A skipped
  poll delays admission of new requests by up to the interval's passes, which shows in `run.ttft_p90`.
- sources: https://www.lmsys.org/blog/2024-12-04-sglang-v0-4/; https://docs.sglang.io/advanced_features/server_arguments.html

```bash
grep -iE "overlap" "$SERVER_LOG" | head
grep -rn "num_continuous_decode_steps" /ref/sglang/python/sglang/srt/   # 2 hits: declared and ordered, never read
```

## Boot, autotune and warmup settings
- signals: run.income, step.busy, kernel.gemm_fp8
- stage: host
- mechanism: weight loading, kernel autotuning, graph capture and warmup requests run at every start, inside the
  engagement clock and every sweep variant; acceptance also times readiness. The FlashInfer autotune pass profiles GEMM
  tactics at boot and caches them per model, dtype, backend and parallel layout (`SGLANG_FLASHINFER_AUTOTUNE_CACHE`, on
  by default, under the user's cache directory); a restart in the same container reuses the cache. Warmup sends
  requests before `/health` turns ready.
- where: `disable_flashinfer_autotune`, `flashinfer_autotune_skip_ops` (exec fields); `skip_server_warmup`, `warmups`
  (serving fields); `model_executor/runner/flashinfer_autotune.py`; the `Engine startup timings (s):` boot line
- measure: phase times from the boot log: `Load weight begin`/`end`, `Running FlashInfer autotune`/`FlashInfer autotune
  completed`, each `Capture ... graph end. elapsed=`, and `Engine startup timings` to `The server is fired up and ready to
  roll!` (`config_sprint.py` prints them). A cache file whose recorded GPU or library version differs is skipped whole,
  so the pass runs again. Confirm steady-state step time did not change after a boot change.
- bound: boot seconds saved x restarts left in the engagement; it changes no income per counted hour, and a skipped
  autotune can cost step time on every request (the tuned tactic was the faster one).
- fails: skipping warmup leaves the first requests slow and lazily compiled kernels compiling mid-run; read the first
  minutes of the next full-window run after the change. A cache under a path the container does not keep is rebuilt every start.
- sources: https://docs.flashinfer.ai/autotuning.html; https://docs.sglang.io/advanced_features/server_arguments.html

```bash
grep -E "Load weight (begin|end)|FlashInfer autotune|graph end\. |Engine startup timings|fired up" "$SERVER_LOG" | cut -c1-160
```
