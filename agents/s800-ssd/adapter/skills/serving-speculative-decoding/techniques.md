# Speculative decoding techniques

Reference cards for the speculative layer, one mechanism an entry: looked up when a measurement matches one, not the
space of designs (a design no card holds is as valid). Look one up by the loss the profile names:
`techniques --signal log.accept_len`, `techniques --skill serving-speculative-decoding`, `techniques show NAME`. Every
entry keeps the plain target's output: verification is exact, so a rejected draft costs time and never changes a token.
Each one is priced the same way: tokens committed per verify E(g) over step time T(B, g) at the served batch, against
1 / T(B, 0) of plain decode (`spec_breakeven.py`). Scripts are in `skills/serving-speculative-decoding/scripts/`.
Elsewhere: lookahead decoding (serving-decode), multi-step draft graphs and post-verify capture (serving-fusion),
verify-width attention (serving-kernels), a frequency-ranked draft head and draft depth on MoE (serving-specialize),
the tail block of a prefix hit under speculation (serving-cache).

## Depth priced at the served batch, zero where it loses
- signals: map.decode, log.accept_len, step.decode_ms, hw.decode_step, step.draft
- stage: decode
- mechanism: E(g) = S(0) + ... + S(g), with S(k) the share of verifies that accept at least k drafts, is a property of
  the traffic; T(B, g) grows with the batch because every request verifies g + 1 rows and drafts g steps. The depth with
  the most B x E(g) / T(B, g) falls as the batch fills, and past a crossing batch plain decode wins. Pin the measured best
  depth per batch bucket with the stock adaptive routing (one candidate per bucket, so the EMA cannot move it), with 0
  where plain decode wins; the zero-step path runs a one-token verify through the captured graph.
- where: `DEFAULT_ADAPTIVE_CONFIG`, `AdaptiveSpeculativeParams._route` (pads the batch to a captured graph size, then
  takes the largest key at or below), `cuda_graph_bs_for_step` in speculative/adaptive_spec_params.py;
  `adaptive_unsupported_reason` (EAGLE or EAGLE3, topk 1, no attention DP, multi-layer EAGLE, two-batch overlap or PD-mux);
  `_build_trivial_verify_input` and `SGLANG_SPEC_SKIP_ZERO_STEP_DRAFT_EXTEND` in eagle_worker_v2.py
- measure: `spec_log.py LOG --steps G --csv` on a plain run (G = 0) and on runs at two or three depths, into one table;
  the per-request histograms from one traffic run with request logging; then `spec_breakeven.py --hist ... --table ...`.
  `spec_log.py` also prints the batch buckets the traffic spends its lines in: the buckets that carry the income
- bound: map.decode times the line-weighted gain of the per-bucket best over the current setting, from the table; zero
  where the current depth is already the best in every bucket the traffic reaches
- fails: log cycle times include prefill steps between log lines (confirm with `roofline step`); a histogram measured at
  depth G is extrapolated past G; a bucket whose step was not captured runs eager (`log.graph_share`); an unset
  `--max-running-requests` is reset to 48 under any speculative algorithm, which caps the batch before any depth choice
- sources: https://arxiv.org/abs/2406.14066; https://arxiv.org/abs/2408.11049; https://github.com/sgl-project/sglang/blob/v0.5.22/python/sglang/srt/speculative/adaptive_spec_params.py
```bash
S=skills/serving-speculative-decoding/scripts
python3 $S/spec_log.py plain.log --after 300 --steps 0 --csv > steps.csv
python3 $S/spec_log.py spec3.log --after 300 --steps 3 --csv | tail -n +2 >> steps.csv
python3 $S/spec_breakeven.py --hist reqlog/*.log --table steps.csv --gate 20    # gate: the SLO's stream tokens/s
```

## A cost-model depth policy behind the adaptive protocol
- signals: log.accept_len, map.decode, step.draft, step.decode_ms, kernel.spec
- stage: decode
- mechanism: the stock slot steps one candidate at a time on an EMA of accepted drafts with fixed thresholds; it reads
  no draft or verify cost, so it can sit at a depth whose E/T is below plain decode. A policy with the same protocol keeps
  a per-position survival estimate from `num_correct_drafts_per_req` and a step-time table measured after capture, and
  returns argmax over g of B x E(g) / T(B, g) for each batch. Per-token stopping (DISCO, SpecDec++, AdaEDL) goes further:
  it ends a chain when the draft's own confidence predicts a rejection, which needs a device-side exit in the draft graph.
- where: the `AdaptiveSpecPolicy` protocol and `AdaptiveController` in speculative/adaptive_runtime_state.py; the policy
  is constructed in `EAGLEWorkerV2.__init__` (eagle_worker_v2.py); DSPARK already reads a measured steps-per-second table
  by batch tokens (`SpsCostTable`, dspark_components/dspark_sps.py, built by sglang/benchmark/dspark_sps_profiler.py)
- measure: per-request `spec_correct_drafts_histogram` over successive windows of one run: if the best depth from
  `spec_breakeven.py` differs between windows at the same bucket, a fixed pin loses the difference
- bound: map.decode times the gap between the per-bucket pin and the per-window best, both from `spec_breakeven.py` on
  the windowed histograms; no more than the gap between the best and worst candidate in the table
- fails: acceptance does not move within a run (a pin is as good); each candidate needs captured graphs and its KV
  allocation (`get_alloc_len_per_decode` takes the largest); a per-token stop inside a graph needs conditional nodes
- sources: https://arxiv.org/abs/2405.04304; https://arxiv.org/abs/2405.19715; https://arxiv.org/abs/2410.18351; https://arxiv.org/abs/2505.15141
```bash
grep -n "class AdaptiveSpecPolicy" -A16 /ref/sglang/python/sglang/srt/speculative/adaptive_runtime_state.py
grep -n "AdaptiveController(" -A6 /ref/sglang/python/sglang/srt/speculative/eagle_worker_v2.py
```

## A trained draft: MTP head, EAGLE-3 head, block draft or small model
- signals: log.accept_len, map.decode, step.draft, kernel.spec, step.decode_ms
- stage: decode
- mechanism: a draft that reads the target's hidden state predicts several tokens for the cost of one small block:
  a shipped MTP layer (NEXTN resolves to EAGLE; several MTP layers with `--enable-multi-layer-eagle`), an EAGLE-3 head
  (fused low, middle and high features), a block draft that proposes a whole block in one forward (DFLASH, DSPARK), a
  head that reads the target's KV instead of keeping its own (FROZEN_KV_MTP), or an independent small model (STANDALONE).
  The draft decides acceptance only; exactness comes from the verify.
- where: `SpeculativeAlgorithm` (EAGLE, EAGLE3, NEXTN, STANDALONE, NGRAM, DFLASH, DSPARK, UNO) in speculative/spec_info.py;
  `_handle_eagle_family` and `_auto_choose_speculative_params` in arg_groups/speculative_hook.py (the launch defaults when
  no depth is given); workers eagle_worker_v2.py, multi_layer_eagle_worker_v2.py, frozen_kv_mtp_worker_v2.py,
  dflash_worker_v2.py, standalone_worker_v2.py
- measure: whether the checkpoint ships a draft layer (its config), then one launch per candidate draft at the depth
  `spec_breakeven.py` suggests; accept len on this traffic from `spec_log.py`, draft time against verify time in
  `roofline step` (`step.draft`)
- bound: map.decode times (1 - T(B, g) / (E(g) x T(B, 0))) at the served batch; it is negative where E(g) < T(B, g) / T(B, 0)
- fails: no draft for the checkpoint; a draft trained on chat accepts less on tool calls and code; a draft that is a
  sparse layer reads experts per draft step; DFLASH and DSPARK depths come from the checkpoint and are not adaptive
- sources: https://arxiv.org/abs/2404.19737; https://arxiv.org/abs/2412.19437; https://arxiv.org/abs/2503.01840; https://arxiv.org/abs/2602.06036; https://arxiv.org/abs/2211.17192
```bash
python3 -c "import json,sys;c=json.load(open(sys.argv[1]+'/config.json'));print({k:v for k,v in c.items() if any(s in k.lower() for s in ('nextn','mtp','draft','eagle','block_size'))})" "$MODEL_PATH"
grep -n "def _auto_choose_speculative_params" -A32 /ref/sglang/python/sglang/srt/arg_groups/speculative_hook.py | grep return
```

## Prompt lookup over the request's own context
- signals: log.accept_len, map.decode, step.draft, hw.decode_hbm
- stage: decode
- mechanism: agentic replies re-emit code, paths and tool output that are already in the prompt. Index the prompt on
  prefill (a suffix structure per request, or n-gram keys to positions) and draft the tokens that followed the longest
  match of the current suffix. SGLang 0.5.22's NGRAM worker does not do this: each step it inserts only the last
  `--speculative-ngram-max-trie-depth` tokens of each decoding request into a shared trie, so the prompt body is never
  indexed. Inserting the new part of each prompt at prefill (per request, freed when it finishes) is the build.
- where: `_update_ngram_corpus` and `_prepare_draft_tokens` in speculative/ngram_worker.py (the FIXME on inserting the
  prompt); the trie and suffix automaton in sglang/kernels/jit/csrc/ngram_corpus/ (`Ngram::batchMatch`, trie.cpp,
  suffix_automaton.cpp); vLLM's `ngram` method matches the prompt (`prompt_lookup_max`)
- measure: `copy_bound.py` on a request log from one traffic run: accept len of the `prompt` and `context` sources against
  `ngram-like` (what the shipped trie can see); the gap is what indexing the prompt adds
- bound: feed the `context` histogram to `spec_breakeven.py --hist-list` with the plain step table; map.decode times
  that gain, minus the host time of the index (`step.schedule_cpu`)
- fails: replies that do not copy (new prose, reasoning); a per-request index over a very long prompt costs host memory
  and prefill-time CPU; with the width fixed (next entry) unmatched steps still pay full verify
- sources: https://github.com/apoorvumang/prompt-lookup-decoding; https://arxiv.org/abs/2411.04975; https://docs.vllm.ai/en/latest/features/speculative_decoding/n_gram/; https://github.com/sgl-project/sglang/blob/v0.5.22/python/sglang/srt/speculative/ngram_worker.py
```bash
python3 skills/serving-speculative-decoding/scripts/copy_bound.py reqlog/requests.log --depth 8 --limit 300
grep -n "FIXME: Whether to insert" -A8 /ref/sglang/python/sglang/srt/speculative/ngram_worker.py
```

## Cross-request suffix corpus of finished outputs
- signals: log.accept_len, map.decode, step.draft
- stage: decode
- mechanism: subagents and later turns repeat what earlier requests generated (tool-call syntax, file edits, the same
  identifiers). A corpus over finished outputs, with counts per continuation, proposes a draft whose length follows its
  measured frequency (SuffixDecoding's global tree; SAM decoding's suffix automaton). SGLang's shared trie holds recent
  windows of decoding text only; its suffix automaton (`--speculative-ngram-external-corpus-path`, `/add_external_corpus`,
  a draft budget `--speculative-ngram-external-sam-budget`) holds a corpus loaded from outside.
- where: `Ngram::batchMatch` and `combineRootResults_` (ngram.cpp, result.cpp) merge the trie and the automata;
  speculative/cpp_ngram/ngram_corpus.py; `add_external_corpus` in ngram_worker.py and entrypoints/http_server.py
- measure: `copy_bound.py`: accept len of `+outputs` against `context`; the gain is the cross-request share
- bound: as for prompt lookup, from the `+outputs` histogram; at most the share of output tokens inside spans that an
  earlier output contains
- fails: a corpus built from anything but this server's own earlier outputs (held-out text, the replay's prompts) is
  fitting to the replay; outputs that do not recur; the automaton's memory (`--speculative-ngram-external-corpus-max-tokens`)
- sources: https://arxiv.org/abs/2411.04975; https://arxiv.org/abs/2411.10666; https://arxiv.org/abs/2311.08252; https://github.com/snowflakedb/ArcticInference; https://docs.vllm.ai/en/latest/features/speculative_decoding/suffix/

## Lookup drafts verified only where they matched
- signals: step.decode_ms, map.decode, log.accept_len, kernel.attention
- stage: decode
- mechanism: SGLang's NGRAM drafts a fixed `--speculative-num-draft-tokens` tree for every request every step and pads
  an unmatched one with token 0, so a batch of B verifies B x width rows whether or not anything matched. At load that
  turns a bandwidth-bound decode into a compute-bound verify. Send unmatched requests as one-row decodes and give the
  rows to matched ones (per-request width), or drop the batch to width 1 when the matched share is low.
- where: `fillResult` zero padding in sglang/kernels/jit/csrc/ngram_corpus/result.cpp; the width assert in
  `_prepare_draft_tokens` (ngram_worker.py); ragged verify (`supports_ragged_verify`, speculative/ragged_verify.py) is
  wired for DSPARK only; vLLM suffix decoding's adaptive verification verifies only the slots it scores worth it
- measure: `copy_bound.py` matched share of the `ngram-like` source; verify step time at width 1 and the launched width
  at the served batch (`roofline step`); rows wasted per step = B x width x (1 - matched share)
- bound: map.decode times (T(B, width) - T_gated) / T(B, width), with T_gated priced from the per-row term of the step curve
  for the rows that remain
- fails: most requests match (nothing to gate); mixed widths need captured buckets or run eager; NGRAM also disables
  mixed chunked prefill and has no attention-DP support in 0.5.22
- sources: https://docs.vllm.ai/en/latest/features/speculative_decoding/suffix/; https://arxiv.org/abs/2502.15197; https://github.com/sgl-project/sglang/blob/v0.5.22/python/sglang/srt/speculative/ngram_worker.py
```bash
grep -n "zero padding" -A4 /ref/sglang/python/sglang/kernels/jit/csrc/ngram_corpus/result.cpp
grep -n "always enforce it" -A3 /ref/sglang/python/sglang/srt/speculative/ngram_worker.py
```

## Lookup candidates merged into a model draft
- signals: log.accept_len, map.decode, step.draft, kernel.spec
- stage: decode
- mechanism: a model draft is good on new text and poor on long copies (its depth is short); a lookup is the reverse.
  Add the lookup continuation as a branch of the model draft's tree, or replace the chain when the match is longer than
  the model's expected run, so one verify tests both. The tree verify already accepts the longest valid path.
- where: the tree inputs of `build_tree_kernel_efficient` (parent list, scores) in speculative/eagle_utils.py; the
  NGRAM corpus as a lookup service (speculative/cpp_ngram/ngram_corpus.py, `batch_get`); UNO's fixed-budget best-first
  tree (speculative/uno_tree.py) expresses a proposal in EAGLE's lineage format
- measure: per position, which source would have been accepted: `copy_bound.py` histograms against the model draft's
  `spec_correct_drafts_histogram`; the positions where the lookup accepts more than the model are the gain
- bound: map.decode times the E/T gain of max(model, lookup) per step over the model alone, at the merged tree's width
- fails: the merged tree's width raises verify cost at load; topk above 1 disables the adaptive ladder and, on models with
  recurrent state, needs a state per branch
- sources: https://arxiv.org/abs/2411.04975; https://arxiv.org/abs/2411.10666; https://arxiv.org/abs/2406.16858

## Dynamic draft tree from draft confidence
- signals: log.accept_len, map.decode, step.draft, kernel.spec, kernel.attention
- stage: decode
- mechanism: a tree spends verify rows on alternatives where the draft is unsure; EAGLE-2 expands by path probability and
  keeps the best nodes, Sequoia picks the topology for a node budget, SpecExec takes the most probable continuations of a
  large draft tree. Acceptance is bounded by the tree's depth while its cost grows with node count, so the node budget is
  set from step time per width at the served batch.
- where: `--speculative-eagle-topk`, `--speculative-num-draft-tokens`; `build_tree_kernel_efficient` and
  `verify_tree_greedy_func` in speculative/eagle_utils.py; topk above 1 with page size above 1 only on flashinfer, fa3 or
  triton (`_handle_eagle_family`); UNO (uno_tree.py) as another builder
- measure: accept len at topk 1 against topk above 1 at equal verify width, and verify time per width at the served batch
- bound: map.decode times the gain of E(tree)/T(tree) over the best chain's E/T
- fails: at load the extra nodes are paid in FLOPs; topk above 1 turns the adaptive ladder off and is refused by some
  attention backends; badly calibrated draft probabilities on this traffic
- sources: https://arxiv.org/abs/2406.16858; https://arxiv.org/abs/2402.12374; https://arxiv.org/abs/2406.02532; https://arxiv.org/abs/2305.09781

## Per-request verify width at load
- signals: step.decode_ms, log.accept_len, kernel.spec, map.decode
- stage: decode
- mechanism: requests in one batch accept very different counts. Give the batch a verify-token budget priced from the
  step curve and allocate it to the draft tokens most likely to survive (by the draft's own probability, known before
  verify), so rows go where they pay (TETRIS; AdaServe per request SLO). DSPARK ships this as ragged verify: cap-accept,
  compact, and filling the graph's padded token bucket with real drafts.
- where: `RaggedVerifyLayout`, `round_up_grid`, `SGLANG_RAGGED_VERIFY_MODE` (static, cap-accept, compact) in
  speculative/ragged_verify.py; `--speculative-dspark-align-verify-tokens-to-graph-tier`; dspark_components/dspark_planner.py
- measure: the spread of per-request histograms within a batch, and verify tokens per step against accepted tokens per
  step: the share of verified rows that are rejected
- bound: map.decode times the rejected-row share times the compute-bound part of the verify step
- fails: positions, masks and KV desynchronize across requests (published forensics found batch implementations that
  corrupt output); small batches have nothing to trim; widths outside the captured buckets run eager
- sources: https://arxiv.org/abs/2502.15197; https://arxiv.org/abs/2501.12162; https://arxiv.org/abs/2510.22876; https://arxiv.org/abs/2404.15778

## Exact verify rules that accept more on sampled traffic
- signals: log.accept_len, map.decode, kernel.sampling
- stage: decode
- mechanism: under sampling, the default verify treats each draft as a point mass (draft probabilities passed as zeros)
  and accepts a candidate with its target probability p: exact, but below min(1, p/q) when the draft sampled from q.
  Rejection sampling uses q; block verification accepts the longest prefix jointly and is optimal for a chain. Both keep
  the target's distribution. Under greedy requests the verify is an argmax compare and none of this changes anything.
- where: `eagle_sample` in speculative/eagle_utils.py (`draft_probs` zeros unless rejection sampling); kernels
  `tree_speculative_sampling_target_only` and `chain_speculative_sampling_triton` (`block_verification`) in
  sglang/kernels/ops/speculative/; flags `--speculative-use-rejection-sampling`, `--speculative-use-block-verification`
  (EAGLE or EAGLE3 or NEXTN, topk 1; incompatible with `--enable-deterministic-inference`)
- measure: the traffic's sampling parameters (temperature, top-p) first; then accept len with each rule at the same depth
- bound: map.decode times the E/T gain from the accept len change; zero for greedy traffic
- fails: greedy traffic; trees (topk above 1); `--speculative-accept-threshold-single` / `-acc` below 1.0 are not this
  rule: they accept tokens the target did not choose and are forbidden
- sources: https://arxiv.org/abs/2211.17192; https://arxiv.org/abs/2302.01318; https://arxiv.org/abs/2403.10444

## Verify step cost reduction
- signals: kernel.spec, kernel.sampling, step.decode_ms, step.small_kernels, map.decode
- stage: decode
- mechanism: between the target forward and the next draft, the sampled path materializes a (B x draft tokens, vocab)
  fp32 softmax and renormalizes it, then runs the accept kernel, index and cache-location kernels; the accept reads only
  the candidates' probabilities. Gather candidate logits, normalize with one reduction per row, and compute the residual
  only for the rejecting row; fuse accept, bonus choice and KV index updates.
- where: `target_probs` (`sampling_softmax`, `top_k_renorm_prob`, `top_p_renorm_prob`) in `eagle_sample`,
  speculative/eagle_utils.py; `assign_extend_cache_locs_func` (sglang/kernels/ops/speculative/cache_locs.py);
  `move_accept_tokens_to_target_kvcache` (speculative/spec_utils.py)
- measure: `roofline step` on a speculative trace: the time of softmax, renorm, accept and index kernels between the
  target forward and the next draft (`kernel.spec`, `kernel.sampling`)
- bound: map.decode times those kernels' share of the cycle; the target forward is untouched
- fails: greedy traffic already takes the argmax path (`verify_tree_greedy_func`); the time is host gaps, not kernels
  (`step.schedule_cpu`; serving-fusion's post-verify capture)
- sources: https://github.com/sgl-project/sglang/blob/v0.5.22/python/sglang/srt/speculative/eagle_utils.py; https://arxiv.org/abs/2211.17192

## Draft KV: shared, windowed, kept out of the pool
- signals: log.kv_pool, step.draft, map.decode, log.retractions, kernel.kv_metadata
- stage: memory
- mechanism: a draft with its own KV takes pool bytes per token of every running request and a draft-extend over the
  accepted tokens each step. A head that reads the target's KV owns no pool; a draft that attends a recent window and
  sinks reads less per step (MagicDec's argument at long context); a ring of window slots per request would return the
  rest of the draft pool to the target. Changing the draft changes acceptance only.
- where: frozen_kv_mtp_worker_v2.py; `--speculative-draft-window-size`, `--speculative-draft-sink-size` (honoured by the
  built-in EAGLE/MTP draft on Triton and FlashInfer draft backends, Llama EAGLE-3 and DFLASH); draft-extend graphs
  (eagle_draft_extend_cuda_graph_runner.py, `SGLANG_DISABLE_DRAFT_EXTEND_CUDA_GRAPH`); `get_alloc_len_per_decode`
  (mem_cache/allocation_sizing.py) reserves max(topk x steps, draft tokens) per request per step
- measure: pool tokens and running requests in the boot log with and without the draft (`log.kv_pool`); draft-extend
  and draft attention spans in `roofline step`
- bound: freed draft bytes over bytes per token become pool tokens (more running requests where the pool binds), plus
  map.decode times the draft-extend and draft-attention share of the cycle
- fails: the window does not shrink the pool without a ring allocator; a window cuts acceptance on long contexts; the
  draft KV dtype stays at the task's precision (`--speculative-draft-kv-cache-dtype` below it is forbidden)
- sources: https://arxiv.org/abs/2408.11049; https://github.com/sgl-project/sglang/blob/v0.5.22/python/sglang/srt/speculative/frozen_kv_mtp_worker_v2.py

## Speculation on a target with recurrent state
- signals: kernel.gdn_verify_state, kernel.state_commit, log.state_per_request, log.state_pool, log.accept_len
- stage: decode
- mechanism: a recurrent layer folds every verified token into one state, so a rejected suffix cannot be dropped like
  KV: verify keeps a state per draft position and commits the last accepted one, or stores the inputs and replays the
  accepted prefix into one checkpoint (ReplaySSM). Trees need a state per branch (STree). The per-position state is the
  term that grows with depth, so it moves the break-even depth down.
- where: `commit_mamba_states_after_verify`, `prepare_mamba_track_for_verify` in speculative/spec_utils.py;
  `--enable-linear-replayssm-spec`; serving-specialize's "Speculative decoding on hybrid models" for the full treatment
- measure: `kernel.gdn_verify_state` and `kernel.state_commit` in `roofline step` against the cycle; state slots per
  running request (`log.state_per_request`) with speculation on and off
- bound: map.decode times those spans' share of the cycle; for memory, the freed state scratch as running requests
- fails: attention-only models; snapshots exhaust the state pool and cut the batch; a replay re-reads the accepted span
- sources: https://arxiv.org/abs/2505.14969; https://tridao.me/blog/2026/replayssm/

## Host-side lookup off the critical path
- signals: step.schedule_cpu, step.busy, hw.cpu_thread, thread.scheduler
- stage: host
- mechanism: NGRAM drafts on the CPU: each step it copies the last accepted tokens to the host, locks the corpus, matches
  every request and builds the masks, all between two GPU launches, and the trie insert queue is drained by
  `synchronize()` before the match. Overlap the match for step t+1 with verify t (draft from the tokens known before the
  bonus, as a pipelined drafter does), keep per-request match state, and move mask building to the device.
- where: `_prepare_draft_tokens` (`prev_token_ids.cpu()`, `ngram_corpus.synchronize()`, `batch_get`) and
  `_prepare_for_speculative_decoding` in speculative/ngram_worker.py; `supports_grammar_overlap` in spec_info.py says
  NGRAM stays synchronous with grammar
- measure: GPU idle gaps between verify steps in a trace (`profile-traffic`, `step.busy`) and the scheduler thread's
  time in the ngram worker (`thread.scheduler`)
- bound: map.decode times the gap share of the cycle that the match and mask building take
- fails: the gap is already hidden at the served batch; drafting before the bonus is known costs acceptance; the corpus
  lock serializes with the insert thread
- sources: https://arxiv.org/abs/2408.11850; https://github.com/sgl-project/sglang/blob/v0.5.22/python/sglang/srt/speculative/ngram_worker.py
```bash
grep -n "\.cpu()\|synchronize()\|batch_get" /ref/sglang/python/sglang/srt/speculative/ngram_worker.py
```

## Draft adapted to this traffic
- signals: log.accept_len, map.decode, step.draft
- stage: decode
- mechanism: acceptance belongs to the traffic, not to the draft. A draft distilled on the target's own greedy outputs
  for this kind of traffic accepts more per step at the same draft cost; only proposals change, so output is exact.
  Online speculative decoding updates the draft from served requests.
- where: nothing trains in the engine; SpecForge trains EAGLE-3 drafts for SGLang; the draft is loaded with
  `--speculative-draft-model-path`; the training text is this server's own earlier outputs (request log)
- measure: accept len of the stock draft on a slice of this run's own outputs that the training did not see, and the
  GPU time the training takes away from serving
- bound: map.decode times the E/T gain of the accept len change at the served batch, net of the training's GPU hours
- fails: one GPU shared with serving; training on the replay's prompts or the graded traffic is fitting to the evaluator;
  a larger draft raises T and can cancel the gain
- sources: https://arxiv.org/abs/2310.07177; https://arxiv.org/abs/2310.08461; https://github.com/sgl-project/SpecForge
