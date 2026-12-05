---
name: serving-speculative-decoding
description: "Load when decode holds most of request time (map.decode) and you are choosing, pricing or building speculation: an `accept len` in the server log, a draft head or MTP layer in the checkpoint, replies that copy code or tool output from their context, a verify or draft span in `roofline step` (step.draft, kernel.spec), or speculation that pays at batch 1 and loses at the served batch. Covers the cost of a step at load, break-even depth per batch from a measured step curve, acceptance accounting, lookup drafts (prompt lookup, suffix corpus) and what SGLang 0.5.22's NGRAM leaves out, exact verify rules, trees, per-request width, hybrids, CUDA graphs and overlap. MoE expert-union depth and hybrid state details: serving-specialize."
---

# Speculative decoding at load: pricing it, building it, checking it

The catalog of buildable mechanisms is `techniques.md` beside this page (`techniques --skill serving-speculative-decoding`,
`techniques --signal log.accept_len`, `techniques show NAME`). Scripts are in `skills/serving-speculative-decoding/scripts/`:
`spec_log.py` (the server log by batch bucket), `spec_breakeven.py` (best depth per batch from acceptance and step
times), `copy_bound.py` (what a lookup draft could accept on this traffic). None needs a GPU.

cost: about 4.9k tokens to read; the scripts take seconds; a depth table is one traffic run per depth.
skip when: decode is a small share of request time in `explore map`, or the served batch is past the crossing that `spec_breakeven.py` finds for every draft you can build.

## The mechanism, priced at the batch the traffic holds

A speculative cycle at batch B and depth g costs T(B, g) = draft (g small forwards, or one block forward) + verify (one
target forward over g + 1 rows per request) + draft-extend (the draft catches up on the accepted tokens) + host work.
It commits E(g) = S(0) + S(1) + ... + S(g) tokens per request, where S(k) is the share of verifies that accepted at least
k drafts and S(0) = 1 is the bonus token the target always emits. Throughput is B x E(g) / T(B, g); a stream's speed is
E(g) / T(B, g). Plain decode is the g = 0 case: B / C(B), with C(B) about a + b x B (serving-decode's `decode_split.py curve`).

Model the step as T(B, g) = a + b B + r B g + g (c + e B): b is a request's cost in a plain step (its KV read and its
row), r is one more verified row of that request (compute and its share of attention; KV is read once per request when
the verify kernel is right, serving-kernels), c + e B is one draft step. Then:

- **Depth 1 pays** when S(1) > (r B + c + e B) / (a + b B). At batch 1 the right side is (r + c + e) / (a + b): small
  when the weights dominate the step, so almost any draft pays. As B grows it tends to (r + e) / b.
- **Depth g + 1 pays over g** when S(g + 1) / E(g) > (r B + c + e B) / T(B, g). Both sides are measured; accept length
  alone never decides it.
- **Long context raises b** (more KV bytes per request) and leaves r nearly unchanged, so r / b falls and speculation
  pays at larger batches again (MagicDec's argument). Measure b at the served context, not at an empty one.
- **A lookup draft has c, e near 0** on the GPU (its cost is host time), so only r B matters: it wins wherever its S(1)
  exceeds r B / (a + b B), and the verify rows it wastes on unmatched requests are the whole cost.
- **Income:** with decode share D of request time (`map.decode`) and gain G = E(g) T(B, 0) / T(B, g) at the served
  batch, the most it adds is about D x (1 - 1/G) of request time, which turns into a higher load or stream speed at the
  SLO. A G below 1 is a loss of the same form.

Worked example (inputs are symbols to replace with your measurements): measured `accept len` L = 2.6 at chain depth 3
gives a constant per-position acceptance a of about 0.72 (`spec_breakeven.py --accept-len 2.6 --depth 3` solves it), so
E(1) = 1.72, E(2) = 2.23, E(3) = 2.6. With a = 10, b = 0.2, r = 0.08, c = 0.8, e = 0.02 ms, at B = 64: T(64, g) = 22.8,
30.0, 37.2, 44.4 ms for g = 0..3; tokens per ms 2.81 plain, 3.66, 3.84, 3.75: depth 2 is the best, depth 3 already loses
to it. Set r = 0.2 (a verified row as costly as a request) and depth 1 is the best from B = 32, and plain decode wins
from B = 128. Run the script with your own numbers, never with these.

Speculation also costs memory and first tokens: KV is allocated per decode step at max(topk x steps, draft tokens) per
request (`get_alloc_len_per_decode`), the verify logits are B x draft tokens x vocab in fp32, a draft with its own KV takes
pool bytes per token, and EAGLE-style drafts run a draft prefill over each new prompt (`_draft_extend_for_prefill`),
which adds to TTFT. Re-read the pools (`log.kv_pool`, running requests) after turning it on.

## From a measured signal to a technique

| measured | what it says | technique (techniques.md) |
|---|---|---|
| log: "Max running requests is reset to 48" and `log.queue` > 0 with KV free | the speculative default caps the batch | set `--max-running-requests` from the pool arithmetic (serving-fundamentals), then price depth |
| `spec_breakeven.py`: best depth differs by bucket, or plain wins at the busiest bucket | one depth for all batches | Depth priced at the served batch, zero where it loses |
| best depth differs between windows of one run | acceptance moves with the traffic phase | A cost-model depth policy behind the adaptive protocol |
| no draft running; checkpoint config has an MTP/NEXTN layer or a draft exists | free acceptance unused | A trained draft |
| `copy_bound.py`: `context` accept len well above `ngram-like` | replies copy from their prompt, which NGRAM does not index | Prompt lookup over the request's own context |
| `+outputs` above `context` | outputs recur across requests | Cross-request suffix corpus |
| NGRAM on, low matched share, verify step far above the plain step | full-width verify for unmatched requests | Lookup drafts verified only where they matched |
| model draft accept len low on copy spans, lookup high there | two drafters each good on one kind of text | Lookup candidates merged into a model draft |
| accept len capped near the chain depth, verify cheap at the served batch | room for width | Dynamic draft tree |
| per-request histograms spread widely inside one batch | verify rows spent on requests that reject early | Per-request verify width at load |
| sampled requests (temperature > 0) | default verify ignores q | Exact verify rules that accept more |
| `kernel.spec`, `kernel.sampling` visible between forwards | softmax and accept bookkeeping | Verify step cost reduction |
| `step.draft` a large share, or pool shrank with the draft on | the draft's own KV and catch-up | Draft KV: shared, windowed, kept out of the pool |
| `kernel.gdn_verify_state`, `kernel.state_commit`, `log.state_per_request` | per-draft recurrent state | Speculation on a target with recurrent state |
| NGRAM on, `step.busy` low, `thread.scheduler` busy | host match between launches | Host-side lookup off the critical path |
| accept len low for every setting of a draft that exists | the draft does not know this traffic | Draft adapted to this traffic |

## Exactness: what keeps the output the target's

Greedy verify commits the target's argmax at every verified position, so it is exact when positions, masks and KV of
every request stay right. Sampled verify (accept with min(1, p/q), resample from norm(max(0, p - q)) on rejection) is exact
for any proposal q: restricting, pruning or replacing the draft (token maps, lookups, trees) costs acceptance only.
Forbidden here: `--speculative-accept-threshold-single` / `--speculative-accept-threshold-acc` below their default of
1.0 (they accept tokens the target did not choose); typical acceptance (Medusa's) and lossy verifiers (vLLM's FLy);
a draft, its lm_head or its KV below the task's precision (`--speculative-draft-model-quantization`, an fp8
`--speculative-draft-kv-cache-dtype`). `SGLANG_SIMULATE_ACC_LEN` forces acceptance and changes output: a microbenchmark
knob, never on a served or measured server. Batched ragged verify is where implementations break (published forensics
found widely used ones corrupting output): verify parity yourself (below).

## SGLang 0.5.22 as shipped

- **Algorithms** (`SpeculativeAlgorithm`, spec_info.py): EAGLE, EAGLE3, NEXTN (resolves to EAGLE), STANDALONE (a small
  model), NGRAM, DFLASH and DSPARK (block drafts), UNO, FROZEN_KV_MTP (chosen by the hook for drafts that read the
  target's KV). With no depth given, `_auto_choose_speculative_params` picks steps/topk/draft tokens by architecture; with
  topk 1 the draft tokens are forced to steps + 1.
- **Defaults that bind at load:** an unset `--max-running-requests` becomes 48 for every speculative algorithm; NGRAM
  turns mixed chunked prefill off and has no attention-DP support; EAGLE-family keeps mixed chunk only where
  `supports_mixed_chunk` allows.
- **The adaptive ladder** (`--speculative-adaptive`, adaptive_spec_params.py): `DEFAULT_ADAPTIVE_CONFIG` keyed by batch:
  `"1": [1,3,5,7]`, `"8": [0,1,3]`, `"32": [0,1]`, `"64": [0]` candidate steps. The batch is padded to its graph size and
  routed to the largest key at or below it. Per slot an EMA (alpha 0.2) of accepted drafts; after 10 warm-up batches, every
  5 it steps down while the EMA is at or below the lower step - 0.5 (0.5 toward 0; the batch-1 slot adds -0.25) and up
  while above the current step - 0.5. Step 0 is a one-token verify through the captured graph; the draft-extend still runs
  unless `SGLANG_SPEC_SKIP_ZERO_STEP_DRAFT_EXTEND` is set (then the draft is cold on the way back up). Only EAGLE/EAGLE3 at
  topk 1, without attention DP, multi-layer EAGLE, two-batch overlap or PD-mux; otherwise the log says
  `speculative_adaptive disabled` and it runs static. `--speculative-adaptive-config` takes the same keys plus
  `ema_alpha`, `update_interval`, `warmup_batches`, the hysteresis and `ceiling_coeff`. The policy is a protocol
  (`AdaptiveSpecPolicy`, adaptive_runtime_state.py): a cost model can replace it without touching the workers.
- **NGRAM** (ngram_worker.py, sglang/kernels/jit/csrc/ngram_corpus/): one trie shared by all requests, fed each step with
  the last `--speculative-ngram-max-trie-depth` tokens of each decoding request (the prompt body is never inserted); BFS
  (recency) or PROB (frequency) match; a tree of `--speculative-num-draft-tokens` per request (default 12, topk = the BFS
  breadth), zero-padded when nothing matched, so the verify width is fixed; an optional suffix automaton over an external
  corpus with its own draft budget. The match runs on the host inside the step.
- **Verify rules:** greedy uses `verify_tree_greedy_func`. Sampled uses `tree_speculative_sampling_target_only` with
  the draft probabilities passed as zeros (each draft a point mass): exact, below min(1, p/q).
  `--speculative-use-rejection-sampling` passes q (EAGLE/EAGLE3/NEXTN, topk 1); `--speculative-use-block-verification`
  verifies the block jointly. Both are refused with `--enable-deterministic-inference`.
- **CUDA graphs:** with speculation the decode capture list is dense at small batch (every size to 8, then steps of 2 to
  32, 4 to 64, 8 to 256); verify is captured at a fixed width per request. Adaptive builds a graph set per candidate step,
  only for the batch sizes whose bucket lists that step (`cuda_graph_bs_for_step`), and swaps state by reference.
  `--speculative-attention-mode` (prefill or decode) picks the attention kernels for verify and draft-extend.
- **Overlap:** the v2 workers overlap scheduling with the GPU by default; `--disable-overlap-schedule` gives the
  synchronous path. Under overlap, results are processed one step behind, so NGRAM splices the last accepted tokens in
  from the device (`prev_token_ids.cpu()`), a sync per step.
- **Hybrid targets:** verify keeps per-step recurrent states and `commit_mamba_states_after_verify` commits the last
  accepted one; `--enable-linear-replayssm-spec` replays inputs instead (serving-specialize).

## Acceptance accounting

- `accept len` (decode log line) = accepted tokens per verify, bonus included (floor 1.0 = every draft rejected),
  averaged over requests in the log interval. `accept rate` = correct drafts / (verifies x (launched draft tokens - 1)):
  under adaptive depth or a tree the denominator is wrong, so do not compare it across settings.
- Per request: `spec_verify_ct`, `spec_num_correct_drafts`, `spec_correct_drafts_histogram` (h[k] = verifies that
  accepted k drafts) in `meta_info` of `/generate`, in `sglext.spec_tokens_details` of `/v1/completions` with
  `return_spec_tokens_details: true`, and in the request log (`--log-requests --log-requests-level 3
  --log-requests-format json --log-requests-target DIR`, one diagnostic traffic run: it writes every prompt).
- The adaptive switches are logged as `Adaptive spec params updated: steps A -> B (ema_accept_len=...)`.
- A histogram at depth G gives S(k) for k <= G only; a tree's histogram gives the tree's E. Acceptance belongs to the
  traffic: measure it on the replayed traffic, at its turn depth, never on a benchmark prompt set.

## The field, 2023-2026

- **Engines:** SGLang (above). vLLM: EAGLE, MTP, draft model, n-gram over the prompt, suffix decoding with a global
  corpus of finished outputs and adaptive verification (it verifies only the slots it scores worth it), per-request
  acceptance metrics. TensorRT-LLM: draft-target, NGram (prompt and output), Medusa, ReDrafter, EAGLE-1/2, lookahead.
  llama.cpp: draft model, EAGLE-3, DFlash variants, MTP, several n-gram drafters including one hashed pool shared by all
  slots. TGI: Medusa heads and n-gram. LMDeploy: EAGLE-3 and MTP drafts (experimental).
- **Verification:** Leviathan et al. and Chen et al. (exact rejection sampling); block verification (optimal for a
  chain); SpecInfer (token-tree verify); correctness forensics of batched ragged verify.
- **Drafts:** Medusa and Hydra (heads), EAGLE / EAGLE-2 (dynamic tree) / EAGLE-3 (multi-level features), MTP heads,
  ReDrafter (recurrent), DFlash (block diffusion draft), small-model drafts, DistillSpec and online speculative
  decoding (draft fitted to served traffic), FR-Spec and DynaSpec (draft vocabulary).
- **No draft model:** prompt lookup, REST (retrieval), SAM decoding (suffix automaton), SuffixDecoding (per-request and
  global suffix trees, adaptive length), lookahead decoding (serving-decode).
- **Depth and width control:** DISCO (dynamic lookahead), SpecDec++, AdaEDL (entropy stop), BanditSpec, PEARL
  (parallel draft and verify, adaptive length), Sequoia and SpecExec (tree shape for a budget).
- **Serving at load:** TurboSpec (goodput-driven speculation control, chooses 0 under load), MagicDec (long context makes
  large-batch speculation pay), BASS (batched ragged speculation), TETRIS (draft token selection across a batch),
  AdaServe (per-request SLO trees). Hybrids: STree (trees on state-space models), ReplaySSM.

## Checking that it is right and that it paid

1. Greedy output identical to the plain target on your own long-context prompts at batch 1 and at a full batch, right
   after a traffic run (`parity-check`), and with a draft that mostly misses (large depth), so rollback paths run.
2. Lengths and stops hold when a verify accepts past them: requested output lengths exact, stop strings honoured,
   logprobs (`compute_spec_logprobs`) and structured output paths if the behaviour tests use them.
3. The behaviour tests, and `precision-check` (the draft's precision is part of the launch).
4. Paid: tokens per ms at the served bucket (`spec_log.py` before and after, same load), the pools re-read, and the
   income of a paired traffic run; never accept length alone.

## Failure modes in this layer

- A depth tuned at batch 1 shipped at load: E rises, T rises faster (serving-plan's designs.md SP1). Price per bucket.
- The speculative default of 48 running requests quietly capping the batch below what the pool holds.
- `accept rate` compared across adaptive or tree settings (its denominator is the launch width).
- Lookup drafts priced by their matched steps only: every unmatched request still pays the full verify width in NGRAM.
- Speculating deeper on a hybrid before the verify state is cheap: state slots per request rise, the batch falls
  (the records' failures.md W6).
- A corpus, token map or fine-tune built from the replay's prompts or the graded traffic: fitting to the evaluator. Build
  from this server's own earlier outputs.
- A width outside the captured graphs: eager verify (`log.graph_share`).

## Retrieve more

```bash
techniques --skill serving-speculative-decoding; techniques --signal log.accept_len; techniques --signal step.draft
techniques show "Prompt lookup over the request's own context"
refs grep "suffix_decoding\|SuffixDecod" --repos vllm          # vLLM's suffix proposer and adaptive verification
refs grep "ngram\|prompt_lookup" --repos deepinfer,sglang,vllm
refs grep "accept_len\|num_accepted\|draft_tokens" --repos deepinfer
prsearch search "suffix decoding"; prsearch search "adaptive speculative decoding"; prsearch search "ngram speculative"
S=/ref/sglang/python/sglang
grep -n "DEFAULT_ADAPTIVE_CONFIG" -A24 $S/srt/speculative/adaptive_spec_params.py
grep -n "reset to 48" $S/srt/arg_groups/speculative_hook.py               # every algorithm's default batch cap
grep -n "def _update_ngram_corpus" -A25 $S/srt/speculative/ngram_worker.py  # what the trie is fed
grep -n "zero padding" -A4 $S/kernels/jit/csrc/ngram_corpus/result.cpp     # fixed verify width
grep -n "def eagle_sample" -A40 $S/srt/speculative/eagle_utils.py          # greedy vs sampled verify
grep -n "def get_alloc_len_per_decode" -A30 $S/srt/mem_cache/allocation_sizing.py
grep -n "def commit_mamba_states_after_verify" -A30 $S/srt/speculative/spec_utils.py
grep -n "spec_correct_drafts_histogram" $S/srt/managers/tokenizer_manager.py
```

Papers: https://arxiv.org/abs/2211.17192, https://arxiv.org/abs/2302.01318, https://arxiv.org/abs/2403.10444,
https://arxiv.org/abs/2305.09781, https://arxiv.org/abs/2401.10774, https://arxiv.org/abs/2402.05109,
https://arxiv.org/abs/2401.15077, https://arxiv.org/abs/2406.16858, https://arxiv.org/abs/2503.01840,
https://arxiv.org/abs/2404.19737, https://arxiv.org/abs/2403.09919, https://arxiv.org/abs/2602.06036,
https://arxiv.org/abs/2311.08252, https://arxiv.org/abs/2411.10666, https://arxiv.org/abs/2411.04975,
https://arxiv.org/abs/2405.04304, https://arxiv.org/abs/2405.19715, https://arxiv.org/abs/2410.18351,
https://arxiv.org/abs/2505.15141, https://arxiv.org/abs/2408.11850, https://arxiv.org/abs/2402.12374,
https://arxiv.org/abs/2406.02532, https://arxiv.org/abs/2406.14066, https://arxiv.org/abs/2408.11049,
https://arxiv.org/abs/2404.15778, https://arxiv.org/abs/2502.15197, https://arxiv.org/abs/2501.12162,
https://arxiv.org/abs/2510.22876, https://arxiv.org/abs/2505.14969, https://arxiv.org/abs/2310.08461,
https://arxiv.org/abs/2310.07177, https://arxiv.org/abs/2502.14856, https://arxiv.org/abs/2510.13847.
Docs: https://docs.sglang.io/advanced_features/speculative_decoding.html,
https://docs.vllm.ai/en/latest/features/speculative_decoding/, https://nvidia.github.io/TensorRT-LLM/advanced/speculative-decoding.html,
https://github.com/ggml-org/llama.cpp/blob/master/docs/speculative.md,
https://huggingface.co/docs/text-generation-inference/conceptual/speculation,
https://lmdeploy.readthedocs.io/en/latest/advance/spec_decoding.html, https://tridao.me/blog/2026/replayssm/.

Verified against SGLang 0.5.22 (baa9bef) on 2026-11-20: every flag, env var, function and file named here.
