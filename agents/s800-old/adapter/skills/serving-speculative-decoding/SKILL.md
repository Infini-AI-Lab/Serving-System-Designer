---
name: serving-speculative-decoding
description: "Load when building or tuning a speculative design (draft, verify, depth policy, token map): what a step costs, the engine's accept statistics, what keeps verify exact and what breaks it, SGLang's verify rule, adaptive ladder and token map as shipped, where speculation stops paying, and the engine changes worth building (cost-model depth, fused verify, trees, per-request depth, n-gram drafts). Whether a draft depth pays, and hybrid targets: serving-specialize."
---

# Speculative decoding: building and tuning it

cost: about 2.5k tokens to read; a depth probe is a traffic run; a verify change is builder work.
skip when: decode is not the largest share of request time, or a step at the served batch is compute-bound.

Whether a depth pays (the break-even `E(g+1)/E(g) > T(g+1)/T(g)`) and why accept length alone never decides it are
serving-specialize row 8; state per draft token, ReplaySSM, block and confidence-gated verify on hybrids are its
"Speculative decoding on hybrid models". This page is what you need to build or tune one.

## What a step costs, and what the engine reports

- **The step** is `T_draft(g) + T_verify(g) + T_draft_extend + host overhead`. The draft has to catch its KV up over the
  accepted tokens after each verify; the textbook formula leaves that out. Read each span in a profile (`roofline step`,
  codebook `step.draft`) at the served batch.
- **The scheduler log's two statistics:** `accept len` is accepted tokens per verify including the bonus token (floor
  1.0, which means every draft was rejected); `accept rate` is correct drafts over proposed drafts. Know which you compare.
- **Trees:** with topk > 1 acceptance is bounded by tree depth while verify cost grows with tree size; widening raises
  cost with no change to the ceiling.
- **Separating draft quality from step speed:** `SGLANG_SIMULATE_ACC_LEN` forces the acceptance length. It changes the
  output, so it is a microbenchmark knob only: never on a served, measured-for-income or graded server.

## Why it is exact, and what breaks that

Greedy verify is exact when the implementation commits the target's argmax at every verified position. Sampled verify
(accept with `min(1, p/q)`, resample from `norm(max(0, p - q))` on rejection) is exact for **any** proposal q, so
restricting, pruning or replacing the draft (token maps, n-gram, prompt lookup) costs only acceptance, never correctness.

What breaks it, and is forbidden here:
- `--speculative-accept-threshold-single` / `--speculative-accept-threshold-acc` below their default of 1.0: they accept
  tokens the target did not choose. They look like performance flags.
- Typical acceptance (Medusa's) and anything that retrains the backbone with the heads.
- A draft, its lm_head or its KV below the task's precision (`--speculative-draft-model-quantization`, an fp8
  `--speculative-draft-kv-cache-dtype`, a quantized draft lm_head: all forbidden). Acceptance stays exact; precision still binds.
- **Bugs in ragged batched verify:** requests accepting different counts desynchronize positions, masks and KV, and
  published work found widely used implementations corrupting output at competitive speed. Compare greedy output against
  the plain target on your own prompts at batch 1 and a full batch, and run the behaviour tests.

## SGLang 0.5.22 as shipped

- **Sampled verify.** The default non-greedy path (`tree_speculative_sampling_target_only`, `speculative/eagle_utils.py`)
  accepts a candidate with its target probability and never reads q: exact, but it accepts less than `min(1, p/q)`.
  `--speculative-use-rejection-sampling` is the optimal rule and needs topk 1 (chains, no trees);
  `--speculative-use-block-verification` turns it on for EAGLE/EAGLE3.
- **The adaptive ladder** (`--speculative-adaptive`, `speculative/adaptive_spec_params.py`). `DEFAULT_ADAPTIVE_CONFIG`
  is keyed by batch size: `"1": [1,3,5,7]`, `"8": [0,1,3]`, `"32": [0,1]`, `"64": [0]` candidate steps. The batch is padded
  to its CUDA-graph size and routed to the largest key at or below it. Each slot keeps an EMA (alpha 0.2) of accepted
  drafts per request, without the bonus token; after 10 warm-up batches, every 5 batches it steps down while the EMA is at
  or below the next lower step - 0.5 (0.5 for a step of 0; the batch-1 slot adds -0.25 hysteresis) and otherwise up while
  above the current step - 0.5. **Step 0 turns drafting off:** verify runs a one-token input through the captured
  verify graph, a plain decode, and the draft-extend still runs to keep the draft KV warm unless
  `SGLANG_SPEC_SKIP_ZERO_STEP_DRAFT_EXTEND` is set; from 0 the next update probes the smallest positive step. At batch 64
  and above the default ladder is `[0]`: no speculation. `--speculative-adaptive-config` takes a JSON with the same keys
  plus `ema_alpha`, `update_interval`, `warmup_batches`, the hysteresis and `ceiling_coeff`. It runs for EAGLE/EAGLE3
  (NEXTN resolves to EAGLE) at topk 1, without attention DP, multi-layer EAGLE, two-batch overlap or PD-mux; otherwise
  it logs `speculative_adaptive disabled` and runs static. DFLASH and DSPARK are not covered: their block size comes
  from the checkpoint, and a depth policy there is a patch.
- **The hot-token map** (`--speculative-token-map`): a frequency-ranked draft lm_head (FR-Spec, arXiv:2502.14856). With a
  one-layer draft and a large vocabulary the lm_head dominates the draft's cost, which shows as a draft cost per token
  that does not move with depth. It shrinks the draft head only, not the verify buffer; with a map the draft stops
  sharing the target's lm_head; EAGLE3 ignores it (its checkpoint ships one). Build it from the model's own outputs.

## Where it stops paying

- **Large batch.** Decode turns compute bound and each speculated token costs real FLOPs; in the compute-bound limit any
  acceptance below 1 is a loss. **Except at long context** (MagicDec, arXiv:2408.11049): once KV reads, which batching
  does not amortize, dominate, speculation helps at large batch again. Measure which regime the served load is in.
- **Out-of-distribution traffic.** Acceptance belongs to the traffic, not the model pair: a draft trained on chat loses
  acceptance on code, tool calls or other languages, and a depth tuned in-distribution is too deep there.
- **Memory.** The verify logits are `batch x draft_tokens x vocab` in fp32. KV is allocated per decode step at
  `max(topk x steps, draft_tokens)` per request instead of 1 (`mem_cache/allocation_sizing.py`), so fewer requests fit:
  re-read the pools after turning speculation on.
- **CUDA graphs.** Verify is captured at a fixed per-request width; a width outside the captured set drops to eager. The
  adaptive path captures a graph set per candidate step and swaps state by reference (`adaptive_runtime_state.py`).

## Engine changes worth building

A flag run says whether speculation helps at all and is config tuning; each of these is tested by a changed engine.

- **A cost-model depth policy.** The stock ladder is an EMA with hysteresis over accepted drafts; it models no draft or
  verify cost, queue or goodput. Replace `AdaptiveStepSlot._recompute_params` (same signature) with step times measured
  per candidate and batch: SpecDec++ (arXiv:2405.19715, a threshold on the predicted rejection probability), AdaEDL
  (arXiv:2410.18351, stop on draft-logit entropy), BanditSpec (arXiv:2505.15141), SmartSpec (arXiv:2406.14066, goodput,
  will choose 0 under load).
- **Fuse the verify.** The accept loop reads only the candidates' target probabilities, yet the full `(batch x
  draft_tokens, vocab)` fp32 softmax is materialized first (`target_probs` in `eagle_utils.py`). Gather candidate
  probabilities from the logits and compute the residual only for the rejecting row.
- **Change the tree, not its size.** Sequoia (arXiv:2402.12374) builds the optimal topology for a token budget on the
  device; substituting the construction from the parent list leaves the accept kernels untouched.
- **Per-request depth.** The ragged-verify machinery (`ragged_verify.py`, `SGLANG_RAGGED_VERIFY_MODE`) is wired for the DSPARK
  family only; elsewhere it is a port, and per-request widths must round up to a captured bucket.
- **Context-adaptive vocabulary** (DynaSpec, arXiv:2510.13847): a per-step hot-token set instead of a fixed one; exact,
  since the target verifies over the full vocabulary.
- **No draft model.** Where the traffic repeats text (shared prefixes, recurring identifiers), n-gram or prompt-lookup
  drafting (`--speculative-algorithm NGRAM`) costs no memory and no forward pass, and is exact.

## Knowing whether it worked

Tokens per step over step time at the served batch, acceptance measured on this traffic, the pools re-read, and greedy
output equal to the plain target at batch 1 and a full batch, then the behaviour tests.

Verified against SGLang 0.5.22 (baa9bef) on 2026-11-07: `DEFAULT_ADAPTIVE_CONFIG`, `AdaptiveStepSlot` and routing (adaptive_spec_params.py), `adaptive_unsupported_reason` and its fallback (speculative_hook.py), the step-0 trivial verify and `SGLANG_SPEC_SKIP_ZERO_STEP_DRAFT_EXTEND` (eagle_worker_v2.py, environ.py), `--speculative-accept-threshold-*` (1.0), `--speculative-use-rejection-sampling`, `--speculative-use-block-verification`, `--speculative-token-map` and `init_token_map`, `--speculative-draft-kv-cache-dtype`, `--speculative-adaptive-config`, `tree_speculative_sampling_target_only` and `target_probs` (eagle_utils.py), `get_alloc_len_per_decode` (allocation_sizing.py), `accept len`/`accept rate` (metrics_reporter.py), `SGLANG_SIMULATE_ACC_LEN`, NGRAM.
