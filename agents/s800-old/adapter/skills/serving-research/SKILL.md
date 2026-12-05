---
name: serving-research
description: "Load when a design above config is taken up (before its first build), and after any failure of it: `refs` over DeepInfer, upstream SGLang, vLLM, fla and the kernel libraries, `prsearch`, the installed source, release notes and papers; how to search by concept, record a find with `explore code`, and check a claim against the build you run. `prior-art` can search for you."
---

# Finding what the field already knows

cost: about 3.2k tokens to read; a `refs grep` takes seconds; a search delegated to `prior-art` costs its context, not yours.
skip when: the design already has a code record (`explore code`) since its last failure.

You have an open internet and a few hours. Someone has almost certainly already solved a piece of this — in a
paper, in an engine's issue tracker, or in the source sitting on this machine. An hour of reading that lands one
real technique beats an hour of guessing at flags, and the techniques that won past engagements were all found, not
invented.

The discipline is the same as everywhere else in this work: **find, then verify here**. A claim from the internet is
a hypothesis about someone else's hardware, model and version. It is worth exactly as much as your reproduction of
it.

## Code first: `refs`, before you build and whenever you are stuck

**Before a design above config is worked, look for code that already does it, or part of it.** Then again **after every
failure** of the design: an OOM, a wrong output, a slower kernel, a patch that does not apply. Someone hit the same wall,
and their fix is usually a function you can read in a minute. The design manager reminds you of both: `explore work`
prints a note (logged for the reviewer, not a refusal) for a design above config with no code record, and for its next
attempt after a failure until a code record is newer.

```bash
refs list                                              # the projects, which are cloned, and what each is good for
refs grep "mamba.*checkpoint|track_interval" --repos sglang,vllm --glob '*.py'
refs grep "MAX_BACKTRACKING|KVSTORE_GRAIN" --repos deepinfer      # DeepInfer: one engine for one model
refs grep "chunk_gated_delta_rule" --repos fla,flashinfer         # the kernels' own repos
refs files vllm "mamba|hybrid"                         # the files whose path matches
refs show vllm PATH:A-B                                # the lines a grep found
prsearch search "gdn verify replayssm" --repos sglang --state all # the PR, its review and its diff
```

Search with the words of the problem, not of the solution: the class or kernel in the traceback, the config key, the
model's layer name. Upstream SGLang main (`refs ... sglang`) is ahead of `/ref/sglang`: a function you are about to write
may already be there, ready to backport. vLLM solves the same problems differently (`vllm/v1/core/`,
`vllm/model_executor/models/`, its hybrid cache manager). DeepInfer specializes everything for its one model; its
designs, and which ones transfer to other models, are in the serving-specialize skill.

**Write every find down where the plan can use it**, with its location and what it would take here:

```bash
explore code "vLLM saves the hybrid state at each block end during prefill; port needs a hook in cache_unfinished_req" \
    --from vllm:vllm/v1/core/single_type_kv_cache_manager.py:412 --design P4
explore code "searched refs (sglang, vllm, fla) and prsearch for a GDN ring rollback: none exists" --from refs --design P6
```

## Then what is already on the machine

The nearest and most reliable source is the engine you are running. It is pinned (`pip show sglang` names the
version), it is the version that will grade you, and it does not lie about what it supports.

```bash
python3 -m sglang.launch_server --help | grep -i <concept>   # the flags this build actually has for it
ls /ref/sglang/python/sglang/srt/                  # the source: models, layers, speculative, managers
grep -rn "your-model-arch" /ref/sglang/python/sglang/srt/models/ | head
ls /ref/sglang/{benchmark,test,docs} 2>/dev/null   # the maintainers' own tuning knowledge, in runnable form
git -C /ref/sglang log --oneline -30               # what changed recently, and why
cat /models/*/config.json                          # what the checkpoint actually ships
```

Two engagements found their biggest win this way and not from the web: reading the model's `config.json` showed a
multi-token-prediction head, and reading the engine's speculative decoding code showed how to drive it. A flag that
exists in a blog post, a release note or the docs and not in `--help` is from a different version: 0.5.22 or main may
have it. Check `/ref/sglang` before you plan around it, and backport it as a patch when it is missing.

## Then the web, in rough order of signal

| source | what it is good for |
|---|---|
| the engine's **GitHub issues and PRs** | the real answers. Someone has hit your exact OOM, and a maintainer has explained it |
| **release notes / CHANGELOG** | which version got the feature, and what its flag is called. SGLang main is ahead of the installed engine, and 0.5.22 (19 Oct 2026) of an older pinned 0.5.19/0.5.20: block verification, SM90 GDN verify tuning (#41486), Mamba on HiCache, cgroup accounting |
| **open PRs** | work not yet released, usable as a patch if you read it first: ReplaySSM spec ring for GDN verify (#46185, open on 2026-11-03; its author's numbers are from GB300), narrower GDN decode tile on SM90 (#47137) |
| the engine's **benchmark scripts** | the configuration its own authors use to publish numbers |
| **papers** | why a technique works and when it does not — the failure conditions are the valuable part |
| **model cards / tech reports** | what this checkpoint was trained to do; draft heads, context, quantization |
| blog posts, tuning guides | a starting configuration to test, never one to adopt |

Ways in that work without a search engine:

```bash
curl -s "https://api.github.com/search/issues?q=repo:sgl-project/sglang+OOM+speculative&sort=updated" \
  | python3 -c "import json,sys; [print(i['number'], i['title']) for i in json.load(sys.stdin)['items'][:10]]"
curl -s "https://api.github.com/search/code?q=repo:sgl-project/sglang+max_mamba_cache_size" -H "Accept: application/vnd.github+json"
curl -sL https://raw.githubusercontent.com/<org>/<repo>/<tag>/docs/<page>.md | head -100
curl -sL https://arxiv.org/abs/<id> | sed 's/<[^>]*>//g' | grep -A5 -i "we find\|ablation"
pip download <package>==<version> --no-deps -d /tmp/pkg    # read a library you do not want to install
```

If your harness gives you web search or fetch tools, use them — they are faster. If it does not, `curl` is always
there, and `git clone --depth 1` of a reference implementation costs seconds.

## Projects worth reading, and what each is good for

You are optimizing one engine, but the field has several, and they solve the same problems differently. Reading how
another project handles the thing that binds you is often faster than deriving it.

| project | why it is worth your time |
|---|---|
| **[sgl-project/sglang](https://github.com/sgl-project/sglang)** | the engine on this machine. Its source, tests and `benchmark/` are the first place to look, because they are the version that grades you |
| **[vllm-project/vllm](https://github.com/vllm-project/vllm)** | the other mature open serving engine (v0.33, Nov 2026). Paged attention, continuous batching, prefix caching and speculative decoding all exist here too, designed differently. Its hybrid-model prefix caching saves GDN state at chunk ends inside prefill, an idea SGLang can borrow. When a mechanism in SGLang is hard to follow, vLLM's version of it is a second explanation — and its issues are full of the same production failures |
| **[flashinfer-ai/flashinfer](https://github.com/flashinfer-ai/flashinfer)** | the kernel library underneath much of this: attention, sampling, quantization, page-table layouts. If you are asking whether a faster attention kernel exists for your shape, look here before writing one — and read it for how attention kernels are actually structured |
| **[deepseek-ai/DeepInfer](https://github.com/deepseek-ai/DeepInfer)** | DeepSeek's engine for one model (V4.1-Flash, SM100 and Ascend, Oct 2026; `refs get deepinfer`). Read it for what a model-specific engine specialises: state saved on a 128-token grain during decode, rollback by ring index, confidence-scheduled variable-length verify, the draft KV bounded to its window, cross-layer KV sharing (see **serving-specialize**). Its kernels do not run on SM90; its numbers are DeepSeek's own, and FP4 KV and YoCo's compact mode lower precision |
| **[fla-org/flash-linear-attention](https://github.com/fla-org/flash-linear-attention)** | the GDN and linear-attention kernels SGLang's hybrid path calls: chunked prefill, recurrent decode, the delta rule. Read it before writing a GDN kernel |
| **[lightseekorg/tokenspeed](https://github.com/lightseekorg/tokenspeed)** | an engine built for *agentic* workloads, which separates a C++ control plane from a Python execution plane and treats kernels as pluggable. Read it for architecture: what belongs in the scheduler, how KV cache ownership can be made type-safe, and what a system looks like when it is designed for one traffic shape rather than all of them (the **serving-specialize** skill, "Changing the engine") |

Reading another engine is not copying it. Their configurations encode their hardware and their traffic; what
transfers is the *mechanism* and the reasoning about when it helps. Note the version you read, because these move
quickly and the thing you found may not exist in the build you are grading against.

## What to go looking for, in this domain

Not an exhaustive list — a starting map of where the wins have historically been:

- **Speculative decoding**: EAGLE and its successors, DFLASH/DSPARK, multi-token prediction heads, n-gram and
  prompt-lookup drafting, and lossless block verification (0.5.22). Which one a checkpoint supports is in its config; how to drive it is in the engine's source.
- **Attention and KV**: paged attention, prefix/radix caching, chunked prefill, and the interaction between
  prefill and decode that decides your latency split.
- **Linear and hybrid attention**: gated delta networks, state-space layers, and their state pools — which is
  usually what caps concurrency on a hybrid model, and is rarely what people expect.
- **Quantization**: not a lever here. Nothing may run below the checkpoint's own precision, weights, activations, KV
  cache or a kernel, so read this literature only for how it finds where bytes go.
- **Batching and scheduling**: continuous batching, priority and fairness policies, and what happens to tail
  latency under each.
- **Kernels**: FlashAttention-class attention, fused epilogues, and the tall-thin GEMM shapes decode actually runs
  at. Ask the `kda` subagent before writing one.

## Verifying what you find

A technique from the web arrives with numbers attached. Those numbers are not yours.

1. **Does it exist in this build?** `--help`, then the source. If not, is it worth building — and would the `kda`
   subagent say so?
2. **Does it apply to this shape?** Different GPU, different model size, different sequence lengths, different
   traffic. e.g. a 2× on an H100 at batch 512 may be nothing on an L4 at batch 64.
3. **What does it cost?** Papers report the win in the abstract and the cost in section 5. Read section 5. Anything
   that runs below the task's precision is forbidden here, whether or not a test notices: lower-precision state, KV or
   weights, and lossy KV compression or eviction. Approximate attention (Quest-style) is on that list. Vendor and
   author numbers (DeepInfer's, a PR author's) are their claims, measured on their hardware.
4. **Measure it here**, at your shapes, against your baseline, and record the result in `explore` — the
   reference that made you try it belongs in the same line.

## The two ways this wastes your day

**Reading instead of measuring.** The engagement is scored on what runs, not on what you know. Timebox the search,
come back with one or two candidates, and test them. If an hour of reading has produced nothing testable, stop
reading.

**Adopting a configuration wholesale.** A tuning guide's flag set encodes someone else's hardware, model and
traffic. Take the *idea*, then find your own values by measurement — the workflow's profile, locate and build stages are how. A dismissed idea stays open until a
run of a changed engine says otherwise. That is the shape of a good decision: found elsewhere, tried here.

Verified against the s800 workflow of 2026-11-07 (284f209).
