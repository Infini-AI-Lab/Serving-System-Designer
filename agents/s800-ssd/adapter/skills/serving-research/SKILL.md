---
name: serving-research
description: "Load when a measured loss has no catalog entry yet (`techniques --signal ID` lists few or none), when a design above config is taken up (before its first build), after any failure of one (an OOM, a wrong output, a slower kernel, a patch that does not apply), and when a flag or function from a doc, PR or paper is not in the pinned engine. A 15-minute recipe: the catalog lookup, the pinned source, `refs` over upstream SGLang, vLLM, DeepInfer, fla and the kernel libraries, `prsearch`, the web, the `prior-art` subagent; how to turn a found PR into a patch on the pinned engine; how to record each find so a design can cite it (`--research`)."
---

# Finding what the field already knows, in bounded time

cost: about 7k tokens to read; one pass of the recipe is 15 minutes and no GPU; a search delegated to `prior-art` costs its context, not yours.
skip when: the design already has a code record (`explore code`) newer than its last failure, and the loss it attacks has not changed since.

Many techniques worth building are already in someone else's code: a function upstream
SGLang already had, a PR that was open, a kernel in another project. A search does not move income by itself. It decides
which build gets the next GPU window and how long that build takes: a PR that applies to the pinned engine after a path
remap is an afternoon of building saved, and a search that shows nothing exists is what lets you start writing with
confidence. **Find, then verify here**: a claim from elsewhere is a hypothesis about someone else's hardware, model and
version until a run of the changed engine says otherwise.

**Who searches what.** Builders and `prior-art` use the whole recipe. The main agent, where an outer loop follows the
engagement (the always-on page says), does not search the field: papers, pull requests and the web are the outer
loop's research (its designer's, and its scout `prior-art`'s), each offer `C<k>` carries its sources, and `explore
ask` names a loss for it to research. There the main agent uses the parts that read code: the catalog, the pinned
engine, `refs` (for a failure's words too), `prsearch show` for a pull request an offer cites, and the port of a pull
request onto the pinned engine. Where no outer loop runs, the whole recipe is the main agent's, `prior-art` included.

## The 15-minute recipe

One pass answers one question: "what exists for this loss (or this failure), and what would it take here?" Run it on
the loss of the current loop (`explore next` names it) or on the failure you just filed.

| minutes | step | commands | done when |
|---|---|---|---|
| 0-1 | what is already known | `explore find "<words>"`, `explore show P<k>` | a code record for this design newer than its last failure exists (then skip) |
| 1-3 | the cards, a reference | `techniques --signal ID`, `techniques show "NAME"`; `python3 skills/serving-research/scripts/research_queries.py ID` | each matching card's `measure` line is read against your run: which could hold; no card matching is no reason to stop |
| 3-6 | the pinned engine | the `pinned` lines of research_queries.py; `grep -rn` the functions in `/ref/sglang/python/sglang/srt`; the flag's help in `arg_groups/fields/` | you know the file and function the change lands in, and which named flags exist in this build |
| 6-10 | other code | `refs grep "A\|B" --repos sglang,vllm,deepinfer` (+ fla, flashinfer, flashattention, deepgemm by layer); `refs show REPO PATH:A-B` | one implementation read, or the repos searched and none found |
| 10-13 | pull requests | `prsearch search "<problem words>" --repos sglang,vllm --in title`; `prsearch show sglang N --files --comments` | its state and merge date against the pin, what it touched, what reviewers objected to |
| 13-15 | record and decide | `explore code ...`, `explore idea ...` (below); `pr_drift.py` on a PR you would port | each find is filed with location, URL and skill page; the next step is a build, a backport or `prior-art` |

**The search ends at 15 minutes, or earlier at the first of these:** one find has a code location and a `measure`
line you can run on your profile; two searches with different words returned the same results; or the question needs
papers or more than two projects read in depth, which is `prior-art`'s job (where it is yours to brief, above: brief it and go back to building;
it files what it finds). A second pass starts only from new evidence: a failure, a changed profile, a new loss.

**Delegate to `prior-art`** (where it is yours to brief) **when** the answer is in papers, issue threads or a project you have not cloned, or would take
more than one pass. Brief it with one question, the model's structure (e.g. "a hybrid model with recurrent GDN layers and
an MTP head"), the GPU's compute capability, the pinned version (`git -C /ref/sglang describe --tags`), the loss with its
evidence id (`L<k>`, `M<k>`), and the design id. It returns a verdict (exists here / worth building / forbidden / does
not transfer / unknown) with evidence, and writes `explore code|fact|idea --by prior-art` records as it goes.

## From a signal, or a failure, to the words of a query

Search with the words of the problem, not of the solution: the function in the traceback, the config key, the kernel's
name in the profile, the layer's class. The catalog's `where` fields hold exactly those words, so the first queries are
built from them: `research_queries.py ID` prints, for every entry against the signal, whether each named flag, variable,
file and function exists in the pinned engine, a `refs grep` over the names (with the repositories picked by the entry's
layer), `prsearch` queries from the entry's name and the PRs it cites, and an `explore code` line to fill in. A name the
pin lacks is the first thing to search upstream: it is newer than the pin (a backport) or another project's.

Where each signal family's code lives, for a signal the catalog has little on:

| signal (codebook id) | in the pinned engine (`/ref/sglang/python/sglang/srt/`) | elsewhere (`refs` alias: path) |
|---|---|---|
| `map.decode`, `hw.decode_step`, `step.decode_ms`, `kernel.attention` | `model_executor/runner/decode_cuda_graph_runner.py`, `layers/attention/flashinfer_backend.py`, `flashattention_backend.py` | `vllm: vllm/v1/attention/backends/`, `flashinfer`, `flashattention` |
| `map.cold_prefill`, `hw.prefill_*`, `step.prefill_ms`, `kernel.gdn_prefill` | `managers/schedule_policy.py` (`PrefillAdder`), `managers/scheduler.py` | `vllm: vllm/v1/core/sched/scheduler.py`, `fla: fla/ops/gated_delta_rule/` |
| `map.thrash`, `cache.*_loss`, `map.uncached_tokens`, `run.cache_hit` | `mem_cache/unified_radix_cache.py`, `mem_cache/evict_policy.py` | `vllm: vllm/v1/core/kv_cache_manager.py`, `lmcache`, `mooncake` |
| `log.state_pool`, `log.state_per_request`, `kernel.state_commit`, `kernel.gdn_*` | `mem_cache/unified_cache/components/mamba.py`, `mem_cache/memory_pool.py`, `layers/attention/linear/gdn_backend.py` | `vllm: vllm/v1/core/single_type_kv_cache_manager.py`, `vllm/model_executor/layers/mamba/`, `fla`, `deepinfer` |
| `map.warm_wait`, `log.queue`, `log.pending_tokens`, `run.ttft_p90`, `log.retractions`, `log.kv_pool` | `managers/scheduler.py`, `managers/schedule_policy.py`, `managers/schedule_batch.py` | `vllm: vllm/v1/core/sched/scheduler.py`, `dynamo` |
| `log.accept_len`, `step.draft`, `kernel.spec`, `kernel.gdn_verify_state` | `speculative/` | `vllm: vllm/v1/spec_decode/`, `deepinfer` |
| `step.small_kernels`, `log.graph_share`, `kernel.*_glue` | `compilation/`, `model_executor/runner/`, `model_executor/model_runner.py` | `vllm: vllm/compilation/`, `mirage` |
| `kernel.moe_*`, `kernel.gemm_*`, `kernel.fp8_quant` | `layers/moe/`, `layers/quantization/fp8_utils.py` | `vllm: vllm/model_executor/layers/fused_moe/`, `deepgemm`, `flashinfer`, `trtllm` |
| `kernel.sampling` | `layers/sampler.py` | `flashinfer` |
| `step.schedule_cpu`, `thread.scheduler`, `hw.cpu_thread`, `thread.tokenizer` | `managers/scheduler.py`, `managers/tokenizer_manager.py` | `tokenspeed`, `vllm: vllm/v1/engine/` |
| `hw.pcie` | `mem_cache/memory_pool_host.py`, `managers/cache_controller.py` | `lmcache`, `mooncake` |
| `ncu.memory_bound`, `ncu.occupancy`, `ncu.tensor_pipe` | the kernel's source, `/ref/sglang/python/sglang/kernels/ops/` (Triton) and `kernels/jit/`, and the backend that launches it | `flashinfer`, `flashattention`, `cutlass`, `triton`, `deepgemm` |

**From a failure**, the words are in the error. Take the innermost engine frame's function and the assert's or
exception's text: `grep -rn "<the message>" /ref/sglang/python/sglang` finds where it is raised; `refs grep "<that
function>" --repos sglang` shows whether upstream main changed it; `prsearch search "<the message's key words>"
--repos sglang --state all` finds the PR that fixed or caused it. A failure is when this pays most: someone hit the
same wall, and the fix is usually a function you can read in a minute. The design manager notes the next attempt of a
design after a failure until a code record is newer than the failure.

## The reference cards: `techniques`

Each layer skill's `techniques.md` holds techniques the field has worked out in that layer, one card per technique,
each naming the codebook signal it moves. The cards are a reference, not the space of designs: look one up when a
measurement names its signal, and treat a design no card holds (from the profile, this engine's code or the field's
research) as just as valid. The tool looks across all of them at once; it ranks nothing.

```bash
techniques                              # how many entries, by skill and by stage
techniques --signal map.decode          # every entry, of any skill, that moves this signal
techniques --signal kernel              # a family: every kernel.* signal
techniques --stage prefill              # by stage: decode | prefill | cache | queue | memory | host | any
techniques --skill serving-cache        # one skill's catalog, one line an entry
techniques draft depth                  # entries holding every word (name, mechanism, where, measure, fails)
techniques show "adaptive draft"        # one entry whole: where, measure, bound, fails, sources, its script
techniques --signal log.state_pool --json   # the same as data
techniques --check --codebook skills/serving-plan/codebook.json   # every catalog well formed (exit 1 otherwise)
```

An entry's fields, and what each is for when you read one:

| field | holds | use it to |
|---|---|---|
| `signals` | codebook ids, the one it moves most first (all of them: codebook.md beside serving-plan's SKILL.md) | match it to the loss of your loop |
| `stage` | decode, prefill, cache, queue, memory, host or any | match it to where the time goes |
| `mechanism` | what it changes and why that removes the loss | say it in the design's `--mechanism` |
| `where` | the engine's files and functions, and where its code exists | the words of the first `refs grep` |
| `measure` | the command that shows it applies, and the number that should move | decide whether it applies to your run |
| `bound` | how to compute the most it can give from the profile | the design's `--gain` and `--basis` |
| `fails` | when it does not apply, and how it goes wrong | what to check before building |
| `sources` | papers, repositories, PRs, docs, by URL | the URL your `explore code` record cites |

**Filing a technique no card holds.** The design manager is the one record, so a find goes there with the same
fields: `explore idea "<name>: <mechanism>" --layer L --signal ID --mechanism "..." --basis "<bound arithmetic, URL>"
--next "<the measure, then the smallest test on a changed engine>" --from <URL>,<repo:path:line>`; its `fails`
conditions go in the text. With its code location read, `explore code` (below) makes it citable as research.

## The tools

**`refs`: other projects' code on this machine.** Aliases: deepinfer, sglang (upstream main, not the pin), vllm,
flashinfer, flashattention, fla, deepgemm, deepep, flashmla, trtllm, cutlass, triton, lmdeploy, mooncake, lmcache,
dynamo, tokenspeed, mirage, or any owner/name.

```bash
refs list                                          # which are cloned, their commit date, what each is good for
refs get vllm fla                                  # shallow clones, seconds each; refused under 2 GB free
refs grep "PrefillAdder|rem_chunk_tokens" --repos sglang,vllm --glob '*.py' -i --max 80
refs files vllm "mamba|hybrid"                     # files whose path matches
refs show vllm vllm/v1/core/single_type_kv_cache_manager.py:1850-1930   # main moves: refs grep "class MambaManager" first
diff /ref/sglang/python/sglang/srt/managers/schedule_policy.py "$(refs path sglang)/python/sglang/srt/managers/schedule_policy.py" | head -80
```

The last line is the fastest drift check for one file: what upstream changed since the pin. The clones are depth 1, so
for the history of one file since the pin use the commits API (below).

**`prsearch`: pull requests, their diffs and reviews.** GitHub's issue search over titles, bodies and comments (not the
code in diffs). Narrow early: a bare query sorted by update returns hundreds.

```bash
PIN=$(git -C /ref/sglang log -1 --format=%cs "$(git -C /ref/sglang describe --tags --abbrev=0 2>/dev/null || echo HEAD)")   # the pinned tag's date
prsearch search "gdn verify" --repos sglang --in title --state merged --since "$PIN"   # merged after the pin
prsearch search "hybrid prefix cache" --repos sglang,vllm --state all --sort comments --body
prsearch show sglang 46185 --files --comments      # state, dates, files, the review thread
prsearch show sglang 46185 --diff --path python/sglang/srt/mem_cache --max-lines 400
prsearch commits "chunked prefill" --repos sglang --limit 20
```

Without `GITHUB_TOKEN` it allows 60 requests an hour and 10 searches a minute; spend them on `show`, not on repeated
searches. DeepInfer has no prsearch alias: use `--repos deepseek-ai/DeepInfer`.

**The pinned engine: what exists in this build.** The always-on file's engine notes (from `skill_flags.py --notes`)
list where the skill pages name a flag or variable this engine lacks. For a flag found anywhere else:

```bash
f=enable-linear-replayssm-spec; grep -rn -A2 "^    ${f//-/_}: A\[" /ref/sglang/python/sglang/srt/arg_groups/fields/ || echo "--$f is not in this build"
grep -n "SGLANG_RAGGED_VERIFY_MODE" /ref/sglang/python/sglang/srt/environ.py      # a variable, its type and default
ls /ref/sglang/docs/docs/advanced_features/        # the docs of the pinned version (.mdx); docs.sglang.io is main
ls /ref/sglang/benchmark/kernels /ref/sglang/test/registered   # the maintainers' own microbenchmarks and tests
cat "$MODEL_DIR/config.json"                        # what the checkpoint ships: draft heads, layer types, dtypes
```

A flag that exists in a doc, a blog or a PR and not in `arg_groups/fields/` is from another version; it is either a
backport (the patch adds it) or something to build. A flag named in a PR's added lines is new until the patch lands.

**Upstream history of one file since the pin** (commits API; `path` and `since` filter it):

```bash
curl -s "https://api.github.com/repos/sgl-project/sglang/commits?path=python/sglang/srt/managers/schedule_policy.py&since=${PIN}T00:00:00Z&per_page=20" \
  | python3 -c "import json,sys; [print(c['sha'][:10], c['commit']['committer']['date'][:10], c['commit']['message'].splitlines()[0][:100]) for c in json.load(sys.stdin)]"
```

**The web.** Use the harness's search and fetch tools when it has them; without them `curl` always works:

```bash
curl -s "https://api.github.com/search/issues?q=repo:sgl-project/sglang+is:issue+OOM+speculative&sort=updated" \
  | python3 -c "import json,sys; [print(i['number'], i['state'], i['title']) for i in json.load(sys.stdin)['items'][:10]]"
curl -s "http://export.arxiv.org/api/query?search_query=abs:%22prefix%20caching%22+AND+abs:serving&sortBy=submittedDate&sortOrder=descending&max_results=10" \
  | grep -E "<title>|<id>http"                       # arXiv: ti: title, abs: abstract, all:, AND/OR/ANDNOT
curl -sL https://docs.sglang.io/llms.txt | grep -i hicache          # the docs index; each page has a .md form
curl -sL https://raw.githubusercontent.com/vllm-project/vllm/main/vllm/v1/core/kv_cache_manager.py | head -120
```

GitHub's code search API needs a token (10 a minute) and searches only the default branch; `refs grep` is faster. The
Semantic Scholar API often answers 429 without a key. In order of signal: the engine's PRs and issues (a maintainer has
explained your OOM), release notes (which version got a feature and what its flag is called), the engine's
`benchmark/` (the configuration its authors publish with), papers (read the failure conditions and ablations, not the
abstract's number), model cards (what the checkpoint was trained for), then blogs and tuning guides (a starting point
to measure, never a configuration to adopt).

**Projects worth reading, by what they are good for.** Upstream SGLang main is ahead of the pin (v0.5.22, released
19 Oct 2026): the function you are about to write may be there. vLLM solves the same problems differently (`vllm/v1/core/`
for scheduling and the hybrid cache manager, `vllm/v1/spec_decode/`); when an SGLang mechanism is hard to follow, its
vLLM version is a second explanation. DeepInfer is DeepSeek's engine specialised for one model (SM100 and Ascend in its
README): read it for what a model-specific engine specialises (bounded replay, confidence-scheduled verify); its numbers
are its authors', and the serving-specialize skill says which of its designs transfer. fla holds the GDN and
linear-attention kernels SGLang's hybrid path calls; FlashInfer the attention, sampling and MoE kernels; tokenspeed an
engine built for agentic traffic with a C++ control plane. What transfers is the mechanism and when it helps, not the
configuration: note the version you read.

## From a found PR to a patch on the pinned engine

A PR is written against upstream main, which moves on after the pin: files move, helpers it calls were added by
earlier PRs, the flag it extends may not exist yet. Five steps, in a worktree (`explore worktree P<k>`), never in a
running engine:

1. **Read it.** `prsearch show sglang N --files --comments`: merged or open, merged before or after the pin's date, what
   it touched, what reviewers measured or objected to, the hardware its numbers come from. A closed, unmerged PR was
   closed for a reason; the thread says which.
2. **Measure the drift.** Fetch the whole diff and run the drift check against the pin:
   ```bash
   curl -sL https://github.com/sgl-project/sglang/pull/N.diff -o /workspace/prN.diff
   python3 skills/serving-research/scripts/pr_drift.py /workspace/prN.diff --apply-check --remap /workspace/prN.pin.diff
   ```
   Per file: `same` (and the share of its context lines found in the pinned file), `moved` (same name, other path: the
   remapped diff rewrites it), `missing` (a file an earlier PR created: a dependency), `new`; the imports the pin lacks;
   the flags and variables it adds or uses and whether the pin has them; its tests.
3. **Apply with three-way merge**, so the conflicts mark exactly where the pin differs:
   ```bash
   cd "$WT" && git fetch --depth 12 https://github.com/sgl-project/sglang.git pull/N/head   # the PR's base blobs
   git apply --reverse --check /workspace/prN.pin.diff 2>/dev/null && echo 'already applied' ||   # never twice
   git apply --3way --exclude='test/*' --exclude="$MISSING" /workspace/prN.pin.diff   # pr_drift --remap prints this line
   git diff --name-only --diff-filter=U               # files with conflict markers: the work, file by file
   ```
   `--3way` needs the blobs the diff was made against; the fetch depth must cover the PR's commits plus its base (the
   `commits` field of `https://api.github.com/repos/sgl-project/sglang/pulls/N`, plus a few). Without them it falls back
   to a direct apply and fails whole. `git apply --reject` instead writes each failed hunk to a `.rej` file to apply by hand.
4. **Resolve the dependencies.** For each `missing` file or absent import, find the PR that added it (the commits API by
   `path` on main, or `prsearch search "<name>"`), then port only what the change uses, or rewrite the change against
   the pinned code. Many conflicts in a hot file (scheduler, memory pool) means the code moved under it: rewriting the
   change from the PR's idea is often shorter than resolving the merge.
5. **Prove it ran and ship it as a patch.** Port the tests' assertions (the test files lean on upstream helpers), see
   the new path fire on the live server (its log line, `ARMED:`), check parity, then capture it into
   `/workspace/patches/engine.patch` with the guarded `git apply` in `setup.sh` (CLAUDE.md, "Editing the engine").

**A worked case.** SGLang #46185 (the ReplaySSM spec ring for DFLASH and DSPARK verify on GDN targets) was opened
24 Oct 2026 and merged 11 Nov 2026, after the v0.5.22 tag: on the pinned engine it is a backport. `pr_drift.py` on its
diff against v0.5.22: 14 files; 8 at the same path, 1 moved (the kernel file is under `kernels/ops/attention/fla/` in the
pin and `.../linear/` on main), 3 missing (a `mem_cache/kv/decl.py` module and two of its tests), 2 new tests; added
imports the pin lacks (`ForwardStateSlots`, a `forward_mode` module); its flags `--enable-linear-replayssm-spec` and
`--linear-replayssm-cache-len` are already in the pin (the PR extends an existing feature). `git apply --check` fails;
after the remap, with the PR head fetched and the missing files and tests excluded, `git apply --3way` merges 2 files
cleanly and leaves 6 with conflicts. That is the size of the backport, known in a minute, before any build.

| backport risk | the sign | what to do |
|---|---|---|
| version drift in a hot file | `same`, but a low context share; conflicts in scheduler or pool code | rewrite against the pin from the PR's idea |
| a moved or split module | `moved`, or a hunk anchor absent in the pin | `--remap`, then compare the function by hand |
| a dependency PR | `missing` files, imports the pin lacks | find and port only what is used, or replace it |
| a flag the pin lacks | a new flag in the added lines | it exists only once your patch adds its field |
| behaviour other code relies on | callers of a changed function in the pin (`grep -rn "<function>(" /ref/sglang/python`) | check every caller the PR did not touch |
| hardware the PR never ran on | the PR's numbers and tests on another compute capability | its kernel path may not dispatch on yours: see it fire |
| precision | a PR that lowers a dtype, quantises, or skips computation | forbidden here, whatever its tests say |

## Recording what you found

Every find goes into the design manager as you find it, with its location, the URL you read and the skill page that
led you to it. Where designs of your own are allowed, `explore add` accepts one only when its `--research` records cite a
skill page path (`.../skills/serving-<name>/...`, a file that exists) and the design rests on a run (`--basis "M<k>:
..."`, or a finding filed from a run); taking an offer or a technique needs no finding of its own:

```bash
explore code "vLLM MambaManager: with prefix caching it keeps recurrent state at block-aligned points and nulls interior ones; port needs a hook in the cache insert" \
    --from vllm:vllm/v1/core/single_type_kv_cache_manager.py:1850,https://github.com/vllm-project/vllm,$SKILLS/serving-research/SKILL.md --design P4
explore code "searched refs (sglang, vllm, fla) and prsearch for a GDN ring rollback: none exists" --from refs,$URL,$SKILLS/serving-research/SKILL.md --design P6
explore fact "PR #N merged after the pin; drift: 8 same, 1 moved, 3 missing; 6 conflicts after remap" --from https://github.com/sgl-project/sglang/pull/N --design P6
explore add "..." --layer speculative --gain 3-8 --basis "bound from M12" --next "..." --research C4,F9
explore build P6 --by sglang-engineer --searched "refs sglang,vllm,fla: ring rollback; prsearch: replayssm"   # nothing found
```

`--research` takes the ids `explore code` and `explore fact` print (C4 and F9 above). `$SKILLS` is the folder the
always-on file lists under "Where the skills live", `$URL` the page you read;
`research_queries.py` prints the full `--from` with the entry's own catalog page in it. `--from` takes several sources separated by commas. A code record
newer than a design's last failure clears its "challenge first" note; `explore build --searched` files the search when
nothing was found.

## Pricing a find before building it

The entry's `bound` line, applied to your profile. Name the share `s` of request time (or of the step) that the loss
holds in the newest map, and the part `f` of it the technique removes, from its mechanism (not from its authors'
speedup). The most it can give is `s·f` of that time; it reaches income only through what the time limits (more load
that fits at the SLO, a shorter TTFT, a faster decode per request). Example arithmetic with made-up numbers: decode is
`s = 0.6` of request time and a verify-state kernel is 0.25 of the decode step, a change that removes 0.8 of that kernel
gives at most `0.6 × 0.25 × 0.8 = 0.12` of request time. The cost side comes from the drift: a PR that is all `same`
with no conflicts is a build of hours; six conflicted files and a missing module may be a day, and rewriting may be
shorter. Both go in the design (`--gain`, `--basis`, `--next`); neither closes it.

## Verifying a find here

1. **Does it exist in this build?** The field in `arg_groups/fields/`, the function in `/ref/sglang`. If not, it is a
   backport or a build, and the drift says which.
2. **Does it apply to this shape?** Another GPU, another model structure (attention variant, recurrent state, experts,
   a draft head), other sequence lengths, other traffic. A result from a large batch on a bigger device may vanish at a
   small batch on one GPU. The entry's `measure` line, on your run, decides.
3. **Is it exact?** Nothing may run below the task's precision (weights, activations, KV cache, recurrent state, a
   kernel), and nothing approximates, skips or caches what the request requires: no sparse or approximate attention, no
   lossy KV compression or eviction, no token pruning. Speculative decoding with exact verification, prefix reuse,
   scheduling, batching, same-precision kernels and fusion are allowed. FA3 casting Q to an fp8 KV cache's dtype is
   accepted as it ships.
4. **Measure it on a changed engine.** The paired check registered with `explore verify`, a log line that shows the new
   path ran, `parity-check` against the parent, `echo-check` after a cache or state change, the behaviour tests on a
   version you keep. Record the result in `explore`, with the reference that made you try it in the same record.

## How research goes wrong

- **A flag from another version.** A doc, blog or PR names a flag the pin lacks; the launch fails or, worse, the agent
  builds around it. A skill once listed `--enable-linear-lossless-verify` as a flag: it is PR #42388, open, not in
  0.5.22. Check `arg_groups/fields/` first.
- **Reading main as if it were the pin.** `refs ... sglang` is upstream main; `/ref/sglang` is what serves and grades.
  Note which one a line came from.
- **Porting a PR without its dependencies.** It applies only after the refactor it sits on; `pr_drift.py` shows it.
- **Adopting someone's numbers or configuration.** A PR author's speedup is measured on their hardware and model; a
  tuning guide's flag set encodes their traffic. Take the mechanism, find the values here.
- **Searching by the solution's name.** The paper's term rarely matches the code's. Search the problem's words: the
  class, kernel, config key, error text.
- **Reading instead of measuring.** One pass, one or two finds, then a build. An hour of reading that has produced
  nothing testable is the signal to build the smallest part of the best find and measure it.
- **Searching again after a compaction.** `explore find` first: a code record is the search already done.
- **A lossy technique dressed as an optimisation.** Eviction by attention score, low-precision state, sparse attention:
  forbidden, whether or not a test notices.

## Retrieve more

```bash
techniques --signal ID; techniques --skill serving-cache; techniques show "NAME"
python3 skills/serving-research/scripts/research_queries.py ID [--max 4] [--json]    # catalog lookup -> ready queries
python3 skills/serving-research/scripts/pr_drift.py PR.diff [--apply-check] [--remap OUT] [--json]
refs grep "PATTERN" --repos deepinfer,sglang,vllm[,fla,flashinfer,flashattention,deepgemm] --glob '*.py'
prsearch search "WORDS" --repos sglang,vllm --in title --state merged --since "$PIN"; prsearch show sglang N --files --comments
grep -rn "FUNCTION\|CLASS" /ref/sglang/python/sglang/srt --include=*.py | head -20
grep -rn -A2 "^    FIELD_NAME: A\[" /ref/sglang/python/sglang/srt/arg_groups/fields/
ls /ref/sglang/docs/docs/advanced_features/ /ref/sglang/benchmark/kernels/
```

Sources: GitHub issue and PR search qualifiers, https://docs.github.com/en/search-github/searching-on-github/searching-issues-and-pull-requests ;
the REST search API and its limits, https://docs.github.com/en/rest/search/search ; listing commits by path and date,
https://docs.github.com/en/rest/commits/commits ; the arXiv API, https://info.arxiv.org/help/api/user-manual.html ;
`git apply` (`--check`, `--3way`, `--reject`, `--exclude`), https://git-scm.com/docs/git-apply ; the SGLang docs index,
https://docs.sglang.io/llms.txt ; the pinned release, https://github.com/sgl-project/sglang/releases/tag/v0.5.22 ; the
worked case, https://github.com/sgl-project/sglang/pull/46185 .
