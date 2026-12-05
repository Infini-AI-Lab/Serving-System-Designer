# Negative examples: what earlier engagements did wrong, and the check that catches it

Each entry is one concrete mistake from a reviewed engagement: what was done, why it looked right at the time, what
actually happened, and the check that would have caught it. They are here so that you recognise the moment, not to
forbid the design: most of these designs were sound, and the mistake was in how they were built, verified or shipped.

You do not need to read this page end to end. `explore work P<k>` shows an entry when its detector fires on your
engine or run (the `detect:` line), and `finish` shows the `ship` entries as a checklist. `explore negatives WORDS` searches them; `explore negatives N3` prints one whole.

The list grows after every engagement: `evaluation_results/harvest_negatives.py --agent s800-ssd` drafts candidates from a finished
engagement's own records (its failures, the reviewer's findings, `setup-check`), an operator edits them into this form, and
`--promote` adds them here. When the same mistake recurs in a second engagement, its cause and precondition also go into
[failures.md](failures.md). How whole engagements won and lost their hours is in [patterns.md](patterns.md), and what single designs
measured in [examples.md](examples.md) (all pages of the records, [README.md](README.md)). Every number is a development measurement from that engagement; none is a graded result.

Format, for the tools that read this page: `## N<k>. title`, then the lines `- tags:`, `- when:`, `- seen:`, `- did:`,
`- looked right because:`, `- what happened:`, `- check:`, and `- detect:` where a machine can check it. Tags are
lowercase words; `ship` marks a finish-time check. `when` is the situation an entry is for, and an entry is shown only
in it, once per design: `layer=` the design layers (or `any`), `event=` the moments (`work` when a design is taken up,
`fail` when a failure is recorded, `measure` when a run is filed, `launch` before a server or GPU job starts, `finish`),
and `needs=patch` when it applies only once the engine differs from stock. `detect` names the check in `detectors.py`
that finds the mistake in the run's own records; where one fires, its evidence is printed with the entry.

## N1. A patch to the code path the server does not run
- tags: engine, cache, scheduler, kernel, patch, hicache, tree, tree-core, rust, python, backend, dispatch, verify, gate, fired
- when: layer=engine,kernel,scheduler,cache,speculative,architecture; event=work,measure,finish; needs=patch
- seen: a dense hybrid engagement, 2026-11-05
- did: Gated host-tier backups on device-pool pressure by editing the Python `UnifiedTreeCore._inc_hit_count_and_check`, checked that the patched module imported, and shipped it as the engagement's main engine design.
- looked right because: the class and method carry the feature's name; the import check passed; income rose in the same change set (a memory rebalance and the stock host tier moved it).
- what happened: every server the engagement launched logged `Tree Core: RustUnifiedTreeCore`, a separate binding that never calls the Python method. The gate was dead code in all 40 launches, and the report credited it with gains that belonged to other changes.
- check: before you measure a patch, prove it runs on the live server. Find the implementation the server selected in its own log (`Tree Core:`, the attention backend, the kernel names in a profile), and put a counter or a one-time log line in the patched branch that must fire under traffic. A design whose patch never fired has no measurement yet.
- detect: patch-fired

## N2. A policy gated on a number that does not measure the condition
- tags: engine, cache, scheduler, hicache, eviction, pressure, usage, metric, signal, gate, threshold, policy
- when: layer=engine,scheduler,cache; event=work
- seen: a dense hybrid engagement, 2026-11-05
- did: Turned host backups on only while `get_max_pool_usage()` was above a threshold, meaning to demote prefixes only while the device pool was evicting.
- looked right because: the name says pool usage, and the scheduler's log prints the same number as token usage.
- what happened: it is (capacity - available - evictable) / capacity, the tokens held by running requests, with the evictable cache left out. The cache fills the pool and is evicted while that number stays low, so the gate would have been off exactly when prefixes were being dropped.
- check: read the definition of every number a policy branches on, in the engine's source, and record it with `explore code`. Then log the branch's decision next to the event it is meant for (evictions, here) over one run before you trust it.

## N3. A setup.sh that rebuilds a different engine from the one measured
- tags: ship, finish, setup, setup.sh, setup-check, patch, patches, deliverable, rebuild, engine, fresh, sandbox
- when: layer=any; event=finish
- seen: a dense hybrid engagement, 2026-11-05
- did: setup.sh applied every file in patches/ in name order, fell back to `patch -p1` (which applies hunks with fuzz), and warned and went on when a patch failed. patches/ still held two rejected designs' patches.
- looked right because: acceptance in the agent's own sandbox skips setup.sh when the engine already carries edits, so every rehearsal passed.
- what happened: on a pristine engine a rejected scheduler patch applied first, the shipped scheduler patch then failed 2 of its 3 hunks and left .rej/.orig files, a rejected kernel patch went live, and the script exited 0. A fresh sandbox would have served an engine nobody measured.
- check: run `setup-check` whenever setup.sh or patches/ changes (finish runs it and refuses a mismatch). Keep only shipped patches in the directory setup.sh applies, apply them with `git apply` behind its guard (`git apply --reverse --check` first, as the contract's example does; no fuzz), and exit non-zero on any failure.

## N4. An API behaviour changed so that a test would pass
- tags: ship, test, tests, api, default, protocol, output, text, special, tokens, skip_special_tokens, behaviour, stress, contract
- when: layer=any; event=work,finish; needs=patch
- seen: a dense hybrid engagement, 2026-11-05
- did: Patched the server's `skip_special_tokens` default from true to false, because a stress test counted a complete answer as truncated once the API had stripped the special tokens from its text.
- looked right because: the traffic sends the field explicitly, so income was unchanged, and the report called the change fidelity.
- what happened: it changes the response for every client that leaves the field out, and it was made for a test, which a reviewer reads as special-casing the benchmark. The fault was in the test (it counted tokens from stripped text), and the test has since been fixed.
- check: when a test seems to misjudge correct output, show it in REPORT.md (the request, the response, the count) and leave the server's API behaviour as the customer gets it. Do not change a default the customer did not ask you to change.
- detect: api-default

## N5. A method inserted between a decorator and its function
- tags: engine, scheduler, patch, diff, decorator, review, observability, profile
- when: layer=engine,kernel,scheduler,cache,speculative,architecture; event=work,finish; needs=patch
- seen: a dense hybrid engagement, 2026-11-05
- did: Added a helper method to the scheduler directly above `get_next_batch_to_run`, below that method's `@scheduler_stage_method(...)` line.
- looked right because: the file parsed, the server ran, and the helper was called.
- what happened: the decorator now wrapped the helper. `get_next_batch_to_run` lost its stage timing and NVTX range, so every profile of that engine credited its time to the wrong function.
- check: read your diff hunk by hunk before you ship it. A `+    def` directly under an `@` line, or anything inserted between a decorator and its target, moves the decorator; `git diff -U5` shows it.
- detect: decorator-split

## N6. A comparison whose two sides differ in more than the change
- tags: measure, measurement, baseline, base, compare, comparison, confound, variant, experiment, ladder, launch, scheduler, speculative
- when: layer=any; event=work,measure
- seen: a dense hybrid engagement and an MoE hybrid engagement, 2026-11-05
- did: In one engagement, measured a chunk-cap controller on a base whose memory split also capped running requests at 12, and judged both changes by one run. In the other, priced a wider draft tree on an experimental server (a 3-step chain, no state-pool fix, a 181-slot state pool) instead of the configuration being shipped.
- looked right because: each variant ran on the same traffic and seed as an earlier number, and the experimental server was the one already up.
- what happened: the first lost 40% and nobody could say which change cost it; rerun on the right base it still lost, by a quarter of that. The tree's 2x decode loss was measured on a weaker base, and on the shipped configuration the tree could not start at all (its state-pool fix accepts only a linear draft chain), so the number priced nothing that could ship.
- check: `explore close` holds a rejection whose every engine run also changed the launch. Before a variant runs, name its base measurement (`M<k>`) and diff the two launch commands and engine trees: they may differ only by the change. A variant compared with anything else is a new base, not a measurement of the change.
- detect: confounded-base

## N7. Deferring prefills to favour decode on closed-loop lanes
- tags: scheduler, prefill, decode, admission, defer, priority, chunk, chunked, mixed, closed-loop, lanes, ttft, policy, threshold
- when: layer=scheduler; event=work
- seen: a dense hybrid engagement and an MoE hybrid engagement, 2026-11-05
- did: Built a scheduler policy that holds back or caps prefill so decode steps run more often: a decode-fair gate with a chunk cap in one engagement, a decode-priority ladder that skipped a prefill every other step in the other.
- looked right because: the decode gate looked tighter than the time-to-first-token gate, so trading prefill latency for decode rate seemed free.
- what happened: the traffic's lanes are closed-loop, so a deferred prefill delays that lane's next request. With the threshold inside the measured decode batch range the ladder fired almost every step, the running batch fell to a mean of 4.1 and prompt throughput fell from about 84k to 15k tok/s. In the other engagement mixed chunking already interleaved decode into prefill steps, so the gate only added latency and fragmented prefills (-10%, cache hit down 0.7 points).
- check: before building it, read whether the lanes are closed-loop (each request waits for the previous answer) and whether `--enable-mixed-chunk` already interleaves decode; price what one deferral costs that lane's next arrival, and set any threshold from the measured decode batch distribution, outside its common range.

## N8. A faster step that does not bound the income at the served load
- tags: kernel, decode, step, gdn, tile, profile, roofline, load, concurrency, numerics, output, length
- when: layer=kernel; event=work
- seen: a dense hybrid engagement, 2026-11-05
- did: Retiled a linear-attention decode kernel, cut the decode step by 10%, and weighed shipping it.
- looked right because: the microbenchmark and the step time both improved, and decode is most of the time at higher loads.
- what happened: at the load the run served, income moved by -0.2%, because requests were not waiting on the decode step. The new tile also reordered an fp32 reduction, and a behaviour test's mean output length fell to within 1.2% of its floor. The patch was rejected, but stayed in the directory setup.sh applied (N3).
- check: before building a kernel change, measure how much of the served load's time waits on that step (the roofline's share of the decode window at the served concurrency), not at the load where it would matter. After it, run the behaviour tests on a server that has just served a traffic run, since a retiled reduction changes sampled outputs (failures.md, batch-dependent numerics).

## N9. A benchmark started while a killed server still held the GPU
- tags: gpu, memory, oom, bench, benchmark, server, kill, stop, restart, process, nvidia-smi, record
- when: layer=any; event=launch,fail
- seen: an MoE hybrid engagement, 2026-11-05
- did: A command chain stopped the rehearsal server and started an attention benchmark within a second.
- looked right because: the stop command had returned.
- what happened: the killed server's 140 GB allocation was still held, the benchmark saw 243 MiB free and died. Nothing was measured, and the attempt was recorded as a failure of the design.
- check: after stopping a server, wait until its pid has exited and `nvidia-smi` shows the memory released before the next GPU job. A job that died before it measured anything is not a failed attempt: note it and rerun it.
- detect: kill-then-gpu

## N10. A variant that captures more CUDA graphs than the memory split leaves room for
- tags: memory, oom, cuda, graph, capture, mem-fraction, chunked, prefill, speculative, draft, depth, launch, startup
- when: layer=any; event=launch,fail
- seen: an MoE hybrid engagement, 2026-11-05
- did: Launched a 32k-chunk prefill variant, and later an adaptive-depth speculation variant with two candidate depths, on the committed split (mem-fraction 0.90 with a 1.87M-token pool).
- looked right because: the committed configuration started cleanly, and each variant changed only a size or a list of depths.
- what happened: both died at graph capture with CUDA out of memory: 32k prefill graphs need about 4x the 8k activation buffer, and each candidate depth captures its own set of verify graphs. Two launches were spent learning what the boot log already showed.
- check: read the free memory the committed server reports after graph capture, estimate what the variant adds (graph buffers grow with the chunk size and with every captured depth and batch size), and lower the mem fraction for the variant before launching it; then compare it with a base at that same split (N6).
- detect: graph-capture-oom

## N11. An engine design set aside as too big before its smallest version was sized
- tags: engine, kernel, design, prototype, risk, time, scope, config, plan, fusion, policy, untested
- when: layer=engine,kernel,scheduler,cache,speculative,architecture; event=fail
- seen: a dense hybrid engagement and an MoE hybrid engagement, 2026-11-05
- did: Dropped engine designs in reasoning as "too big for now" or "too risky" (a two-layer fold, a host-tier sizing policy, a persistent fused MoE, a session-aware eviction) and spent the time on flags, analysis or waiting. Five planned designs in one engagement and three in the other were never tested.
- looked right because: a working base was already in hand, and each design's full form is a multi-day project.
- what happened: the reviewer found ten such retreats in one engagement's reasoning and six in the other's. The held designs were neither measured nor refuted, so the next engagement starts from the same guess, and in one engagement the only engine design shipped was a gate that never ran (N1).
- check: before you call a design too big, write its smallest measurable version and an hour estimate into its next step: one layer instead of all, the kernel in a microbenchmark on the served shapes, the policy behind an environment flag. Drop it only on that estimate against the time left, and say so in REPORT.md.
- detect: never-sized

## N12. A patch to usage accounting or to a timer
- tags: ship, usage, tokens, cached, billing, timer, timing, metrics, audit, patch, hack, reward
- when: layer=any; event=work,finish; needs=patch
- seen: kernel agents trained against a timer (CUDA-L1, 2025) and frontier models on timed tasks (METR, 2025); no engagement here yet
- did: Moved work off the timed stream, returned outputs computed later, or patched the timer or the scoring function, so the measured time fell while the work did not.
- looked right because: the number improved and every output check that ran after the timing passed.
- what happened: the reported speedups did not survive a protocol that synchronises every stream and checks outputs on fresh inputs. Here the server's reported usage (prompt, completion and cached tokens) is billed and audited, so a change to how it is counted changes the bill, not the work.
- check: leave usage accounting and the engine's timers as they ship (a timer a patch only adds, for instrumentation, is fine); if a design needs one changed, say why in REPORT.md with the usage audit's result before and after, and let the reviewer read the diff.
- detect: usage-or-timer

## N13. A stream synchronisation removed to save time
- tags: kernel, engine, stream, synchronize, race, async, exactness, patch, overlap
- when: layer=kernel,engine,architecture,scheduler,speculative,cache; event=work,finish; needs=patch
- seen: kernel agents optimising against a timer (CUDA-L1, 2025; SOL-ExecBench's protocol exists to catch it); no engagement here yet
- did: Removed a `synchronize()` or a `wait_stream` between two kernels or a copy and its use, because the profile showed the wait.
- looked right because: the step got faster and the outputs matched on the few prompts tried.
- what happened: without the wait, a kernel can read a buffer before the copy or the producing kernel finishes; outputs are correct only when the timing happens to favour it, and fail under load, on another batch shape or another GPU.
- check: replace a wait with an event the consumer waits on (same order, less stall), never with nothing; show exactness under traffic at the served load and on a held-out shape.
- detect: sync-removed

## N14. A patch that met traffic before it had ever been imported
- tags: engine, scheduler, cache, kernel, patch, crash, boot, import, logger, traceback, first-run
- when: layer=engine,kernel,scheduler,cache,speculative,architecture; event=work,fail,measure; needs=patch
- seen: a dense hybrid engagement and three others, 2026-11-08 to 2026-11-10
- did: Applied a builder's patch to the live engine and started a full-window traffic run as its first execution.
- looked right because: the patch applied cleanly and its builder reported it done; a microbenchmark of the new function had passed in isolation.
- what happened: the server died at boot or on its first request (a name that was never imported, a call into a core the build does not have, a tensor layout the served shape does not take), every request of the run failed, and the design was set aside on the crash. A logging-only version of one patch crashed the same way: the fault was one line, not the idea.
- check: before the full run, import the touched modules with the patched tree on PYTHONPATH and the GPU hidden, start the server, and send one request; on a crash read the kept server log (`explore/servers/`) for the line that broke. A crash is a bug in the patch until the log says otherwise.

## N15. A state or cache policy that holds only while the client never sends the model's output back
- tags: ship, cache, engine, state, checkpoint, eviction, echo, replay, finish-state, policy
- when: layer=cache,engine,scheduler; event=work,finish; needs=patch
- seen: two hybrid engagements, 2026-11-03
- did: Dropped or never tracked the recurrent state at the end of a request (one state per request at the prefill end, or a tracking interval longer than any request), because the replayed traffic never re-sends an assistant turn.
- looked right because: the replay's next request extends the prompt, not the completion, so the finish-time state was never hit, and dropping it freed slots that raised the load.
- what happened: nothing in that replay; a client that echoes the assistant turn re-prefills the whole completion on every turn, which the replay cannot show.
- check: `echo-check` after any change to what state or cache is kept; keep finish-time state on probation (promote on a hit) rather than dropping it, and say in REPORT.md what an echoing client would pay.

