# Examples from earlier engagements

One entry per example an earlier engagement measured: what was done, on what structure, and what the run's own record
showed. It is a reference for both loops, looked up when a measurement matches an entry's signals (`explore examples
--signal ID`, `--layer L`, `--structure S`, words; `explore examples show E<k>` prints one whole). It is never a plan,
a list of designs to repeat, or a target: every number is a development measurement from the run named in `seen`,
never a graded result, and never an expectation for the task in front of you. A design no entry holds is as valid.
The mistakes behind failed attempts are in [negatives.md](negatives.md) and [failures.md](failures.md); how whole
engagements spent their hours is in [patterns.md](patterns.md).

Format, for the tools that read this page: `## E<k>. title`, then exactly these lines, in this order:
`- layer:` one of cache, scheduler, speculative, kernel, fusion, engine, architecture, runtime, config, process;
`- signals:` codebook ids (skills/serving-plan/codebook.json), comma-separated, or `none`;
`- structure:` the model, hardware or traffic structure it rests on (recurrent hybrid, moe, mla, window, vision tower,
looped, multi-gpu, dense, ...), comma-separated, or `none`; `- did:` what was done; `- measured:` the numbers, as
development measurements; `- seen:` the run keys, or "an earlier engagement" where the source named none; `- from:` the
page the example was taken from.

## E1. Page-by-page host-tier copies on the scheduler thread
- layer: cache
- signals: thread.scheduler, step.schedule_cpu, hw.pcie
- structure: recurrent hybrid
- did: read the scheduler thread with the host tier on and the `direct` IO backend, which copies page by page.
- measured: the copies took 25-77% of the scheduler thread at c=16.
- seen: an earlier engagement
- from: skills/serving-plan/designs.md

## E2. Coalesced host-tier write-back, unit-tested only
- layer: cache
- signals: thread.scheduler, hw.pcie
- structure: none
- did: coalesced contiguous host-tier pages into one copy per run of pages, and measured it in unit tests.
- measured: 67 -> 8 ms and 528 -> 43 ms per write-back in unit tests; never shipped in a run.
- seen: an earlier engagement
- from: skills/serving-plan/designs.md

## E3. State where the traffic resumes: a state at each prefill end and fork
- layer: cache
- signals: cache.other_loss, run.cache_hit, map.thrash
- structure: recurrent hybrid
- did: KV hits with state misses; saved a state at each prefill end and fork point, with a probation segment for answers.
- measured: fork re-prefill 12-16x smaller.
- seen: earlier engagements
- from: skills/serving-specialize/SKILL.md

## E4. Memory split by arithmetic between state slots and KV
- layer: cache
- signals: log.state_pool, log.kv_pool, cache.capacity_loss
- structure: recurrent hybrid
- did: one pool was starved in the boot log; sized the state slots from slots per request x load and gave the rest to KV.
- measured: KV pool about 1.8x.
- seen: earlier engagements
- from: skills/serving-specialize/SKILL.md

## E5. A host tier that demotes (write_back) instead of write-through
- layer: cache
- signals: cache.capacity_loss, map.thrash, hw.pcie
- structure: recurrent hybrid
- did: working set over device memory; a host tier with `write_back`, a fixed state share and coalesced copies.
- measured: +7% where write-through lost 5%.
- seen: earlier engagements
- from: skills/serving-specialize/SKILL.md

## E6. A Python eviction strategy the server never ran
- layer: cache
- signals: cache.policy_loss, map.thrash
- structure: none
- did: wrote a new prefix-tree eviction strategy in Python and measured it as the cache design.
- measured: it never ran: the default Rust tree core takes the eviction policy by name, so the Python strategy was dead code on the default server (the page gives no number).
- seen: an earlier engagement
- from: skills/serving-cache/SKILL.md

## E7. A chunk-size change moved the decode latency gate
- layer: scheduler
- signals: step.decode_ms, run.decode_p10, run.ttft_p90
- structure: none
- did: changed the chunked-prefill size at one load.
- measured: TPOT p50 44 -> 56 ms at that load.
- seen: an earlier engagement
- from: skills/serving-plan/designs.md

## E8. Session scheduling and admission by free memory
- layer: scheduler
- signals: map.warm_wait, map.queue, run.ttft_p90
- structure: none
- did: warm requests waited and allocations failed near full; warm before cold with no refusal, and a prefill guard.
- measured: TTFT p90 about 30% lower.
- seen: earlier engagements
- from: skills/serving-specialize/SKILL.md

## E9. Mixed chunking made outputs batch-dependent on a hybrid
- layer: scheduler
- signals: none
- structure: recurrent hybrid
- did: ran `--enable-mixed-chunk` to fold short extends into the decode forward.
- measured: outputs became batch-dependent (an idle server passed the behaviour tests, a loaded one need not), and `merge_batch` drops the hybrid state's tracking fields (failures.md W1).
- seen: earlier engagements
- from: skills/serving-specialize/SKILL.md, skills/serving-specialize/moe.md

## E10. Speculative-verify logits buffer at a large batch
- layer: speculative
- signals: log.kv_pool, step.draft
- structure: recurrent hybrid
- did: budgeted the buffers used only under load beside the state pool and KV, including the verify logits buffer (batch x draft tokens x vocab in fp32).
- measured: about 604 MB at batch 160.
- seen: an earlier engagement
- from: skills/serving-plan/designs.md

## E11. A deeper speculation chain accepted more and ran slower
- layer: speculative
- signals: log.accept_len, step.draft, step.decode_ms
- structure: none
- did: lengthened the draft chain and read accept length against the cycle time.
- measured: 4.8 of 6 tokens accepted while the cycle went 139 -> 206 ms.
- seen: an earlier engagement
- from: skills/serving-plan/designs.md

## E12. Draft KV held for every pool token behind a windowed draft
- layer: speculative
- signals: log.kv_pool, step.draft
- structure: recurrent hybrid, window
- did: priced the DFLASH2 draft's KV, which holds every pool token while the draft attends a 2,048-token window.
- measured: about 24% of the pool.
- seen: an earlier engagement
- from: skills/serving-plan/designs.md

## E13. Draft depth fitted to the step at the served batch
- layer: speculative
- signals: log.accept_len, step.decode_ms, step.draft
- structure: none
- did: priced depth by E(g+1)/E(g) > T(g+1)/T(g) at the served batch; a hot-token map with rows a multiple of 64.
- measured: +7.9% decode.
- seen: earlier engagements
- from: skills/serving-specialize/SKILL.md

## E14. A dominant draft LM-head term read as a verdict, then shrunk
- layer: speculative
- signals: step.draft, kernel.spec
- structure: none
- did: one agent found the draft head's tied LM head was a large share of each verify round, called the server kernel-bound and stopped; another agent shrank that same term (the draft restricted to frequent tokens, exact because the target verifies the full vocabulary) and committed more load.
- measured: about 20% more load committed after the draft was restricted to frequent tokens.
- seen: an earlier engagement
- from: skills/serving-engagement/time.md

## E15. Long prefill over an fp8 KV cache, and the bf16 dequant path
- layer: kernel
- signals: hw.prefill_tensor, kernel.attention, step.prefill_ms
- structure: recurrent hybrid
- did: measured long prefill attention over an fp8 KV cache, then built a dequant-to-bf16 scratch path followed by FA3 varlen in bf16 for extend (Q exact); built in two earlier engagements, and faster than FA3 over fp8 KV in one.
- measured: before, 180-270 TFLOP/s; after, about 700 TFLOP/s; a cold 100k-token prefill went 28 -> 8.5 s, 3.8-4.2x on extend.
- seen: two earlier engagements
- from: skills/serving-plan/designs.md

## E16. Verify attention and the GDN verify at long context, and a wgmma verify kernel
- layer: kernel
- signals: kernel.attention, kernel.gdn_verify_state, hw.decode_hbm
- structure: recurrent hybrid
- did: read the verify at 100k+ context in a profile, then built a wgmma fp8-KV verify kernel for the verify tile.
- measured: verify at 11-20% of HBM bandwidth on about 24 of 132 SMs; the GDN verify delta rule at 0.46 TB/s; the wgmma kernel 1.5-2x over FA2, +11% decode.
- seen: an earlier engagement
- from: skills/serving-plan/designs.md

## E17. Prefill attention on the fastest stock backend for the KV dtype and head dim
- layer: kernel
- signals: hw.prefill_tensor, kernel.attention, map.cold_prefill
- structure: none
- did: prefill attention ran far below the dense rate; switched to the fastest stock attention backend for this KV dtype and head dim.
- measured: +38-64%, in five engagements.
- seen: five earlier engagements
- from: skills/serving-specialize/SKILL.md

## E18. Tuned MoE kernel tables, flat at decode
- layer: kernel
- signals: kernel.moe_experts, hw.decode_hbm
- structure: moe
- did: tuned the fused-MoE tile tables on a fine-grained BF16 MoE whose decode was weight-read-bound.
- measured: decode MoE already at 92-97% of HBM; the tables were flat at decode and gain only where prefill binds.
- seen: earlier engagements
- from: skills/serving-specialize/SKILL.md, skills/serving-specialize/moe.md

## E19. Split-K over cuBLAS and L2 weight prefetch, flat
- layer: kernel
- signals: kernel.gemm_bf16, kernel.gemm_fp8, hw.decode_hbm
- structure: none
- did: a split-K GEMM in place of cuBLAS, and an L2 weight prefetch.
- measured: flat.
- seen: earlier engagements
- from: skills/serving-specialize/SKILL.md

## E20. A Triton GEMM written for decode shapes
- layer: kernel
- signals: kernel.gemm_bf16, map.decode
- structure: none
- did: wrote a Triton GEMM for the decode step's small-M projection shapes in place of the stock cuBLAS call.
- measured: it returned 0-2% and diverged on a greedy probe.
- seen: an earlier engagement
- from: skills/serving-kernels/techniques.md

## E21. One GEMM's sustained rate by shape
- layer: kernel
- signals: kernel.gemm_bf16, hw.prefill_tensor
- structure: none
- did: `roofline` measured the GPU's BF16 GEMM at a square shape and at a tall-thin (decode-batch) shape
- measured: 636 TFLOP/s on a square 4096 and 29 TFLOP/s on a tall-thin shape
- seen: an earlier engagement
- from: agents/kda.md

## E22. Decode-step overheads: host syncs removed, a verify kernel for the draft width
- layer: fusion
- signals: thread.scheduler, step.busy, step.schedule_cpu
- structure: none
- did: the scheduler thread sat at a core; removed host synchronisations and used a verify kernel for the draft width.
- measured: +11% decode.
- seen: earlier engagements
- from: skills/serving-specialize/SKILL.md

## E23. torch.compile over the decode step on closed-loop traffic
- layer: fusion
- signals: kernel.torch_glue, step.decode_ms, run.decode_p10, run.income
- structure: none
- did: turned on torch.compile over the decode step, with its compile and graph captures at boot.
- measured: the step was 9% faster and decode p10 rose, while income fell 5.5% (the techniques page recorded it as income left flat): closed-loop lanes sat in their think gaps. The boot, compile plus captures, took 29 minutes.
- seen: an earlier engagement
- from: skills/serving-fusion/SKILL.md, skills/serving-fusion/techniques.md

## E24. Boundary costs of a BF16 MoE hybrid's decode step
- layer: fusion
- signals: step.busy, step.small_kernels, step.decode_ms
- structure: moe, recurrent hybrid
- did: priced the decode step's boundary costs from a trace (busy share, idle inside graphs, sub-20 us kernels, the host seam) at the served batch and context.
- measured: at B about 11 and 100k context, 97% GPU-busy, 1% idle inside graphs and 6.3 ms of a 28.5 ms step in sub-20 us kernels; the host seam 6-17% of the cycle at B = 1 and 2-6% at B = 12 (on that engine state).
- seen: an earlier engagement
- from: skills/serving-fusion/SKILL.md

## E25. Fusable share of a dense FP8 hybrid's step with a block draft
- layer: fusion
- signals: step.small_kernels, step.decode_ms, kernel.spec
- structure: dense, recurrent hybrid
- did: priced the fusable chains of a speculative (block draft) decode cycle from a trace at c = 4.
- measured: 4.4 ms of a 13.3 ms step fusable (on that engine state).
- seen: an earlier engagement
- from: skills/serving-fusion/SKILL.md

## E26. Free per-draft state: a state verify without per-draft snapshots
- layer: architecture
- signals: log.state_per_request, log.state_pool, kernel.gdn_verify_state
- structure: recurrent hybrid
- did: snapshot verify scratch rivalled the KV pool; ReplaySSM spec verify or a fold patch removed the state copy per draft token.
- measured: KV pool about 1.8x; decode +14-25% at small batch.
- seen: earlier engagements
- from: skills/serving-specialize/SKILL.md

## E27. ReplaySSM spec verify ported to a dense FP8 hybrid
- layer: architecture
- signals: log.state_per_request, log.state_pool, kernel.gdn_verify_state, log.kv_pool
- structure: recurrent hybrid, dense
- did: ported the ReplaySSM-style verify (draft inputs in a ring, fold of the accepted prefix into the fp32 checkpoint) so no intermediate state snapshots were allocated.
- measured: 19-39 GB of snapshots freed (KV +33%); 16/16 greedy prompts bitwise identical; decode +14-25% at small batch.
- seen: an earlier engagement
- from: skills/serving-specialize/architectures.md

## E28. Prefill only the rows a draft head reads back
- layer: architecture
- signals: step.draft, map.cold_prefill
- structure: draft head
- did: a draft layer ran on every prompt row though only the last row is read back; a KV-only pass for all rows but the last, the last row full.
- measured: draft prefill 2-3x faster on a long prompt.
- seen: earlier engagements
- from: skills/serving-specialize/SKILL.md

## E29. Designs no earlier engagement tried properly
- layer: architecture
- signals: none
- structure: recurrent hybrid, moe, mla, window, vision tower
- did: left untried or tried improperly: a draft KV bounded to its window; cascade verify over a shared prefix; gated-delta decode backends head to head on SM90; a language-model-only load; MLA dispatch by extend shape.
- measured: none
- seen: earlier engagements
- from: skills/serving-specialize/SKILL.md

## E30. Two single-GPU replicas instead of one tensor-parallel pair on GPUs without NVLink
- layer: architecture
- signals: kernel.communication, hw.pcie, map.cold_prefill
- structure: multi-gpu, moe, recurrent hybrid
- did: served two TP1 replicas (data parallel, one per GPU) behind a prefix-affine dispatcher (a prompt follows the replica that served its longest aligned prefix) instead of the reference's single TP2 server; each replica keeps its own KV and recurrent-state pools.
- measured: in the reference, every layer's all-reduce crossed PCIe and took about 27% of a prefill chunk, and the MQA KV was stored twice; the step (dp-size 2 with the replay state verify and prefix affinity) was +12% over the baseline (1.12x) on the search seed's 900 s windows, and the host tier on the replicas then +27% (1.42x).
- seen: qwen3.8-flash-next-awq-int4-2xh200nvl-agentx-v2_claude-sonnet-5-5_20261127-123542
- from: CLAUDE.md, agents/designer.md, skills/serving-plan/SKILL.md

## E31. One host copy of a large embedding table shared by two replicas
- layer: architecture
- signals: none
- structure: multi-gpu
- did: put a 95 GiB per-layer-embedding table in one tmpfs file that both replicas map and page-lock once each, instead of one host copy per replica.
- measured: the boot logs show both replicas serving from the one mapped table; no gain was measured apart from the two-replica layout it made fit.
- seen: qwen3.8-flash-next-awq-int4-2xh200nvl-agentx-v2_claude-sonnet-5-5_20261127-123542
- from: CLAUDE.md, agents/designer.md, skills/serving-plan/SKILL.md

## E32. A host gap in the decode step, gone after first
- layer: runtime
- signals: step.busy, thread.scheduler, step.schedule_cpu
- structure: none
- did: read `roofline step`'s gap (step time minus GPU busy) and went after it before any kernel work.
- measured: a ~9 ms gap in a ~34 ms step.
- seen: an earlier engagement
- from: skills/serving-measurement/profiling.md

## E33. A prefill gain on the engine's clock that the client never saw
- layer: runtime
- signals: run.ttft_p90, thread.tokenizer
- structure: none
- did: judged a prefill change on the engine's own first-token clock.
- measured: the engine's clock showed the gain; it sat in the frontend, and the client's first-token time did not move (the page gives no number).
- seen: an earlier engagement
- from: skills/serving-prefill/SKILL.md

## E34. Page size 16 or 64, flat or worse
- layer: config
- signals: thread.scheduler
- structure: none
- did: ran the KV page size at 16 or 64.
- measured: flashinfer `plan()` took 63% of the scheduler thread.
- seen: earlier engagements
- from: skills/serving-specialize/SKILL.md

## E35. Triton draft backend, FA4 on SM90 and torch.compile, flat or worse
- layer: config
- signals: step.decode_ms, step.draft
- structure: none
- did: tried a Triton draft backend, FA4 on SM90, and torch.compile.
- measured: -34 to -40% (Triton draft backend); 10x slower (FA4 on SM90); -5.5% and a 29 min boot (torch.compile).
- seen: earlier engagements
- from: skills/serving-specialize/SKILL.md

## E36. Zero scores from short-window loads and untested shipments
- layer: config
- signals: run.ttft_p90, run.income
- structure: none
- did: committed a load measured over two-minute windows; in another engagement shipped a configuration whose behaviour tests never ran on it.
- measured: three engagements scored zero for the short-window load, one for the untested configuration; one passed at TTFT p90 of 0.16 s in a short run and failed acceptance at 2.2 s over the full window (whether an engagement passed acceptance is the one outcome here that is not a development measurement; it carries no income).
- seen: four earlier engagements
- from: skills/serving-engagement/SKILL.md, skills/serving-measurement/SKILL.md

## E37. Short windows overstate income
- layer: config
- signals: run.income
- structure: none
- did: screened knobs and loads on 150-360 s windows, then ran them at full length.
- measured: 150-360 s windows overstated income by 3-18%; a +9% knob was -5% at full length (failures.md W11).
- seen: an earlier engagement
- from: skills/serving-measurement/SKILL.md

## E38. An invented margin held as a cushion
- layer: config
- signals: run.income
- structure: none
- did: wrote "10% margin" into the task contract before measuring the spread ("leave 10% margin"), held back a cushion on the binding gate, and then cited the invented rule as proof there was no income left.
- measured: as method.md had it, a cushion 25× its measured ±0.1% spread; as serving-measurement had it, +-0.1% across three full-length runs, a 25% cushion on the binding gate, 250x its spread, and the income inside it given away.
- seen: an earlier engagement
- from: skills/serving-engagement/method.md, skills/serving-measurement/SKILL.md

## E39. A wide run-to-run swing on one configuration
- layer: config
- signals: run.income
- structure: none
- did: repeated one configuration and compared the runs (failures.md W12).
- measured: a 42% swing between runs of one configuration.
- seen: an earlier engagement
- from: skills/serving-measurement/SKILL.md

## E40. Smaller prefill chunks starving decode
- layer: config
- signals: step.decode_ms, run.decode_p10
- structure: none
- did: set chunked prefill to 1024 and compared the decode tail at the same load.
- measured: tpot p90 44→56 ms at the same load: prefill starving decode; failed at that attempt, on the search seed.
- seen: an earlier engagement
- from: skills/serving-engagement/method.md

## E41. A load left measured on a configuration no longer shipped
- layer: config
- signals: run.income
- structure: none
- did: measured the highest passing load thoroughly, then fixed a behaviour-test crash, which changed the memory split; the new build measured better on the binding gate, shipped, and never re-tested a load above its committed one.
- measured: its "highest load that passes" was true of a configuration it was no longer shipping.
- seen: an earlier engagement
- from: skills/serving-measurement/SKILL.md

## E42. Rules that decided when a path stopped paying
- layer: process
- signals: none
- structure: none
- did: the harness held the main agent to stages, lanes, re-tunes, tactics, path rotation and re-measurement limits.
- measured: the run spent its hours waiting on them; they were removed on 2026-11-11 and the reviewer reads the path instead.
- seen: the S800 Opus run, 2026-11-10
- from: skills/serving-plan/reference.md

## E43. A ranking by the top run's map, while the next load step failed on thrash
- layer: process
- signals: map.decode, map.thrash
- structure: none
- did: the design manager ranked the open designs from the top run's map, which put decode designs first.
- measured: the next load step failed on cache thrash, and the host tier built for it waited 4.5 h unrun.
- seen: an earlier engagement, 2026-11-10
- from: skills/serving-plan/reference.md

## E44. Paper estimates against measured runs
- layer: process
- signals: none
- structure: none
- did: priced designs and kernels on paper (kernel estimates, literature numbers, back-of-envelope arithmetic) before a run of a changed engine measured them, and scored the estimates against the measured gains.
- measured: 7 of 9 estimates too high, and the biggest lever 2–3× too low.
- seen: an earlier engagement
- from: skills/serving-engagement/SKILL.md, agents/kda.md, CLAUDE.md

## E45. Stopping on a limit of a configuration since improved
- layer: process
- signals: none
- structure: none
- did: two engagements stopped, each holding a limit it had measured on a configuration it had since improved.
- measured: a third of each budget unspent.
- seen: two earlier engagements
- from: skills/serving-engagement/SKILL.md

## E46. A plateau as a build line that ran dry
- layer: process
- signals: none
- structure: none
- did: read the record of earlier engagements for why the best stopped moving: when each design's first run came, whether it aimed at the largest loss, and where the hours after the last new best went.
- measured: the best stopped moving after a few designs; a design's first run paid less often the later it came; aiming at the largest loss paid only a little more often than aiming elsewhere; the hours after the last new best were most of every long engagement.
- seen: the recorded earlier engagements
- from: skills/serving-engagement/time.md, CLAUDE.md

## E47. Versioned configurations against overwriting in place
- layer: process
- signals: none
- structure: none
- did: some engagements kept each configuration as versions/serve_vN.sh; one overwrote serve.sh in place.
- measured: the versioned ones recovered from bad turns in minutes; the one that overwrote spent an hour rebuilding a configuration it had already had.
- seen: earlier engagements
- from: skills/serving-engagement/method.md

## E48. A closed-loop benchmark cycle against real traffic
- layer: process
- signals: step.decode_ms
- structure: none
- did: measured a configuration's cycle in a closed-loop micro-benchmark at fixed concurrency, then under real traffic.
- measured: 83.5 ms cycle at concurrency 110 in the benchmark, 127-153 ms for the same configuration under real traffic, because contexts grow as the window progresses.
- seen: an earlier engagement
- from: skills/serving-measurement/SKILL.md

## E49. The race rule on recorded runs
- layer: process
- signals: run.income
- structure: none
- did: `sweep --race` stops a variant one behind the best earlier run on its seed and window by 10% at 40% of the window, 8% at half, 5% from 60% on; the rule was replayed over recorded runs.
- measured: on 105 recorded runs the rule stopped 41, two of which ended ahead.
- seen: 105 recorded runs of earlier engagements
- from: skills/serving-measurement/SKILL.md

## E50. The torch profiler's cost on the server
- layer: process
- signals: step.decode_ms
- structure: none
- did: profiled a serving engine with the torch profiler (`profile-traffic`, `/start_profile`) and compared step times with unprofiled runs.
- measured: the profiler slowed the server by about 15% while it recorded.
- seen: earlier engagements
- from: skills/serving-measurement/profiling.md

## E51. nvidia-smi 100% read as no headroom
- layer: process
- signals: hw.pcie, step.busy
- structure: none
- did: took `nvidia-smi` utilization at 100% as proof there was no scheduling headroom.
- measured: the 100% was read during a pure PCIe copy with every SM idle.
- seen: an earlier engagement
- from: skills/serving-measurement/profiling.md

## E52. Winning techniques found in other code
- layer: process
- signals: none
- structure: none
- did: looked for the technique in someone else's code before building it (DeepInfer, upstream SGLang main, vLLM, fla, FlashInfer): a function upstream already had, a PR that was open, a kernel in another project.
- measured: most techniques that won in earlier engagements were found in someone else's code, not invented.
- seen: the recorded earlier engagements
- from: skills/serving-research/SKILL.md, skills/serving-plan/reference.md

## E53. A prefill design priced from a probe on an idle server
- layer: process
- signals: step.prefill_ms, hw.prefill_hbm
- structure: none
- did: priced a prefill design from a probe of prefill steps on an idle server.
- measured: the probe missed the memory bandwidth decode takes under load, so prefill steps under traffic were slower than the probe said (the page gives no number).
- seen: an earlier engagement
- from: skills/serving-prefill/SKILL.md

## E54. A profiler built to hand a kernel question to kda
- layer: process
- signals: none
- structure: none
- did: spent the time building a pinned-load profiler before asking the kernel agent, instead of asking it with the symptom and the shapes
- measured: 75 minutes spent; two instruments failed silently, the measurement was contaminated, and the question was never asked; minutes of arithmetic from the shapes and `roofline` would have answered it
- seen: an earlier engagement
- from: agents/kda.md

## E55. A feature implemented by hand that the installed engine already had
- layer: process
- signals: none
- structure: none
- did: implemented by hand something the installed engine already had, under a name nobody searched for
- measured: the engagement's build time on it was lost (the source gives no number)
- seen: an earlier engagement
- from: agents/prior-art.md

## E56. Second tries against first runs of later designs
- layer: process
- signals: none
- structure: none
- did: tried again a design that lost while one of its parts paid, fixing the defect its postmortem named, instead of a new design.
- measured: in the record, second tries paid more often than first runs of a fourth or later design.
- seen: the recorded engagements
- from: CLAUDE.md

## E57. Designers that filed at the end of their visit
- layer: process
- signals: none
- structure: none
- did: the outer loop's designer worked its offers through and filed them all at the end of its visit, while the main agent's asks waited for an answer.
- measured: a designer's first offer came at a median 33 minutes of a 37-minute visit; the agent's asks waited up to two hours.
- seen: the first engagements with the outer loop's designer (the sync-baseline session's count, 2026-11-29)
- from: agents/designer.md

## E58. Smaller prefill chunks on a hybrid, and the checkpoints they donate
- layer: scheduler
- signals: map.stall, log.state_pool, cache.capacity_loss, run.cache_hit
- structure: recurrent hybrid
- did: a lane controller shrank prefill chunks while decodes waited; on the hybrid every chunk end donated a recurrent-state checkpoint, which filled the state-slot pool and evicted the sessions' prompt-end states.
- measured: income fell by about half; the cache hit fell from 0.97 to 0.78, whole contexts prefilled again.
- seen: an engagement on the sync-baseline branch, 2026-11-30
- from: skills/serving-scheduler/SKILL.md

## E59. Replicas sharing one host copy of a lookup table, instead of tensor parallelism
- layer: architecture
- signals: kernel.communication, log.kv_pool, hw.pcie
- structure: multi-gpu, moe, lookup table larger than device memory
- did: two single-GPU replicas with session- or prefix-affine routing replaced a two-GPU tensor-parallel launch on GPUs without NVLink; the per-layer embedding table was held once in host shared memory and registered for GPU reads by both replicas.
- measured: +12.4% over the tensor-parallel launch on the same seed and load in one run, +16.6% credited in a second; the parallel layout removed every all-reduce per forward (dev measurements).
- seen: qwen3.8-flash-next-awq-int4-2xh200nvl-agentx-v2_claude-sonnet-5-5_20261127-123542; qwen3.8-flash-next-awq-int4-2xh200nvl-agentx-v2-tests5_claude-sonnet-5-5_20261130-061647
- from: discovered (serving-specialize/discovered.md)

## E60. Recurrent states published only at anchors and prompt ends
- layer: cache
- signals: map.thrash, log.state_pool, cache.other_loss
- structure: recurrent hybrid
- did: a chunked cold prefill had donated one recurrent state per chunk boundary; publishing states only at sparse anchors and at the prompt end kept each active session's prompt-end state resident through bursts of long cold prompts.
- measured: +72.7% credited on the same seed and load; a long re-prefill per affected turn became a hit (dev measurements).
- seen: nemotron3.5-super-vl-120b-a12b-nvfp4-h200nvl-agentx-v2_claude-sonnet-5-5_20261129-202214
- from: discovered (serving-cache/discovered.md)

## E61. Prefill MoE dequantised once per layer, then a bf16 grouped GEMM
- layer: kernel
- signals: kernel.moe_experts, step.prefill_ms
- structure: moe, 4-bit weight-only experts
- did: for large extends the 4-bit experts of each layer were decoded once into a shared bf16 scratch and run as a bf16 grouped GEMM; decode kept the 4-bit kernel (dequant checked bit-exact against a direct dequant of the checkpoint; global scale in an fp32 epilogue; error against an fp32 reference no larger than the 4-bit kernel's; the precision gate and every behaviour test passed).
- measured: +16.6% credited over its parent on the same seed and load; prefill MoE time down by about a third at large row counts (dev measurements).
- seen: nemotron3.5-super-vl-120b-a12b-nvfp4-h200nvl-agentx-v2_claude-sonnet-5-5_20261129-202214
- from: discovered (serving-kernels/discovered.md)

## E62. Sparse-attention indexer scored at verify width
- layer: kernel
- signals: kernel.attention, kernel.spec
- structure: trained sparse attention, speculative decoding
- did: the indexer's decode scorer scored all of a request's verify rows and heads against one pass over its keys instead of one thread-block group per row.
- measured: +6.2% credited over its parent on the same seed and load; the scorer had run at a small fraction of HBM bandwidth before (dev measurements).
- seen: qwen3.8-flash-next-awq-int4-2xh200nvl-agentx-v2-tests5_claude-sonnet-5-5_20261130-061647
- from: discovered (serving-kernels/discovered.md)
