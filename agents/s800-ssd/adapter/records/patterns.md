# Process patterns: how earlier engagements won, and how they lost time

One page of the records ([README.md](README.md)). [negatives.md](negatives.md) and [failures.md](failures.md) hold
mistakes in the *system*: a patch, a policy, a load; [examples.md](examples.md) what single designs measured.
This page holds patterns in the *engagement*: where the hours and the GPU went, in the engagements that built the most
and in those that built little. Each row is a behaviour, the measurement in your own record that shows it, and what it
led to. All numbers are development measurements from those engagements' own records; none is a graded result. The reviewer
reads this page against your record; look a pattern up yourself when your record shows its measurement. The page is a
reference, not a plan: a design or a way of working it does not name is as valid.

It grows after every engagement: `evaluation_results/harvest_negatives.py --agent s800-ssd` writes each finished engagement's process findings
(the same measurements, taken from its record) into its draft, and an operator adds a row here when a pattern shows in a
second engagement.

## What the engagements that built the most did

| id | pattern | the measurement that shows it | what it led to | seen in |
|---|---|---|---|---|
| S1 | The engine from the first hour: config was two or three runs, and the first changed engine reached traffic about an hour in | time to the first run of a changed engine; stock-engine runs after it | fourteen runs and a stack several times the baseline in eight hours | the strongest engagement on each of two models |
| S2 | The main agent reads the engine itself while traffic runs | its share of time reading and reasoning (about 40%) against sitting in waits; briefs that name `file:line` and a number | builders that reached the taken dispatch branch at once; designs priced from the code, not from a guess | the same two engagements |
| S3 | Builders in parallel, in short GPU windows | benchmark windows of a minute or two each, between traffic runs, summing to under a fifth of the GPU | kernels priced at the served shapes before one was chosen | the same two engagements |
| S4 | A load step after every engine gain | the load of each run after a kept change | most of the income: a faster engine earns only at a higher load, and each step also shows what binds next | every engagement above three times its baseline |
| S5 | The CPU profiled when the GPU idles | `py-spy dump` of the scheduler thread when kernel-busy time is low at saturation | a host synchronisation that took most of the scheduler thread, removed for a double-digit gain | one strong engagement; absent from every weak one |
| S6 | Loss forensics and a falsifying probe | per-request reading of where a cache loss comes from; one run that changes only capacity | a loss shown to be policy, not capacity, before the capacity design was built | one strong engagement |
| S7 | Correctness on the CPU while the GPU is busy | a reference or interpreter check of a kernel's numerics at the served shapes | an op-order mismatch found without a GPU window | one strong engagement |

## What cost the engagements that built little, and what the best one still left

| id | pattern | the measurement that shows it | what it cost | what to do instead | seen in |
|---|---|---|---|---|---|
| L1 | The dispatcher: every design given to a builder, the main agent waiting on traffic runs and GPU windows | under a tenth of its time reasoning, over half in blocking waits; many briefs, delivered patches never run | half the possible traffic runs in six hours | build the design on the critical path yourself (`explore worktree`); a wait as long as a run is a run of your work lost | one strong-model engagement |
| L2 | Builders' benchmarks taking the GPU that traffic needed | GPU time in benchmark windows about equal to traffic time; GPU windows of five to ten minutes that load a whole engine | a third fewer traffic runs | the lead reserves the GPU for the registered paired check and builders check on the CPU | one strong-model engagement |
| L3 | A flag-sized design built as an engine patch | the launch help or `machine` shows a stock flag for it | a delivered patch that never ran, while the flag was worth a run | before a build, look for the stock flag; run it in the config sprint | two engagements |
| L4 | The behaviour tests on every design | the tests' GPU time (two traffic runs' worth each round) against the number of kept engine versions | one and a half to three hours of GPU in a run | tests on a kept launch and engine version and in the finish phase; `parity-check` on a design | three weaker-model engagements |
| L5 | Seeds and repeats before the finish | the share of runs that measured an already-measured configuration | a quarter to a half of all runs | one paired seed during the search; the finish phase confirms what ships | three weaker-model engagements |
| L6 | Engine patches aimed at a loss that does not bind | the design's loss share in the newest money map against the repeat spread; of fourteen first runs of a new engine, three gained and seven lost | hours of building for changes inside the noise | name the loss and its share before building; a design whose loss is under the repeat spread cannot show a gain | three weaker-model engagements |
| L7 | A crash taken as a verdict | a first run with every request failed, no read of the kept server log, the design set aside | four of fourteen new engines never served a request; two designs dropped on an import error | import the patched modules on the CPU and send one request before the full run; read `explore/servers/` on a crash | four engagements |
| L8 | A load step judged on income alone | the cache thrash and TTFT of the higher load beside the income | a load written off while the patch against its new binding loss sat delivered and unrun | read the higher load's money map; run the design against what broke, then the load again | two engagements |
| L9 | Config tuning as the engagement | dozens of stock-engine runs, no changed engine | a stack that stops at the stock engine's best | one sprint (`sweep`), then the engine | four weaker-model engagements |
| L10 | An idle GPU between runs | traffic time under half of the wall clock, runs an hour apart | a third of the possible measurements, even in the best engagement | `sweep` for anything that needs no new code; the next run queued before the last one ends | every engagement so far |
| L11 | A plateau ridden to the end | no new best in the second half; repeated attempts at one design, and re-validation | eight hours with no gain in the best engagement | when two attempts at a design lose, profile the stack's top again and take the largest loss at the next load step; ask for new designs (`explore ask` where an outer loop runs, else the `designer`); when steps stop paying, start one leap beside them ([leap.md](leap.md)) | the strongest engagement, and three others |
| L12 | A search seed lighter than the others | the same system on other dev seeds earning a fifth to two fifths less than on the search seed | a load and a stack tuned to the easy draw | hedge each kept change once on the heaviest held-out dev seed; choose the load there | the strongest engagement |
| L13 | A deliverable that only its author can run | many default-off switches, a prebuilt binary, constants set from two dev seeds | fragility at hand-over, and a state policy that held only while the client never echoed the model's output | fold proven switches into the default launch; `echo-check` after any cache or state change; `setup-check` | the strongest engagement |
