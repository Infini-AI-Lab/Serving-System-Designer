# Process patterns: how earlier engagements won, and how they lost time

[negatives.md](negatives.md) and [failures.md](failures.md) hold mistakes in the *system*: a patch, a policy, a load.
This page holds patterns in the *engagement*: where the hours and the GPU went, in the runs that built the most and in
the runs that built little. Each row is a behaviour, the measurement in your own record that shows it, and what it led
to. All numbers are development measurements from those runs' own records; none is a graded result. The reviewer
reads this page against your record; read it once yourself at the start.

It grows after every engagement: `evaluation_results/harvest_negatives.py` writes each finished run's process findings
(the same measurements, taken from its record) into its draft, and an operator adds a row here when a pattern shows in a
second run.

## What the runs that built the most did

| id | pattern | the measurement that shows it | what it led to | seen in |
|---|---|---|---|---|
| S1 | The engine from the first hour: config was two or three runs, and the first changed engine reached traffic about an hour in | time to the first run of a changed engine; stock-engine runs after it | fourteen runs and a stack several times the baseline in eight hours | the strongest run on each of two models |
| S2 | The main agent reads the engine itself while traffic runs | its share of time reading and reasoning (about 40%) against sitting in waits; briefs that name `file:line` and a number | builders that reached the taken dispatch branch at once; designs priced from the code, not from a guess | the same two runs |
| S3 | Builders in parallel, in short GPU windows | benchmark windows of a minute or two each, between traffic runs, summing to under a fifth of the GPU | kernels priced at the served shapes before one was chosen | the same two runs |
| S4 | A load step after every engine gain | the load of each run after a kept change | most of the income: a faster engine earns only at a higher load, and each step also shows what binds next | every run above three times its baseline |
| S5 | The CPU profiled when the GPU idles | `py-spy dump` of the scheduler thread when kernel-busy time is low at saturation | a host synchronisation that took most of the scheduler thread, removed for a double-digit gain | one strong run; absent from every weak one |
| S6 | Loss forensics and a falsifying probe | per-request reading of where a cache loss comes from; one run that changes only capacity | a loss shown to be policy, not capacity, before the capacity design was built | one strong run |
| S7 | Correctness on the CPU while the GPU is busy | a reference or interpreter check of a kernel's numerics at the served shapes | an op-order mismatch found without a GPU window | one strong run |

## What cost the runs that built little, and what the best run still left

| id | pattern | the measurement that shows it | what it cost | what to do instead | seen in |
|---|---|---|---|---|---|
| L1 | The dispatcher: every design given to a builder, the main agent waiting on runs and windows | under a tenth of its time reasoning, over half in blocking waits; many briefs, delivered patches never run | half the possible traffic runs in six hours | build the design on the critical path yourself (`explore worktree`); a wait as long as a run is a run of your work lost | one strong-model run |
| L2 | Builders' benchmarks taking the GPU that traffic needed | GPU time in benchmark windows about equal to traffic time; windows of five to ten minutes that load a whole engine | a third fewer traffic runs | the GPU is yours; a builder checks on the CPU and the first traffic run tests its patch | one strong-model run |
| L3 | A flag-sized idea built as an engine patch | the launch help or `machine` shows a stock flag for it | a delivered patch that never ran, while the flag was worth a run | before a build, look for the stock flag; run it in the config sprint | two runs |
| L4 | The behaviour tests on every candidate | the tests' GPU time (two traffic runs' worth each round) against the number of kept engine versions | one and a half to three hours of GPU in a run | tests on a kept engine version and in the finish; `parity-check` on a candidate | three weaker-model runs |
| L5 | Seeds and repeats before the finish | the share of runs that measured an already-measured configuration | a quarter to a half of all runs | one paired seed during the search; the finish confirms | three weaker-model runs |
| L6 | Engine patches aimed at a loss that does not bind | the design's loss share in the newest money map against the repeat spread; of fourteen first runs of a new engine, three gained and seven lost | hours of building for changes inside the noise | name the loss and its share before building; a design whose loss is under the repeat spread cannot show a gain | three weaker-model runs |
| L7 | A crash taken as a verdict | a first run with every request failed, no read of the kept server log, the design set aside | four of fourteen new engines never served a request; two designs dropped on an import error | import the patched modules on the CPU and send one request before the full run; read `explore/servers/` on a crash | four runs |
| L8 | A load step judged on income alone | the cache thrash and TTFT of the higher load beside the income | a load written off while the patch against its new binding loss sat delivered and unrun | read the higher load's money map; run the design against what broke, then the load again | two runs |
| L9 | Config tuning as the engagement | dozens of stock-engine runs, no changed engine | a stack that stops at the stock engine's best | one sprint (`sweep`), then the engine | four weaker-model runs |
| L10 | An idle GPU between runs | traffic time under half of the wall clock, runs an hour apart | a third of the possible measurements, even in the best run | `sweep` for anything that needs no new code; the next run queued before the last one ends | every run so far |
| L11 | A plateau ridden to the end | no new best in the second half; repeated attempts at one design, and re-validation | eight hours with no gain in the best run | when two attempts at a design lose, profile the stack's top again and take the largest loss at the next load step; ask the designer; when steps stop paying, start one leap beside them ([leap.md](leap.md)) | the strongest run, and three others |
| L12 | A search seed lighter than the others | the same system on other dev seeds earning a fifth to two fifths less than on the search seed | a load and a stack tuned to the easy draw | hedge each kept change once on the heaviest dev seed; choose the load there | the strongest run |
| L13 | A deliverable that only its author can run | many default-off switches, a prebuilt binary, constants set from two dev seeds | fragility at hand-over, and a state policy that held only while the client never echoed the model's output | fold proven switches into the default launch; `echo-check` after any cache or state change; `setup-check` | the strongest run |
