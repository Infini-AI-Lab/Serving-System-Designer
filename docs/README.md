# Documentation

Design notes live next to the code they describe (paths below are referenced from code and agent images, so they stay
where they are); this page is the index.

| document | what it covers |
|---|---|
| [runner/ARCHITECTURE.md](../runner/ARCHITECTURE.md) | the four decoupled parts and their interfaces; backends, snapshots, and crash/preemption resume |
| [envs/serving/ENGAGEMENT.md](../envs/serving/ENGAGEMENT.md) | the forward-deployed engagement stance, the brief, `finish`, and fresh-container acceptance |
| [envs/serving/DESIGN.md](../envs/serving/DESIGN.md) | system contract, traffic and test plugin formats, revenue scoring, and anti-cheat gates |
| [envs/serving/TASK_STORE_README.md](../envs/serving/TASK_STORE_README.md) | self-contained per-task dataset entries and calibration checks |
| [agents/CONTRACT.md](../agents/CONTRACT.md), [agents/README.md](../agents/README.md) | what an agent harness must implement, shipped harnesses, and CLI drivers |
| [agents/s800-ssd/README.md](../agents/s800-ssd/README.md), [hermit/README.md](../agents/s800-ssd/hermit/README.md) | SSD's inner-loop skills, design manager (`explore`), paired quick checks, and Hermit outer loop |
| [ui/README.md](../ui/README.md) | the four-stage operator console, live design board, credential isolation, and HTTP API |
| [evaluation_progress/README.md](../evaluation_progress/README.md) | summarized held-out main results and ablations |
| [screencast/](screencast/README.md) | the 2.5-minute narrated screencast and chapter guide |
