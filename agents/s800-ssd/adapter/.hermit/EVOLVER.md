# The live search policy

Hermit validates and installs the version of `skills/serving-plan/search.json` selected by the first-principles
Evolver. With `hermit_profile_focus` enabled, each counted run's traffic profile is compared with what the next
experiment acts on (the oldest waiting patch, else the design being worked, else the first of the ranking). When the
largest loss holds at least 30% of request time and at least twice the share that experiment could touch, the policy
gives that loss the next paired experiment: designs that declare a measured signal for it. With the policy, Hermit
installs `skills/serving-plan/direction.md`, the review the priority is made from: the profile with each loss's
ceiling, every open design against the loss it acts on, the run's counters inside the largest loss, and what the
skills' catalogs hold against it. With `hermit_scout` enabled one search of the field for that loss is started
beside the agent (the prior-art role, a quarter of an hour, at most four an engagement), and its sources are filed
as a report. The priority lasts for one paired result or up to 45 minutes, is withdrawn when the profile or the
next experiment moves, and after it was answered or cleared the same loss is not reviewed again for 90 minutes.
Nothing in the rule names a stage. Baseline and load configuration runs can proceed.

Outside that window, Hermit can reserve a waiting patch's experiment or redirect a stalled line of work. The lead
researches a mechanism and selects the verification route. Fresh sourced evidence can clear a search priority.
