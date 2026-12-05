A second analyst read the same ledger as you, in a session of its own, and named a {what} that you did not:

```json
{named}
```

Decide from the records whether it holds. You have already read the ledger (`{material}/evidence.md`, data in
`{material}/evidence.json`); open the records it cites and what was on record around them. It holds only if {bar}.

Check it as you would check your own: each cited record says what the finding says it says; the times are right (a
run planned before a result arrived was not a decision against that result); nothing on record explains the
decision better. Where it is a failure with decision points, check that each `at` is a decision and that `did` and
`wanted` are what the records show; you may add one `failing` or `holding` point of the ledger that tests it better.

Confirm only what you would have named yourself had you looked there. A finding you do not confirm costs nothing:
the engagement goes on as it is. One you confirm wrongly changes what the agent works from.

**You have {minutes} minutes.** Write `{output}/{answer}`, exactly this shape, then stop:

```json
{"confirm": true, "why": "one or two sentences: what in the records bears it out, or what speaks against it",
 "evidence_ids": ["M5", "F31"],
 "cases": [{"kind": "holding", "at": "M3", "did": "what the agent rightly did at that point", "wanted": "the same"}]}
```

`evidence_ids` are the records you rest on; at least one of them must be among the finding's own. `cases` is
optional and only for a failure: `[]` otherwise.
