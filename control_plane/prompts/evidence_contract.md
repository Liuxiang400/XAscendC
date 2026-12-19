# Evidence and tool outcomes

| Observation | What it supports | Next action |
|---|---|---|
| Static/package failure | Required candidate artifacts are incomplete | Complete the relevant files before device work |
| Candidate compiler/import/registration diagnostic | A failure in the labelled build phase | Inspect that diagnostic and change the source |
| Same-source cached compile result | No new evidence | Do not repeat without a source/runtime change |
| MCP parameter rejection | The call violated the tool schema | Correct the request; no algorithm inference |
| Runtime initialization/launcher failure | Device work was not established | Report infrastructure failure; avoid same-state retries and shell bypass |
| MCP transport timeout | No completed verdict was delivered | Query a known job if supported; otherwise report unavailable evidence |
| Smoke running | Work has started or is pending | Query its result; it is not a verdict |
| Budget exhausted / partial | Only listed completed cases have evidence | Interpret those cases; list unresolved ids |
| Smoke complete passed | The listed cases passed for the reported source | Request a separately chosen regression case |
| Smoke complete failed | Specific case failures are available | Inspect real errors/mismatches |
| Source changed after a pass | The pass describes an earlier source | Revalidate or label the final source unvalidated |

Facts should identify case, report, source and runtime when present. Source
deductions should name the symbol that produces the behavior. Untested causes
and projected improvements remain hypotheses; the controller's official
evaluation is the only correctness and score authority.

## Output check contract

Each output carries `checks.elementwise`, `checks.gather` and `checks.range`
(with `structure`, `prefix` and `reference` added for Cummin); statuses are
`passed | failed | skipped | not-run | unknown`. The case verdict is separate
from these checks. Only explicit execution evidence establishes a check pass.

- `skipped` and `not-run` checks carry no error statistics and disprove
  nothing: skipped elementwise comparison cannot exclude indexing, address or
  cache mechanisms, and missing gather evidence stays unknown even on a
  passing case.
- Executed comparisons keep their original metric names: prefer the actual
  `max_diff`; a separately zero-valued `max_abs_diff` must not erase it.
- Cummin additionally needs `structure`, `prefix` and `reference`: int64
  indices must stay inside each output position's prefix and match the torch
  golden indices, including tie and NaN behavior. A passed gather check alone
  is not enough.

## Source identity and queries

Evidence is bound to the source and runtime that produced it: archive,
source-tree and wheel hashes are different references. After an edit, earlier
compile/smoke/probe evidence only describes the earlier source.

`read_node_source` and `read_node_result` read controller-registered
current-run evidence on demand; they execute no device work. Use
`detail="compact"` first, and follow continuation fields for pagination.
Agent claims are not observed outcomes.
