# Contributing

Start from a source checkout and follow the [setup guide](docs/getting-started.md).
For architecture and implementation boundaries see [control plane design](docs/control-plane-design.md).
The [release manifest](release-manifest.json) distinguishes source identities from device acceptance.

## Report a bug or a result

Include the exact framework and evaluator revisions, dirty patch identity, machine/runtime,
operator and task lock, controller kind, condition, model/role configuration, and
resolved budgets. Indicate what actually ran, the expected/observed result, and the
smallest test or evidence that distinguishes them. For search failures include
candidate/run/session IDs, source and wheel hashes if available, and the relevant
exit status. For memory bugs include the starting snapshot and what was actually
recalled/read. Do not attach provider configuration, credentials or whole session homes.

For a performance claim, identify the baseline and measure all required cases after
formal correctness passes. Publish per-case regressions and coverage along with the
aggregate. A compile, smoke/probe, missing measurement or controller status alone does
not establish a full speedup. Keep failed candidate source and original trace locally.

## Change and verify

Keep CannBench and the independent six-part evaluator's scoring protocols distinct.
The controller owns budgets and search state; formal evaluation owns correctness and
performance. Infrastructure faults, candidate errors and missing performance need
separate outcomes. Keep source, evidence and trace identity intact when fixing reports;
record additional measurements separately from the original search.

Run focused checks for the behavior changed. The [CI workflow](.github/workflows/ci.yml)
documents the Python 3.11 device-free suite, import smoke and undefined-name checks.
For a substantial integration change run the real supported entry point in an authorized
environment; document the exact platform, what passed and what remains unverified.
A CPU pass cannot verify NPU results or Landlock behavior. See the
[receiving-host checks](docs/release-status.md#receiving-host-acceptance).

PRs should explain the observed problem, resulting behavior, source/measurement identity
if relevant, and validation performed. Do not add third-party files or experimental traces
without checking their [provenance and sharing scope](docs/third-party-and-artifact-notices.md).
