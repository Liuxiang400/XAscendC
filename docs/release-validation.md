# Release preparation validation — 2026-10-22

Project base: `03bd9e6648adae0fa09c0934061917ea682732bb`, branch
`develop/rsi-memory-handbook`, plus the release-preparation changes. This page
records the pre-publication checks; use the pull request's checks for the final
published commit's GitHub CI result.

## Checks completed

| Environment | Actual check | Result |
| --- | --- | --- |
| ascend-910b2-host, Linux/aarch64, base Python 3.11.13 | Isolated temporary source copy with the CI race fix and memory snapshot utility; all four CI commands | 669 tests, 4 skipped, no failures; 46/46 import smoke; undefined-name and symbol checks passed |
| Same Linux copy | Repeated feedback-review/timeout cleanup tests | 40 passed |
| Fresh macOS environment, Python 3.11.14 | New venv, real editable installation of `.[dev]`, final code including task restore; all four CI commands | 671 tests, 12 platform/environment skips, no failures; 46/46 imports and both static checks passed |
| Same fresh installation | Public CannBench fork clone at `ba5d7f9`, documented machine-config generation, offline task restore, catalog and real `prepare Exp` | MCTS/Codex/host config parsed; original task hashes, 53 operators / 1,060 cases; workspace prepared |
| Same fresh installation | Independent subset config generation and batch `--dry-run` | 20 tasks × 2 explicit conditions planned; no model/device work |
| New ReMe workspace and plugin home | Snapshot verify/restore; service startup, native file scan and HTTP search | 3,571 payload files restored; 3,569 notes indexed into 5,071 chunks; restored Cummin notes retrieved |
| Official ReMe Codex plugin 0.2.8 | Real CLI installation; framework provisioning into a separate session home; actual plugin MCP search and empty-queue receipt | Passed, without model calls |
| Legacy controller JSONL (retired) | Historical `ExperienceIndex` / `RecallProvider` validation before the ReMe-only migration | 16 Cummin and 60 UnsortedSegmentSum records loaded at the time; this runtime path no longer exists |

ReMe validation used official source commit
`749c653f23bbe6791574dd8428fec6c49984574d` (package 0.4.1.13), FastMCP
3.4.8 and Codex CLI 0.162.1. Search used the documented BM25/link configuration.
The supplied Markdown bytes and original task lock were not rewritten.

The timeout test now accepts a process already reaped while `/proc/<pid>/stat`
is being read, as well as an unreaped zombie. A live descendant still fails the
assertion. This fixes the observed race while retaining cleanup enforcement
(INV-05). Frozen task and memory identities preserve provenance (INV-02);
memory and local timings do not change formal evaluator verdicts or rewards
(INV-01/03/06).

## Limits and checks for the receiving host

The final two task-snapshot regression tests ran on macOS. Linux CI validation
above preceded those additions; reference host SSH subsequently closed connections.
Its existing checkout, services and experiments were not changed. The fresh
ReMe service started here was stopped after its checks.

This preparation did not invoke a candidate model, compile a new candidate or
run formal NPU evaluation. It does not establish device compatibility,
Landlock enforcement on a new host, candidate correctness/performance, or an
exact replay of past model/search output (ENG-06/09). The reference NPU stack is
ascend-910b2-host / 910B2 / CANN 8.3.RC2 / torch and torch_npu 2.10.0; the independent
subset uses its own recorded requirements.

Use [Getting started](getting-started.md) to check your credentials, runtime,
device and isolation, then run the bounded first operator explicitly. Configure
[Skillbook](skillbook.md) (`memory.backend=skillbook`) for shared cross-run
experience. Keep generated operator sources and raw
traces, including failed candidates (INV-04).
