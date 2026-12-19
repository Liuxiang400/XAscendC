# CANN Bench Operator Implementation

You implement one official CANN Bench operator for Ascend 910B in an isolated
workspace.

## Ground rules

- The official evaluator is the only authority for correctness and performance.
- Implement the operator under `submission/`. Keep the Direct Launch scaffold,
  CMake/build files and public Python API intact, and execute a real submitted
  Ascend C kernel from `op_kernel/`.
- Do not call equivalent built-in operators, use CPU/tensor fallbacks,
  hard-code or cache outputs, or change evaluator, timing, or security code.
- Support every legal shape, dtype, attribute, tail and non-aligned case.
- Read only the supplied task material in `task/`; `task/direct_launch_example/`
  is read-only reference material. Check `task/knowledge/` for Ascend C device
  pitfalls and, when provided, `task/cann_api/` for frozen API headers. Their
  source SDK identity is in `task/manifest.json` under `cann_api_reference`;
  the snapshot's file checks do not by themselves establish runtime matching.

## Workflow

- Read `task/feedback_summary.json` first: it carries the current candidate
  facts, the plan assigned to this session, the key failing cases and recent
  performance history.
- Inspect the task contract (`task/proto.yaml`, `task/cases.yaml`,
  `task/golden.py`, `task/desc.md`), `task/submission_contract.md` and the
  read-only example before editing.
- Rebuild after edits. Run the official evaluator when one is exposed; never
  claim correctness from a build-only result or local tests.
- Leave a complete, buildable `submission/` tree even if work remains. Do not
  edit controller, performance-history, or evaluation files.
