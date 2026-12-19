# Tests

Tests are grouped by behavior and evaluation stack:

```text
unit/cannbench/       candidate feedback, formal evidence, runtime identity
unit/kernelbench/    LLM4AscendC subset, six-part format, suite configuration
unit/control_plane/  search, budgets, checkpoint recovery, role/workspace policies
unit/tool_services/  shared memory, cleanup and workspace permissions
support/             reusable fixtures and fake inputs; no test cases
integration/         subprocess/MCP, Linux isolation and opt-in NPU acceptance
fixtures/            fixed evidence which reproduces real regressions
```

Keep fixtures separate from test cases: never import a `test_*` module from
another test. Use a temporary workspace and explicit input configuration, restore
environment/cwd/patches, and close subprocess streams. No test should consume the
result of a previous test or modify the developer's machine config, task dataset,
operator artifacts or traces.

Prefer a few tests of public behavior and meaningful boundaries. Avoid tests
which freeze aliases, prompt wording, historical defaults or copies of production
logic. Recovery scenarios should retain their state/replay checks.

The fast suite requires only the agent environment (e.g. `uv pip install -e '.[dev]'`), never torch/torch_npu:

```bash
python3 -m unittest discover -s tests/unit -t . -p 'test_*.py' -q
python3 -m unittest discover -s tests -t . -p 'test_*.py' -q
```

The full command also executes bounded subprocess tests and skips unsupported
Linux/NPU tests. All tests validate themselves through exit status/assertions;
examining logs manually is not a test verdict. Unsupported environments skip with
an explicit reason. Linux isolation must also run on Linux, and NPU acceptance
must run on the deployed runtime after a runtime/harness change.

`integration/check_environment.py --help` documents explicit NPU checking.
Experiments do not import this code, require its receipt, or run its fixture at
startup/resume. Set `ASCEND_EXP_RUN_DEVICE_TESTS=1` plus the documented config,
operator and fixture environment variables to include real NPU acceptance in
unittest discovery. Keep fixture inputs outside model-readable roots.
