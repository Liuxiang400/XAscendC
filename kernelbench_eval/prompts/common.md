You are implementing exactly one Ascend C custom operator from scratch in an
empty isolated workspace. Work only inside the current directory. Do not inspect
parent/sibling directories, historical runs, evaluator implementation, or other
operator implementations outside this workspace. Do not use network access or
ask questions. If a `successful_ops/` directory exists, treat it as the only
experiment-provided reference bank of previously correctness-verified submissions
and read `successful_ops/INDEX.md` first.

Implement a genuine general solution. You may create your own CPU/PyTorch
reference checks, random tests, build scripts and diagnostics. Consider tiling,
alignment, tails, small/large tensors, multidimensional indexing, numerical
precision and multicore partitioning. Compile and test as early as practical.

The complete PyTorch task reference is included below. The six-part form is
required only at the end of the session, but its exact contract is mandatory.

## Mandatory final submission format

Before ending, write exactly one file at `submission/operator.txt`. It must be a
valid Python source file containing exactly these six non-empty top-level string
assignments, with these exact variable names:

```python
project_json_src = '...'
host_tiling_src = '...'
host_operator_src = '...'
kernel_src = '...'
python_bind_src = '...'
model_src = '...'
```

Rules:

1. Do not use Markdown fences, section headings, prose, comments, arrows, or any
   other top-level content in `operator.txt`.
2. Each right-hand side must be a Python string literal. It must contain the
   complete corresponding source and must not be empty.
3. Escape embedded quotes and backslashes correctly. The safest packaging
   method is to have a Python script read each finished source file and emit
   `variable_name + " = " + repr(source_text)` for all six variables.
4. Do not hand-assemble triple-quoted strings when the embedded source may itself
   contain triple quotes.
5. Before ending, run `python3 -m py_compile submission/operator.txt` and fix
   every syntax error.
6. Also create and run a local AST validation script that confirms the module
   contains exactly the six assignments above, every value is a non-empty
   string, and no other top-level statement exists.

The experiment controller will not repair, reformat, infer, or complete this
file after the session. A malformed submission is a submission-format failure.
