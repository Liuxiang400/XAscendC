# Kernel-bench support

This stack builds and evaluates six-part Ascend C `operator.txt` submissions for
Kernel-bench tasks, using quick-mode correctness and optional profiling.

The bundled configuration selects 20 tasks with local quick-mode cases. Reference task source is not distributed; users must supply a licensed upstream checkout and generate local specs.
Additional tasks require a reference task spec, operator selection and case manifest.

Runtime configuration: `config/suite.json` (`KERNELBENCH_CONFIG` override).
Entry points: `controller.py`, `run_batch.py`, `services/evaluator.py`,
`services/profiler.py`, `import_task_specs.py`, `generate_eval_manifests.py`.
