"""Reusable smoke repair fixtures."""

import shutil


from cannbench_adapter.packaging import source_hash


def report(statuses):
    return {
        "result_stage": "correctness",
        "operators": [
            {
                "operator": "Op",
                "cases": [
                    {
                        "case_id": i,
                        "status": s,
                        "accuracy": {
                            "output_results": [
                                {
                                    "name": "values",
                                    "mismatch_count": 0 if s == "success" else 100,
                                }
                            ]
                        },
                    }
                    for i, s in enumerate(statuses, 1)
                ],
            }
        ],
    }


class JobRunner:
    def cached_smoke(self, selected):
        return None

    def __init__(self, workspace):
        self.workspace = workspace
        (workspace / "submission").mkdir()
        (workspace / "submission/source.cpp").write_text("immutable input")
        self.command_timeout = 60

    @property
    def source_digest(self):
        return source_hash(self.workspace / "submission")

    def _select_cases(self, requested):
        return requested or [1]

    def case_plan(self):
        return {"default_case_ids": [1]}

    def _snapshot(self, root):
        shutil.copytree(self.workspace / "submission", root / "submission")
        return root / "submission"
