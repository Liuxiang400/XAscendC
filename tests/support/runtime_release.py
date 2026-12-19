import subprocess
import sys
from pathlib import Path


def environment(base):
    base = Path(base)
    venv = base / "venv"
    subprocess.run(
        [sys.executable, "-m", "venv", "--without-pip", str(venv)],
        check=True,
        capture_output=True,
    )
    harness = base / "harness"
    for name in (
        "VERSION",
        "tasks/metadata/VERSION",
        "src/kernel_eval/__init__.py",
        "scripts/run_evaluation.sh",
    ):
        path = harness / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("1.0" if name.endswith("VERSION") else "")
    return venv, harness
