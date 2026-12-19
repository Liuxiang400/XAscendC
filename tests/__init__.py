"""Test bootstrap selects version-controlled defaults without writing machine config."""

import os
from pathlib import Path

os.environ.setdefault(
    "ASCEND_EXP_CONFIG",
    str(
        Path(__file__).resolve().parents[1]
        / "control_plane/config/experiment.json.example"
    ),
)
