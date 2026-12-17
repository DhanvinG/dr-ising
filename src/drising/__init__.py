"""Spatial conditional-Ising modelling of two-year diabetic-retinopathy worsening."""
from __future__ import annotations

import os
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_protocol() -> dict:
    with open(PROJECT_ROOT / "configs" / "protocol.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def data_root() -> Path:
    """Folder holding raw/, interim/ and processed/.

    Set the DRISING_DATA environment variable, or put the path on the first
    line of configs/local_data_path.txt. It must be a short path on Windows.
    """
    env = os.environ.get("DRISING_DATA")
    if env:
        return Path(env)
    local = PROJECT_ROOT / "configs" / "local_data_path.txt"
    if local.exists():
        return Path(local.read_text(encoding="utf-8").strip().splitlines()[0])
    return PROJECT_ROOT / "data"
