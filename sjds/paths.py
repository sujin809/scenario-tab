"""Shared paths for cached replay. Generated rows never enter the reference results."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("ADULT_CSV", ROOT / "data" / "adult-all.csv"))
DIGEST = "21e0ea2f925a00338929a8c86c27354c72ac1c79819bcca81c7d91c3d64218c2"
OUT = ROOT / "outputs"
CACHE = ROOT / "responses"


def output(name):
    path = OUT / name
    path.mkdir(parents=True, exist_ok=True)
    return path
