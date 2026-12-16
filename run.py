"""Run the fixed 1216 protocol from the repository root."""

import argparse
import subprocess
import sys
from pathlib import Path

STAGES = {
    "adult": ["common12", "final", "run", "summary", "check", "evaluate"],
    "credit": ["run", "check", "audit"],
}
PLOTS = {"adult": ["project", "plot"], "credit": ["project"]}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=STAGES)
    parser.add_argument(
        "--umap", action="store_true", help="Also plot the three generated populations"
    )
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    if args.dataset == "credit" and not (root / "data/default.xls").is_file():
        parser.error("Place the UCI Credit workbook at data/default.xls (see README).")
    for stage in STAGES[args.dataset] + (PLOTS[args.dataset] if args.umap else []):
        subprocess.run(
            [sys.executable, "-m", f"{args.dataset}.{stage}"], cwd=root, check=True
        )
