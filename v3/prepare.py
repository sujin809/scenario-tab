"""Fetch the UCI CSV snapshots described in DATA.md and prepare benchmark tables."""

import argparse
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parent / "data"
SOURCES = {
    "adult": (2, "26b38f8623766396e2ba0d1a235a283db8ed993cc32bf32fc8aab09708c3bdf2"),
    "bank": (222, "94a5cb4b7d461dab12f7f6123723054911fbdd28d84a2c4ec92378af019be686"),
    "credit": (350, "45bcf4df62ff2e237a74eb155cabfb4bbbc171219a0637daef44fdad07503dd0"),
}


def split(
    frame: pd.DataFrame, seed: int
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Shuffle independent row positions once. Reserve a fifth for each holdout."""
    holdout = len(frame) // 5
    if not holdout:
        raise ValueError("A 60/20/20 split requires at least five rows.")
    order = np.random.default_rng(seed).permutation(len(frame))
    train, valid, test = np.split(
        order, [len(frame) - 2 * holdout, len(frame) - holdout]
    )
    return (
        frame.iloc[train].reset_index(drop=True),
        frame.iloc[valid].reset_index(drop=True),
        frame.iloc[test].reset_index(drop=True),
    )


def normalize(name: str, raw: bytes) -> pd.DataFrame:
    df = pd.read_csv(BytesIO(raw), na_values=["?"])
    if name == "adult":
        df["income"] = df["income"].str.removesuffix(".")
    elif name == "bank":
        df.rename(columns={"day_of_week": "day_of_month"}, inplace=True)
    elif name == "credit":
        df = df.drop(columns="ID")
        months = ("sep", "aug", "jul", "jun", "may", "apr")
        labels = ["limit_bal", "sex", "education", "marriage", "age"]
        for prefix in ("repay_status", "bill", "payment"):
            labels.extend(f"{prefix}_{month}" for month in months)
        df.rename(
            columns={f"X{i}": label for i, label in enumerate(labels, 1)}
            | {"Y": "default_next_month"},
            inplace=True,
        )
        # Preserve categorical codes when reloaded by a standard CSV reader.
        for col in labels[1:4] + labels[5:11] + ["default_next_month"]:
            df[col] = "code_" + df[col].astype(str)
    else:
        raise ValueError(f"Unknown dataset {name}")
    return df


def fetch(name: str) -> Path:
    dataset_id, digest = SOURCES[name]
    url = f"https://archive.ics.uci.edu/static/public/{dataset_id}/data.csv"
    with urlopen(url, timeout=60) as response:
        raw = response.read()
    if sha256(raw).hexdigest() != digest:
        raise ValueError(f"Unexpected UCI snapshot. Check {url} before updating pin.")
    frame = normalize(name, raw)
    DATA.mkdir(exist_ok=True)
    path = DATA / f"{name}.csv"
    frame.to_csv(path, index=False, lineterminator="\n")
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", nargs="*", help="adult bank credit (default all)")
    args = parser.parse_args()
    for name in args.datasets or SOURCES:
        if name not in SOURCES:
            parser.error(f"Unknown dataset {name}")
        print(fetch(name))
