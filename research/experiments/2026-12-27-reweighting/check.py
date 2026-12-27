"""Compare reweighting controls using aggregate, binary three-way tables only."""

import argparse
import csv
from itertools import combinations, permutations, product
from pathlib import Path
import sys

import numpy as np


HERE = Path(__file__).resolve().parent
DATASETS = ("Credit", "Adult", "Shoppers")
CELLS = ["".join(map(str, key)) for key in product(range(2), repeat=3)]
LABELS = {
    "Credit": ("4월 연체", "5월 연체", "6월 연체"),
    "Adult": ("자영업", "학사", "전문직"),
    "Shoppers": ("주말 방문", "재방문", "정보 페이지 열람"),
}


def tabulate(*columns):
    x = np.column_stack(columns)
    if x.dtype != bool or x.shape[1] != 3:
        raise ValueError("Expected three binary variables.")
    return np.bincount(x @ np.array([4, 2, 1]), minlength=8).reshape((2, 2, 2))


def raw_counts(args):
    import pandas as pd

    credit = pd.read_excel(args.credit, header=1, engine="calamine",
                           usecols=["PAY_6", "PAY_5", "PAY_4"])
    # Archived split where the group with repeated delinquency is hidden.
    hidden = np.load(args.cluster, allow_pickle=False) == 3
    if len(credit) != len(hidden) or hidden.sum() != 4417:
        raise ValueError("Expected the original Credit split.")
    credit = credit.loc[~hidden]
    adult = pd.read_csv(args.adult, header=None, usecols=[1, 3, 6],
                        skipinitialspace=True, na_values=["?"]).dropna()
    shops = pd.read_csv(args.shoppers, usecols=["Weekend", "VisitorType", "Informational"])
    if credit.isna().any().any() or shops.isna().any().any():
        raise ValueError("Unexpected missing data.")
    return {
        "Credit": tabulate(credit.PAY_6 > 0, credit.PAY_5 > 0, credit.PAY_4 > 0),
        "Adult": tabulate(adult[1].isin(["Self-emp-inc", "Self-emp-not-inc"]),
                          adult[3] == "Bachelors", adult[6] == "Prof-specialty"),
        "Shoppers": tabulate(shops.Weekend, shops.VisitorType == "Returning_Visitor",
                             shops.Informational > 0),
    }


def read_counts():
    with (HERE / "counts.csv").open(encoding="utf-8") as source:
        return {row["dataset"]: np.array([int(row[c]) for c in CELLS]).reshape(2, 2, 2)
                for row in csv.DictReader(source)}


def project(p, q, order):
    """KL projection onto the order-bounded log-density-ratio family via IPF."""
    if (p <= 0).any() or (q <= 0).any() or p.shape != q.shape:
        raise ValueError("This demonstration requires positive tables with common support.")
    axes = list(combinations(range(p.ndim), p.ndim - order))
    goals = [q.sum(axis=a, keepdims=True) for a in axes]
    fitted = p.copy()
    for _ in range(10000):
        for a, target in zip(axes, goals):
            fitted *= target / fitted.sum(axis=a, keepdims=True)
        err = max(np.max(abs(fitted.sum(axis=a, keepdims=True) - t))
                  for a, t in zip(axes, goals))
        if err < 1e-14:  # Numerical convergence only.
            return fitted
    raise ArithmeticError("IPF did not converge.")


def tv(p, q):
    return 0.5 * np.abs(p - q).sum()


def controls(tables):
    for name in DATASETS:
        table = tables[name]
        p = table / table.sum()
        for size in (1, 2, 3):
            # Each intervention only changes the sampling weight of old cells.
            selected = np.indices(p.shape)[:size].all(axis=0)
            q = p * np.where(selected, 3, 1)
            q /= q.sum()
            # Match the probability of meeting the actual sampling condition.
            replay = p * np.where(selected, q[selected].sum() / p[selected].sum(),
                                  q[~selected].sum() / p[~selected].sum())
            np.testing.assert_allclose(replay, q, atol=1e-12, rtol=0)
            errors = []
            for order in (1, 2, 3):
                r = project(p, q, order)
                if order >= size:
                    np.testing.assert_allclose(r, q, atol=1e-12, rtol=0)
                elif tv(r, q) <= 1e-12:
                    raise AssertionError("Missing a known interaction.")
                # Reversing the roles of the three indicators must not change the fit.
                for axes in permutations(range(p.ndim)):
                    alt = project(p.transpose(axes), q.transpose(axes), order)
                    np.testing.assert_allclose(alt, r.transpose(axes), atol=1e-12, rtol=0)
                errors.append(float(np.sum(q * np.log(q / r))))
            if np.any(np.diff(errors) > 1e-12):
                raise AssertionError("KL cannot increase with nested control families.")
            yield [name, int(table.sum()), " + ".join(LABELS[name][:size]),
                   int(table[selected].sum()), int(table[1, 1].sum()), int(table[1, 1, 1]),
                   f"{100 * p[1, 1, 1] / p[1, 1].sum():.6f}",
                   f"{100 * q[1, 1, 1] / q[1, 1].sum():.6f}",
                   *[f"{max(0., loss):.9f}" for loss in errors],
                   f"{100 * tv(replay, q):.6f}"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("credit", "cluster", "adult", "shoppers"):
        parser.add_argument("--" + arg, type=Path)
    args = parser.parse_args()
    writer = csv.writer(sys.stdout, lineterminator="\n")
    if any(vars(args).values()):
        if not all(vars(args).values()):
            parser.error("Use all four paths to rebuild counts, or none to use counts.csv.")
        writer.writerow(["dataset", *CELLS])
        for dataset, table in raw_counts(args).items():
            writer.writerow([dataset, *table.flatten()])
    else:
        writer.writerow(["자료", "전체 행 수", "가중치 3배 대상", "해당 원본 수",
                         "앞의 두 조건 해당 원본 수", "세 조건 해당 원본 수",
                         "앞 두 조건에서 셋째 비율 원본(%)", "앞 두 조건에서 셋째 비율 조정 후(%)",
                         "개별 비율 보정 후 KL", "모든 두 변수 보정 후 KL",
                         "세 변수 보정 후 KL", "실제 선택 조건 보정 후 TV(%)"])
        writer.writerows(controls(read_counts()))


if __name__ == "__main__":
    main()
