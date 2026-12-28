"""Post-hoc comparison of the two published samples for each training table."""
import os
from pathlib import Path

import pandas as pd

RESULTS = Path(__file__).resolve().parent / "results"


def compare(one, two):
    """Count values shared across types, irrespective of the number of copies."""
    assert one.columns.is_unique and two.columns.is_unique and set(one) == set(two)
    assert not one.isna().any().any() and not two.isna().any().any()
    left = pd.MultiIndex.from_frame(one)
    right = pd.MultiIndex.from_frame(two[one.columns])
    return dict(columns=len(one.columns), per_type=len(one),
                common_distinct=len(left.intersection(right)),
                type1_matching_rows=int(left.isin(right).sum()),
                type2_matching_rows=int(right.isin(left).sum()))


def audit(data):
    for source in ("regions", "examples"):
        for row in pd.read_csv(RESULTS / f"{source}.csv").itertuples():
            rank = getattr(row, "mask_rank", 0)
            folder = data / row.dataset / f"fold{row.fold}" / str(rank)

            def draws(name):
                return pd.concat([pd.read_pickle(folder / f"{name}_{seed}.pkl")
                                  for seed in (101, 202, 303)], ignore_index=True)

            two = draws("scenario")
            if source == "examples":
                one = pd.read_pickle(folder / "base.pkl")
                extra = pd.read_pickle(folder / "scenario_404.pkl").iloc[:1000]
                two = pd.concat([two, extra], ignore_index=True)
                assert len(one) == len(two) == row.per_type == 10000
            else:
                one = draws("ordinary")
                assert len(one) == len(two) == 9000
            yield dict(task=getattr(row, "task", "대표 Shared UMAP"), dataset=row.dataset,
                       fold=row.fold, mask_rank=rank, group=row.group,
                       condition=getattr(row, "condition", ""), **compare(one, two))


if __name__ == "__main__":
    result = pd.DataFrame(audit(Path(os.environ["NEXT"]) / "data"))
    assert not result.duplicated(["task", "dataset", "fold", "mask_rank"]).any()
    result.to_csv(RESULTS / "row_overlap.csv", index=False)
