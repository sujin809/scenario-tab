"""Overlap by original row position. No predictions, synthetic rows or IDs are exported."""
from pathlib import Path
import os
import numpy as np
import pandas as pd
from tables import raw


def audit():
    credit = raw("Credit")
    # 12/21 pipeline: seed 0, 80% candidates, then remove the upper age range.
    # Apply to the same row order as the current leave-one-group-out benchmark.
    idx = np.random.default_rng(0).permutation(len(credit))[:round(.8 * len(credit))]
    age = credit.AGE.to_numpy()
    cutoff = int(credit.AGE.iloc[idx].quantile(.9, interpolation="lower"))
    old = np.zeros(len(credit), dtype=bool)
    old[idx] = age[idx] <= cutoff
    labels = np.load(Path(os.environ["REF"]) / "Credit/labels1227.npy")
    new = labels != 0
    actual = pd.read_pickle(Path(os.environ["SRC"]) / "Credit/train0.pkl")
    pd.testing.assert_frame_equal(credit.loc[new].reset_index(drop=True), actual, check_exact=True)
    assert cutoff == 49 and old.sum() == 21847 and new.sum() == 24066
    row = dict(total=len(credit), old_train=old.sum(), old_max_age=cutoff,
               current_train=new.sum(), both=(old & new).sum(),
               only_old=(old & ~new).sum(), only_current=(new & ~old).sum(),
               neither=(~old & ~new).sum(), current_above_cutoff=(new & (age > cutoff)).sum())
    pd.DataFrame([row]).to_csv(Path(__file__).with_name("credit_split.csv"), index=False)


if __name__ == "__main__":
    audit()
