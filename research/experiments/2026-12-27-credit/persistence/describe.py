"""Post-hoc aggregate check of delinquency persistence in the saved Credit study."""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
REPO = STUDY.parents[2]
sys.path[:0] = [str(STUDY / "replay"), str(REPO), str(REPO / "sjds_cluster")]

from design import measurements
from sjds.common import load_meta, load_table


# In the archived partition, the held-out group with repeated late status.
FOLD = 3
COUNTS = ["late", "low", "unpaid"]


def histories(frame):
    states, bands, transitions = measurements(frame)
    late = states["late"]
    # April-August status/bill counts, May-August payment count.
    consecutive = (late[:, :-2] & late[:, 1:-1] & late[:, 2:]).any(axis=1)
    counts = pd.DataFrame({
        "late": late.sum(axis=1),
        "low": bands["low"].sum(axis=1),
        "unpaid": transitions["zero_pay"].sum(axis=1),
        "consecutive": consecutive,
    })
    return counts.query("late >= 3 and low >= 3 and unpaid >= 2")


def describe(label, seed, n, data, reference, focus):
    # Standardise only under observed overlap. Empty empirical cells are unknown.
    observed = data.groupby(COUNTS)["consecutive"].agg(["size", "sum"])
    shared = observed.join(reference.rename("rate"), how="inner")
    common_n = int(shared["size"].sum())
    if not common_n or focus not in observed.index:
        raise ValueError("The saved comparison cell is missing. Check the split and input files.")
    rate = shared["sum"].sum() / common_n
    expected = shared["size"].dot(shared["rate"]) / common_n
    return {
        "자료": label,
        "반복": seed,
        "전체 행": n,
        "시나리오 조건 충족": len(data),
        "훈련표에서 같은 횟수 조합이 관측된 행": common_n,
        "공통 범위에서 3개월 이상 연속 연체": int(shared["sum"].sum()),
        "공통 범위 연속 연체율(%)": round(rate * 100, 4),
        "횟수 구성만 맞춘 훈련표 기대율(%)": round(expected * 100, 4),
        "3회 연체·5회 저사용·2회 무납부": int(observed.at[focus, "size"]),
        "그중 3개월 연속 연체": int(observed.at[focus, "sum"]),
        "시나리오 조건 충족 중 5개월 모두 연체": int((data.late == 5).sum()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="UCI Credit .xls")
    parser.add_argument("--replay", type=Path, default=STUDY / "replay")
    args = parser.parse_args()
    run = args.replay
    cfg = json.loads((run / "scenario.json").read_text())
    reply = json.loads((run / "plans" / f"{FOLD}_output.json").read_text())
    plan = json.loads(reply["choices"][0]["message"]["content"])["proposals"][0]
    assert (plan["state"], plan["band"], plan["transition"]) == ("late", "low", "zero_pay")
    raw = load_table(args.data, load_meta("default"))
    held = np.load(run / "hidden" / "cluster.npy") == FOLD
    assert len(raw) == len(held) == 30000 and held.sum() == 4417
    train = histories(raw.loc[~held])
    reference = train.groupby(COUNTS)["consecutive"].mean()
    focus = train.groupby(COUNTS).size().idxmax()
    assert focus == (3, 5, 2) and len(train) == 107
    rows = [describe("실제 학습 고객", "원본", int((~held).sum()), train, reference, focus)]
    audit = pd.read_csv(STUDY / "replay" / "results" / "adherence.csv")
    logged = audit[(audit.group == FOLD) & (audit.arm == "p1")].set_index("seed")
    for label, arm, column in [("기존 분포 재현", "type1", "base_match"),
                               ("사전 1순위 가설 반영", "p1", "selected_match")]:
        records = []
        for seed in cfg["seeds"]:
            sample = pd.read_csv(run / "gen" / f"{FOLD}_{seed}_{arm}.csv")
            events = histories(sample)
            assert len(sample) == cfg["budget"] and len(events) == logged.at[seed, column]
            records.append(events)
            rows.append(describe(label, seed, len(sample), events, reference, focus))
        rows.append(describe(label, "합계", len(records) * cfg["budget"],
                             pd.concat(records, ignore_index=True), reference, focus))
    test = histories(raw.loc[held])
    assert len(test) == 257
    rows.append(describe("가린 실제 고객", "원본", int(held.sum()), test, reference, focus))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
