"""Offline regression checks. No HTTP requests or experiment files are written."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd

import run
from targets import Feedback


def check_credit():
    uid = "r1_S11"
    train = run.references("default")[uid]
    card = run.read(run.O / "default" / f"{uid}.json")
    feedback = Feedback("default", train, card)
    archived = pd.read_csv(run.cr.O / "T1.csv")
    trace = pd.read_csv(run.cr.O / "T1_trace.csv")
    sample = archived[trace.uid == uid]
    assert len(sample) == 929
    primary = feedback.tables[0]
    assert list(primary.counts(train)) == [1579, 267, 106, 34, 26, 18]
    assert list(primary.counts(sample)) == [875, 54, 0, 0, 0, 0]
    assert feedback.plan(sample.head(0), 34)[0]["next_batch"] == [26, 5, 2, 1, 0, 0]
    plan = feedback.plan(sample.head(100), 34)
    assert plan[0]["accepted"] == [95, 5, 0, 0, 0, 0]
    assert plan[0]["next_batch"] == [18, 9, 4, 1, 1, 1]
    for table in plan:
        assert min(table["next_batch"]) >= 0 and sum(table["next_batch"]) == 34
    print("Credit r1_S11 after 100 archived rows:", plan[0])
    print("Payment comparison:", plan[2])


def check_recovery(folder):
    name = "default"
    uid = "r0_S5"
    train = run.references(name)[uid]
    row, _, _ = run.precision.parse(run.precision.D / f"default--{uid}--0003.json")[2][0]
    # Re-encode one accepted pilot row in the paired format for a simulated response.
    data = row.copy()
    suffixes = []
    for i in range(6, 22, 3):
        high, low = divmod(abs(row[i]), 100)
        data[i] = -high if row[i] < 0 else high
        suffixes.append(low)
    raw = [data, suffixes]
    assert run.validate(name, uid, raw) == ("accepted", run.decode(name, row))
    mock = {"id": "offline", "cost": 0, "content": json.dumps({"rows": [[], raw]})}
    with patch.object(run, "generate", return_value=mock) as submit:
        summary, _, _ = run.run_card(name, uid, train, folder, False, 1, 10)
        assert summary["accepted"] == 1
        saved = run.read(folder / uid / "status.json")
        assert saved["audit"] == {"format": 1, "accepted": 1}
        assert sum(saved["tables"][0]["accepted"]) == 1
        resumed, _, _ = run.run_card(name, uid, train, folder, False, 0, 10)
        assert resumed == summary and submit.call_count == 1
        assert pd.read_csv(folder / uid / "trace.csv")["index"].tolist() == [1]


if __name__ == "__main__":
    with TemporaryDirectory() as temp, patch("requests.post", side_effect=AssertionError("offline")):
        check_credit()
        check_recovery(Path(temp))
        for name, expected in [("adult", 421), ("default", 35), ("shoppers", 133)]:
            train = run.references(name)
            assert sum(map(len, train.values())) == len(run.ds[name].t)
            assert sum(run.quota[name].values()) == 10000
            total = 0
            for uid, ref in train.items():
                card = run.read(run.O / name / f"{uid}.json")
                pilot = pd.DataFrame(run.archived(name, uid))
                total += len(pilot)
                feedback = Feedback(name, ref, card)
                for batch in (1, 45 if name == "adult" else 34, 0):
                    plan = feedback.plan(pilot, batch)
                    for table in plan:
                        assert sum(table["accepted"]) == len(pilot)
                        assert min(table["next_batch"]) >= 0
                        assert sum(table["next_batch"]) == batch
                        assert np.isclose(sum(table["training_share"]), 1)
            assert total == expected
            print(name, len(train), "cards checked,", total, "pilot rows")
