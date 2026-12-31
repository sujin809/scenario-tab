import json
from itertools import product

import pandas as pd
import pytest

from interaction import interaction


def parity(even, odd):
    return pd.DataFrame(
        [
            x
            for x in product(range(2), repeat=3)
            for _ in range(odd if sum(x) % 2 else even)
        ],
        columns=list("abc"),
    )


def test_parity_direction_and_bounds():
    train, reverse = parity(20, 5), parity(5, 20)
    r = interaction(train, train, train.columns)
    json.dumps(r, allow_nan=False)
    assert r["valid_bounds"] == [0, 25]
    assert r["train_effect"] == pytest.approx(-0.075)
    assert r["status"] == "tested" and r["p"] < 1e-7
    assert interaction(train, reverse, train.columns)["p"] > 0.9999


def test_exact_tail_and_null():
    train = parity(0, 2)
    # Possible 111 counts 0, 1, 2 have relative masses 1, 16, 1.
    assert interaction(train, train, train.columns)["p"] == pytest.approx(1 / 18)
    null = parity(1, 1)
    assert interaction(train, null, train.columns)["p"] == pytest.approx(17 / 18)
    assert interaction(null, train, train.columns)["status"] == "inconclusive"


def test_no_variation_or_no_rows():
    train = parity(2, 0)
    for valid in [train.iloc[:0], train.assign(b=1), train.assign(c=train.a)]:
        r = interaction(train, valid, train.columns)
        assert r["status"] == "inconclusive" and r["p"] == 1
    assert interaction(train.assign(a=None), train, train.columns)["p"] == 1
    assert interaction(train, train, ["a", "b", "b"])["p"] == 1


def test_split_frozen_and_missing_excluded():
    train = parity(10, 2)
    train["c"] = train.c.map({0: "a", 1: "b"})
    valid = train.copy()
    valid.loc[0, "c"] = None
    valid.loc[1:4, "a"] = 100
    r = interaction(train, valid, train.columns)
    assert r["splits"]["c"]["value"] == "a"
    assert r["splits"]["a"]["value"] == 0.5
    assert sum(r["valid_counts"]) == len(train) - 1
