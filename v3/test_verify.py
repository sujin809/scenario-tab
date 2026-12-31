"""Statistical endpoints and split isolation, without network access."""
import json
from itertools import product
import pandas as pd
import pytest
from interaction import interaction
from measure import evidence, shape
from verify import audit, check_rule


def parity4(even, odd):
    return pd.DataFrame(
        [
            bits
            for bits in product(range(2), repeat=4)
            for _ in range(odd if sum(bits) % 2 else even)
        ],
        columns=list("abcd"),
    )


def test_four_way_fiber():
    t = parity4(2, 0)
    # The 1111 count has mass 1:256:1 for 0,1,2 conditioned on all triples.
    p = interaction(t, t, list("abcd"))
    assert p["p"] == pytest.approx(1 / 258)
    assert p["valid_bounds"] == [0, 2]
    assert p["train_effect"] == pytest.approx(1 / 16)
    assert interaction(t, parity4(0, 2), list("abcd"))["p"] == pytest.approx(1.0)
    assert interaction(t, t, ["a", "b", "c"])["status"] == "inconclusive"


def test_four_way_does_not_leak_into_standard_metrics():
    t = parity4(20, 5)
    r = dict(role="D", kind="interaction", cols=list("abcd"))
    assert evidence(t, r)["signal"]
    rows = audit(t, t, {k: dict(name=k) for k in t}, [r, r])
    assert [row["unique_four"] for row in rows] == [True, False]
    assert all(
        not z["standard_distinct"] and not z["selected"] and not z["unique_h"]
        for z in rows
    )
    assert rows[0]["role_support"]
    json.dumps(rows, allow_nan=False)


def test_fd_minimality_and_unseen_keys():
    t = pd.DataFrame(
        dict(a=[0, 1, 1, 0] * 50, b=[0, 0, 1, 1] * 50, c=[0, 1, 0, 1] * 50)
    )
    r = dict(role="C", kind="fd", cols=list("abc"))
    assert evidence(t, r)["signal"]
    result = check_rule(t, t, r)
    assert result["observed_exact"] and result["removable_keys"] == []
    altered = t.assign(c=3)
    assert check_rule(t, altered, r)["valid"]["unseen"] == len(t)
    assert not check_rule(t, altered, r)["observed_exact"]
    redundant = t.assign(a=t.b)
    assert check_rule(redundant, redundant, r)["removable_keys"] == ["c"]
    assert not audit(redundant, redundant, {k: dict(name=k) for k in t}, [r])[0][
        "role_support"
    ]


def test_rule_diagnostics():
    t = pd.DataFrame(dict(a=[2, 3] * 50, b=[1, 1] * 50, c=[1, 2] * 50))
    r = dict(role="C", kind="sum", cols=list("abc"))
    assert check_rule(t, t, r)["observed_exact"]
    assert check_rule(t, t.assign(a=3), r)["valid"]["violations"] == 50
    logic = dict(role="C", kind="missing_implies", cols=list("ab"))
    assert not evidence(t, logic)["executed"]
    assert check_rule(t, t.assign(b=None), logic)["valid"]["violations"] == len(t)
    assert evidence(t, dict(role="C", kind="le", cols=list("ba")))["signal"]


def test_shape_freezes_threshold_and_tail():
    t = pd.DataFrame(dict(a=[1, 4] * 100, b=["x", "y"] * 100))
    r = dict(role="D", kind="shape", cols=list("ab"))
    s = shape(t, t, r)
    assert s["target_le"] == 1 and s["p"] < 1e-20
    reverse = shape(t, t.assign(a=[4, 1] * 100), r)
    assert reverse["p"] > 0.999 and reverse["target_le"] == s["target_le"]
    assert shape(t, t.head(20), r)["status"] == "inconclusive"
    assert evidence(t, r)["signal"]
    json.dumps(s, allow_nan=False)
