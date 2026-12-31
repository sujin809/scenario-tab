import numpy as np
import pandas as pd

from common import contrast, evaluate_one, holm, summarize


def test_family_counts_unusable_and_repeated_slots():
    assert np.allclose(holm([0.02, 0.001, 1, 0.018]), [0.054, 0.004, 1, 0.054])
    good = dict(status="supported", train_diff=1, valid_diff=1, key="a", p=0.001)
    slots = [good, good, dict(good, key="b", p=0.002)]
    scores = summarize(slots + [dict(status="format")] * 27)
    assert scores[0]["adjusted"] == 0.03
    assert [r["replicated"] for r in scores[:3]] == [True, True, False]
    assert [r["distinct"] for r in scores[:3]] == [True, False, False]
    assert all(r["adjusted"] == 1 and not r["executable"] for r in scores[3:])
    assert "adjusted" not in good


def test_unusable_family_and_focus():
    assert not any(r["replicated"] for r in summarize([dict(status="expression")] * 30))
    train = pd.DataFrame(dict(x0=[0, 1] * 100, x1=["a", "b"] * 100))
    p = dict(target="x1", expr="x0")
    assert evaluate_one(train, train, p, ("x0", "x1"))["status"] == "focus"
    assert evaluate_one(train, train, dict(p, expr="x0.tolist()"), None)["status"] == "expression"
    short = evaluate_one(train, train.head(20), p, None)
    assert short["status"] == "small_group" and summarize([short])[0]["executable"]
    reversed_valid = train.assign(x1=train.x1[::-1].reset_index(drop=True))
    assert evaluate_one(train, reversed_valid, p, None)["p"] > 0.99
    assert evaluate_one(train, train, p, None)["p"] < 0.001


def test_contrast_fixed_by_train():
    a = pd.Series(range(300))
    b = pd.Series(range(50))
    y = (a > 100).astype(str)
    m, z, k = contrast(a, b, y, b.astype(str))
    u, v, h = contrast(a, b + 900, y, b.astype(str)[::-1])
    assert h == k
    assert np.array_equal(m[:300], u[:300]) and np.array_equal(z[:300], v[:300])
