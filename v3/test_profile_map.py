import json

import numpy as np
import pandas as pd
import pytest

from profile_map import build


def test_directed_fd_and_modal_counts():
    # x1 -> x0, but each x0 permits two distinct x1 values.
    t = pd.DataFrame(
        dict(x0=["a", "a", "b", "b"] * 2, x1=list("pqrs") * 2, x2=range(8))
    )
    m = build(t)
    assert "x0" not in m["x0"]
    assert m["x0"]["x1"]["fd"] == pytest.approx(1)
    assert m["x1"]["x0"]["fd"] == pytest.approx(0.5)
    assert m["x0"]["x1"]["dep"] == pytest.approx(2 / 3)
    assert m["x1"]["x0"]["violations"] == 4
    assert m["x0"]["x1"]["violations"] == 0
    assert m["x0"]["x2"]["fd"] == m["x0"]["x2"]["repeat"] == 0
    assert m["x2"]["x0"]["le_support"] == 0
    assert json.loads(json.dumps(m, allow_nan=False)) == build(t)


def test_missing_and_order():
    t = pd.DataFrame(dict(x0=[1, 2, None, 2], x1=[1, 1, None, 2], x2=[None] * 4))
    m = build(t)
    z = m["x0"]["x1"]
    assert z["missing_dep"] == pytest.approx(1)
    assert z["le_support"] == 3 and z["le_rate"] == pytest.approx(2 / 3)
    assert z["repeat"] == 0.5 and z["violations"] == 1
    assert m["x1"]["x0"]["le_rate"] == 1
    assert m["x2"]["x1"]["fd"] == m["x2"]["x1"]["dep"] == 0
    assert m["x0"]["x2"]["violations"] == 2
    json.dumps(m, allow_nan=False)


def test_binned_nmi_raw_fd_and_independence():
    x = np.arange(5000)
    m = build(pd.DataFrame(dict(x0=x, x1=x, x2=x % 2, x3=(x // 2) % 2)))
    assert m["x0"]["x1"]["dep"] == pytest.approx(1)
    assert m["x2"]["x3"]["dep"] == pytest.approx(0)
    assert m["x0"]["x2"]["fd"] == pytest.approx(np.log(2) / np.log(len(x)))
    assert m["x0"]["x2"]["violations"] == len(x) - 2
