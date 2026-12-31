import numpy as np
import pandas as pd
from planner import Planner, candidates, ARMS
from profile_map import build
from run import discover

INV: dict = {"rules": [], "groups": []}


def frame():
    t = pd.DataFrame(
        np.random.default_rng(17).integers(0, 2, (1300, 9)),
        columns=[f"x{i}" for i in range(9)],
    )
    return t, {k: dict(name=k, type="numeric", distinct=2, missing=0) for k in t}


def test_priority_and_expansion():
    t, s = frame()
    m = build(t)
    m["x0"]["x1"]["dep"] = 1.0
    m["x1"]["x0"]["dep"] = 1.0
    for arm in ["combined", "statistics"]:
        p = Planner(s, m, INV, 0, arm)
        p.exposure["x0"] = 2
        task = p.choose()
        assert ("x0" in task["cols"]) == (arm == "statistics")
    p = Planner(s, m, INV, 0, "semantic")
    p.expansion["x3"] = 1
    task = p.extend(["x1", "x2"], [])
    assert "x3" not in task["options"]
    assert "x0" in task["options"]


def test_direct_and_recursive():
    t, s = frame()
    p = Planner(s, build(t), INV, 1, "combined")

    def log(cols, signal, kind):
        task = p.task(kind, cols, "pair" if kind == "raw" else "guided", [])
        p.record(
            dict(
                task,
                step=len(p.log),
                evidence=dict(signal=signal, executed=True, train_contrast=0.1),
            )
        )

    log(["x1", "x2"], False, "raw")
    assert len(p.choose()["cols"]) == 3
    log(["x2", "x4", "x5"], True, "interaction")
    q = p.choose()
    assert q["parents"] == [1] and len(q["cols"]) == 4
    assert p.memory(q)[0]["step"] == 1


def test_fd_and_exception():
    t, s = frame()
    t["x1"] = t.x0
    m = build(t)
    assert ("fd", ["x1", "x0"]) in candidates(s, m, INV)
    p = Planner(s, m, INV, 2, "coverage")
    task = p.choose()
    assert task["kind"] == "fd"
    p.record(
        dict(task, step=0, evidence=dict(signal=True, executed=True, violations=0))
    )
    assert len(p.alias) == 1
    assert not set(p.choose()["cols"]) & p.alias.keys()
    q = p.task("fd", ["x2", "x3"], "constraint", [])
    p.record(dict(q, step=1, evidence=dict(signal=False, executed=True, violations=10)))
    assert len(p.constraints[0][1]) == 3 and p.pending[-1]["step"] == 1


def test_no_holdout_or_network(tmp_path):
    def agent(path, schema, task, memory):
        return dict(reason="test", extra=next(iter(task["options"]), None)), {}

    t, s = frame()
    for arm in ARMS:
        plan = discover(t, s, build(t), INV, 0, arm, 12, tmp_path, agent)
        assert len(plan.log) == 12
        assert len(plan.seen) == sum(len(r["cols"]) > 2 for r in plan.log)
        assert all(all(i < r["step"] for i in r["parents"]) for r in plan.log)

