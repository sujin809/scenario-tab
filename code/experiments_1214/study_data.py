"""실험 D의 조건만 읽어 Adult 학습 분할과 숨김 마스크를 복원한다."""
import json
import os
import sys
from pathlib import Path

import numpy as np

repo = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(repo / "code"))
from scenario_tab import prep
from scenario_tab.cards import condition_masks, in_region

ROOT = Path(os.environ.get("SCENARIO_RUN_DIR", repo / "work" / "1214"))
out = ROOT / "out"
out.mkdir(exist_ok=True, parents=True)


def truth_impossible_pairs(schema):
    """기존 실험의 Adult 코드 검사 목록. 모집단의 보편 규칙으로 해석하지 않는다."""
    c = schema.cats
    pairs = {("relationship", "Husband", "sex", "Female"),
             ("relationship", "Wife", "sex", "Male")}
    for status in c["marital-status"]:
        if status not in ("Married-civ-spouse", "Married-AF-spouse"):
            for relation in ("Husband", "Wife"):
                pairs.add(("marital-status", status, "relationship", relation))
    for work in c["workclass"]:
        for job in c["occupation"]:
            if (work in ("?", "Never-worked")) != (job == "?"):
                pairs.add(("workclass", work, "occupation", job))
    for gain in c["capital-gain"][1:]:
        for loss in c["capital-loss"][1:]:
            pairs.add(("capital-gain", gain, "capital-loss", loss))
    return pairs


def val_label(schema, col, value):
    if col not in schema.num:
        return value
    edges = schema.edges[col]
    index = schema.cats[col].index(value)
    capital = col in ("capital-gain", "capital-loss")

    def fmt(x):
        return f"{x:g}" if capital else str(int(x))

    if index == 0:
        return "0" if capital else f"<= {fmt(edges[0])}"
    if index == len(edges):
        return f"> {fmt(edges[-1])}"
    return f"{fmt(edges[index-1])} < x <= {fmt(edges[index])}"


def load():
    work = ROOT / "prep"
    if not (work / "data.npz").is_file():
        prep.prepare(repo / "data/adult/adult-all.csv", work, seed=0)
    table = prep.load(work)
    scenarios = json.loads((repo / "result/f1_hidden_scenarios.json").read_text(encoding="utf8"))
    for case in scenarios:
        masks = condition_masks(table.schema, case["conditions"])
        case["region"] = [np.ones(k, bool) if v is None else v.astype(bool)
                          for v, k in zip(masks, table.schema.K)]
        case["hit"] = in_region(table.X, masks)
        if case["hit"].sum() != case["n_rows"]:
            raise ValueError(f"Unexpected split for {case['id']}")
    return table, scenarios


t, h = load()
s = t.schema
B3 = json.loads((repo / "data/adult/sonnet_b3_conditions.json").read_text(encoding="utf8"))
labels = [[val_label(s, c, v) for v in s.cats[c]] for c in s.cols]


def show(masks):
    return {s.cols[j]: [labels[j][i] for i in np.flatnonzero(v)]
            for j, v in enumerate(masks) if v is not None and not np.all(v)}
