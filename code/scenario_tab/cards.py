"""시나리오 카드: 조건을 마스크로 바꾸기, 원본 행 수로 판정하기, 빈 영역 목록.

마스크 목록은 컬럼마다 (K,) 0/1 배열이고, 제한이 없는 컬럼은 None이다.
"""
import json

import numpy as np

NEW, EXISTING = "새 영역", "기존 영역"
IMPOSSIBLE, REJECTED = "불가능", "불가능 주장 기각"


def load_cards(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def condition_masks(schema, conditions):
    masks = [None] * schema.d
    for c, values in conditions.items():
        m = np.zeros(schema.K[schema.index[c]])
        m[[schema.cats[c].index(v) for v in values]] = 1
        masks[schema.index[c]] = m
    return masks


def rule_masks(schema, card):
    """경계 규칙. range = 그 컬럼은 이 값들만 허용."""
    masks = [None] * schema.d
    for r in card.get("rules", []):
        if r["kind"] != "range":
            raise ValueError(f"{card['id']}: 지원하지 않는 규칙 {r['kind']!r} (불가능 조합은 별도 카드로 작성)")
        masks = merge(masks, condition_masks(schema, {r["column"]: r["values"]}))
    return masks


def region_masks(region):
    """인코더 리프 영역(불리언 배열 목록) → 마스크 목록."""
    return [None if m.all() else m.astype(float) for m in region]


def merge(a, b):
    return [x if y is None else (y if x is None else x * y) for x, y in zip(a, b)]


def in_region(X, masks):
    ok = np.ones(len(X), bool)
    for i, m in enumerate(masks):
        if m is not None:
            ok &= m[X[:, i]] > 0
    return ok


def judge(schema, cards, X, eps_max=0.10, avoid_max=0.1):
    """새 시나리오인지는 LLM의 주장이 아니라 원본 행 수로 정한다.

    불가능: 영역 안 행이 전체의 eps_max 이하이고, 독립일 때 기대 행 수의 avoid_max 이하여야 인정
    """
    N, out = len(X), []
    n_new = max(5, int(0.001 * N))
    for card in cards:
        masks = condition_masks(schema, card["conditions"])
        n = int(in_region(X, masks).sum())
        expected = float(N * np.prod([(m[X[:, i]] > 0).mean() for i, m in enumerate(masks) if m is not None]))
        if card["plausibility"] == "불가능":
            ok = n <= eps_max * N and n / max(expected, 1e-9) <= avoid_max
            verdict = IMPOSSIBLE if ok else REJECTED
        else:
            verdict = NEW if n < n_new else EXISTING
        out.append({"id": card["id"], "text": card["text"], "n_real": n,
                    "n_expected_indep": round(expected, 1), "verdict": verdict})
    return out


def split_cards(schema, cards, X):
    """판정을 통과한 새 시나리오 카드 목록과, 잘라낼 불가능 영역의 마스크 목록."""
    verdicts = [r["verdict"] for r in judge(schema, cards, X)]
    new = [c for c, v in zip(cards, verdicts) if v == NEW]
    cut = [condition_masks(schema, c["conditions"]) for c, v in zip(cards, verdicts) if v == IMPOSSIBLE]
    return new, cut


def empty_regions(schema, X, top=20):
    """독립이면 많아야 하는데(E ≥ 30) 원본에 거의 없는(n ≤ 2) 컬럼 쌍 조합 (LLM 입력용)."""
    out, cols = [], schema.cols
    for i in range(schema.d):
        for j in range(i + 1, schema.d):
            M = np.zeros((schema.K[i], schema.K[j]))
            np.add.at(M, (X[:, i], X[:, j]), 1)
            E = np.outer(M.sum(1), M.sum(0)) / len(X)
            for u, v in zip(*np.where((M <= 2) & (E >= 30))):
                out.append({"n_expected_indep": round(float(E[u, v]), 1), "n_real": int(M[u, v]),
                            cols[i]: schema.cats[cols[i]][u], cols[j]: schema.cats[cols[j]][v]})
    return sorted(out, key=lambda r: -r["n_expected_indep"])[:top]
