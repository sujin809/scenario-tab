"""F1 비교 2: 시나리오 하나를 숨기고, 정답 영역을 알려줬을 때 어느 디코더가 잘 복원하는가.

절차: train에서 비중 1~5% 시나리오 s*의 행을 지우고 정답 D*로 보관
      → 지운 표만으로 모형을 새로 만들고 정답 영역에서 생성 → D*와 비교
정답 영역에는 LLM의 범위 규칙이 없으므로 경계 (a)는 불가능 영역 자르기뿐이다.

D1         (a)만. 컬럼별 주변분포를 영역으로 잘라 독립으로 뽑음
D2         (b)만. 전체 tree를 영역으로 자름
D3         (a)+(b) 전체 tree  ← 주 방법
D4         (a)+(b) 시나리오별 tree + 거리 가중 (h는 튜닝용 시나리오로 선택)
D4p        (a)+(b) 시나리오별 tree + 사후 가중
O          상한. D*의 절반으로 만든 tree
real-half  D*의 두 절반끼리 비교 (표본 크기 때문에 생기는 바닥)
"""
import numpy as np
import pandas as pd

from .cards import in_region, region_masks, split_cards
from .cltree import CLTree, onehot_masks
from .decoder import distance_weights, draw, is_bad, posterior_weights
from .encoder import Encoder, ScenarioMixture, region_to_conditions
from .metrics import PhantomMass, mean_tvd, mmd

N_GEN = 2000
N_HIDE = 10
TUNE = (0, 4, 8)  # 비중 순으로 정렬한 10개 중 튜닝용
H_GRID = (0.1, 0.3, 0.5, 1.0, np.inf)
METRICS = ["col_TVD", "pair_TVD", "MMD", "phantom_%", "reject_%"]


def hidden_scenarios(schema, X):
    """여러 설정의 인코더 리프 중 비중 1~5%이고 서로 많이 겹치지 않는(IoU < 0.5) 것 10개."""
    found = []
    for depth in (3, 4):
        for k in (4, 6, 8, 12):
            for seed in (0, 1, 2):
                for region in Encoder(schema, k, depth, seed=seed).fit(X).regions:
                    hit = in_region(X, region_masks(region))
                    if 0.01 <= hit.mean() <= 0.05 and all(
                            (hit & f["hit"]).sum() / (hit | f["hit"]).sum() < 0.5 for f in found):
                        found.append({"hit": hit, "region": region, "share": hit.mean()})
        if len(found) >= N_HIDE:
            break
    found = sorted(found, key=lambda f: f["share"])[:N_HIDE]
    for i, f in enumerate(found):
        f.update(id=f"hide_{i}", role="tune" if i in TUNE else "eval")
    return found


def restore(schema, X, hidden, cut, phantom, seed):
    """숨긴 시나리오 하나를 디코더별로 복원하고 지표를 잰다."""
    rng, K = np.random.default_rng(seed), schema.K
    R = region_masks(hidden["region"])
    cols = [i for i, m in enumerate(R) if m is not None]

    D_star = X[hidden["hit"]]
    perm = rng.permutation(len(D_star))
    D_fit, D_eval = D_star[perm[:len(D_star) // 2]], D_star[perm[len(D_star) // 2:]]

    X_left = X[~hidden["hit"]]
    X_left = X_left[~is_bad(X_left, cut)]
    tree = CLTree(K).fit(X_left)
    oracle = CLTree(K).fit(D_fit)
    marginals = [np.bincount(X_left[:, i], minlength=K[i]).astype(float) for i in range(schema.d)]
    enc = Encoder(schema, seed=seed).fit(X_left)
    assign = enc.assign(X_left)
    mixture = ScenarioMixture(schema).fit(X_left, assign, enc.regions)
    scenario_rows = [X_left[assign == j] for j in range(len(enc.regions))]

    def independent(n):
        x = np.zeros((n, schema.d), int)
        for i in range(schema.d):
            p = marginals[i] * (1 if R[i] is None else R[i])
            x[:, i] = rng.choice(K[i], n, p=p / p.sum())
        return x

    def borrow(n, weight_fn):
        """조건 컬럼은 전체 tree에서, 나머지는 가중치로 고른 시나리오 tree에서 뽑는다."""
        x_c = tree.sample(n, R, rng)
        evidence = onehot_masks(x_c, cols, K)
        W = weight_fn(evidence, n)
        pick = (W.cumsum(1) < rng.random((n, 1))).sum(1).clip(max=W.shape[1] - 1)
        x = np.zeros_like(x_c)
        for j in np.unique(pick):
            hit = pick == j
            x[hit] = mixture.trees[j].sample(hit.sum(), [None if e is None else e[hit] for e in evidence], rng)
        return x

    def by_distance(h):
        w = distance_weights(schema, R, cols, [m + 0.5 for m in marginals], scenario_rows, h)
        return lambda n: borrow(n, lambda evidence, m: np.broadcast_to(w, (m, len(w))))

    decoders = {"D1": (independent, cut), "D2": (lambda n: tree.sample(n, R, rng), []),
                "D3": (lambda n: tree.sample(n, R, rng), cut)}
    decoders |= {f"D4 h={h}": (by_distance(h), cut) for h in H_GRID}
    decoders |= {"D4p": (lambda n: borrow(n, lambda e, m: posterior_weights(mixture, e, m)), cut),
                 "O": (lambda n: oracle.sample(n, R, rng), cut)}

    def score(name, x, reject):
        return {"hide": hidden["id"], "role": hidden["role"], "seed": seed, "method": name,
                "col_TVD": mean_tvd(schema, x, D_eval, 1), "pair_TVD": mean_tvd(schema, x, D_eval, 2),
                "MMD": mmd(x, D_eval, rng), "phantom_%": 100 * phantom(x), "reject_%": 100 * reject}

    rows = [score(name, *draw(gen, N_GEN, c)) for name, (gen, c) in decoders.items()]
    return rows + [score("real-half", D_fit, 0.0)]


def run(table, cards, seeds=(0, 1, 2)):
    s, X = table.schema, table.X
    _, cut = split_cards(s, cards, X)
    phantom = PhantomMass(s, table.X_all)
    hidden, rows = hidden_scenarios(s, X), []
    for h in hidden:
        for seed in seeds:
            rows += restore(s, X, h, cut, phantom, seed)
        print(f"{h['id']} 완료", flush=True)
    info = [{"id": h["id"], "role": h["role"], "share": round(float(h["share"]), 4), "n_rows": int(h["hit"].sum()),
             "conditions": region_to_conditions(s, h["region"])} for h in hidden]
    return info, pd.DataFrame(rows)


def summarize(raw):
    """D4의 h를 튜닝용 시나리오로 고른 뒤, 평가용 시나리오에서 디코더별 평균과 D3 대비 승수."""
    is_d4 = raw.method.str.startswith("D4 h=")
    best = raw[(raw.role == "tune") & is_d4].groupby("method").pair_TVD.mean().idxmin()
    ev = raw[(raw.role == "eval") & (~is_d4 | (raw.method == best))]
    group = ev.groupby("method", sort=False)[METRICS]
    out = group.mean().join(group.std(), rsuffix="_std").round(4)
    pair = ev.pivot(index=["hide", "seed"], columns="method", values="pair_TVD")
    out["wins_vs_D3"] = pair.lt(pair["D3"], axis=0).sum()
    out["n_cases"] = len(pair)
    return out.reset_index()
