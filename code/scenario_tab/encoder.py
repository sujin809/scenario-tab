"""인코더 (k-prototypes → 결정 tree 리프 = 원본 시나리오)와 시나리오별 tree 혼합 모형."""
import numpy as np
from kmodes.kprototypes import KPrototypes
from sklearn.tree import DecisionTreeClassifier

from .cltree import CLTree, GlobalPairs


def featurize(schema, X):
    """결정 tree 입력: 숫자 컬럼은 구간 번호, 범주 컬럼은 one-hot."""
    feats, fmap = [], []
    for i in range(schema.d):
        if i in schema.num_idx:
            feats.append(X[:, [i]].astype(float))
            fmap.append((i, "num", None))
        else:
            for v in range(schema.K[i]):
                feats.append((X[:, [i]] == v).astype(float))
                fmap.append((i, "cat", v))
    return np.hstack(feats), fmap


class Encoder:
    """리프 하나 = 시나리오 하나. 리프끼리 겹치지 않아 모든 행이 정확히 한 시나리오에 속한다.

    regions[j][i]: 시나리오 j가 컬럼 i에서 허용하는 값 (불리언 배열)
    """

    def __init__(self, schema, n_clusters=6, depth=3, n_min=200, seed=0):
        self.schema = schema
        self.k, self.depth, self.n_min, self.seed = n_clusters, depth, n_min, seed

    def fit(self, X):
        s = self.schema
        sub = np.random.default_rng(self.seed).choice(len(X), min(6000, len(X)), replace=False)
        Z = X[sub].astype(float)
        for i in s.num_idx:
            Z[:, i] /= s.K[i] - 1
        labels = KPrototypes(n_clusters=self.k, init="Cao", n_init=2, max_iter=30,
                             random_state=self.seed).fit_predict(Z, categorical=s.cat_idx)
        F, self.fmap = featurize(s, X[sub])
        min_leaf = max(10, int(self.n_min * len(sub) / len(X)))
        self.dt = DecisionTreeClassifier(max_depth=self.depth, min_samples_leaf=min_leaf,
                                         random_state=self.seed).fit(F, labels)
        self._extract_regions()
        return self

    def _extract_regions(self):
        """루트에서 리프까지의 분기 조건을 컬럼별 허용 값으로 바꾼다."""
        t = self.dt.tree_
        self.leaf_index, self.regions = {}, []

        def walk(node, allow):
            if t.children_left[node] < 0:
                self.leaf_index[node] = len(self.regions)
                self.regions.append(allow)
                return
            col, kind, val = self.fmap[t.feature[node]]
            left, right = [a.copy() for a in allow], [a.copy() for a in allow]
            if kind == "num":
                bins = np.arange(self.schema.K[col])
                left[col] &= bins <= t.threshold[node]
                right[col] &= bins > t.threshold[node]
            else:
                left[col][val] = False
                right[col][:] = False
                right[col][val] = allow[col][val]
            walk(t.children_left[node], left)
            walk(t.children_right[node], right)

        walk(0, [np.ones(k, bool) for k in self.schema.K])

    def assign(self, X):
        F, _ = featurize(self.schema, X)
        return np.array([self.leaf_index[leaf] for leaf in self.dt.apply(F)])


class ScenarioMixture:
    """시나리오별 tree T_j. 전체 데이터의 쌍 조건부 쪽으로 alpha만큼 축소한다."""

    def __init__(self, schema, alpha=50.0):
        self.schema, self.alpha = schema, alpha

    def fit(self, X, assign, regions):
        K = self.schema.K
        prior = GlobalPairs(X, K)
        self.trees = [CLTree(K).fit(X[assign == j], prior=prior, alpha=self.alpha) for j in range(len(regions))]
        self.logZ = [float(t.logZ(r)[0]) for t, r in zip(self.trees, regions)]
        self.share = np.bincount(assign, minlength=len(regions)) / len(X)
        return self

    def loglik(self, X, assign):
        """P(x) = Σ_s P(s) · T_s(x) 1[x ∈ R(s)] / Z_s 의 로그우도."""
        ll = np.zeros(len(X))
        for j, t in enumerate(self.trees):
            hit = assign == j
            if hit.any():
                ll[hit] = np.log(self.share[j]) + t.loglik(X[hit]) - self.logZ[j]
        return ll


def describe_scenarios(schema, encoder, X):
    """원본 시나리오마다 조건 묶음 C, 비중, 컬럼별 상위 3개 값 (LLM 입력용)."""
    assign, out = encoder.assign(X), []
    for j, region in enumerate(encoder.regions):
        Xj = X[assign == j]
        rec = {"id": f"obs_{j}", "share": round(len(Xj) / len(X), 4), "n": len(Xj),
               "conditions": region_to_conditions(schema, region), "profile": {}}
        for i, c in enumerate(schema.cols):
            p = np.bincount(Xj[:, i], minlength=schema.K[i]) / len(Xj)
            rec["profile"][c] = {schema.cats[c][v]: round(float(p[v]), 2) for v in np.argsort(-p)[:3]}
        out.append(rec)
    return out


def region_to_conditions(schema, region):
    """제한된 컬럼만 {컬럼: 허용 값 목록}으로."""
    return {schema.cols[i]: [schema.cats[schema.cols[i]][v] for v in np.where(a)[0]]
            for i, a in enumerate(region) if not a.all()}


def select_encoder(schema, X, clusters=(4, 6, 8, 12), alphas=(2, 10, 50)):
    """군집 수와 축소 강도를 train에서 떼어 둔 10%의 로그우도로 비교한다."""
    p = np.random.default_rng(1).permutation(len(X))
    val, fit = X[p[:len(X) // 10]], X[p[len(X) // 10:]]
    rows = [{"model": "전체 tree 1개", "val_loglik": CLTree(schema.K).fit(fit).loglik(val).mean()}]
    for k in clusters:
        enc = Encoder(schema, n_clusters=k).fit(fit)
        a_fit, a_val = enc.assign(fit), enc.assign(val)
        for alpha in alphas:
            m = ScenarioMixture(schema, alpha).fit(fit, a_fit, enc.regions)
            rows.append({"model": "시나리오별 tree", "n_clusters": k, "alpha": alpha,
                         "n_scenarios": len(enc.regions), "val_loglik": m.loglik(val, a_val).mean()})
    return rows
