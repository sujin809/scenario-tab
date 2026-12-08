"""평가 지표: TVD, MMD, TSTR AUC, train 정확 일치, 헛질량."""
import itertools

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score


def tvd(schema, A, B, cols):
    """컬럼 묶음 cols의 조합 표로 본 두 분포의 차이. 0이면 같고 1이면 전혀 안 겹친다."""
    size = [schema.K[c] for c in cols]
    pa, pb = (np.bincount(np.ravel_multi_index(Z[:, cols].T, size), minlength=int(np.prod(size))) / len(Z)
              for Z in (A, B))
    return 0.5 * np.abs(pa - pb).sum()


def mean_tvd(schema, A, B, order):
    """컬럼 order개 묶음 전부의 TVD 평균 (1 = 컬럼, 2 = 쌍, 3 = 3개 조합)."""
    return float(np.mean([tvd(schema, A, B, list(c)) for c in itertools.combinations(range(schema.d), order)]))


def mmd(A, B, rng, n=1000):
    """행 전체 단위의 차이. 커널 exp(-다른 컬럼 비율)의 MMD², 최대 n행씩 뽑아 계산."""
    A = A[rng.choice(len(A), min(n, len(A)), replace=False)]
    B = B[rng.choice(len(B), min(n, len(B)), replace=False)]

    def kernel(X, Y):
        return np.exp(-(X[:, None, :] != Y[None, :, :]).mean(2))

    kaa, kbb, kab = kernel(A, A), kernel(B, B), kernel(A, B)
    na, nb = len(A), len(B)
    return float((kaa.sum() - np.trace(kaa)) / (na * (na - 1))
                 + (kbb.sum() - np.trace(kbb)) / (nb * (nb - 1)) - 2 * kab.mean())


def tstr_auc(schema, X_syn, X_test, target="income"):
    """합성 표로 분류기를 학습하고 실제 test에서 잰 AUC."""
    y = schema.index[target]
    feat = [i for i in range(schema.d) if i != y]
    clf = HistGradientBoostingClassifier(categorical_features=[True] * len(feat), max_iter=200, random_state=0)
    clf.fit(X_syn[:, feat], X_syn[:, y])
    return float(roc_auc_score(X_test[:, y], clf.predict_proba(X_test[:, feat])[:, 1]))


class ExactMatch:
    """train 행과 (구간 코드 기준) 완전히 같은 행의 비율. 베끼기 확인용."""

    def __init__(self, X):
        self.keys = set(map(tuple, X.tolist()))

    def __call__(self, X):
        return float(np.mean([r in self.keys for r in map(tuple, X.tolist())]))


class PhantomMass:
    """헛질량: 실제 표(train + test)에 한 번도 없는 컬럼 쌍 조합을 가진 행의 비율."""

    def __init__(self, schema, X_all):
        self.unseen = {}
        for i, j in itertools.combinations(range(schema.d), 2):
            M = np.zeros((schema.K[i], schema.K[j]), int)
            np.add.at(M, (X_all[:, i], X_all[:, j]), 1)
            self.unseen[i, j] = M == 0

    def __call__(self, X):
        bad = np.zeros(len(X), bool)
        for (i, j), unseen in self.unseen.items():
            bad |= unseen[X[:, i], X[:, j]]
        return float(bad.mean())
