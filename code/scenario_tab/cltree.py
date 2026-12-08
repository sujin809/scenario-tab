"""Chow-Liu tree: 학습, 마스크(허용 값) 아래의 정규화 상수, 조건부 샘플링, 로그우도.

마스크는 컬럼마다 (K,) 또는 (n, K) 불리언/실수 배열. None이면 모든 값 허용.
"""
import numpy as np


def pair_counts(X, w, i, j, Ki, Kj):
    M = np.zeros((Ki, Kj))
    np.add.at(M, (X[:, i], X[:, j]), w)
    return M


class GlobalPairs:
    """전체 데이터의 쌍 조건부 P_g(c | p) (Jeffreys 0.5). 시나리오 tree의 축소 목표."""

    def __init__(self, X, K, w=None):
        self.X, self.K = X, K
        self.w = np.ones(len(X)) if w is None else w
        self.cache = {}
        self.marg = [ (np.bincount(X[:, c], weights=self.w, minlength=K[c]) + 0.5) for c in range(len(K)) ]
        self.marg = [m / m.sum() for m in self.marg]

    def cond(self, p, c):
        key = (p, c)
        if key not in self.cache:
            M = pair_counts(self.X, self.w, p, c, self.K[p], self.K[c]) + 0.5
            self.cache[key] = M / M.sum(1, keepdims=True)
        return self.cache[key]


class CLTree:
    def __init__(self, K):
        self.K = list(K)
        self.d = len(K)

    def fit(self, X, w=None, prior=None, alpha=0.5, structure=None):
        """prior=None: Jeffreys (alpha=0.5 칸당). prior=GlobalPairs: 그 쪽으로 alpha 크기 축소."""
        n, d = X.shape
        w = np.ones(n) if w is None else w
        K = self.K
        if structure is None:
            MI = np.zeros((d, d))
            for i in range(d):
                for j in range(i + 1, d):
                    M = pair_counts(X, w, i, j, K[i], K[j]) + 0.5 / (K[i] * K[j])
                    P = M / M.sum()
                    pi, pj = P.sum(1, keepdims=True), P.sum(0, keepdims=True)
                    MI[i, j] = MI[j, i] = (P * np.log(P / (pi * pj))).sum()
            parent = self._mst(MI)
        else:
            parent = structure
        self.parent = parent
        self.order = self._order(parent)
        self.children = [[c for c in range(d) if parent[c] == v] for v in range(d)]
        self.cpt = [None] * d
        for v in range(d):
            p = parent[v]
            if p < 0:
                cnt = np.bincount(X[:, v], weights=w, minlength=K[v]).astype(float)
                if prior is None:
                    self.cpt[v] = (cnt + alpha) / (cnt.sum() + alpha * K[v])
                else:
                    self.cpt[v] = (cnt + alpha * prior.marg[v]) / (cnt.sum() + alpha)
            else:
                M = pair_counts(X, w, p, v, K[p], K[v])
                if prior is None:
                    self.cpt[v] = (M + alpha) / (M.sum(1, keepdims=True) + alpha * K[v])
                else:
                    Q = prior.cond(p, v)
                    self.cpt[v] = (M + alpha * Q) / (M.sum(1, keepdims=True) + alpha)
        return self

    @staticmethod
    def _mst(MI):
        d = len(MI)
        parent = -np.ones(d, int)
        intree = np.zeros(d, bool)
        intree[0] = True
        best = MI[0].copy()
        bp = np.zeros(d, int)
        for _ in range(d - 1):
            cand = np.where(~intree, best, -np.inf)
            v = int(np.argmax(cand))
            intree[v] = True
            parent[v] = bp[v]
            upd = (~intree) & (MI[v] > best)
            best[upd] = MI[v][upd]
            bp[upd] = v
        return parent

    @staticmethod
    def _order(parent):
        d = len(parent)
        root = int(np.where(parent < 0)[0][0])
        order, stack = [], [root]
        while stack:
            v = stack.pop(0)
            order.append(v)
            stack += [c for c in range(d) if parent[c] == v]
        return order

    # ---------- 마스크 아래 계산 ----------
    def _masks(self, masks, n):
        out = []
        for v in range(self.d):
            m = None if masks is None else masks[v]
            if m is None:
                m = np.ones((n, self.K[v]))
            else:
                m = np.asarray(m, float)
                if m.ndim == 1:
                    m = np.broadcast_to(m, (n, self.K[v]))
            out.append(m)
        return out

    def _upward(self, masks, n):
        """b[v] (n,K_v) = mask_v * Π_children msg. msg_v (n, K_parent)."""
        mk = self._masks(masks, n)
        b = [None] * self.d
        logscale = np.zeros(n)
        for v in reversed(self.order):
            bv = mk[v].copy()
            for c in self.children[v]:
                msg = b[c] @ self.cpt[c].T  # (n, K_v)
                s = msg.max(1, keepdims=True)
                s[s == 0] = 1.0
                msg = msg / s
                logscale += np.log(s[:, 0])
                bv = bv * msg
            b[v] = bv
        return b, logscale

    def logZ(self, masks, n=1):
        b, ls = self._upward(masks, n)
        r = self.order[0]
        z = b[r] @ self.cpt[r]
        with np.errstate(divide="ignore"):
            return np.log(z) + ls

    def sample(self, n, masks=None, rng=None):
        rng = np.random.default_rng() if rng is None else rng
        b, _ = self._upward(masks, n)
        x = np.zeros((n, self.d), int)
        for v in self.order:
            p = self.parent[v]
            if p < 0:
                pr = b[v] * self.cpt[v][None, :]
            else:
                pr = b[v] * self.cpt[v][x[:, p]]
            s = pr.sum(1, keepdims=True)
            bad = (s[:, 0] <= 0)
            s[bad] = 1.0
            pr = pr / s
            u = rng.random((n, 1))
            x[:, v] = (pr.cumsum(1) < u).sum(1).clip(max=self.K[v] - 1)
            x[bad, v] = -1
        return x

    def loglik(self, X):
        ll = np.zeros(len(X))
        for v in range(self.d):
            p = self.parent[v]
            if p < 0:
                ll += np.log(self.cpt[v][X[:, v]])
            else:
                ll += np.log(self.cpt[v][X[:, p], X[:, v]])
        return ll


def onehot_masks(X, cols, K):
    """행마다 cols 컬럼을 관측값 하나로 고정하는 (n,K) 마스크 목록 (나머지 None)."""
    n = len(X)
    out = [None] * len(K)
    for c in cols:
        m = np.zeros((n, K[c]))
        m[np.arange(n), X[:, c]] = 1
        out[c] = m
    return out
