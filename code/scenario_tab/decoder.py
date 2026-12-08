"""디코더: Q_s(x) ∝ P_C(x_C) · P_model(x_rest | x_C) · m(x).

- P_C     조건 컬럼의 값 분포. 원본 시나리오는 실제 행의 값, 새 시나리오는 전체 tree를 영역으로 자른 것
- P_model 나머지 컬럼을 채우는 모형. 기본은 전체 Chow-Liu tree 1개
- m(x)    경계. 불가능 영역에 걸리면 버리고 다시 뽑는다 (범위 규칙은 마스크로 미리 반영)
"""
import numpy as np

from .cards import condition_masks, in_region, merge, rule_masks
from .cltree import CLTree, onehot_masks
from .encoder import ScenarioMixture


def is_bad(x, cut):
    """샘플링 실패(-1)이거나 불가능 영역에 걸린 행."""
    bad = (x < 0).any(1)
    for m in cut:
        bad |= in_region(np.clip(x, 0, None), m)
    return bad


def draw(gen, n, cut, max_tries=50):
    """gen(m)에서 뽑아 나쁜 행을 버리며 n행을 모은다. (행, 버린 비율)"""
    out, drawn, kept = [], 0, 0
    for _ in range(max_tries):
        x = gen(2 * n)
        x = x[~is_bad(x, cut)]
        out.append(x)
        drawn, kept = drawn + 2 * n, kept + len(x)
        if kept >= n:
            return np.vstack(out)[:n], 1 - kept / drawn
    raise RuntimeError(f"{max_tries}번 다시 뽑아도 {n}행을 채우지 못함 ({kept}행). 경계와 P_model이 맞지 않음")


class Decoder:
    """obs_model: 원본 시나리오의 P_model. 'global' = 전체 tree 1개, 'scenario' = 시나리오별 tree.

    새 시나리오는 항상 전체 tree로 채운다 (F1 비교 2에서 시나리오별 tree의 이득이 없었음).
    """

    def __init__(self, schema, X, encoder, cut, obs_model="global"):
        self.schema, self.cut = schema, cut
        self.X = X[~is_bad(X, cut)]
        self.n_removed = len(X) - len(self.X)
        self.tree = CLTree(schema.K).fit(self.X)
        assign = encoder.assign(self.X)
        S = len(encoder.regions)
        self.share = np.bincount(assign, minlength=S) / len(assign)
        self.rows = [self.X[assign == j] for j in range(S)]
        self.cond_cols = [[i for i, m in enumerate(r) if not m.all()] for r in encoder.regions]
        self.obs_trees = [self.tree] * S
        if obs_model == "scenario":
            self.obs_trees = ScenarioMixture(schema).fit(self.X, assign, encoder.regions).trees

    def sample_obs(self, j, n, rng):
        rows = self.rows[j]

        def gen(m):
            x_c = rows[rng.integers(0, len(rows), m)]
            return self.obs_trees[j].sample(m, onehot_masks(x_c, self.cond_cols[j], self.schema.K), rng)

        return draw(gen, n, self.cut)

    def sample_new(self, card, n, rng):
        masks = merge(condition_masks(self.schema, card["conditions"]), rule_masks(self.schema, card))
        # 영역으로 자른 전체 tree에서 한 번에 뽑기 = P_C(x_C) · P_model(x_rest | x_C)
        return draw(lambda m: self.tree.sample(m, masks, rng), n, self.cut)


def target_shares(obs_share, new_cards, pi_new, alpha="llm"):
    """원본 (1 - pi_new)·p_s, 새 시나리오 pi_new·alpha_s."""
    a = np.array([c["suggested_share"] if alpha == "llm" else 1.0 for c in new_cards], float)
    return np.concatenate([(1 - pi_new) * obs_share, pi_new * (a / a.sum())])


def sample_target(decoder, new_cards, shares, n, rng):
    """P_target에서 n행. (행, 행마다 시나리오 이름, 새 시나리오별 버린 비율)"""
    S = len(decoder.share)
    counts = rng.multinomial(n, shares)
    parts, labels, rejected = [], [], {}
    for j in range(S):
        if counts[j]:
            parts.append(decoder.sample_obs(j, counts[j], rng)[0])
            labels += [f"obs_{j}"] * counts[j]
    for card, m in zip(new_cards, counts[S:]):
        if m:
            x, rejected[card["id"]] = decoder.sample_new(card, m, rng)
            parts.append(x)
            labels += [card["id"]] * m
    return np.vstack(parts), np.array(labels), rejected


# ---------- 시나리오별 tree에서 빌려오기 (F1 비교 조건 D4, D4p) ----------
def distance_weights(schema, region, cols, marginals, scenario_rows, h):
    """D4: 조건 컬럼의 평균 위치가 가까운 원본 시나리오일수록 크게. h=inf면 행 수에 비례."""
    if np.isinf(h):
        w = np.array([len(r) for r in scenario_rows], float)
        return w / w.sum()

    def position(p, i):
        p = p / p.sum()
        return (p * np.arange(schema.K[i])).sum() / (schema.K[i] - 1) if i in schema.num_idx else p

    def gap(a, b, i):
        return a - b if i in schema.num_idx else 0.5 * np.abs(a - b).sum()

    new = {i: position(region[i] * marginals[i], i) for i in cols}
    d2 = np.array([sum(gap(new[i], position(np.bincount(r[:, i], minlength=schema.K[i]), i), i) ** 2 for i in cols)
                   for r in scenario_rows])
    w = np.exp(-(d2 - d2.min()) / h ** 2)
    return w / w.sum()


def posterior_weights(mixture, evidence, n):
    """D4p: 뽑힌 조건 값 x_C가 어울리는 시나리오일수록 크게. w_j ∝ p_j · T_j(x_C), 행마다 다름."""
    L = np.stack([np.log(p) + t.logZ(evidence, n) for p, t in zip(mixture.share, mixture.trees)], 1)
    P = np.exp(L - L.max(1, keepdims=True))
    return P / P.sum(1, keepdims=True)
