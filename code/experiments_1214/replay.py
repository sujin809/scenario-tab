"""기존 Sonnet 제안과 통계 기준선의 조건부 샘플링 및 평가."""
import itertools
import json
import os
from study_data import B3, h, labels, out, s, show, t, truth_impossible_pairs
from scenario_tab import prep
from scenario_tab.cards import in_region
from scenario_tab.cltree import CLTree
from scenario_tab.metrics import mean_tvd
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.naive_bayes import CategoricalNB
N = 10000
DIMS = np.arange(s.d)
Z = {}
for a, x, b, y in truth_impossible_pairs(s):
    i, j = (s.index[a], s.index[b])
    Z.setdefault((i, j), np.zeros((s.K[i], s.K[j]), bool))[s.cats[a].index(x), s.cats[b].index(y)] = True
# 1차 실험 후 추가한 데이터별 제외 조건. 원래 규칙도 별도로 실행 가능하다.
if os.environ.get('SCENARIO_INITIAL') != '1':
    i, j = (s.index['marital-status'], s.index['relationship'])
    for cat in ['Married-civ-spouse', 'Married-AF-spouse']:
        Z[i, j][s.cats['marital-status'].index(cat), s.cats['relationship'].index('Unmarried')] = True
else:
    out = out.parent / 'initial'
    out.mkdir(exist_ok=True)


def bad(X):
    return np.logical_or.reduce([z[X[:, i], X[:, j]] for (i, j), z in Z.items()])


def masks(c):
    if not 2 <= len(c) <= 4:
        raise ValueError()
    m = [None] * s.d
    for col, vals in c.items():
        j = s.index[col]
        q = np.zeros(s.K[j])
        q[[labels[j].index(a) for a in vals]] = 1
        if not q.any():
            raise ValueError()
        m[j] = q
    return m


def valid(m):
    """두 조건이 동시에 모든 허용 조합을 위반하는지 점검한다."""
    for (i, j), z in Z.items():
        if m[i] is not None and m[j] is not None and z[np.ix_(m[i] > 0, m[j] > 0)].all():
            return False
    return True


def pick(X, cards, tag, rep):
    """관측 0건, 독립 기대 빈도 5 이상 중 기대 빈도가 가장 높은 후보를 고른다."""
    candidates = []
    seen = set()
    for k, card in enumerate(cards):
        c = card.get('conditions', {})
        r = dict(hide=tag, rep=rep, proposal=k + 1, conditions=json.dumps(c, ensure_ascii=False), status='schema_error')
        audit.append(r)
        try:
            m = masks(c)
        except (ValueError, KeyError, TypeError, AttributeError):
            continue
        sig = str(show(m))
        if sig in seen:
            r['status'] = 'duplicate'
            continue
        seen.add(sig)
        if not valid(m):
            r['status'] = 'contradiction'
            continue
        n = in_region(X, m).sum()
        e = len(X) * np.prod([v[X[:, i]].mean() for i, v in enumerate(m) if v is not None])
        r.update(n=n, ind_expected=e)
        if n > 0:
            r['status'] = 'observed'
            continue
        if e < 5:
            r['status'] = 'defer'
            continue
        r['status'] = 'candidate'
        candidates.append((e, k, m, r))
    if not candidates:
        return None
    e, k, m, r = max(candidates, key=lambda a: a[0])
    r['status'] = 'selected'
    return m


def draw(tree, m, n, rng, excluded=None, hard=True, soft=None):
    """규칙 위반은 제외하고 감쇠 대상 행은 한 번만 확률 0.5로 거른다."""
    parts = []
    total = reject = 0
    remain = n
    for _ in range(12):
        if remain <= 0:
            break
        x = tree.sample(max(200, int(1.32 * remain)), m, rng)
        x = x[(x >= 0).all(1)]
        if excluded is not None:
            x = x[~in_region(x, excluded)]
        total += len(x)
        b = bad(x)
        reject += b.sum()
        if hard:
            x = x[~b]
        if soft:
            risky = np.logical_or.reduce([tab[x[:, i], x[:, j]] for i, j, tab in soft])
            x = x[~risky | (rng.random(len(x)) < 0.5)]
        parts.append(x[:remain])
        remain -= len(x[:remain])
    if remain > 0:
        raise ValueError('not enough acceptable samples')
    return (np.vstack(parts), reject / max(total, 1))


def risk(X, m):
    """정의 조건끼리의 쌍은 제외하고 0건이면서 기대 빈도 10 이상인 쌍을 찾는다."""
    out = []
    for i, j in itertools.combinations(DIMS, 2):
        if m[i] is not None and m[j] is not None:
            continue
        a = np.bincount(X[:, i] * s.K[j] + X[:, j], minlength=s.K[i] * s.K[j]).reshape(s.K[i], s.K[j])
        b = (a == 0) & (np.outer(a.sum(1), a.sum(0)) >= len(X) * 10)
        if b.any():
            out.append((i, j, b))
    return out


def pair(A, B):
    return mean_tvd(s, A, B, 2) if len(A) else np.nan


def modelauc(x, te, ht):
    model = CategoricalNB(min_categories=s.K[:-1]).fit(x[:, :-1], x[:, -1])
    z = model.predict_proba(te[:, :-1])[:, 1]

    def u(a):
        return roc_auc_score(te[a, -1], z[a]) if len(np.unique(te[a, -1])) == 2 else np.nan
    return (u(np.ones(len(te), bool)), u(ht))


def overlap(x, y):
    return np.sum(x & y) / np.sum(x | y)


def decoded(A, ref, seed):
    return prep.to_raw_values(s, A, ref, np.random.default_rng(seed))


def evaluate():
    global logs, audit, failures, sweep
    logs = []
    audit = []
    failures = []
    sweep = []
    te = t.X_test
    for case in [r for r in h if r['role'] == 'eval']:
        tag = case['id']
        flag = case['hit']
        X = t.X[~flag]
        real = t.raw.loc[~flag]
        truth = [v.astype(float) if not v.all() else None for v in case['region']]
        ht = in_region(te, truth)
        tree = CLTree(s.K).fit(X)
        print(tag, show(truth), flush=True)
        target = round(N * flag.mean())
        for rep in range(3):
            seed = 1214 + rep
            cards = B3[f'adult|B3|{tag}|{rep}']
            q = pick(X, cards, tag, rep)
            print(rep, show(q) if q else 'none', flush=True)
            rng = np.random.default_rng(seed)
            base, _ = draw(tree, None, N, rng)
            for method in ['base', 'sonnet', 'known_raw', 'known_hard', 'known_soft', 'pair_search']:
                m = q if method == 'sonnet' else None if method == 'base' else truth
                if method == 'pair_search':
                    pair_candidates = []
                    for i, j in itertools.combinations(DIMS, 2):
                        tab = np.bincount(X[:, i] * s.K[j] + X[:, j], minlength=s.K[i] * s.K[j]).reshape(s.K[i], s.K[j])
                        expected = np.outer(tab.sum(1), tab.sum(0)) / len(X)
                        for a0, b0 in zip(*np.where((tab == 0) & (expected >= 5))):
                            p = [None] * s.d
                            p[i] = np.eye(s.K[i])[a0]
                            p[j] = np.eye(s.K[j])[b0]
                            if valid(p):
                                pair_candidates.append((expected[a0, b0], p))
                    m = max(pair_candidates, key=lambda z: z[0])[1] if pair_candidates else None
                wanted = target if m is not None else 0
                if wanted:
                    rest = base[~in_region(base, m)]
                    if len(rest) < N - wanted:
                        extra, _ = draw(tree, None, N - wanted - len(rest), np.random.default_rng(seed + 67), excluded=m)
                        rest = np.vstack((rest, extra))
                    rest = rest[:N - wanted]
                    if method in ('known_soft', 'sonnet', 'pair_search'):
                        weights = risk(X, m)
                    else:
                        weights = None
                    try:
                        generated, pre = draw(tree, m, wanted, np.random.default_rng(seed + 19), hard=method != 'known_raw', soft=weights)
                    except ValueError:
                        failures.append((tag, rep, method))
                        generated = np.empty((0, s.d), int)
                        pre = np.nan
                        rest = base
                        wanted = 0
                    a = np.vstack((rest, generated))
                    idx = np.random.default_rng(seed + 36).permutation(N)
                    a = a[idx]
                    assert len(a) == N
                    actual = int(in_region(a, m).sum()) if wanted else 0
                    if wanted:
                        assert actual == wanted
                else:
                    a = base
                    generated = np.empty((0, s.d), int)
                    actual = 0
                    pre = np.nan
                if method != 'known_raw':
                    assert not bad(a).any()
                hits = in_region(a, truth)
                if m is not None:
                    mtrain = in_region(t.X, m)
                    iou = overlap(mtrain, flag)
                else:
                    iou = 0.0
                auc, local = modelauc(a, te, ht)
                logs.append(dict(
                    hide=tag,
                    rep=rep,
                    method=method,
                    requested_n=target,
                    assigned_n=wanted,
                    selected_n=actual,
                    test_n=int(ht.sum()),
                    hit_n=int(hits.sum()),
                    proposal_iou=iou,
                    hit50=int(iou >= 0.5),
                    mass_error_pp=100 * abs(hits.mean() - ht.mean()),
                    full_pair_tvd=pair(a, te),
                    inner_pair_tvd=pair(a[hits], te[ht]),
                    outside_pair_tvd=pair(a[~hits], te[~ht]),
                    bad_pre=pre,
                    bad_post=bad(a).mean(),
                    bad_new=bad(generated).mean() if len(generated) else np.nan,
                    auc=auc,
                    local_auc=local,
                    high_income_test=te[ht, -1].mean(),
                    high_income_synth=a[hits, -1].mean() if hits.any() else np.nan
                ))
                if method == 'sonnet' and rep == 0 and wanted and (out.name != 'initial'):
                    rows = decoded(a, real, seed)
                    rows.to_csv(out / f'Sonnet_{tag}.csv', index=False)
                    for j, c in enumerate(s.cols):
                        if c in s.num:
                            assert np.array_equal(s.bin_codes(c, rows[c].values), a[:, j])
                    if tag == 'hide_9':
                        for share in [0, 0.01, 0.05, 0.1, 0.2]:
                            size = round(N * share)
                            b, _ = draw(tree, None, N - size, np.random.default_rng(seed + 11), excluded=m)
                            if size:
                                g, _ = draw(tree, m, size, np.random.default_rng(seed + 19), soft=risk(X, m))
                                b = np.vstack([b, g])
                            count = int(in_region(b, m).sum())
                            assert count == size
                            sweep.append(dict(share=share, actual_n=count, income_above_50k=b[:, -1].mean(), violation_rate=bad(b).mean(), TVD_to_test=pair(b, te)))
                            if share == 0.1:
                                decoded(b[np.random.default_rng(seed).permutation(N)], real, seed).to_csv(out / 'Scenario_10pct.csv', index=False)
        pd.DataFrame(logs).to_csv(out / 'runs.csv', index=False)
    pd.DataFrame(audit).to_csv(out / 'gate1.csv', index=False)
    if sweep:
        pd.DataFrame(sweep).to_csv(out / 'weights.csv', index=False)
    if failures:
        raise RuntimeError(f'Failed draws: {failures}')
    z = pd.DataFrame(logs)
    v = z.groupby('method').mean(numeric_only=True)
    v.to_csv(out / 'summary.csv')
    print(v.T)
if __name__ == '__main__':
    evaluate()
