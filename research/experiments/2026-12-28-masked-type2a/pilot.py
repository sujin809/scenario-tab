"""Oracle-condition reconstruction, never blind discovery. Only outer training tables are read."""
import importlib.util
import os
from multiprocessing import get_context
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from aligned import contrast_sample, direct, evidence, matched_sample
from discover import h, rules
from generate import install
from generate_types import conditional, draw, flags, keyed, SEEDS
from policy import assess

HERE = Path(__file__).resolve().parent
FROZEN = HERE.parent / '2026-12-28-edges/results'
CACHE = Path(os.environ['MASKED_WORK'])
spec = importlib.util.spec_from_file_location(
    'base_dag', HERE.parent / '2026-12-27-three-tables/generate.py')
base_dag = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base_dag)


def cases():
    data = pd.read_csv(FROZEN / 'selected.csv')
    cols = ['dataset', 'fold', 'rank', 'condition', 'triple', 'train', 'ab', 'ac', 'bc']
    data = data.loc[data.branch == 'A', cols]
    assert len(data) == 39 and not data.duplicated(cols[:3]).any()
    return data.to_dict('records')


def directory(case):
    return CACHE / case['dataset'] / f"fold{case['fold']}_rule{case['rank']}"


def split(case):
    """The evaluator locks the query, including its numeric cutoffs, before hiding it."""
    n, g, key = case['dataset'], case['fold'], case['triple']
    data = h.train(n, g)
    catalog, _ = h.lexicon(n, data)
    query = {k: catalog[k] for k in key.split('+')}
    assert len({entry[1] for entry in query.values()}) == 3
    assert ' · '.join(v[0] for v in query.values()) == case['condition']
    mask = h.states(data, query, key) == 7
    assert mask.sum() == case['train'] > 0
    reduced = data.loc[~mask].reset_index(drop=True)
    omitted = data.loc[mask].reset_index(drop=True)
    counts = np.bincount(h.states(reduced, query, key), minlength=8)
    assert counts[7] == 0 and counts[[6, 5, 3]].min() >= 10
    assert list(counts[[6, 5, 3]]) == [case[k] for k in ['ab', 'ac', 'bc']]
    return reduced, omitted, query


def refit(n, data, query, p):
    # The scenario text and named relationship are given. Relearn all numeric evidence.
    t = h.clean(n, data)
    c, d = h.lexicon(n, t)
    c.update(query)
    states = h.states(t, c, p['triple'])
    assert not (states == 7).any()
    code = h.code(t, d, p['relation'])
    local = h.cells(code[np.isin(states, [3, 5, 6])])
    p.update(base=h.delta(h.cells(code)), local=h.delta(local),
             smaller=int(local.sum(1).min()), skip_change='' if p['reasoned'] else '관계 설명 부족')
    if not direct(p) and (p['smaller'] < 10 or local.sum(0).min() < 5):
        p['skip_change'] = '관계 비교 부족'
    p['target'] = p['base'] + (p['local'] - p['base']) * p['smaller'] / (p['smaller'] + 50)
    if not direct(p) and not np.isfinite(p['local']):
        question, status = p['reason'], '관계 비교 부족'
    else:
        question, _, status = evidence(n, t, c, d, p)
    case = SimpleNamespace(dataset=n, fold=p['fold'], rank=p['rank'], branch='A',
                           source=p['situation'], question=question, condition=p['scenario'],
                           triple=p['triple'], status=status)
    decision = SimpleNamespace(**assess(t, c, d, p, case))
    model = conditional.Cohort(n, data)
    model.cat = c
    model.fit(p['triple'])
    if decision.shift:
        install(model, decision, d, p)
    return model, decision.action, d, status


def ordinary(model, count, seed):
    # Same redraw rule as the reference experiment for invalid generated rows.
    base_dag.N = count
    try:
        return model.generate(None, seed)[0]
    except AssertionError as exc:
        if len(exc.args) != 1 or not isinstance(exc.args[0], tuple):
            raise
        base_dag.N = (count + 1) // 2
        return pd.concat([model.generate(None, seed + offset)[0] for offset in (0, 100000)],
                         ignore_index=True).iloc[:count]


def run(case):
    path = directory(case)
    path.mkdir(parents=True, exist_ok=True)
    if (path/'complete.csv').exists():
        return
    n, g, j = case['dataset'], case['fold'], case['rank']
    train, _, query = split(case)
    given = rules(n, g)[j - 1]
    columns = ['dataset','fold','rank','situation','triple','direction','reason',
               'relation','x','y','z','reasoned','scenario']
    p = {key: given[key] for key in columns}
    assert p['triple'] == case['triple']
    def match(df):
        return h.states(df, query, p['triple']) == 7
    model, action, d, status = refit(n, train, query, p)
    keys = keyed(model.train)
    base = base_dag.Model(n, train)
    t = h.clean(n, train)
    rows = []
    for seed in SEEDS:
        z = draw(model, j, seed, keys, 3400)
        rng = np.random.default_rng([seed, 4303, j])
        size = min(3000, len(z))
        if size:
            if direct(p):
                ix, info = matched_sample(t, z, p, size, rng, status)
            else:
                ix, info = contrast_sample(z, d, p, size, rng, status)
            z = z.iloc[rng.permutation(ix)].reset_index(drop=True)
            assert len(z) == size and match(z).all() and not flags(z, keys).any()
        z.to_pickle(path/f'scenario{seed}.pkl')
        u = ordinary(base, 3000, seed)
        assert len(u) == 3000
        hit = u.loc[match(u)].reset_index(drop=True)
        hit.to_pickle(path/f'baseline{seed}.pkl')
        rows.append(dict(seed=seed, n_fit=len(train), n_condition=int(match(train).sum()),
                         action=action, status=status, type1_matches=len(hit), type2_matches=len(z),
                         unique_synth=len(z.drop_duplicates())))
    # A separate conditional control. Keep natural hits only, never upsample for fidelity.
    pool = ordinary(base, 30000, 77123)
    assert len(pool) == 30000
    same = pool.loc[match(pool)].reset_index(drop=True)
    same.to_pickle(path/'matched.pkl')
    pd.DataFrame(rows).assign(hits_in_30k=len(same)).to_csv(path/'complete.csv',index=False)
    print(n, g, j, action, [r['type2_matches'] for r in rows], len(same), flush=True)


if __name__ == '__main__':
    jobs = cases()
    jobs.sort(key=lambda row: (row['fold'], row['rank'], row['dataset']))
    for a in jobs:
        split(a)
    with get_context('fork').Pool(int(os.getenv('WORKERS','3'))) as workers:
        list(workers.imap_unordered(run, jobs, chunksize=1))
