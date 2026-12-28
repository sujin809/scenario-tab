"""Retrospective set intersections. Reuse frozen real splits, samples and distance rules."""
import os
from pathlib import Path
from multiprocessing import get_context

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from common_split import view, DATA, NAMES
from masks import EXCLUDE
from tables import raw, OUT, SEEDS
import evaluate
import hypotheses_first as h

evaluate.observed = view
HERE = Path(__file__).resolve().parent
PREV = HERE.parent / '2026-12-28-common' / 'results'
SCORES = pd.read_csv(PREV/'scores.csv')
CASES = pd.read_csv(PREV/'cases.csv')
ARMS = {'basic':'0', 'ours':'1', 'matched':'match1'}


def support(n, train, hidden):
    """Match all categorical levels. Audit numeric interpolation and exact raw values separately."""
    t, v = h.clean(n, train), h.clean(n, hidden)
    assert t.shape[1] == {'Credit':20, 'Adult':12, 'Shoppers':16}[n]
    cats = [k for k in t if t[k].dtype == object]
    nums = [k for k in t if k not in cats]
    seen = np.logical_and.reduce([v[k].isin(t[k]).to_numpy() for k in cats])
    exact = seen & np.logical_and.reduce([v[k].isin(t[k]).to_numpy() for k in nums])
    inside = seen & np.logical_and.reduce([v[k].between(t[k].min(),t[k].max()).to_numpy() for k in nums])
    assert not (exact & ~inside).any()
    return {'all':np.ones(len(v), dtype=bool), 'levels_and_range':inside, 'exact':exact}, seen


def pattern_visits(n,g,hidden,frames,spans,z,valid,people,radius):
    """Any patterns are selected strictly on real data. A hit must match the same
    hidden row AND the same specific triple in each repeat. Rows count once."""
    patterns = np.load(Path(os.environ['W'])/'partial'/f'{n}-{g}.npy')
    x = hidden.drop(columns=EXCLUDE,errors='ignore').reset_index(drop=True)
    order = sorted([key for key in frames if key[0] in ARMS])
    y = pd.concat([x]+[frames[key][x.columns] for key in order],ignore_index=True)
    assert not y.isna().any().any()
    codes = np.column_stack([pd.factorize(y[k])[0] for k in x.columns])
    people_idx = np.unique(patterns[:,0])
    start = len(x)
    edges = {}
    for key in order:
        span = spans[key]
        mask = valid[span]
        hits = np.zeros(len(patterns),dtype=bool)
        if mask.any() and len(people_idx):
            samples = codes[start:start+len(mask)][mask]
            tree = cKDTree(z[span][mask])
            nearby = tree.query_ball_point(people[people_idx],radius[people_idx]+1e-8)
            by_row = np.argsort(patterns[:,0])
            borders = np.searchsorted(patterns[by_row,0],np.r_[people_idx,len(x)])
            for i,neighbors,lo,hi in zip(people_idx,nearby,borders[:-1],borders[1:]):
                if not neighbors:continue
                ids = by_row[lo:hi]
                matches = samples[neighbors]==codes[i]
                hits[ids] = matches[:,patterns[ids,1:4]].all(axis=2).any(axis=0)
        edges[key] = hits
        start += len(mask)
    assert start == len(y)
    out = []
    for part,sel in [('exact',np.ones(len(patterns),bool)),('balanced',patterns[:,4]==1)]:
        row = patterns[sel,0]
        def mark(flag):
            return np.bincount(row[flag],minlength=len(x))>0
        repeats,ever = {},{}
        for arm in ARMS:
            yes = np.stack([edges[arm,s][sel] for s in SEEDS])
            repeats[arm],ever[arm] = mark(yes.all(0)),mark(yes.any(0))
        a,b,c = (repeats[k] for k in ARMS)
        out.append(dict(scope=part,eligible=len(np.unique(row)),type1_all=a.sum(),type2_all=b.sum(),
                        matched_all=c.sum(),type2_only=(b&~ever['basic']).sum(),
                        type1_only=(a&~ever['ours']).sum(),
                        type2_only_both=(b&~ever['basic']&~ever['matched']).sum(),
                        matched_only_both=(c&~ever['basic']&~ever['ours']).sum()))
    return out


def audit(job):
    n,g = job
    scores = SCORES[(SCORES.dataset==n)&(SCORES.fold==g)]
    rules = CASES[(CASES.dataset==n)&(CASES.fold==g)]
    assert len(rules) > 0 and rules.allocation.sum() == 3000
    directory = OUT/n/f'fold{g}'
    real = raw(n)
    group = np.load(DATA/n/'labels1227.npy') == g
    t, hidden = [real[m].reset_index(drop=True) for m in (~group,group)]
    assert t.equals(pd.read_pickle(DATA/n/f'train{g}.pkl'))
    assert hidden.equals(pd.read_pickle(DATA/n/f'hidden{g}.pkl'))
    checks, seen = support(n,t,hidden)
    meta = dict(dataset=n,fold=g,group=scores.group.iloc[0],held=len(hidden),levels=int(seen.sum()))
    frames = {(arm,s):pd.read_pickle(directory/f'{s}_{tag}.pkl')
              for arm,tag in ARMS.items() for s in SEEDS}
    unseen = rules[rules.train_hits==0]
    for r in unseen.itertuples():
        for s in SEEDS:
            frames[r.rank,s] = pd.read_pickle(directory/f'{s}_part{r.rank}.pkl')
    _, z, valid, people, radius = evaluate.geometry(n, DATA/n, real, g, list(frames.values()))
    offsets = np.cumsum([0]+[len(a) for a in frames.values()])
    spans = {k:slice(i,j) for k,i,j in zip(frames,offsets,offsets[1:])}

    def reached(key, eligible=None):
        index = spans[key]
        mask = valid[index]
        if eligible is not None:
            mask = mask & eligible
        pts = z[index][mask]
        if not len(pts):
            return np.zeros(len(people),dtype=bool)
        return cKDTree(pts).query(people)[0] <= radius + 1e-8

    visits = {a:np.stack([reached((a,s)) for s in SEEDS]) for a in ARMS}
    for row in scores.itertuples():
        assert visits[row.arm][SEEDS.index(row.seed)].sum() == row.hit
    a,b,c = (visits[k] for k in ['basic','ours','matched'])
    counts = dict(type1_all=a.all(0), type2_all=b.all(0), matched_all=c.all(0),
                  type1_only=a.all(0)&~b.any(0), type2_only=b.all(0)&~a.any(0),
                  type2_only_both=b.all(0)&~a.any(0)&~c.any(0))
    rows = []
    for name,eligible in checks.items():
        rows.append(dict(**meta,scope=name,eligible=int(eligible.sum()),
                         **{k:int((v & eligible).sum()) for k,v in counts.items()}))
    # Require a real person and a generated row to both satisfy the frozen rule.
    cases = []
    dictionary,_ = h.lexicon(n,t)
    for r in rules.itertuples():
        def same(table):
            return np.asarray(h.states(table,dictionary,r.triple)==7)
        exact_condition = same(hidden)
        assert exact_condition.sum() == r.held_hits and same(t).sum() == r.train_hits
        entered = np.stack([reached(('ours',s),same(frames['ours',s])) for s in SEEDS])
        for arm in ['basic','ours','matched']:
            patterns = np.stack([same(frames[arm,s]) for s in SEEDS])
            arrival = np.stack([reached((arm,s),sel) for s,sel in zip(SEEDS,patterns)])
            if arm=='ours':
                assert np.array_equal(entered,arrival)
            for j,s in enumerate(SEEDS):
                mark = dict(**meta,rank=r.rank,scenario=r.scenario,train=r.train_hits,
                            hidden=r.held_hits,arm=arm,seed=s,matching_generated=int(patterns[j].sum()),
                            same_rule_near=int((arrival[j]&exact_condition).sum()),
                            same_rule_all_seeds=int((arrival.all(0)&exact_condition).sum()))
                if r.train_hits==0:
                    mark.update(inside=int((checks['levels_and_range']&exact_condition).sum()),
                                raw_exact=int((checks['exact']&exact_condition).sum()))
                    if arm=='ours':
                        own = reached((r.rank,s))
                        assert same(frames[r.rank,s]).all()
                        inputs = h.clean(n,frames[r.rank,s])
                        mark.update(distinct_inputs=len(inputs.drop_duplicates()),
                                    input_match=len(inputs.merge(hidden.loc[exact_condition,inputs.columns].drop_duplicates())),
                                    own_near=int(own.sum()),own_same=int((own&exact_condition).sum()),
                                    own_same_unique=int((own&exact_condition&~a.any(0)&~c.any(0)).sum()))
                cases.append(mark)
    print(n,g,rows[0]['type2_only'],flush=True)
    strict = [dict(**meta,**r) for r in pattern_visits(n,g,hidden,frames,spans,z,valid,people,radius)]
    return rows,cases,strict


if __name__=='__main__':
    with get_context('fork').Pool(int(os.getenv('WORKERS',2))) as workers:
        results = workers.map(audit,[(n,g) for n in NAMES for g in range(5)])
    for i,name in enumerate(['reach','cohorts','intersections']):
        frame = pd.DataFrame([row for data in results for row in data[i]])
        frame.to_csv(HERE/(name+'.csv'),index=False,float_format='%.0f')
