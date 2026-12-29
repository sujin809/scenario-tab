"""Evaluate fixed, nested budgets on masked customers. Never pass hits to the generator."""
import time
from multiprocessing import get_context
from pathlib import Path
import numpy as np
import pandas as pd

import fixed
from more import OUT, JOBS, SEEDS, ex
from reach import blind_test

BASE = Path(__file__).resolve().parent.parent/'2026-12-28-observed'/'results'
BUDGETS = [3000, 9000, 18000, 30000]


def evaluate(key):
    n,g,_ = key
    d = OUT/f'{n}_{g}'
    for i in range(1800):
        if (d/'checked').exists():
            break
        time.sleep(1)
    assert (d/'checked').exists()
    previous = pd.read_csv(BASE/'folds.csv').set_index(['dataset','fold']).loc[n,g]
    held, hit = blind_test(key)
    mask = np.load(fixed.DATA/n/'labels1227.npy')==g
    assert len(held)==mask.sum()==previous.hidden
    pd.testing.assert_frame_equal(held,pd.read_pickle(fixed.DATA/n/f'hidden{g}.pkl'))
    reference = np.load(fixed.CACHE/f'{n}_{g}_hits.npz')
    cache = d/'batches.npz'
    if not cache.exists():
        data = {}
        for label,arm in [('type1','ordinary'),('type2','scenario')]:
            blocks = []
            for s in [*fixed.SEEDS,*SEEDS]:
                src = ex.dest(key) if s in fixed.SEEDS else d
                batch = pd.read_pickle(src/f'{arm}_{s}.pkl')
                assert len(batch)==3000
                blocks.append(hit(batch,np.arange(len(held)))[0])
            data[label]=np.stack(blocks)
        # Also compare only the hidden rows matching the proposed conditions.
        matched = np.zeros(len(held),bool)
        specific = np.zeros_like(data['type2'])
        train = ex.fit_table(key)
        for card in ex.cards(key).itertuples():
            _,q = ex.specification(key,train,card)
            ids = np.flatnonzero(ex.h.states(held,q,card.triple)==7)
            matched[ids] = True
            if len(ids):
                for i,s in enumerate([*fixed.SEEDS,*SEEDS]):
                    src = ex.dest(key) if s in fixed.SEEDS else d
                    z = pd.read_pickle(src/f'scenario_{s}_{card.rank}.pkl')
                    specific[i,ids] |= hit(z,ids)[0]
        np.savez_compressed(cache,**data,matched=matched,specific=specific)
    data = np.load(cache)
    a,b = [np.logical_or.accumulate(data[c],axis=0) for c in ['type1','type2']]
    spec = np.logical_or.accumulate(data['specific'],axis=0)
    for label,c in [('type1',a),('type2',b)]:
        np.testing.assert_array_equal(c[2],reference[label])
    assert spec[2].sum()==previous.matched_reached and data['matched'].sum()==previous.matched
    stats=[]
    for count in BUDGETS:
        i = count//3000-1
        one,two = a[i],b[i]
        stats.append(dict(dataset=n,fold=g,group=previous.group,hidden=len(held),
                          per_type=count,type1=one.sum(),type2=two.sum(),
                          type1_only=(one&~two).sum(),type2_only=(two&~one).sum(),
                          both=(one&two).sum(),neither=(~one&~two).sum(),
                          union=(one|two).sum(),type2_beyond_type1_9k=(two&~a[2]).sum(),
                          type2_beyond_type2_9k=(two&~b[2]).sum(),
                          type2_beyond_both_9k=(two&~b[2]&~a[2]).sum(),
                          matched=data['matched'].sum(),matched_reached=spec[i].sum()))
    # Same total budget as 30k Type 1, after beginning with the same first 9k Type 1.
    compare = dict(dataset=n,fold=g,group=previous.group,hidden=len(held),initial=a[2].sum(),
                   type1_extra=(a[9]&~a[2]).sum(),type2_extra=(b[6]&~a[2]).sum(),
                   type1_total=a[9].sum(),mixed_total=(a[2]|b[6]).sum())
    print(n,g,'T2',[int(r['type2']) for r in stats],flush=True)
    return stats,compare


if __name__ == '__main__':
    with get_context('fork').Pool(2) as pool:
        outputs = pool.map(evaluate,JOBS,chunksize=1)
    result = pd.DataFrame([r for stats,_ in outputs for r in stats]).sort_values(['dataset','fold','per_type'])
    result.to_csv('results/coverage.csv',index=False)
    totals = result.drop(columns=['fold','group']).groupby(['dataset','per_type']).sum().reset_index()
    totals.to_csv('results/totals.csv',index=False)
    pd.DataFrame([s for _,s in outputs]).sort_values(['dataset','fold']).to_csv('results/budget.csv',index=False)
