"""Supplementary analysis. Keep only sparse Type 1 candidates, then resample to size."""
from reach import join,rows,blind_test,given_test,Density,inspect
from design import *
import time

def check(key):
    n,g,j=key
    d=dest(key)
    t=fit_table(key)
    density=Density(n,t,pd.read_pickle(d/'selection.pkl'))
    sparse=[]
    copies=[]
    for z,seed in zip(rows(d,'tail'),SEEDS):
        subset=z[density.low(z)]
        assert 0<len(subset)<3000
        sparse.append(subset)
        copies.append(subset.sample(3000,replace=True,random_state=12800+seed))
    test,hit=given_test(key) if j else blind_test(key)
    masks={}
    for a in cards(key).itertuples():
        p,q,r=inspect(key,t,a)
        masks[a.rank]=np.flatnonzero(h.states(test,q,a.triple)==7)
    targets=np.unique(np.concatenate(list(masks.values())))
    base=evaluation_base(key)
    ids=targets[~hit(base,targets)[0]]
    rare=Density(n,t,base).low(test.iloc[ids])
    def covered(z):
        return hit(z,ids)[0] if len(ids) else np.zeros(0,dtype=bool)
    strict=covered(join(copies))
    every=covered(join(sparse))
    ordinary=covered(join(rows(d,'ordinary')))
    tail=covered(join(rows(d,'tail')))
    assert not (strict&~every).any() and not (every&~tail).any()
    out=np.zeros(len(test),bool)
    for rank,targets in masks.items():
        idx=np.intersect1d(ids,targets)
        if not len(idx):continue
        parts=[pd.read_pickle(d/f'scenario_{s}_{rank}.pkl') for s in SEEDS]
        out[idx]|=hit(join(parts),idx)[0]
    combined=ordinary|tail
    bonus=out[ids]&~combined
    r=dict(**meta(key),missed=len(ids),low_missed=rare.sum(),sparse_rows=len(join(sparse)),
           strict_added=strict.sum(),strict_rare=(strict&rare).sum(),all_sparse_added=every.sum(),
           all_sparse_rare=(every&rare).sum(),ordinary_added=ordinary.sum(),tail_added=tail.sum(),
           scenario_added=out.sum(),combined_added=combined.sum(),unique_added=bonus.sum(),
           unique_rare=(bonus&rare).sum(),controls_only=(combined&~out[ids]).sum())
    pd.DataFrame([r]).to_csv(d/'pure.csv',index=False)
    print(*key,r['strict_added'],r['unique_added'],flush=True)

if __name__=='__main__':
    for key in JOBS:
        while not (dest(key)/'draw.done').exists():time.sleep(2)
        if not (dest(key)/'pure.csv').exists():check(key)
    pd.concat([pd.read_csv(dest(k)/'pure.csv') for k in JOBS]).to_csv(R/'low_only.csv',index=False)
