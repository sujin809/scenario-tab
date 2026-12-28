"""Paired re-scoring. The same distance, eligibility and distinct-X budgets in both rounds."""
import os
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import hypergeom
from scipy.spatial import cKDTree
from aligned import h,DEST,rules,direct,pair_scores,SEEDS,PLANS,usable
import evaluate
from tables import raw
from common_split import view
from multiprocessing import get_context
evaluate.observed=view

def compare(job):
    n,g=job
    folder=Path(os.environ['PRIOR_W'])/'output'/n/f'fold{g}'
    now=h.OUT/n/f'fold{g}'
    t=h.train(n,g)
    real=raw(n)
    held=pd.read_pickle(h.SRC/n/f'hidden{g}.pkl')
    c,d=h.lexicon(n,t)
    inputs=list(h.clean(n,t))
    cases=pd.read_csv(DEST/'cases.csv')
    items=[]; audit=[]
    for p in rules(n,g):
        if not usable(p):continue
        j=p['rank']
        frames={(j,s):pd.read_pickle(folder/f'{s}_part{j}.pkl') for s in SEEDS}
        if p['train_hits']==0:
            frames.update({(-j,s):pd.read_pickle(now/f'{s}_part{j}.pkl') for s in SEEDS})
        _,z,ok,people,radius=evaluate.geometry(n,h.SRC/n,real,g,list(frames.values()))
        pos=np.flatnonzero(h.states(held,c,p['triple'])==7)
        meta=dict(dataset=n,fold=g,rank=j,context=p['scenario'],train=p['train_hits'],held=len(pos))
        old=[]
        cursor=0
        for (k,s),frame in frames.items():
            assert (h.states(frame,c,p['triple'])==7).all()
            sp=slice(cursor,cursor+len(frame))
            cursor+=len(frame)
            count=np.zeros(len(pos),bool)
            if len(pos) and ok[sp].any():
                count=cKDTree(z[sp][ok[sp]]).query(people[pos])[0]<=radius[pos]+1e-8
            if k>0:old.append(count)
            if p['train_hits']==0:
                selected=np.flatnonzero(~frame.duplicated(inputs))
                shown=len(pd.read_pickle(now/f'matches{j}.pkl').drop_duplicates(inputs))
                m=min(len(selected),shown)
                neighbors=cKDTree(z[sp][selected]).query_ball_point(people[pos],radius[pos]+1e-8)
                hits=[int(ok[sp][selected[ix]].sum()) for ix in neighbors]
                assert np.array_equal(np.asarray(hits)>0,count)
                prob=hypergeom.sf(0,len(selected),hits,m)
                audit.append(dict(**meta,round='직전' if k>0 else '이번',seed=s,unique_x=len(selected),
                                  equal_n=m,expected_coverage=prob.mean(),all_x_coverage=count.mean()))
        cur=cases[(cases.dataset==n)&(cases.fold==g)&(cases['rank']==j)&(cases.arm=='조건부 생성')]
        assert len(cur)==3
        earlier=pd.concat([frames[j,s] for s in SEEDS],ignore_index=True)
        if direct(p):
            plan=PLANS[n]
            keep=[i for i,_,_ in pair_scores(t,earlier,plan)]
            col,op,cut=plan['forecast']
            forecast=h.mask(earlier.iloc[np.concatenate(keep)][col],cut).mean() if keep else np.nan
        else:
            _,col,cut=d[p['z']]
            forecast=h.mask(earlier[col],cut).mean()
        items.append(dict(**meta,before_once=np.any(old,axis=0).sum(),after_once=cur.once.iloc[0],
                          before_repeat=np.all(old,axis=0).sum(),after_repeat=cur.always.iloc[0],before_forecast=forecast))
    return items,audit

if __name__=='__main__':
    with get_context('fork').Pool(3) as pl:
        data=pl.map(compare,h.JOBS,chunksize=1)
    table=pd.DataFrame([r for a,b in data for r in a])
    behavior=pd.read_csv(DEST/'behavior.csv')
    key=['dataset','fold','rank']
    cols=['assessable','real_extra','control_extra','synthetic_extra','abs_synthetic','abs_control']
    table=table.merge(behavior[key+cols],on=key,how='left',validate='1:1')
    table['abs_previous']=(table.real_extra-table.before_forecast).abs()
    table.to_csv(DEST/'paired.csv',index=False)
    pd.DataFrame([r for a,b in data for r in b]).to_csv(DEST/'exact_budget.csv',index=False)
