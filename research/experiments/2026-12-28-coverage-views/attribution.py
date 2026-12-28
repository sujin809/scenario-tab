"""Trace added coverage to the exact proposal and check distance to the Type 1 sample."""
from multiprocessing import get_context
import os
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.neighbors import NearestNeighbors
from spaces import HERE, OUTPUT, SYNTH, ORIGINAL, SEEDS, rows, Space, encode, REP, VIEWS
from increment import features
from discover import catalog, h

def assignment(name, g, side, part, expected):
    # Reconstruct proposal IDs from archived draws, without resolving overlaps by guesswork.
    seq=[]
    for s in SEEDS:
        draws=[]
        for p in part.itertuples():
            f=SYNTH.parent/name/f'fold{g}'/side/f'{s}_part{p.rank}.pkl'
            draws.append(pd.read_pickle(f).assign(proposal=p.rank))
        seq.append(pd.concat(draws,ignore_index=True).sample(frac=1,random_state=s+111))
    sampled=pd.concat(seq,ignore_index=True).sample(5000,random_state=1227).reset_index(drop=True)
    ids=sampled.pop('proposal')
    pd.testing.assert_frame_equal(expected,sampled,check_exact=True)
    return ids

def run(job):
    name,g=job
    plans=pd.read_csv(HERE.parent/'2026-12-28-edges/results/selected.csv')
    plans=plans[(plans.dataset==name)&(plans.fold==g)]
    real,base,a,b=rows(g,name)
    src=ORIGINAL.parent/name
    held=np.load(src/'labels1227.npy')==g
    train=real[~held].reset_index(drop=True)
    test=real[held].reset_index(drop=True)
    extra=pd.read_pickle(src/f'fold{g}'/'fresh.pkl').iloc[7000:].reset_index(drop=True)
    c,_=catalog(name,h.clean(name,train))
    c.update(h.lexicon(name,train)[0])
    out=[]
    # Mirror before_umap.csv, independent of the evaluation neighborhood sizes.
    x=encode(VIEWS[name][1],[real,base,a,b,extra],name)[len(real):].astype(float)
    ref=NearestNeighbors(n_neighbors=30,algorithm='brute',n_jobs=1).fit(x[:10000])
    radius=np.quantile(ref.kneighbors()[0][:,-1],.9)
    low=ref.kneighbors(x[10000:])[0][:,-1]>=radius
    low_a,low_b,low_extra=np.split(low,[5000,10000])
    # Measure coverage in the evaluation space. The real labels are read for scoring only.
    enc=Space(features(real,name))
    def mat(t):return enc.encode(features(t,name)).astype(float)
    z=mat(real)
    hids=z[held]
    def neighbors(target,queries,k):
        if name=='Credit':return cKDTree(target).query(queries,k=k)[1]
        return NearestNeighbors(n_neighbors=k,algorithm='brute',n_jobs=1).fit(target).kneighbors(queries,return_distance=False)
    kth=neighbors(hids,hids,6)[:,5]
    radii=np.linalg.norm(hids-hids[kth],axis=1)+1e-8
    def cover(t, masks):
        m=mat(t)
        u,rev=np.unique(m,axis=0,return_inverse=True)
        valid=(held[neighbors(z,u,15)].sum(axis=1)>=8)[rev]
        for mask in masks:
            sample=m[valid & mask]
            if not len(sample):
                yield np.zeros(len(hids),bool)
                continue
            ix=neighbors(sample,hids,1).reshape(-1)
            yield np.linalg.norm(hids-sample[ix],axis=1)<=radii
    baseline,=cover(base,[True])
    miss=~baseline
    fresh,low_fresh=cover(extra,[True,low_extra])
    report=dict(dataset=name,fold=g,held=len(test),missed=miss.sum(),low_type1_extra=low_extra.mean(),
                low_type2a=low_a.mean(),low_type2b=low_b.mean(),low_type2=low[:10000].mean(),
                extra_1=(miss&fresh).sum(),low_added_extra=(miss&low_fresh).sum())
    union=np.zeros(len(test),bool)
    strict=union.copy()
    tails=union.copy()
    by_side={}
    for side,t,tail in [('A',a,low_a),('B',b,low_b)]:
        part=plans[plans.branch==side]
        ids=assignment(name,g,side,part,t)
        all_side=np.zeros(len(test),bool)
        exact=all_side.copy()
        *by_rule,low_side=cover(t,[ids.to_numpy()==p.rank for p in part.itertuples()]+[tail])
        for p,hits in zip(part.itertuples(),by_rule):
            cond=h.states(test,c,p.triple)==7
            assigned=ids.to_numpy()==p.rank
            assert (h.states(t[assigned],c,p.triple)==7).all()
            assert (h.states(train,c,p.triple)==7).sum()==p.train
            all_side|=hits
            exact|=hits&cond
            out.append(dict(dataset=name,fold=g,branch=side,condition=p.condition,train=p.train,
                            hidden=cond.sum(),allocated=assigned.sum(),type1_90k=p.type1_pool,
                            missed=(miss&cond).sum(),added_nearby=(miss&hits).sum(),
                            added_same=(miss&hits&cond).sum(),added_extra=(miss&cond&fresh).sum(),
                            only_scenario=(miss&hits&cond&~fresh).sum()))
        union|=all_side
        by_side[side]=exact
        strict|=exact
        tails|=low_side
        report['add_'+side.lower()]=(miss&all_side).sum()
        report['same_'+side.lower()]=(miss&exact).sum()
    # Check which of the same-condition recoveries the full Type 1 bank misses.
    # Only query rows still unmatched after the first 20k. Avoid a 90k x 49k allocation.
    remaining=miss & strict & ~fresh
    report['same_after_20k']=remaining.sum()
    if remaining.any():
        ref=mat(pd.read_pickle(src/f'fold{g}'/'reference.pkl'))
        ids=np.flatnonzero(remaining)
        for start in range(0,len(ids),32):
            sel=ids[start:start+32]
            from scipy.spatial.distance import cdist
            risk=cdist(hids[sel],ref)<=radii[sel,None]
            cols=np.flatnonzero(risk.any(axis=0))
            if len(cols):
                near=neighbors(z,ref[cols],15)
                valid=held[near].sum(axis=1)>=8
                remaining[sel]=(risk[:,cols] & valid).sum(axis=1)==0
    report['same_after_110k']=remaining.sum()
    for side,exact in by_side.items():
        report[f'same_{side.lower()}_after_110k']=(remaining&exact).sum()
    report.update(either=(miss&union).sum(),same_condition=(miss&strict).sum(),
                  low_added_type2=(miss&tails).sum(),same_and_low_area=(miss&strict&tails).sum())
    print(name,g,report['either'],report['same_condition'],flush=True)
    return out,report

if __name__=='__main__':
    jobs=[(n,g) for n in REP for g in range(5)]
    with get_context('fork').Pool(int(os.getenv('SCORE_WORKERS',3))) as pool:
        data=pool.map(run,jobs,chunksize=1)
    details=pd.DataFrame([r for out,_ in data for r in out])
    table=pd.DataFrame([r for _,r in data])
    for n in REP:
        prev=pd.read_csv(OUTPUT/(('' if n=='Credit' else n+'_')+'increment.csv')).query('k==5')
        for col in ['fold','held','missed','add_a','add_b','either','extra_1']:
            np.testing.assert_array_equal(prev[col],table[table.dataset==n][col])
    details.to_csv(OUTPUT/'matching_conditions.csv',index=False)
    table.to_csv(OUTPUT/'support.csv',index=False)
