"""Evaluate each frozen specification separately. Never credit a mixture neighbor to a proposal."""
from multiprocessing import get_context
import os
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import hypergeom
from sklearn.neighbors import NearestNeighbors
from tables import raw,Space,SEEDS
from discover import R,OUT,h,catalog,rules
from common_split import view
from collisions import keyed,flags
from aligned import direct,PLANS,pair_scores
from recovery import discretize,compare

labels=pd.read_csv(R/'groups.csv').set_index(['dataset','fold']).group
plans=pd.read_csv(R/'selected.csv')
def run(job):
    n,g=job
    folder=OUT/n/f'fold{g}'
    real=raw(n)
    test=np.load(h.SRC/n/'labels1227.npy')==g
    t=h.train(n,g)
    held=real[test].reset_index(drop=True)
    assert t.equals(real[~test].reset_index(drop=True))
    c,d=catalog(n,t)
    c.update(h.lexicon(n,t)[0])
    mapper=Space(view(n,real))
    coords=mapper.encode(view(n,real)).astype(float)
    target=coords[test]
    radius=cKDTree(target).query(target,k=6)[0][:,5]+1.e-8
    clean=h.clean(n,t)
    cols=list(clean)
    observed=np.logical_and.reduce([held[k].isin(clean[k]).to_numpy() for k in cols])
    train_keys=keyed(t.drop(columns='PageValues',errors='ignore'))
    real_keys=keyed(held.drop(columns='PageValues',errors='ignore'))
    knn=NearestNeighbors(n_neighbors=15,algorithm='brute',n_jobs=1).fit(coords) if n=='Adult' else cKDTree(coords)
    local=plans[(plans.dataset==n)&(plans.fold==g)]
    res=[]; audit=[]; utility=[];equal=[]
    basic={s:pd.read_pickle(h.SRC/n/f'fold{g}'/f'{s}_0.pkl') for s in SEEDS}
    for a in local.itertuples():
        side=a.branch
        path=folder/side
        j=a.rank
        p=rules(n,g)[j-1]
        def matches(x):return h.states(x,c,a.triple)==7
        assert matches(t).sum()==a.train and ((a.train==0)==(side=='B'))
        pos=np.flatnonzero(matches(held))
        eh=held.iloc[pos]
        meta=dict(dataset=n,fold=g,group=labels[n,g],branch=side,rank=j,condition=a.condition,
                  train=a.train,hidden=len(pos),distinct_held=len(eh.drop_duplicates(cols)),known=int(observed[pos].sum()),
                  type1_pool=a.type1_pool,min_pair=min(a.ab,a.ac,a.bc),size=a.size)
        frames={}
        pool=pd.read_pickle(path/f'matches{j}.pkl')
        rng=np.random.default_rng([1227,g,j])
        for s in SEEDS:
            frames['시나리오',s]=pd.read_pickle(path/f'{s}_part{j}.pkl')
            frames['기본 합성',s]=basic[s].loc[matches(basic[s])].reset_index(drop=True)
            if a.type1_pool:frames['조건 합성 재추출',s]=pd.read_pickle(path/f'{s}_control{j}.pkl')
            if side=='A':frames['조건 실측 재추출',s]=t.loc[matches(t)].sample(a.size,replace=True,random_state=s).reset_index(drop=True)
        if a.type1_pool:frames['후보',0]=pool
        # Geometry is computed once per unique feature vector, before any projection.
        off=np.cumsum([0]+[len(f) for f in frames.values()])
        spans={k:slice(i,l) for k,i,l in zip(frames,off,off[1:])}
        allrows=pd.concat(list(frames.values()),ignore_index=True)
        assert matches(allrows).all()
        z=mapper.encode(view(n,allrows)).astype(float)
        dist={}
        if len(pos):
            unique,rev=np.unique(z,axis=0,return_inverse=True)
            idx=knn.kneighbors(unique,return_distance=False) if n=='Adult' else knn.query(unique,k=15)[1]
            ok=(test[idx].sum(1)>=8)[rev]
            hx,fx=discretize(t,[eh,allrows],cols)
        else:ok=np.zeros(len(allrows),bool)
        ignore={c[k][1] for k in a.triple.split('+')}
        if direct(p):
            plan=PLANS[n]
            ignore.update({plan['measure'][0],plan['target'][0],plan['match'],*[r[0] for r in plan['scope']]})
        else:ignore.update([d[p['x']][1],d[p['y']][1]])
        keep=[i for i,col in enumerate(cols) if col not in ignore]
        record=dict(**meta)
        distinct={}
        for k,f in frames.items():
            arm,s=k
            ix=spans[k]
            ux=np.flatnonzero(~f.duplicated(cols))
            distinct[k]=ux
            neighbors=[[] for _ in pos]
            if len(pos) and ok[ix].any():
                within=np.flatnonzero(ok[ix])
                found=cKDTree(z[ix][within]).query_ball_point(target[pos],radius[pos])
                neighbors=[within[b] for b in found]
            dist[k]=neighbors
            nclose=len(set(r for b in neighbors for r in b))
            if arm=='후보':continue
            train_copy=held_copy=None
            if arm=='시나리오':
                assert len(f)==a.size and not flags(f,train_keys).any()
                train_copy=0
                held_copy=flags(f,real_keys).sum()
            audit.append(dict(**meta,arm=arm,seed=s,generated=len(f),distinct=len(ux),near=nclose,
                            real_hits=sum(len(b)>0 for b in neighbors),train_copies=train_copy,hidden_copies=held_copy))
        for arm,prefix in [('시나리오','ours'),('기본 합성','basic'),('조건 합성 재추출','matched'),('조건 실측 재추출','real')]:
            if (arm,101) not in frames:continue
            marks=np.array([[len(b)>0 for b in dist[arm,s]] for s in SEEDS],dtype=bool)
            rows=[q for q in audit if q['branch']==side and q['rank']==j and q['arm']==arm]
            record[prefix+'_hits']=' / '.join(map(str,marks.sum(1)))
            record[prefix+'_once']=marks.any(0).sum()
            record[prefix+'_repeat']=marks.all(0).sum()
            record[prefix+'_known_repeat']=(marks.all(0)&observed[pos]).sum()
            record[prefix+'_near']=sum(r['near'] for r in rows)
            record[prefix+'_unique']=np.mean([r['distinct'] for r in rows])
            record[prefix+'_generated']=sum(r['generated'] for r in rows)
        res.append(record)
        if len(pos) and a.type1_pool:
            for s in SEEDS:
                size=min(len(distinct['후보',0]),len(distinct['시나리오',s]))
                for k in [('후보',0),('시나리오',s)]:
                    u=distinct[k]
                    counts=[np.isin(q,u).sum() for q in dist[k]]
                    expected=hypergeom.sf(0,len(u),counts,size).mean()
                    tv=np.mean([compare(fx[spans[k]][rng.choice(u,size,replace=False)],hx,keep)[1] for _ in range(10)])
                    equal.append(dict(**meta,arm=k[0],seed=s,equal_n=size,expected_reach=expected,pair=tv))
        def behavior(f):
            if not len(f):return 0,np.nan,np.nan
            if direct(p):
                arr=list(pair_scores(t,f.reset_index(drop=True),plan))
                if not arr:return 0,np.nan,np.nan
                ind=np.concatenate([k for k,_,_ in arr])
                col,op,v=plan['forecast']
                return len(ind),np.concatenate([r for _,r,_ in arr]).mean(),h.mask(f.iloc[ind][col],v).mean()
            _,col,cut=d[p['z']]
            return len(f),h.delta(h.cells(h.code(f,d,p['relation']))),h.mask(f[col],cut).mean()
        r=dict(**meta)
        for key,f in [('held',eh),('pool',pool),('ours',pd.concat([frames['시나리오',s] for s in SEEDS],ignore_index=True))]:
            r[key+'_eligible'],r[key+'_measure'],r[key+'_extra']=behavior(f)
        r['sufficient']=min(r[k+'_eligible'] for k in ['held','pool','ours'])>=20
        utility.append(r)
    print(n,g,[(v['branch'],v['hidden'],v['ours_repeat']) for v in res],flush=True)
    return res,audit,utility,equal

if __name__=='__main__':
    with get_context('fork').Pool(int(os.getenv('WORKERS',2))) as w:
        data=w.map(run,sorted(h.JOBS,key=lambda j:j[0]!='Credit'),chunksize=1)
    for j,tag in enumerate(['cases','seeds','behavior','equal']):
        pd.DataFrame([row for part in data for row in part[j]]).sort_values(['branch','dataset','fold','rank']).to_csv(R/f'{tag}.csv',index=False)
