"""Additional coverage counts real rows, not synthetic rows. No UMAP coordinates enter here."""
import os,sys
from multiprocessing import get_context
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from spaces import rows,ORIGINAL,OUTPUT,HERE,Space,behavior,REP,path,observed,TARGET

from sklearn.neighbors import NearestNeighbors

def features(t,name):
    if name!='Credit':
        v=t.drop(columns=[TARGET[name],'PageValues'],errors='ignore')
        b=observed(name,t)
        return pd.concat([b,v.drop(columns=b.columns)],axis=1)
    return pd.concat([behavior(t),t[['AGE','LIMIT_BAL','SEX','MARRIAGE','EDUCATION']]],axis=1)

def run(job):
    name,fold=job
    src=ORIGINAL.parent/name
    root=src/f'fold{fold}'
    real,base,a,b=rows(fold,name)
    f=pd.read_pickle(root/'fresh.pkl')
    pd.testing.assert_frame_equal(base,pd.concat([pd.read_pickle(root/'101_0.pkl'),f.iloc[:7000]],ignore_index=True))
    extra=f.iloc[7000:].reset_index(drop=True)
    assert len(extra)==10000
    reference=pd.read_pickle(root/'reference.pkl')
    assert len(reference)==90000
    held=np.load(src/'labels1227.npy')==fold
    assert real.loc[held].reset_index(drop=True).equals(pd.read_pickle(src/f'hidden{fold}.pkl'))
    encoder=Space(features(real,name))
    def matrix(t):return encoder.encode(features(t,name)).astype(float)
    z=matrix(real)
    def neighbors(target,queries,k):
        if name=='Credit':return cKDTree(target).query(queries,k=k)[1]
        return NearestNeighbors(n_neighbors=k,algorithm='brute',n_jobs=1).fit(target).kneighbors(queries,return_distance=False)
    def distance(target,queries):
        if name=='Credit':return cKDTree(target).query(queries)[0]
        idx=neighbors(target,queries,1)[:,0]
        return np.linalg.norm(queries-target[idx],axis=1)
    def limits(x,ks):
        index=neighbors(x,x,max(ks)+1)
        return np.column_stack([np.linalg.norm(x-x[index[:,k]],axis=1) for k in ks])+1e-8
    group=cKDTree(z[held])
    kth=[3,5,10]
    radii=group.query(group.data,k=[k+1 for k in kth])[0]+1e-8 if name=='Credit' else limits(group.data,kth)
    combined=pd.concat([base,a,b,extra,reference],ignore_index=True)
    allx=matrix(combined)
    assert len(allx)==120000
    # Same 15-neighbor majority and fifth-neighbor radius as main evaluation.
    q,rev=np.unique(allx,axis=0,return_inverse=True)
    near=neighbors(z,q,15)
    local=(held[near].sum(axis=1)>=8)[rev]
    def dist(s,t):
        values=allx[s:t][local[s:t]]
        if not len(values):return np.full(held.sum(),np.inf)
        return distance(values,group.data)
    d0=dist(0,10000)
    da=dist(10000,15000)
    db=dist(15000,20000)
    five=[dist(j,j+5000) for j in range(20000,120000,5000)]
    ten=[np.minimum(*five[j:j+2]) for j in range(0,20,2)]
    rec=[]; controls=[]
    for j,k in enumerate(kth):
        r=radii[:,j]
        miss=d0>r
        A,B=(da<=r)&miss,(db<=r)&miss
        fresh=(ten[0]<=r)&miss
        big=np.minimum.reduce(ten)<=r
        g=dict(fold=fold,k=k,held=int(held.sum()),covered=int((~miss).sum()),missed=int(miss.sum()),
               add_a=A.sum(),add_b=B.sum(),either=(A|B).sum(),both=(A&B).sum(),
               extra_1=fresh.sum(),only_scenario=((A|B)&~fresh).sum(),only_extra=(fresh&~(A|B)).sum(),
               missed_after_110k=(miss&~big).sum(),a_after_110k=(A&~big).sum(),b_after_110k=(B&~big).sum(),
               either_after_110k=((A|B)&~big).sum())
        for m,ds in [(5000,five),(10000,ten)]:
            counts=[int(((v<=r)&miss).sum()) for v in ds]
            g.update({f'control_{m}_{stat}':val for stat,val in zip(['min','mean','max'],[min(counts),np.mean(counts),max(counts)])})
            controls.extend(dict(fold=fold,k=k,budget=m,block=i,added=value) for i,value in enumerate(counts))
        rec.append(g)
        if fold==REP[name] and k==5:
            np.savez_compressed(path(name)/'held.npz',index=np.flatnonzero(held),miss=miss,a=A,b=B,extra=fresh)
    # Secondary: all real rows including training, with no cluster-membership constraint.
    full_radius=limits(z,[5])[:,0]
    def full(start,end):return distance(allx[start:end],z)<=full_radius
    baseline=full(0,10000)
    supplemental=[full(u,v)&~baseline for u,v in [(10000,15000),(15000,20000),(20000,30000)]]
    fa,fb,fe=supplemental
    allrec=dict(fold=fold,rows=len(z),covered=baseline.sum(),missed=(~baseline).sum(),
                add_a=fa.sum(),add_b=fb.sum(),either=(fa|fb).sum(),extra_1=fe.sum())
    print(name,fold,rec[1]['either'],rec[1]['extra_1'],flush=True)
    return rec,controls,[allrec]

if __name__=='__main__':
    labels=pd.read_csv(HERE.parent/'2026-12-28-edges/results/groups.csv')
    for name in sys.argv[1:] or REP:
        with get_context('fork').Pool(int(os.getenv('SCORE_WORKERS',2))) as p:
            runs=p.map(run,[(name,g) for g in range(5)],chunksize=1)
        for i,tag in enumerate(['increment','controls','all_real']):
            df=pd.DataFrame([row for out in runs for row in out[i]])
            df.insert(1,'group',df.fold.map(labels[labels.dataset==name].set_index('fold').group))
            df.to_csv(OUTPUT/((name+'_' if name!='Credit' else '')+tag+'.csv'),index=False)
