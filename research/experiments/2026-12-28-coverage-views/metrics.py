"""Coordinate diagnostics are descriptive only. Never optimize the view to increase separation."""
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from spaces import OUTPUT,ORIGINAL,rows,encode,REP,COUNT,path,VIEWS

MODES=['joint','real','type1']
def measure(x,tag,mode,p=2):
    _,t,a,b=np.split(x,[-20000,-10000,-5000])
    assert len(t)==10000 and len(a)==len(b)==5000
    ref=cKDTree(t)
    ks=[10,30,50]
    base=ref.query(t,k=[i+1 for i in ks],p=p)[0]
    dist=ref.query(np.vstack([a,b]),k=ks,p=p)[0]
    rec=[]
    for j,k in enumerate(ks):
        for cut in [.90,.95]:
            radius=np.quantile(base[:,j],cut)
            low=dist[:,j]>=radius
            rec.append(dict(view=tag,fit=mode,k=k,quantile=cut,threshold=radius,
                             type1=(base[:,j]>=radius).mean(),type2a=low[:5000].mean(),
                             type2b=low[5000:].mean(),combined=low.mean()))
    return rec

def tables(names):
    results=[]
    for name in names:
        rec=[]
        for mode in MODES:
            for tag in VIEWS[name]:
                x=np.load(path(name)/f'{tag}-{mode}.npy')
                assert x.shape==(COUNT[name]+20000,2)
                rec.extend(measure(x,tag,mode))
        rec.extend(measure(np.load(path(name)/'train_only_joint.npy'),VIEWS[name][-1],'train_joint'))
        frame=pd.DataFrame(rec)
        frame.insert(0,'dataset',name)
        results.append(frame)
    df=pd.concat(results,ignore_index=True)
    print(df.query('k==30 and quantile==.90').round(4).to_string(index=False))
    df.to_csv(OUTPUT/'map_density.csv',index=False)

def source_space(name):
    from scipy.spatial.distance import cdist
    g=REP[name]
    r,t,a,b=rows(g,name)
    control=pd.read_pickle(ORIGINAL.parent/name/f'fold{g}'/'fresh.pkl').iloc[7000:].reset_index(drop=True)
    records=[]
    for tag in VIEWS[name]:
        data=encode(tag,[r,t,a,b,control],name)[len(r):].astype(float)
        dist='cityblock' if tag.startswith('raw') else 'euclidean'
        # One distance table per chunk. Exclude each Type 1 query's own row.
        d=[]
        for i in range(0,len(data),500):
            block=cdist(data[i:i+500],data[:10000],metric=dist)
            if i<10000:block[np.arange(len(block)),i+np.arange(len(block))]=np.inf
            block.partition([9,29,49],axis=1)
            d.append(block[:,[9,29,49]])
        d=np.vstack(d)
        for j,k in enumerate([10,30,50]):
            for cut in [.9,.95]:
                radius=np.quantile(d[:10000,j],cut)
                low=d[:,j]>=radius
                records.append(dict(dataset=name,view=tag,k=k,quantile=cut,threshold=radius,
                    type1=low[:10000].mean(),type2a=low[10000:15000].mean(),type2b=low[15000:20000].mean(),
                    combined=low[10000:20000].mean(),extra_1=low[20000:].mean()))
        print(name,tag,records[-4],flush=True)
    pd.DataFrame(records).to_csv(path(name)/'source.csv',index=False)

if __name__=='__main__':
    for name in REP:
        source_space(name)
    pd.concat([pd.read_csv(path(n)/"source.csv") for n in REP],ignore_index=True).to_csv(OUTPUT/"before_umap.csv",index=False)
    tables(REP)
