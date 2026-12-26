"""Retrieve a previously omitted group in a new mixed pool of real customers.
No benchmark centroids, group assignments, uid, or next-month outcome enter a predictor.
"""
import sys,json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from groups import Space,view
from split import dataset,split_masks
from common_eval import regions,match,synth,learner,ranking,SEEDS

def feature_table(rows):
    return view('default',rows.drop(columns='default'))

def scores(train,test,synthetic,ids,registry):
    a,b,c=map(feature_table,[train,test,synthetic])
    space=Space(a)
    x,z,h=[space.encode(q) for q in (a,b,c)]
    assert x.shape[1]==7
    limits=registry['cuts']
    ab,bb,cb=[regions(q,limits) for q in (a,b,c)]
    conditions=[q['conditions'] for q in registry['cards']]
    exact=np.zeros(len(b),bool)
    dist=np.full(len(b),np.inf)
    for i,card in enumerate(conditions,1):
        assert not match(ab,card).any()
        assert match(cb.loc[ids==i],card).all()
        exact|=match(bb,card)
        # Nearest interval on each constrained axis in the training midrank space.
        sq=np.zeros(len(b))
        for k,level in card.items():
            col=space.cols.index(k)
            observed=x[ab[k].eq(level),col]
            assert len(observed)
            offset=z[:,col]-np.clip(z[:,col],observed.min(),observed.max())
            sq+=offset.astype(float)**2
        dist=np.minimum(dist,np.sqrt(sq))
    result={'rule':exact.astype(float),'region':-dist,
            'outlier':cKDTree(x).query(z,k=5,workers=1)[0][:,-1]}
    if len(h):
        xx=np.vstack([x,h])
        yy=np.r_[np.zeros(len(x),int),np.ones(len(h),int)]
        # Same model and sampling seeds for all splits. Labels denote real/synthetic source.
        p=[learner(s,len(x)/len(h)).fit(xx,yy).predict_proba(z)[:,1] for s in SEEDS]
        result['synth']=np.mean(p,axis=0,dtype=np.float64)
    else:result['synth']=np.zeros(len(test))
    return exact,result

def run(root,out):
    _,t,group,fold=dataset(root)
    results=[];logs=[]
    for j in range(1,6):
        for g in (5,4,3,2,1):
            folder=out/'private'/f'C{g}_fold{j}'
            tr,te=split_masks(group,fold,g,j)
            a=t[tr].reset_index(drop=True)
            b=t[te].reset_index(drop=True)
            r=json.loads((folder/'credit_context_log.json').read_text())
            c,ids=synth(folder/'credit_context.csv',a)
            exact,methods=scores(a,b,c,ids,r)
            # The benchmark label is accessed for evaluation only.
            y=(group[te]==g).astype(int)
            logs.append(dict(group=g,fold=j,train=tr.sum(),test=te.sum(),positives=y.sum(),
                        syn_n=len(c),rule_flagged=exact.sum(),rule_tp=y[exact].sum()))
            for zone,mask in [('all',np.ones(len(y),bool)),('outside',~exact)]:
                for method,p in methods.items():
                    results.append(dict(group=g,fold=j,scope=zone,method=method,
                           **ranking(y[mask],p[mask])))
            print('complete',g,j,'positive',y.sum(),'synthetic',len(c),flush=True)
    a=pd.DataFrame(results)
    audit=pd.DataFrame(logs)
    assert (audit.groupby('group').test.sum()==len(t)).all()
    assert audit.groupby('group').positives.sum().tolist()==np.bincount(group)[1:].tolist()
    assert (a[a.scope=='all'].k10==600).all()
    a.to_csv(out/'discovery.csv',index=False)
    audit.to_csv(out/'discovery_audit.csv',index=False)
    keys=['group','scope','method']
    mean=a.groupby(keys,as_index=False).agg(n=('n','sum'),positives=('positives','sum'),budget=('k10','sum'),
                hits=('hits10','sum'),ap=('ap','mean'),auc=('auc','mean'),low_ap=('ap','min'),high_ap=('ap','max'))
    mean['precision']=mean.hits/mean.budget
    mean['recall']=mean.hits/mean.positives
    mean.to_csv(out/'discovery_summary.csv',index=False)
if __name__=='__main__':
    run(*map(Path,sys.argv[1:3]))
