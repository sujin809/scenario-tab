"""Post-hoc audit of already frozen Credit proposals. Run from sjds_v3 with sjds_cluster and sjds_dag on PYTHONPATH."""
from pathlib import Path
from itertools import combinations
import json,sys
import numpy as np,pandas as pd
from scipy.spatial import cKDTree
import cards
from groups import load,view,Space,fit,seed
from context_check import discrete
from credit_context import matches
from sklearn.model_selection import StratifiedKFold

def bits(a):
    return int.from_bytes(np.packbits(a).tobytes(),'little')
def to_bins(f,edges):
    x=f.copy()
    for k,q in edges.items():
        x[k]=np.where(f[k].between(q[0],q[-1]),np.searchsorted(q[1:-1],f[k]),-1)
    return x

def audit(root,out,follow=None):
    _,t=load('default')
    v=view('default',t.drop(columns='default'))
    space=Space(v)
    z=space.encode(v)
    model=fit(z,5,seed)
    labels=np.load(root/'group.npy')
    assert (labels==model.labels_).all()
    cards.cols['context']=list(v.columns)
    folds=np.zeros(len(t),int)
    for j,(_,ix) in enumerate(StratifiedKFold(5,shuffle=True,random_state=2718).split(v,labels),1):
        folds[ix]=j
    results=[];cases=[]
    for j in range(6 if follow else 1):
        for i in range(5):
            train=(labels!=i)&(folds!=j)
            test=(labels==i)&((folds==j) if j else True)
            a=v[train].reset_index(drop=True);b=v[test].reset_index(drop=True)
            uid=fit(Space(a).encode(a),4,seed).labels_
            tr,te,cuts=discrete(a,b)
            candidates=cards.candidates('context',tr,uid)
            picked=cards.shortlist(candidates)
            pairs_only=cards.shortlist(sorted(candidates,key=lambda item:-min(item['pair_n'])))
            folder=follow/f'C{i+1}_fold{j}' if j else root/f'C{i+1}'
            log=json.loads((folder/'credit_context_log.json').read_text())
            assert cuts==log['cuts'] and [r['conditions'] for r in picked]==[r['conditions'] for r in log['cards']]
            assert len(picked)==3
            cond=[item['conditions'] for item in candidates]
            mask=[matches(te,c) for c in cond]
            sets=[bits(m) for m in mask]
            triples=[tuple(c) for c in cond]
            opts=[(sets[l]|sets[m]|sets[n]).bit_count() for l,m,n in combinations(range(len(cond)),3) if len({triples[l],triples[m],triples[n]})==3]
            assert opts
            raw=pd.read_csv(folder/'credit_context.csv',float_precision='round_trip',dtype={k:str for k in t.select_dtypes('object')})
            ids=raw.pop('uid').to_numpy()
            vf=view('default',raw.drop(columns='default'))
            generated=to_bins(vf,cuts)
            assert len(vf)==len(ids)==sum(x['final_n'] for x in log['cards'])
            syn=space.encode(vf)
            assigned=model.predict(syn)==i
            orig=z[test].astype(float)
            # Additional five-way checks use condition counts only, no geometric claims for small folds.
            cover=np.zeros(len(b),bool); exact=np.zeros(len(b),bool)
            if j==0:
                radius=cKDTree(orig).query(orig,k=6)[0][:,5]
                general=cKDTree(syn[assigned]).query(orig)[0]<=radius+1e-8
                prev=pd.read_csv(folder/'context_eval.csv').iloc[0]
                assert general.sum()==prev.covered and assigned.sum()==prev.hits
            for pos,item in enumerate(picked,1):
                c=item['conditions']
                assert not matches(tr,c).any()
                assert [matches(tr,dict(pair)).sum() for pair in combinations(c.items(),2)]==item['pair_n']
                part=ids==pos
                assert matches(generated.loc[part],c).all()
                ok=matches(te,c)
                exact|=ok
                if j==0:
                    near=cKDTree(syn[assigned&part]).query(orig)[0]<=radius+1e-8
                    cover |= ok&near
                    cases.append(dict(group=i+1,position=pos,conditions=json.dumps(c,default=int),train=0,
                             real=int(ok.sum()),generated=part.sum(),close_same=(ok&near).sum(),min_pair=min(item['pair_n'])))
            if j==0:
                assert exact.sum()==prev.matched and np.all(~cover|general) and np.all(~cover|exact)
            ref=np.logical_or.reduce([matches(te,c['conditions']) for c in pairs_only])
            results.append(dict(fold=j,group=i+1,n=len(b),pool=len(cond),legal=len(opts),expected=float(np.mean(opts)),pairs_only=ref.sum(),chosen=exact.sum(),
                      possible=np.logical_or.reduce(mask).sum(),matched_scenarios=sum(matches(te,c['conditions']).any() for c in picked),
                      nearby=general.sum() if not j else None,same_and_nearby=cover.sum() if not j else None))
    df=pd.DataFrame(results)
    df.to_csv(out/'summary.csv',index=False)
    pd.DataFrame(cases).to_csv(out/'per_scenario.csv',index=False)
    print(df[df.fold==0].round(2).to_string(index=False))
    print(df[df.fold!=0].groupby('group')[['n','expected','pairs_only','chosen','possible','matched_scenarios']].sum().round(1))
    print(pd.DataFrame(cases).to_string(index=False))
if __name__=='__main__':
    audit(*map(Path,sys.argv[1:]))
