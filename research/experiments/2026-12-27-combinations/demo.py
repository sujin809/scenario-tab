"""Illustrative run without a clustering operation or external model call."""
import os
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.metrics import normalized_mutual_info_score
from sjds.common import Discretizer,column_types,violations
from synthesis import Dataset,Sampler,save_json
from unseen import describe,read

class Reference:
    references_relaxed=Dataset.references_relaxed
    def __init__(self,bins): self.train=bins

class Table:
    def __init__(self,meta,table,discrete,edges):
        self.name='default'
        self.target=meta['target']
        self.pos='yes'
        self.train=table
        self.rules=meta['rules']
        self.parents=json.loads((Path(os.environ["R"])/'sjds_cluster/parents.json').read_text())['default']
        self.cuts=edges
        self.disc=Discretizer(table,column_types(table))
        self.proxy=Reference(discrete)
    def references(self,kind,u,cond):return self.proxy.references_relaxed(cond)
    def folds(self,kind,cond,refs):return Dataset.folds(self.proxy,kind,cond,refs)
    def valid(self,frame,kind,u,cond):return ~violations(frame,self.rules)
    def events(self,t):
        v=describe(t)
        for k,q in self.cuts.items():
            v[k]=np.where(v[k].between(q[0],q[-1]),np.searchsorted(q[1:-1],v[k]),-1)
        return v
def match(v,c):
    return v[list(c)].eq(pd.Series(c)).all(axis=1)
def run():
    meta,t,b,e,candidates=read()
    chosen=[];keys=set()
    for example in candidates:
        k=tuple(example['conditions'])
        if k in keys:continue
        keys.add(k);chosen.append(example)
        if len(chosen)==3:break
    assert len(t)==30000 and len(chosen)==3
    d=Table(meta,t,b,e)
    s=Sampler(d)
    z=d.disc(t)
    for k in d.parents:
        for col in b:
            s.mi[k,col]=normalized_mutual_info_score(z[k],b[col])
    info=[]
    for j,reg in enumerate(chosen,1):
        c=reg['conditions']
        assert not match(b,c).any()
        assert reg['pair_support']==[len(r) for r in d.references(2,j,c)]
        rows,log=s.sample(2,j,12000,c)
        ok=match(d.events(rows),c)
        kept=rows[ok].drop(columns=['uid']).drop_duplicates()
        assert match(d.events(kept),c).all()
        info.append({**reg,'proposed':len(rows),'matched':int(ok.sum()),'unique':len(kept)})
        print(info[-1],flush=True)
        if len(kept):kept.to_csv(Path(__file__).with_name(f'demo_{j}.csv'),index=False)
    save_json(Path(__file__).with_name('result.json'),dict(records=len(t),eligible_scenarios=len(candidates),cuts=e,selected=info))
if __name__=='__main__':run()
