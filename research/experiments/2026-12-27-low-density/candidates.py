"""Generate new proposals from existing, frozen scenario specifications. Training data only."""
import os,json
from pathlib import Path
from multiprocessing import get_context
import pandas as pd
import numpy as np
from hypotheses_first import packet,lexicon,train,states,code,SRC,OUT
from conditional import Cohort
from prepare_rows import copied,tuples
import conditional,generate
from tables import observed,Space

HERE=Path(__file__).resolve().parent
RES=HERE/'results'
LOW=Path(os.environ['LOW'])
assert LOW.is_absolute() and not LOW.is_relative_to(HERE.parents[2])
PANELS=HERE.parent/'2026-12-27-main-umap/results/panels.csv'
def jobs():
    return [(p.dataset,p.fold) for p in pd.read_csv(PANELS).itertuples() if p.main]
def plans(n,g):
    return [p for p in json.loads(packet(n,g,'rules').read_text()) if p['allocation']]
def sample(job):
    n,g,j=job
    t=train(n,g)
    path=LOW/n
    path.mkdir(exist_ok=True,parents=True)
    if not j:
        m=generate.Model(n,t)
        generate.N=17000
        fresh,bad=m.generate(None,seed=81012)
        original=pd.read_pickle(OUT/n/f'fold{g}/101_0.pkl')
        base=pd.concat([original,fresh.iloc[:7000]],ignore_index=True)
        base.to_pickle(path/'base.pkl')
        fresh.iloc[7000:].reset_index(drop=True).to_pickle(path/'extra.pkl')
        print(n,'T1',len(base),bad,flush=True)
        return
    p=next(a for a in plans(n,g) if a['rank']==j)
    c,d=lexicon(n,t)
    model=Cohort(n,t)
    model.cat=c
    model.fit(p['triple'])
    conditional.N=30000
    z,log=model.sample(81012,j)
    assert len(z)==30000
    exact=copied(z,set(tuples(t[list(z)])))
    pool=z[~exact].reset_index(drop=True)
    assert (states(pool,c,p['triple'])==7).all()
    pool.to_pickle(path/f'candidate{j}.pkl')
    print(n,j,len(pool),log,flush=True)

if __name__=='__main__':
    todos=[(n,g,i) for n,g in sorted(jobs(),key=lambda j:j[0]!='Credit')
           for i in [0]+[p['rank'] for p in plans(n,g)]]
    with get_context('fork').Pool(3) as pool:list(pool.imap_unordered(sample,todos))
