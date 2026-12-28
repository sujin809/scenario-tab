"""Generate the same budgets offline. Only the source folds and frozen plans are inputs."""
import os,json
from pathlib import Path
import numpy as np
import pandas as pd
from multiprocessing import get_context
from synth import h,conditional,pool,flags,keyed,SEEDS
from tables import POS

def rules(n,g):
    return json.loads(h.packet(n,g,'rules').read_text())

def usable(p):
    # Freeze the unsuccessful first generation rather than replace it after evaluation.
    return p['allocation'] and not (p['dataset']=='Credit' and p['fold']==4 and p['rank']==1)

def diagnostic(model,p,folder,keys):
    for seed in SEEDS:
        conditional.N=4000
        rng=model.s.rng
        rng.bit_generator.state=np.random.default_rng([seed,1,630]).bit_generator.state
        model.fallback=0
        z=pd.concat([model.batch(4000) for _ in range(30)],ignore_index=True)
        z[model.target]=POS[model.label]
        z=z[list(model.train)]
        pred=model.s.lr.predict_proba(model.s.enc.transform(model.disc(z).drop(columns=model.target)))[:,1]
        z[model.target]=model.s.lr.classes_[(rng.random(len(z))<pred).astype(int)]
        z=z.loc[~flags(z,keys)].reset_index(drop=True)
        assert (h.states(z,model.cat,p['triple'])==7).all()
        z.to_pickle(folder/f'{seed}_trial.pkl')
        print('trial',seed,len(z),flush=True)

def generate(job):
    n,g=job
    folder=h.OUT/n/f'fold{g}'
    folder.mkdir(exist_ok=True,parents=True)
    if (folder/'drawn').exists():return
    t=h.train(n,g)
    model=conditional.Cohort(n,t)
    model.cat,_=h.lexicon(n,t)
    keys=keyed(model.train)
    plans=rules(n,g)
    active=[p for p in plans if usable(p)]
    unseen=[p for p in active if p['train_hits']==0]
    first=(n,g) in [('Adult',0),('Credit',0),('Shoppers',2)]
    for p in plans:
        if not p['allocation']:continue
        model.fit(p['triple'])
        if not usable(p):
            diagnostic(model,p,folder,keys)
            continue
        j=p['rank']
        for s in SEEDS:
            z=pool(model,p,s,3000,3000//len(active),keys)
            z.to_pickle(folder/f'{s}_pool{j}.pkl')
        if first and p in (unseen or active):
            z=pool(model,p,81012,30000,10000,keys)
            z.to_pickle(folder/f'81012_pool{j}.pkl')
    (folder/'drawn').touch()
    print('drawn',job,flush=True)

if __name__=='__main__':
    with get_context('fork').Pool(3) as w:
        list(w.imap_unordered(generate,sorted(h.JOBS,key=lambda j:(j[1]!=0,j[0]!='Credit'))))
