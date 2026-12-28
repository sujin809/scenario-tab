"""Conditional DAG sampling using frozen specs. No held-out files are opened here."""
import os,json,shutil,sys
from multiprocessing import get_context
from planning import h,spec
from generate_groups import constrained
from collisions import keyed,flags
from tables import SEEDS
import conditional
import pandas as pd
import numpy as np

def plans(n,g):
    folder=h.OUT/n/f'fold{g}'
    used=[p for p in json.loads(h.packet(n,g,'rules').read_text())
          if p['allocation'] and not (folder/f"failed{p['rank']}.json").exists()]
    assert used
    for p in used:p['allocation']=3000//len(used)
    return used

def take(z,d,p,k,rng):
    if p['skip_change']:return z.iloc[rng.permutation(len(z))[:k]].reset_index(drop=True)
    return constrained(z,d,spec.command(p),k,rng)

def pool(gen,p,seed,count,size,keys):
    remaining=0
    parts=[]
    attempts=0
    while remaining<size:
        conditional.N=count
        z,r=gen.sample(seed+30000*attempts,p['rank'])
        clean=z.loc[~flags(z,keys)].reset_index(drop=True)
        parts.append(clean)
        remaining+=len(clean)
        attempts+=1
        if attempts>10:raise ValueError(p['scenario'])
    return pd.concat(parts,ignore_index=True)

def primary(job):
    n,g=job
    source=h.SRC/n/f'fold{g}'
    out=h.OUT/n/f'fold{g}'
    out.mkdir(exist_ok=True,parents=True)
    if (out/'primary_done').exists():return
    t=h.train(n,g)
    c,d=h.lexicon(n,t)
    model=conditional.Cohort(n,t)
    model.cat=c
    keys=keyed(model.train)
    specs=plans(n,g)
    assert sum(p['allocation'] for p in specs)==3000
    ref=pd.read_pickle(source/'reference.pkl')
    details=[]
    for p in specs:
        j=p['rank']
        m=p['allocation']
        model.fit(p['triple'])
        ctrl=ref[h.states(ref,c,p['triple'])==7].reset_index(drop=True)
        assert len(ctrl)==p['reference_hits']
        ctrl.to_pickle(out/f'matches{j}.pkl')
        for s in SEEDS:
            rng=np.random.default_rng([s,4303,j])
            try:
                z=pool(model,p,s,3000,max(m,3001 if m==3000 else m),keys)
            except ValueError as exc:
                if exc.args[0][0]!='no viable draw': raise
                reason,triple,attempted,accepted=exc.args[0]
                assert triple==p['triple']
                (out/f'failed{j}.json').write_text(json.dumps(dict(dataset=n,fold=g,rank=j,reason=reason,
                     triple=triple,attempted=attempted,accepted=accepted,seed=s)))
                return primary(job)
            v=take(z,d,p,m,rng)
            assert (h.states(v,c,p['triple'])==7).all() and not flags(v,keys).any()
            v.to_pickle(out/f'{s}_part{j}.pkl')
            if len(ctrl):
                ctrl.iloc[rng.integers(len(ctrl),size=m)].reset_index(drop=True).to_pickle(out/f'{s}_control{j}.pkl')
            def change(a):return h.delta(h.cells(h.code(a,d,p['relation'])))
            details.append(dict(dataset=n,fold=g,rank=j,seed=s,n=m,pre=change(z),post=change(v),target=p.get('target')))
        print(n,g,p['scenario'],m,len(ctrl),flush=True)
    for s in SEEDS:
        shutil.copyfile(source/f'{s}_0.pkl',out/f'{s}_0.pkl')
        for key,tag in [('part','1'),('control','match1')]:
            if key=='control' and not all(p['reference_hits'] for p in specs):continue
            z=pd.concat([pd.read_pickle(out/f"{s}_{key}{p['rank']}.pkl") for p in specs],ignore_index=True)
            z.sample(frac=1,random_state=s+111).reset_index(drop=True).to_pickle(out/f'{s}_{tag}.pkl')
    pd.DataFrame(details).to_csv(out/'changes.csv',index=False)
    pd.DataFrame(specs).to_csv(out/'gen.csv',index=False)
    (out/'primary_done').touch()
def run(job):
    primary(job)

if __name__=='__main__':
    with get_context('fork').Pool(3) as p:
        list(p.imap_unordered(run,sorted(h.JOBS,key=lambda a:a[0]!='Credit')))
