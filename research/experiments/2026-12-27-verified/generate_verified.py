"""Generate from frozen rules. No task or held-out data."""
from compile_rules import *
from conditional import Cohort
from generate_groups import constrained
from multiprocessing import get_context
import shutil
def run(job):
    n,g=job
    folder=OUT/n/f'fold{g}'
    folder.mkdir(exist_ok=True,parents=True)
    plans=json.loads(packet(n,g,'rules').read_text())
    ref=pd.read_pickle(SRC/n/f'fold{g}/reference.pkl')
    t=train(n,g)
    c,d=lexicon(n,t)
    gen=Cohort(n,t)
    gen.cat=c
    log=[]
    for p in plans:
        j=p['rank']
        if not p['allocation']:continue
        gen.fit(p['triple'])
        control=ref[states(ref,c,p['triple'])==7].reset_index(drop=True)
        assert len(control)>0 and len(control)==p['reference_hits']
        control.to_pickle(folder/f'matches{j}.pkl')
        rule=command(p)
        for seed in SEEDS:
            rng=np.random.default_rng([seed,4303,j])
            z,report=gen.sample(seed,j)
            if p['allocation']==N:
                extra,more=gen.sample(30000+seed,j)
                z=pd.concat([z,extra],ignore_index=True)
                report={k:v+more[k] for k,v in report.items()}
            z.to_pickle(folder/f'{seed}_pool{j}.pkl')
            size=p['allocation']
            syn=z.iloc[rng.permutation(len(z))[:size]].reset_index(drop=True) if p['skip_change'] else constrained(z,d,rule,size,rng)
            cr=control.iloc[rng.integers(0,len(control),size=size)].reset_index(drop=True)
            assert (states(syn,c,p['triple'])==7).all()
            syn.to_pickle(folder/f'{seed}_part{j}.pkl')
            cr.to_pickle(folder/f'{seed}_control{j}.pkl')
            log.append(dict(dataset=n,fold=g,rank=j,seed=seed,n=size,before=delta(cells(code(z,d,p['relation']))),
                            after=delta(cells(code(syn,d,p['relation']))),target=p.get('target'),**report))
        print(n,g,j,p['scenario'],p['allocation'],flush=True)
    for seed in SEEDS:
        shutil.copyfile(SRC/n/f'fold{g}/{seed}_0.pkl',folder/f'{seed}_0.pkl')
        for name,tag in [('part','1'),('control','match1')]:
            parts=[pd.read_pickle(folder/f"{seed}_{name}{p['rank']}.pkl") for p in plans if p['allocation']]
            mix=pd.concat(parts,ignore_index=True).sample(frac=1,random_state=seed+111).reset_index(drop=True)
            assert len(mix)==N
            mix.to_pickle(folder/f'{seed}_{tag}.pkl')
    pd.DataFrame(log).to_csv(folder/'changes.csv',index=False)
    pd.DataFrame(plans).to_csv(folder/'gen.csv',index=False)
if __name__=='__main__':
    jobs=sorted(JOBS,key=lambda j:j[0]!='Credit')
    with get_context('fork').Pool(3) as pool:list(pool.imap_unordered(run,jobs))
