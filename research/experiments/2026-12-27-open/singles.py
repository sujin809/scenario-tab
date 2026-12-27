"""A single accepted scenario needs a surplus to calibrate the conditional association."""
from build import *
def extra(job):
    n,g,rank=job
    t=train(n,g)
    c,d=lexicon(n,t)
    p=plans(n,g)[rank-1]
    gen=Cohort(n,t)
    gen.cat=c
    gen.fit('+'.join(p[k] for k in 'abc'))
    folder=OUT/n/f'fold{g}'
    for seed in SEEDS:
        more,_=gen.sample(30000+seed,rank)
        more.to_pickle(folder/f'extra{seed}.pkl')
        print(n,g,seed,flush=True)

def calibrate(n,g):
    folder=OUT/n/f'fold{g}'
    unc=folder/'uncalibrated.csv'
    inp=unc if unc.exists() else folder/'gen.csv'
    frame=pd.read_csv(inp)
    a=frame[frame.allocation==N]
    if len(a)==0 or a.skip_change.notna().any():return
    j=int(a.iloc[0]['rank'])
    if not all((folder/f'extra{seed}.pkl').exists() for seed in SEEDS):extra((n,g,j))
    t=train(n,g)
    c,d=lexicon(n,t)
    ref=pd.read_pickle(SRC/n/f'fold{g}/reference.pkl')
    p=plans(n,g)[j-1]
    rec,rule,refs=assess(n,g,t,p,c,d,ref,j)
    logs=[]
    for seed in SEEDS:
        z=pd.concat([pd.read_pickle(folder/key) for key in [f'{seed}_pool{j}.pkl',f'extra{seed}.pkl']],ignore_index=True)
        rng=np.random.default_rng([seed,4303])
        s=constrained(z,d,rule,N,rng)
        assert (states(s,c,rec['triple'])==7).all()
        s.to_pickle(folder/f'{seed}_part{j}.pkl')
        s.sample(frac=1,random_state=seed+111).reset_index(drop=True).to_pickle(folder/f'{seed}_1.pkl')
        pair=rule['model_pair']
        logs.append(dict(dataset=n,fold=g,rank=j,seed=seed,before=delta(cells(code(z,d,pair))),
                         after=delta(cells(code(s,d,pair))),target=spec(rule),n=N))
    pd.DataFrame(logs).to_csv(folder/'changes.csv',index=False)
if __name__=='__main__':
    for job in JOBS:calibrate(*job)
