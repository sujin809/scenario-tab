"""Refit observed-scenario controls from the four retained groups."""
from multiprocessing import get_context
from split_data import HERE,ROOT,FOLDS,pd,np
from candidates import profile,vocab,ids
from generate_id import Conditional

def fit_one(job):
    name,i=job
    base=ROOT/f'{name}_{i}'
    if (base/'one.done').exists():return
    t=pd.read_pickle(base/'train.pkl')
    previous=pd.read_csv(HERE.parent/'2026-12-28-observed/results/scenario_profiles.csv',dtype={'pair':str})
    pool=previous[(previous.dataset==name)&previous.table.str.endswith('_0')]
    options=set(pool.pair.str.zfill(2))
    counts=profile(name,t)['counts']
    allowed=options&set(counts)
    # Reuse only the event vocabulary of previous LLM scenarios, never the old counts or thresholds.
    pair=max(sorted(allowed),key=lambda tag:min(counts[tag]))
    events=[vocab(name,t)[int(j)] for j in pair]
    print('running',name,i,pair,counts[pair],flush=True)
    model=Conditional(name,t,events)
    one=model.sample(30000,81012)
    ref=model.sample(10000,88770)
    one.to_pickle(base/'one.pkl')
    ref.to_pickle(base/'ref.pkl')
    generated=np.bincount(ids(one,events),minlength=4)
    entries=[dict(dataset=name,fold=i,first=events[0][3],second=events[1][3],
                  first_present=k//2,second_present=k%2,training_rows=v,generated=generated[k])
             for k,v in enumerate(counts[pair])]
    pd.DataFrame(entries).to_csv(base/'events.csv',index=False)
    (base/'one.done').touch()
    print('ready',name,i,flush=True)


if __name__=='__main__':
    with get_context('fork').Pool(2) as p:
        for _ in p.imap_unordered(fit_one,FOLDS,chunksize=1):pass
    pd.concat([pd.read_csv(ROOT/f'{n}_{g}/events.csv') for n,g in FOLDS]).to_csv(
        HERE/'results/observed.csv',index=False)
