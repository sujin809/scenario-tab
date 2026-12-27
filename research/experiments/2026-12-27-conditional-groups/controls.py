"""The larger unconditional control is independent of the three fixed Type 1 tables."""
from propose import *
from tables import SEEDS,N
from pool import POOL

def inspect(n,g):
    t,plans=getplans(n,g)
    c=library(n,t)
    folder=OUT/n/f'fold{g}'
    ref=pd.read_pickle(folder/'reference.pkl')
    b=[pd.read_pickle(folder/f'{s}_0.pkl') for s in SEEDS]
    assert len(ref)==POOL
    rows=[]
    for rank,plan in enumerate(plans,1):
        p=plan['triple']
        matched=ref.loc[states(ref,c,p)==7].reset_index(drop=True)
        matched.to_pickle(folder/f'matches{rank}.pkl')
        if len(matched):
            for s in SEEDS:
                z=matched.sample(n=N,replace=True,random_state=19000+s+rank).reset_index(drop=True)
                z.to_pickle(folder/f'{s}_match{rank}.pkl')
        rows.append(dict(dataset=n,fold=g,rank=rank,scenario=' · '.join(c[k][0] for k in p.split('+')),
            training=len(t),train_hits=(states(t,c,p)==7).sum(),
            basic_hits=sum((states(x,c,p)==7).sum() for x in b),reference=len(ref),reference_hits=len(matched),
            reference_unique=len(matched.drop_duplicates()),**plan))
    return rows

if __name__=='__main__':
    data=pd.DataFrame([r for n in NAMES for g in range(5) for r in inspect(n,g)])
    data.to_csv(RES/'support.csv',index=False)
    print(data.query("rank==1")[['dataset','scenario','train_hits','basic_hits','reference_hits']].to_string(index=False))
