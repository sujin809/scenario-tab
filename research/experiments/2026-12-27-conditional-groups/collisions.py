"""Post-evaluation exact comparisons with canonical real data. No scores feed back into the model."""
from tables import *
from prepare import RES
from recovery import LABELS

def schema(name):
    t=raw(name)
    if name=='Shoppers':t=t.drop(columns='PageValues')
    return t

def keyed(t):
    assert not t.isna().any().any()
    return set(t.itertuples(index=False,name=None))

def flags(z,keys):
    return np.fromiter((r in keys for r in z.itertuples(index=False,name=None)),dtype=bool,count=len(z))

def audit(name):
    t=schema(name)
    cols=list(t.columns)
    predictors=[k for k in cols if k!=TARGET[name]]
    labels=np.load(OUT/name/'labels1227.npy')
    cases=[]
    for g in range(5):
        train=t[labels!=g]
        hidden=t[labels==g]
        full=[keyed(x) for x in [train,hidden]]
        features=[keyed(x[predictors]) for x in [train,hidden]]
        for seed in SEEDS:
            for rank in range(4):
                folder=OUT/name/f'fold{g}'
                z=pd.read_pickle(folder/f'{seed}_{rank}.pkl')
                assert z.columns.tolist()==cols and z.dtypes.equals(t.dtypes) and len(z)==N
                a,b=[flags(z,x) for x in full]
                c,d=[flags(z[predictors],x) for x in features]
                assert not ((a|b)&~(c|d)).any()
                cases.append(dict(dataset=name,fold=g,group=LABELS[name][g],rank=rank,seed=seed,arm='Type 2' if rank else 'Type 1',
                    columns=len(cols),rows=N,train=int(a.sum()),hidden=int(b.sum()),any_real=int((a|b).sum()),
                    train_no_label=int(c.sum()),hidden_no_label=int(d.sum()),any_no_label=int((c|d).sum()),
                    unique_matches=len(z.loc[a|b].drop_duplicates()),within_duplicates=z.duplicated().sum()))
    return cases
if __name__=='__main__':
    from multiprocessing import get_context
    with get_context('fork').Pool(3) as p:
        data=pd.DataFrame([r for rows in p.map(audit,NAMES) for r in rows])
    data.to_csv(RES/'collisions.csv',index=False)
    print(data.groupby(['dataset','rank'])[['rows','train','hidden','any_real','any_no_label','within_duplicates']].sum().to_string())
    print(data.query('rank>0 and any_no_label>0').groupby(['dataset','fold','rank'])[['any_real','any_no_label']].sum().to_string())
