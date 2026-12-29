"""Count each synthetic row once per split, even if it reaches many held rows."""
from density import pd,np,CACHE,OLD,ROOT,NAMES

INPUT=OLD
VIEWS=['fixed','joint','features']


def counts(n,g,r):
    path=ROOT/f'{n}_{g}'
    old=np.load(ROOT/f'{n}_split.npz')
    train=pd.read_pickle(path/'train.pkl')
    z=pd.read_pickle(path/'two.pkl')
    assert len(z)==30000
    xy=np.load(path/'two_xy.npy')
    inside=np.argmin(((xy[:,None]-old['centers'])**2).sum(axis=2),axis=1)==g
    assert inside.sum()==r.two_inside
    eligible=np.load(CACHE/f'{n}_{g}_eligible.npy')
    masks=dict(inside=inside, close=eligible,inside_close=inside&eligible)
    record=dict(dataset=n,fold=g,trait=r.trait,held=r.held,held_hit=r.two_hit,training=len(train))
    sensitivity=[]
    for tag in VIEWS:
        with np.load(CACHE/f'{n}_{g}_{tag}_metrics.npz') as d:
            record[tag+'_mixing']=float(d['mixing'])
            record[tag+'_held_sparse']=float(d['k30_p90_held'])
            masks[tag+'_sparse']=d['sparse']
            for k in (5,30):
                for p in (90,95):
                    sensitivity.append(dict(dataset=n,fold=g,space=tag,k=k,percentile=p,
                        **{arm:float(d[f'k{k}_p{p}_{arm}']) for arm in ['train','held','two']}))
    sparse=masks['features_sparse']
    masks.update(sparse_close=sparse&eligible,sparse_unconfirmed=sparse&~eligible)
    plans=pd.read_csv(path/'plans.csv')
    by_scenario=[]
    offset=0
    for row in plans.itertuples():
        stop=offset+row.generated
        ix=slice(offset,stop)
        entry=dict(dataset=n,fold=g,condition=row.condition,draws=row.generated,
                   **{k:int(v[ix].sum()) for k,v in masks.items()})
        if n=='Shoppers':
            entry['new_visits']=int(z.VisitorType.iloc[ix].eq('New_Visitor').sum())
        by_scenario.append(entry)
        offset=stop
    assert offset==len(z)
    return dict(record,draws=len(z),**{k:int(v.sum()) for k,v in masks.items()}),sensitivity,by_scenario


if __name__=='__main__':
    totals,variants,items=[],[],[]
    scores=pd.read_csv(INPUT/'scores.csv')
    for n in NAMES:
        for r in scores[scores.dataset==n].itertuples():
            row,checks,scenarios=counts(n,r.fold,r)
            totals.append(row)
            variants.extend(checks)
            items.extend(scenarios)
    s=pd.DataFrame(totals)
    s.to_csv('results/folds.csv',index=False,float_format='%.8f')
    pd.DataFrame(variants).to_csv('results/sensitivity.csv',index=False,float_format='%.8f')
    df=pd.DataFrame(items)
    df['new_visits']=df.new_visits.astype('Int64')
    df.to_csv('results/scenarios.csv',index=False)
    summarize={k:'mean' if k.endswith(('mixing','held_sparse')) else 'sum' for k in s
               if k not in ['dataset','fold','trait']}
    t=s.groupby('dataset',sort=False).agg(summarize)
    t.to_csv('results/summary.csv',float_format='%.8f')
    print(t.to_string())
