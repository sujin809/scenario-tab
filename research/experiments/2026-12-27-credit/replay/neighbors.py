"""Describe nearest-neighbour agreement on the unseen month. Not a synthesis metric."""
from population import *
from scipy.spatial import cKDTree
from tasks import events
def peer(u,k):
    # Pick among ties by a reproducible permutation, removing self even where many share coordinates.
    rng=np.random.default_rng(1067)
    perm=rng.permutation(len(u)); jj=perm[cKDTree(u[perm]).query(u,k=k+1)[1]]
    sel=jj!=np.arange(len(u))[:,None]
    ids=jj[sel&(sel.cumsum(1)<=k)].reshape(len(u),k)
    assert not (ids==np.arange(len(u))[:,None]).any()
    return ids
def measure(a,b,u,k):
    actual=np.zeros(len(u));expected=np.zeros(len(u))
    for state in np.unique(a):
        ok=a==state
        ll=b[ok]
        idx=peer(u[ok],k)
        actual[ok]=(ll[idx]==ll[:,None]).mean(1)
        expected[ok]=(np.bincount(ll+2)[ll+2]-1)/(len(ll)-1)
    return actual.mean(),expected.mean()
if __name__=='__main__':
    t=table();a=np.minimum(status(t.PAY_2).values.astype(int),1);b=np.minimum(status(t.PAY_0).values.astype(int),1)
    q=behavior(t).drop_duplicates().index.to_numpy()
    rows=[]
    for seed in [1227,202,303,404,505]:
        path=Path(f'saved/map{seed}.npy')
        u=np.load(path)
        for sub in [np.arange(len(u)),q]:
            for k in ([5,15,30] if seed==1227 else [15]):
                group,random=measure(a[sub],b[sub],u[sub],k)
                rows.append(dict(seed=seed,n=len(sub),neighbors=k,observed=group,expected=random))
    pd.DataFrame(rows).to_csv('audit/neighbors.csv',index=False)
    print(pd.DataFrame(rows).round(4).to_string(index=False))
