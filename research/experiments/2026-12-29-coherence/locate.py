"""Track fixed UMAP and high dimensional hits on exactly the same real rows."""
import time
from scipy.spatial import cKDTree
from split_data import FOLDS, raw, pd, np
from score_two import SOURCE,WORK,HERE
from assess_mask import get_hits


def real_hits(n,g):
    folder=WORK/f'{n}_{g}'
    dest=folder/'hits90.npy'
    if dest.exists():return
    mask=np.load(SOURCE/f'{n}_split.npz')['labels']==g
    z=pd.concat([pd.read_pickle(folder/f'more{i}.pkl') for i in (2,3)],ignore_index=True)
    add=get_hits(n,raw(n),mask)(z,np.zeros(len(z),bool))[0]
    both=add|np.load(folder/'reached.npz')['two']
    np.save(dest,both)
    print('Located',n,g,both.sum(),flush=True)


def compare(n,g):
    folder=WORK/f'{n}_{g}'
    s=np.load(SOURCE/f'{n}_split.npz')
    held=s['real'][s['labels']==g]
    radii=cKDTree(held).query(held,k=[6])[0][:,0]+1e-8
    xy=np.load(folder/'fixed90.npy')
    inside=(((xy[:,None]-s['centers'])**2).sum(axis=2)).argmin(axis=1)==g
    rows=[]
    for k in (30000,90000):
        near=cKDTree(xy[:k][inside[:k]]).query(held)[0]<=radii
        actual=(np.load(folder/'reached.npz')['two'] if k==30000 else np.load(folder/'hits90.npy'))
        rows.append(dict(dataset=n,fold=g,draws=k,held=len(held),inside=inside[:k].sum(),
            near=near.sum(),map_fraction=near.mean(),actual=actual.sum(),
            both=(actual&near).sum(),only_map=(near&~actual).sum()))
        np.save(folder/f'near{k}.npy',near)
    return rows


if __name__=='__main__':
    deadline=time.monotonic()+3600
    for n,g in FOLDS:
        while not (WORK/f'{n}_{g}/increase.done').exists():
            if time.monotonic()>deadline:raise RuntimeError(n,g)
            time.sleep(2)
        real_hits(n,g)
    while not all((WORK/f'{n}_{g}/fixed90.npy').exists() for n,g in FOLDS):
        if time.monotonic()>deadline:raise RuntimeError('Projection timeout')
        time.sleep(2)
    pd.DataFrame([r for n,g in FOLDS for r in compare(n,g)]).to_csv(HERE/'results/map_reach.csv',index=False)
