"""Descriptive embedding only, fit on benchmark X with no target or synthetic records."""
from groups import *
from umap import UMAP


if __name__=='__main__':
    name=sys.argv[1]
    root=Path(sys.argv[2])/name
    meta,t=load(name)
    y=np.load(root/'group.npy')
    v=view(name,t.drop(columns=meta['target']))
    space=Space(v)
    z=space.encode(v)
    model=UMAP(n_components=2,n_neighbors=30,min_dist=.12,metric='euclidean',random_state=seed,transform_seed=seed,n_jobs=1,compatibility_layout=True)
    model.fit(z)
    xx=[];tag=[];gnum=[]
    for j in range(1,6):
        folder=root/f'C{j}'
        if not (folder/'sampling.json').exists():raise ValueError(f"Awaiting {folder}")
        for k in [1,2,3]:
            file=folder/f'T{k}.csv'
            if not file.exists():continue
            x=pd.read_csv(file,dtype={c:str for c in t.select_dtypes('object')})
            xx.append(space.encode(view(name,x.drop(columns=meta['target']))))
            tag.extend([k]*len(x))
            gnum.extend([j]*len(x))
    p=model.embedding_
    xy=model.transform(np.vstack(xx))
    if np.ptp(p[:,0])<np.ptp(p[:,1]):p=p[:,::-1];xy=xy[:,::-1]
    assert np.isfinite(xy).all() and np.isfinite(p).all()
    np.savez_compressed(root/'map.npz',real=p,generated=xy,kind=tag,fold=gnum)
    print(name,len(p),len(xy),flush=True)

    if name=='default':
        extra=[]; cs=[]
        for g in range(1,6):
            x=pd.read_csv(root/f'C{g}/credit_context.csv',dtype={c:str for c in t.select_dtypes('object')})
            extra.append(space.encode(view(name,x.drop(columns=meta['target']))))
            cs.extend([g]*len(x))
        more=model.transform(np.vstack(extra))
        e=model.embedding_
        if np.ptp(e[:,0])<np.ptp(e[:,1]):more=more[:,::-1]
        assert np.isfinite(more).all()
        np.savez_compressed(root/'additional.npz',xy=more,fold=cs)
