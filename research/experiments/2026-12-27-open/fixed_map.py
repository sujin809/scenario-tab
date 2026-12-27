"""Per fold fit once on the unconditioned 3,000 Type 1 rows, then transform queries."""
import pickle
import sys
import umap
from tables import NAMES, observed, Space, OUT, N, np, pd, os, Path

SRC=Path(os.environ['SRC'])
def project(n,g,stage):
    src=SRC/n
    root=OUT/n/f'fold{g}'
    root.mkdir(parents=True,exist_ok=True)
    ref=observed(n,pd.read_pickle(src/f'fold{g}/101_0.pkl'))
    sp=Space(ref)
    train,ind=np.unique(sp.encode(ref),axis=0,return_inverse=True)
    idx={v.tobytes():i for i,v in enumerate(train)}
    if stage=='fit':
        mdl=umap.UMAP(n_neighbors=30,min_dist=.12,n_jobs=1,n_epochs=180,
                      random_state=1227,transform_seed=1227,compatibility_layout=True).fit(train)
        with (root/'type1.umap').open('wb') as f:pickle.dump(mdl,f)
        np.save(root/'type1.npy',mdl.embedding_[ind])
        print('fit',n,g,len(train),flush=True)
        return
    with (root/'type1.umap').open('rb') as f:mdl=pickle.load(f)
    # Only the small-data query path uses sklearn's pairwise_distances. Use
    # its native Euclidean implementation to avoid Python calls per pair.
    assert mdl.metric=='euclidean' and mdl._small_data
    mdl._input_distance_func='euclidean'
    t1=np.load(root/'type1.npy')
    np.testing.assert_equal(mdl.embedding_[ind],t1)
    xy={'type1':t1}
    paths=dict(type2=root/'101_1.pkl',hidden=src/f'hidden{g}.pkl',train=src/f'train{g}.pkl')
    if (root/'101_match1.pkl').exists():paths['control']=root/'101_match1.pkl'
    arrays=[sp.encode(observed(n,pd.read_pickle(path))) for path in paths.values()]
    vals,inverse=np.unique(np.vstack(arrays),axis=0,return_inverse=True)
    lookup=np.array([idx.get(v.tobytes(),-1) for v in vals])
    new=lookup<0
    coords=mdl.embedding_[lookup].copy()
    if new.any():
        coords[new]=mdl.transform(vals[new])
    assert np.isfinite(coords).all()
    np.testing.assert_equal(mdl.embedding_[ind],t1)
    xy.update(zip(paths,np.split(coords[inverse],np.cumsum(list(map(len,arrays)))[:-1])))
    np.savez_compressed(root/'fixed.npz',**xy)
    print('transform',n,g,len(vals),new.sum(),flush=True)
if __name__=='__main__':
    for n in NAMES:
        for g in range(5):
            project(n,g,sys.argv[1])
