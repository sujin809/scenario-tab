"""Out-of-sample UMAP display only. All quantitative metrics use the original representation."""
from tables import *
import time,pickle

def project(name):
    start=time.time()
    root=OUT/name
    with (root/'embedding.pkl').open('rb') as f:
        model=pickle.load(f)
    t=raw(name)
    v=observed(name,t)
    sp=Space(v)
    # umap-learn 0.6.0 unique=True expands the fitted coordinates, but query() indexes
    # unique rows. Align both arrays to the exact ordering of the stored neighbor index.
    _,first=np.unique(model._unique_inverse_,return_index=True)
    indexed=sp.encode(v)[first]
    np.testing.assert_allclose(indexed[model._knn_search_index._vertex_order],model._knn_search_index._raw_data)
    model.embedding_=np.ascontiguousarray(model.embedding_[first])
    model._raw_data=indexed
    print('mapped index',name,len(first),round(time.time()-start),flush=True)
    for _ in range(900):
        if all((root/f'fold{g}/gen.csv').exists() for g in range(5)):break
        time.sleep(2)
    # Project all arms together. Repeated rows, including controls, share coordinates.
    prior=Path(os.environ['SRC'])/name
    def paths(g):
        folder=root/f'fold{g}'
        return [folder/f'101_{k}.pkl' for k in (0,1)]+[prior/f'fold{g}/101_1.pkl',folder/'101_match1.pkl']
    a=np.concatenate([sp.encode(observed(name,pd.read_pickle(file))) for g in range(5) for file in paths(g)])
    unique,inverse=np.unique(a,axis=0,return_inverse=True)
    xy=model.transform(unique)[inverse]
    assert np.isfinite(xy).all()
    np.save(root/'shared.npy',xy.reshape(5,4,N,2))
    print(name,xy.shape,round(time.time()-start),flush=True)
if __name__=='__main__':
    from proposal import evaluation_files
    evaluation_files()
    for name in ['Credit','Shoppers','Adult']:project(name)
