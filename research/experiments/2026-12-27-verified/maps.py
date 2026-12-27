"""Retain the exact Type 1 map and prior coordinates for previously seen inputs."""
import pickle
from hypotheses_first import *
from tables import observed,Space

def project(n,g):
    root=OUT/n/f'fold{g}'
    old=PRIOR/n/f'fold{g}'
    src=SRC/n
    ref=observed(n,pd.read_pickle(root/'101_0.pkl'))
    sp=Space(ref)
    vals,inv=np.unique(sp.encode(ref),axis=0,return_inverse=True)
    with (old/'type1.umap').open('rb') as f:mdl=pickle.load(f)
    assert mdl.metric=='euclidean' and mdl._small_data
    mdl._input_distance_func='euclidean'
    with np.load(old/'fixed.npz') as f:prev=dict(f)
    np.testing.assert_array_equal(prev['type1'],mdl.embedding_[inv])
    np.testing.assert_array_equal(vals,mdl._raw_data)
    cache={v.tobytes():p for v,p in zip(vals,mdl.embedding_)}
    paths=dict(train=src/f'train{g}.pkl',hidden=src/f'hidden{g}.pkl',type2=old/'101_1.pkl',control=old/'101_match1.pkl')
    def encode(path):return sp.encode(observed(n,pd.read_pickle(path)))
    for k,path in paths.items():
        for v,p in zip(encode(path),prev[k],strict=True):cache[v.tobytes()]=p
    new=[encode(root/name) for name in ['101_1.pkl','101_match1.pkl']]
    vec,ind=np.unique(np.vstack(new),axis=0,return_inverse=True)
    xy=np.zeros((len(vec),2),dtype=mdl.embedding_.dtype)
    unseen=[]
    for i,v in enumerate(vec):
        if v.tobytes() in cache:xy[i]=cache[v.tobytes()]
        else:unseen.append(i)
    if unseen:xy[unseen]=mdl.transform(vec[unseen])
    assert np.isfinite(xy).all()
    np.testing.assert_array_equal(prev['type1'],mdl.embedding_[inv])
    a,b=np.split(xy[ind],2)
    np.savez_compressed(root/'fixed.npz',type1=prev['type1'],train=prev['train'],hidden=prev['hidden'],type2=a,control=b)
    print(n,g,len(unseen),flush=True)
if __name__=='__main__':
    for n,g in JOBS:project(n,g)
