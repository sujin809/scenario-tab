"""Transform once per encoded row on the frozen Type 1 map. No held-out inputs."""
import pickle, time
from candidates import *
from hypotheses_first import PRIOR
from multiprocessing import get_context

def run(job):
    n,g=job
    path=LOW/n
    path.mkdir(exist_ok=True,parents=True)
    source=OUT/n/f'fold{g}'
    basic=observed(n,pd.read_pickle(source/'101_0.pkl'))
    sp=Space(basic)
    arr,ix=np.unique(sp.encode(basic),axis=0,return_inverse=True)
    with (PRIOR/n/f'fold{g}/type1.umap').open('rb') as f:mdl=pickle.load(f)
    assert mdl.metric=='euclidean' and mdl._small_data
    mdl._input_distance_func='euclidean'
    with np.load(source/'fixed.npz') as f:
        real=f['train']
        fixed=f['type1']
        old2=f['type2']
    np.testing.assert_array_equal(arr,mdl._raw_data)
    np.testing.assert_array_equal(fixed,mdl.embedding_[ix])
    def encode(f):return sp.encode(observed(n,f))
    cache={x.tobytes():z for x,z in zip(arr,mdl.embedding_,strict=True)}
    for X,Z in [(encode(train(n,g)),real),(encode(pd.read_pickle(source/'101_1.pkl')),old2)]:
        cache.update({x.tobytes():z for x,z in zip(X,Z,strict=True)})
    np.save(path/'real.npy',real)
    def project(tag):
        out=path/f'{tag}.npy'
        if out.exists():
            r=encode(pd.read_pickle(path/f'{tag}.pkl'))
            cache.update({x.tobytes():c for x,c in zip(r,np.load(out),strict=True)})
            return
        t=time.monotonic()
        while not (path/f'{tag}.pkl').is_file():
            if time.monotonic()-t>900:raise TimeoutError(tag)
            time.sleep(2)
        time.sleep(.15)
        v,ix=np.unique(encode(pd.read_pickle(path/f'{tag}.pkl')),axis=0,return_inverse=True)
        need=np.array([j for j,x in enumerate(v) if x.tobytes() not in cache],int)
        rng=np.random.default_rng(431)
        for block in np.array_split(rng.permutation(need),max(1,int(np.ceil(len(need)/7000)))):
            if not len(block):continue
            xy=mdl.transform(v[block])
            assert np.isfinite(xy).all()
            cache.update({v[j].tobytes():p for j,p in zip(block,xy,strict=True)})
        coords=np.stack([cache[x.tobytes()] for x in v])[ix]
        if tag=='base':np.testing.assert_array_equal(fixed,coords[:3000])
        np.save(out,coords)
        print(n,tag,len(need),round(time.monotonic()-t,1),flush=True)
    for tag in ['base','extra']+[f"candidate{p['rank']}" for p in plans(n,g)]:project(tag)
    np.testing.assert_array_equal(fixed,mdl.embedding_[ix])
if __name__=='__main__':
    with get_context('fork').Pool(3) as p:list(p.imap_unordered(run,jobs()))
