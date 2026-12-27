"""Use the prior projection verbatim and transform only changed, previously unseen features."""
import pickle
import numpy as np
import pandas as pd
from hypotheses_first import PRIOR,OUT,JOBS,SRC
from prepare_rows import RESULT,DEST
from tables import Space,observed

def map_rows(n,g):
    source=OUT/n/f'fold{g}'
    dst=DEST/n/f'fold{g}'
    base=PRIOR/n/f'fold{g}'
    with np.load(source/'fixed.npz') as f:
        t1=f['type1']
        train=f['train']
        t2=f['type2'].copy()
        control=f['control']
    with np.load(dst/'membership.npz') as f:
        changed=f['changed']
        unseen=f['unseen']
    with np.load(base/'fixed.npz') as f:
        np.testing.assert_array_equal(t1,f['type1'])
        np.testing.assert_array_equal(train,f['train'])
    basic=observed(n,pd.read_pickle(source/'101_0.pkl'))
    sp=Space(basic)
    with (base/'type1.umap').open('rb') as f:mdl=pickle.load(f)
    assert mdl.metric=='euclidean' and mdl._small_data
    arr,idx=np.unique(sp.encode(basic),axis=0,return_inverse=True)
    np.testing.assert_array_equal(mdl._raw_data,arr)
    np.testing.assert_array_equal(mdl.embedding_[idx],t1)
    def encode(path):return sp.encode(observed(n,pd.read_pickle(path)))
    tab=encode(dst/'101_1.pkl')
    raw=encode(source/'101_1.pkl')
    np.testing.assert_array_equal(tab[~changed],raw[~changed])
    novel=0
    if changed.any():
        cache={v.tobytes():c for v,c in zip(arr,mdl.embedding_,strict=True)}
        for a,b in [(encode(SRC/n/f'train{g}.pkl'),train),(raw,t2),(encode(source/'101_match1.pkl'),control)]:
            for x,y in zip(a,b,strict=True):cache[x.tobytes()]=y.copy()
        vals,inv=np.unique(tab[changed],axis=0,return_inverse=True)
        missing=[i for i,x in enumerate(vals) if x.tobytes() not in cache]
        if missing:
            mdl._input_distance_func='euclidean'
            novel=len(missing)
            coords=mdl.transform(vals[missing])
            cache.update({vals[i].tobytes():c for i,c in zip(missing,coords,strict=True)})
        t2[changed]=np.vstack([cache[x.tobytes()] for x in vals])[inv]
    with np.load(source/'fixed.npz') as f:
        np.testing.assert_array_equal(f['type2'][~changed],t2[~changed])
    np.testing.assert_array_equal(mdl.embedding_[idx],t1)
    assert len(tab)==len(t1)==len(t2)==len(unseen)==3000 and np.isfinite(t2).all()
    np.savez_compressed(dst/'shared.npz',real=train,type1=t1,type2=t2,unseen=unseen)
    print(n,g,len(train),unseen.sum(),novel,flush=True)
    return dict(dataset=n,fold=g,train=len(train),type1=len(t1),type2=len(t2),unseen=int(unseen.sum()),
                type2_replaced=int(changed.sum()),new_coordinates=novel)

if __name__=='__main__':
    table=pd.DataFrame([map_rows(n,g) for n,g in JOBS])
    labels=pd.read_csv(RESULT/'audit.csv').query('seed==101')
    table=table.merge(labels[['dataset','fold','group']],on=['dataset','fold'],validate='one_to_one')
    # Illustrations chosen after the experiment. Never use held-out outcomes or coverage to break ties.
    table['main']=False
    table.loc[table.groupby('dataset').unseen.idxmax(),'main']=True
    table.to_csv(RESULT/'panels.csv',index=False)
