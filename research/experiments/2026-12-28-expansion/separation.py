"""Descriptive spatial separation, independent of any screen position or test label."""
import time
from sklearn.neighbors import NearestNeighbors
from design import *

def measure(key):
    folder=dest(key)
    output=folder/'mixing.csv'
    if output.exists():return
    t=fit_table(key)
    n=key[0]
    enc=Space(view(n,t))
    vec=lambda f:enc.encode(view(n,f)).astype(float)
    baseline=vec(evaluation_base(key))
    ref=NearestNeighbors(n_neighbors=30,algorithm='brute',n_jobs=1).fit(baseline)
    cut=np.quantile(ref.kneighbors()[0][:,-1],[.8,.9,.95])
    result=[]
    for name in ['ordinary','tail','plain','scenario']:
        z=vec(pd.concat([pd.read_pickle(folder/f'{name}_{s}.pkl') for s in SEEDS],ignore_index=True))
        assert len(z)==9000
        data=np.vstack([baseline[:len(z)],z])
        idx=np.random.default_rng(440).permutation(len(data))
        nn=NearestNeighbors(n_neighbors=30,algorithm='brute',n_jobs=1).fit(data[idx])
        near=nn.kneighbors(return_distance=False)
        label=idx>=len(z)
        cross=(label[near]!=label[:,None]).mean(axis=1)
        rates=(ref.kneighbors(z)[0][:,-1,None]>=cut).mean(axis=0)
        result.append(dict(**meta(key),arm=name,mixing=cross.mean(),type1_neighbors=cross[label].mean(),
                           low20=rates[0],low10=rates[1],low05=rates[2]))
    pd.DataFrame(result).to_csv(output,index=False)
    print(*key,flush=True)

if __name__=='__main__':
    for key in JOBS:
        while not (dest(key)/'draw.done').exists():time.sleep(2)
        measure(key)
    data=pd.concat([pd.read_csv(dest(k)/'mixing.csv') for k in JOBS])
    data.to_csv(R/'separation.csv',index=False)
    data.groupby(['task','dataset','arm'],as_index=False)[['mixing','type1_neighbors','low20','low10','low05']].mean().to_csv(R/'density.csv',index=False)
