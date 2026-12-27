from pathlib import Path
import os, json, sys
import numpy as np
import pandas as pd
from sjds.common import load_table, load_meta
from groups import Space, view
from population import behavior

STUDY = Path(__file__).resolve().parent
ROOT = STUDY.parents[2]
OUT = Path(os.environ['OUT'])
LLMROOT = Path(os.environ['LLMROOT'])
NAMES = ['Adult', 'Credit', 'Shoppers']
DB = dict(zip(NAMES, ['adult', 'default', 'shoppers']))
TARGET = dict(zip(NAMES, ['income', 'default', 'Revenue']))
POS = dict(zip(NAMES, ['>50K', 'yes', 'True']))
PARENTS = json.loads((ROOT/'sjds_cluster/parents.json').read_text())
SEEDS = [101, 202, 303]
N = 3000
def metadata(name):
    if name == 'Shoppers':
        return json.loads((LLMROOT/'scenario-tab-1215/sjds2/meta/shoppers.json').read_text())
    return load_meta(DB[name])

def raw(name):
    base = {'Adult': ROOT, 'Credit': LLMROOT/'sjds_v3', 'Shoppers': LLMROOT/'scenario-tab-1215'}[name]
    m = metadata(name)
    t = load_table(base/m['file'],m)
    assert len(t)==dict(Adult=48842,Credit=30000,Shoppers=12330)[name]
    assert not t.isna().any().any() and t[TARGET[name]].nunique()==2 and POS[name] in set(t[TARGET[name]])
    return t

def observed(name,t):
    if name=='Credit':
        return behavior(t)
    return view(DB[name],t.drop(columns=TARGET[name]))

def design(name,seed=1227):
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score,adjusted_rand_score
    import umap, pickle
    root=OUT/name
    root.mkdir(exist_ok=True)
    t=raw(name)
    v=observed(name,t)
    z=Space(v).encode(v)
    model=umap.UMAP(n_neighbors=30,min_dist=.12,random_state=seed,n_jobs=1,n_epochs=180,
                    unique=True,compatibility_layout=True)
    u=model.fit_transform(z)
    part=KMeans(n_clusters=5,random_state=1227,n_init=30).fit_predict(u)
    print(name,seed,np.bincount(part),flush=True)
    np.save(root/f'labels{seed}.npy',part)
    if seed!=1227:
        other=np.load(root/'labels1227.npy')
        print(name,'ARI',adjusted_rand_score(other,part),flush=True)
        return
    with (root/'embedding.pkl').open('wb') as f:
        pickle.dump(model,f)
    np.save(root/'layout.npy',u)
    # No label or index accompanies a training row.
    for g in range(5):
        t.loc[part!=g].reset_index(drop=True).to_pickle(root/f'train{g}.pkl')
        t.loc[part==g].reset_index(drop=True).to_pickle(root/f'hidden{g}.pkl')
    assert np.all(np.isfinite(u)) and len(part)==len(t)
    assert pd.DataFrame({'profile':pd.util.hash_pandas_object(v,index=False),'group':part}).groupby('profile').group.nunique().max()==1
    print(name, 'silhouette',*[silhouette_score(x,part,sample_size=2500,random_state=1227) for x in [u,z]],flush=True)

if __name__=='__main__':
    design(sys.argv[1],int(sys.argv[2]))
