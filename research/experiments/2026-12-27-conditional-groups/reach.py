"""Supplementary analysis: a previously unreached neighborhood does not prove new support."""
from tables import *
from prepare import RES
from propose import library,states
from recovery import LABELS
from sklearn.neighbors import NearestNeighbors
from scipy.spatial import cKDTree
import time
def evaluate(name):
    root=OUT/name
    t=raw(name)
    v=observed(name,t)
    sp=Space(v)
    def encode(f):return sp.encode(observed(name,f)).astype(float)
    z=sp.encode(v).astype(float)
    label=np.load(root/'labels1227.npy')
    prior=pd.read_csv(RES/'support.csv')
    nn=NearestNeighbors(n_neighbors=15,algorithm='brute',n_jobs=1).fit(z) if name=='Adult' else cKDTree(z)
    for g in range(5):
        folder=root/f'fold{g}'
        train=t[label!=g]
        hidden=t[label==g]
        row=prior.query('dataset==@name and fold==@g and rank==1').iloc[0]
        use=states(hidden,library(name,train),row.triple)==7
        h=z[label==g]
        r=cKDTree(h).query(h[use],k=6)[0][:,5]
        def hit(a):
            if not len(a):return np.zeros(use.sum(),bool)
            return cKDTree(a).query(h[use])[0]<=r+1.e-8
        base=pd.concat([pd.read_pickle(folder/f'{s}_0.pkl') for s in SEEDS],ignore_index=True)
        def all_hits(f):
            pts=encode(f)
            return hit(pts),hit(pts[states(f,library(name,train),row.triple)==7])
        small,small_exact=all_hits(base)
        large,large_exact=all_hits(pd.read_pickle(folder/'reference.pkl'))
        covered=large|small
        exact=small_exact|large_exact
        for seed in SEEDS:
            while not (folder/f'{seed}_1.pkl').exists():time.sleep(1)
            pts=encode(pd.read_pickle(folder/f'{seed}_1.pkl'))
            if use.any():
                uq,inv=np.unique(pts,axis=0,return_inverse=True)
                idx=nn.kneighbors(uq,return_distance=False) if name=='Adult' else nn.query(uq,k=15)[1]
                valid=((label[idx]==g).sum(axis=1)>=8)[inv]
                hits=hit(pts[valid])
            else:hits=np.zeros(0,bool)
            yield dict(dataset=name,fold=g,group=LABELS[name][g],seed=seed,scenario=row.scenario,
                held_hits=use.sum(),hits=hits.sum(),reachable_9000=small.sum(),
                reachable_99000=covered.sum(),same_condition_99000=exact.sum(),
                additional_9000=(hits&~small).sum(),additional_99000=(hits&~covered).sum(),
                additional_exact_99000=(hits&~exact).sum())
if __name__=='__main__':
    rows=[]
    for n in NAMES:
        rows.extend(evaluate(n))
        print(n,flush=True)
    pd.DataFrame(rows).to_csv(RES/'reach.csv',index=False)
