"""Exploratory check: require exact scenario agreement on both sides of the neighbor test."""
from hypotheses import *
from tables import observed,raw,Space,SEEDS,N
from prepare import RES
from recovery import LABELS,waitgen
from scipy.spatial import cKDTree
from scipy.spatial.distance import pdist
from sklearn.neighbors import NearestNeighbors

def evaluate(name):
    root=OUT/name
    real=raw(name)
    v=observed(name,real)
    sp=Space(v)
    z=sp.encode(v).astype(float)
    labels=np.load(root/'labels1227.npy')
    knn=NearestNeighbors(n_neighbors=15,algorithm='brute',n_jobs=1).fit(z) if name=='Adult' else cKDTree(z)
    results=[]
    marked=[]
    for g in range(5):
        folder=waitgen(root,g)
        tr,plans=getplans(name,g)
        c=library(name,tr)
        p=plans[0]['triple']
        selected=states(real[labels==g],c,p)==7
        hidden=z[labels==g]
        r=cKDTree(hidden).query(hidden,k=6)[0][selected,5]
        h=hidden[selected]
        for seed in SEEDS:
            base=pd.read_pickle(folder/f'{seed}_0.pkl')
            new=pd.read_pickle(folder/f'{seed}_1.pkl')
            a,b=[states(f,c,p) for f in (base,new)]
            if seed==101:
                marked.append(np.stack([a==7,b==7,(a!=7)&(b==7),a!=b]))
            for arm,table,which in [('Type 1',base,a==7),('Type 2',new,b==7),('새로 충족',new,(b==7)&(a!=7))]:
                pts=sp.encode(observed(name,table)).astype(float)[which]
                n=len(pts)
                close=hit=0
                if n and len(h):
                    idx=knn.kneighbors(pts,return_distance=False) if name=='Adult' else knn.query(pts,k=15)[1]
                    admitted=((labels[idx]==g).sum(axis=1)>=8)
                    if admitted.any():
                        dist,index=cKDTree(h).query(pts[admitted])
                        close=int((dist<=r[index]+1.e-8).sum())
                        hit=int((cKDTree(pts[admitted]).query(h)[0]<=r+1.e-8).sum())
                results.append(dict(dataset=name,fold=g,group=LABELS[name][g],seed=seed,arm=arm,
                    scenario=' · '.join(c[k][0] for k in p.split('+')),held_count=len(h),count=n,
                    hits=hit,close=close,share=hit/len(h) if len(h) else np.nan,
                    precision=close/n if n else np.nan,unique=len(np.unique(pts,axis=0)),
                    distance=pdist(pts).mean() if n>1 else np.nan))
    np.save(root/'primary_masks.npy',np.stack(marked))
    return results

if __name__=='__main__':
    rows=[]
    for name in NAMES:
        rows.extend(evaluate(name))
        print(name,flush=True)
    pd.DataFrame(rows).to_csv(RES/'target.csv',index=False)
