"""Post-hoc checks. Do not use to tune proposals or quotas."""
from proposal import *
from recovery import geometry
from tables import SEEDS,raw
from multiprocessing import get_context
def run(job):
    n,g=job
    sizes=pd.read_csv(OUT/n/f'fold{g}/gen.csv').query('seed==101')
    tr=load(n,g)
    c=library(n,tr)
    dr=OUT/n/f'fold{g}'
    frames=[]
    assigned=np.repeat(sizes.train_hits.to_numpy()==0,sizes.n)
    tags=[]
    if not assigned.any():return [dict(dataset=n,fold=g,seed=s,assigned_n=0,assigned_coverage=0,incidental_coverage=0) for s in SEEDS]
    keys=sizes.query('train_hits==0').triple
    for seed in SEEDS:
        f=pd.read_pickle(dr/f'{seed}_1.pkl')
        frames.append(f)
        known=pd.Series(assigned).sample(frac=1,random_state=seed+111).to_numpy()
        yes=np.logical_or.reduce([states(f,c,k)==7 for k in keys])
        assert all(yes[known])
        tags.append([known,yes])
    from scipy.spatial import cKDTree
    _,z,ok,h,r=geometry(n,OUT/n,raw(n),g,frames)
    rec=[]
    for i,s in enumerate(SEEDS):
        v=slice(i*3000,(i+1)*3000)
        def cover(m):
            x=z[v][m&ok[v]]
            return (cKDTree(x).query(h)[0]<=r+1e-8).mean() if len(x) else 0.
        a,b=tags[i]
        rec.append(dict(dataset=n,fold=g,seed=s,assigned_n=a.sum(),assigned_coverage=cover(a),incidental_coverage=cover(b)))
    return rec
def fairness():
    rel=pd.read_csv(RES/'relationships.csv')
    rng=np.random.default_rng(8294)
    out=[]
    for r in rel.query('train_hits==0 and comparable').itertuples():
        n,g,j=r.dataset,r.fold,r.rank
        d=levels(n,load(n,g))
        dr=OUT/n/f'fold{g}'
        key=proposals(n,g)[j-1]['test_pair']
        sources=[pd.read_pickle(dr/f'matches{j}.pkl'),pd.concat([pd.read_pickle(dr/f'{s}_part{j}.pkl') for s in SEEDS])]
        a,b=[cells(code(z,d,key)) for z in sources]
        m=np.minimum(a.sum(1),b.sum(1))
        def err(h):
            probs=rng.hypergeometric(h[:,1],h[:,0],m,size=(1000,2))/m
            return np.abs(probs[:,1]-probs[:,0]-r.real).mean()
        out.append(dict(dataset=n,fold=g,rank=j,scenario=r.scenario,n0=m[0],n1=m[1],matched_error=err(a),generated_error=err(b)))
    pd.DataFrame(out).to_csv(RES/'balanced_relations.csv',index=False)
if __name__=='__main__':
    fairness()
    with get_context('fork').Pool(2) as pool:rows=[r for x in pool.map(run,JOBS) for r in x]
    pd.DataFrame(rows).to_csv(RES/'contribution.csv',index=False)
