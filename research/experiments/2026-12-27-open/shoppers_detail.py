"""Post hoc decomposition for Shoppers. Count each component against the whole held cluster."""
from open_plans import *
from evaluate import geometry
from recovery import LABELS
from scipy.spatial import cKDTree
from tables import raw

def run():
    n='Shoppers'
    records=[]
    real=raw(n)
    for g in range(5):
        folder=OUT/n/f'fold{g}'
        a=pd.read_csv(folder/'gen.csv')
        s=a[a.allocation>0]
        frames={(seed,j):pd.read_pickle(folder/f'{seed}_part{j}.pkl') for seed in SEEDS for j in s['rank']}
        _,z,ok,h,r=geometry(n,SRC/n,real,g,list(frames.values()))
        counts=np.cumsum([len(b) for b in frames.values()])
        ids=dict(zip(frames,np.split(np.arange(len(z)),counts[:-1])))
        for seed in SEEDS:
            hits=[]
            for p in s.itertuples():
                k=ids[seed,p.rank]
                good=k[ok[k]]
                hit=cKDTree(z[good]).query(h)[0]<=r+1e-8 if len(good) else np.zeros(len(h),bool)
                hits.append(hit)
                records.append(dict(dataset=n,fold=g,group=LABELS[n][g],seed=seed,rank=p.rank,scenario=p.scenario,
                         coverage=hit.mean(),uses_relationship=pd.isna(p.skip_change),n=len(k)))
            total=pd.read_csv(folder/'scores.csv').query("arm=='ours' and seed==@seed").iloc[0]
            assert np.logical_or.reduce(hits).sum()==total.hit
    out=pd.DataFrame(records)
    out.to_csv(RES/'shoppers_detail.csv',index=False)
    print(out.groupby(['group','scenario']).coverage.mean().round(4).to_string())
if __name__=='__main__':run()
