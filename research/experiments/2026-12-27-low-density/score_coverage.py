"""Evaluate locked 20k tables, using the same real-space geometry as the 15-fold experiment."""
from candidates import *
from select_rows import arms, radius
from evaluate import geometry
from scipy.spatial import cKDTree
from tables import raw
from recovery import LABELS

def run(job):
    n,g=job
    path=LOW/n
    real=raw(n)
    held=pd.read_pickle(SRC/n/f'hidden{g}.pkl')
    labels=np.load(SRC/n/'labels1227.npy')
    pd.testing.assert_frame_equal(real[labels==g].reset_index(drop=True),held)
    frames={k:pd.read_pickle(path/f'{k}.pkl') for k in ['base',*arms]}
    _,z,admit,h,r=geometry(n,SRC/n,real,g,list(frames.values()))
    assert len(h)==len(held) and len(z)==50000
    coords=dict(zip(frames,np.split(z,len(frames))))
    valid=dict(zip(frames,np.split(admit,len(frames))))
    tree=cKDTree(h)
    def coverage(k):
        p=coords[k][valid[k]]
        if not len(p):return np.zeros(len(h),bool),0
        hits=cKDTree(p).query(h)[0]<=r+1e-8
        d,i=tree.query(p)
        return hits,int((d<=r[i]+1e-8).sum())
    baseline,b_count=coverage('base')
    rows=[]
    for arm,method in arms.items():
        hit,count=coverage(arm)
        gained=(hit&~baseline)
        rows.append(dict(dataset=n,fold=g,group=LABELS[n][g],arm=arm,method=method,held=len(held),
            base_hits=int(baseline.sum()),base_coverage=baseline.mean(),missed=int((~baseline).sum()),
            added_hits=int(hit.sum()),added_coverage=hit.mean(),added_precision=count/10000,
            gained=int(gained.sum()),recovered=gained.sum()/(~baseline).sum(),total_hits=int((hit|baseline).sum()),
            total_coverage=(hit|baseline).mean(),precision=(count+b_count)/20000))
    print(n,[(a['arm'],a['gained']) for a in rows],flush=True)
    return rows
if __name__=='__main__':
    assert (RES/'selection.csv').exists()
    with get_context('fork').Pool(3) as pool:res=pool.map(run,jobs())
    data=pd.DataFrame([r for part in res for r in part])
    a=data.merge(pd.read_csv(RES/'selection.csv'),on=['dataset','fold','arm','method'],validate='one_to_one')
    a.to_csv(RES/'coverage.csv',index=False)
    print(a[['dataset','arm','low_rate','base_coverage','gained','recovered','total_coverage','added_precision']].round(4).to_string(index=False))
