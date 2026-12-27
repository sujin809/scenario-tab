"""Descriptive sensitivity of recovery to exact collisions. Never used as independent evaluation."""
from tables import *
from collisions import schema,flags,keyed
from propose import library,states
from prepare import RES
from recovery import LABELS,geometry
from scipy.spatial import cKDTree
from multiprocessing import get_context
import time

def assess(job):
    n,g=job
    t=raw(n)
    root=OUT/n
    folder=root/f'fold{g}'
    label=np.load(root/'labels1227.npy')
    tr=t[label!=g]
    hdata=t[label==g]
    p=json.loads((RES.parent/'plans'/f'{n}_{g}.output.json').read_text())['plans'][0]['triple']
    cat=library(n,tr)
    same=states(hdata,cat,p)==7
    ref=schema(n)
    keys=keyed(ref.drop(columns=TARGET[n]))
    export=pd.read_csv(RES/'delivery.csv')
    cases=[]
    frames=[]
    for seed in SEEDS:
        path=export.query('dataset==@n and fold==@g and rank==1 and seed==@seed').iloc[0].file
        clean=pd.read_csv(OUT/'delivery'/path,dtype={k:str for k in ref.select_dtypes('object')},float_precision='round_trip',keep_default_na=False)
        frames.extend([pd.read_pickle(folder/f'{seed}_1.pkl'),clean])
    metrics,x,admitted,h,r=geometry(n,root,t,g,frames)
    for i,frame in enumerate(frames):
        idx=np.arange(N*i,N*(i+1))
        dup=flags(frame.drop(columns=TARGET[n]),keys)
        if i%2:assert not dup.any()
        assert (states(frame,cat,p)==7).all()
        pts=x[idx[admitted[idx]&~dup]]
        hit=cKDTree(pts).query(h)[0]<=r+1.e-8 if len(pts) else np.zeros(len(h),bool)
        cases.append(dict(dataset=n,fold=g,group=LABELS[n][g],seed=SEEDS[i//2],arm='전달용' if i%2 else '평가용',
            feature_matches=dup.sum(),kept=N-dup.sum(),coverage=metrics[i]['coverage'],precision=metrics[i]['precision'],
            excluded_coverage=hit.mean(),excluded_target_hits=hit[same].sum(),held_hits=same.sum(),
            excluded_target_coverage=hit[same].mean() if same.any() else np.nan))
    return cases

if __name__=='__main__':
    with get_context('fork').Pool(3) as pool:
        d=pd.DataFrame([r for block in pool.map(assess,[(n,g) for n in NAMES for g in range(5)]) for r in block])
    d.to_csv(RES/'sensitivity.csv',index=False)
    print(d.groupby(['dataset','arm'])[['coverage','precision','excluded_coverage','excluded_target_coverage']].mean())
