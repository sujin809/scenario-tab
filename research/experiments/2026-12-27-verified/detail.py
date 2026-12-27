"""Supplementary post hoc decomposition of the eight training-absent conditions."""
from audit import *
from tables import raw
from evaluate import geometry
from scipy.spatial import cKDTree
def run():
    a=pd.read_csv(RES/'cases.csv')
    old=pd.read_csv(BASE.parent/'2026-12-27-relations/results/cases.csv')
    out=[]
    for (n,g),cases in a[a.train_hits==0].groupby(['dataset','fold']):
        folder=OUT/n/f'fold{g}'
        t=train(n,g)
        c,_=lexicon(n,t)
        v=pd.read_pickle(SRC/n/f'hidden{g}.pkl')
        prev=old[(old.dataset==n)&(old.fold==g)]
        frames={(s,'기본 합성',0):pd.read_pickle(folder/f'{s}_0.pkl') for s in SEEDS}
        for j in cases['rank']:
            for s in SEEDS:
                for arm,k in [('조건 일치 재추출','control'),('이번 생성','part')]:
                    frames[s,arm,j]=pd.read_pickle(folder/f'{s}_{k}{j}.pkl')
        _,z,ok,h,r=geometry(n,SRC/n,raw(n),g,list(frames.values()))
        idx=dict(zip(frames,np.split(np.arange(len(z)),np.cumsum([len(v) for v in frames.values()])[:-1])))
        for p in cases.itertuples():
            text,extra=detail(n,g,p.rank,t)
            for extended in ([False,True] if extra else [False]):
                def match(f):
                    common=states(f,c,p.triple)==7
                    return common & np.asarray(extra(f)) if extended else common
                sel=match(v)
                for key,frame in frames.items():
                    seed,kind,j=key
                    if j not in [0,p.rank]:continue
                    u=idx[key][match(frame)]
                    pts=z[u[ok[u]]]
                    hit=cKDTree(pts).query(h)[0]<=r+1e-8 if len(pts) else np.zeros(len(h),bool)
                    prior=any(set(k.split('+'))==set(p.triple.split('+')) for k in prev.triple)
                    out.append(dict(dataset=n,fold=g,group=p.group,rank=p.rank,scenario=p.scenario,prior=prior,
                        condition=text if extended else '세 조건',arm=kind,seed=seed,held=len(h),held_matches=int(sel.sum()),
                        budget=len(frame),matched=len(u),covered=int(hit[sel].sum()),coverage=hit[sel].mean() if sel.any() else np.nan,
                        whole=hit.mean()))
    res=pd.DataFrame(out)
    res.to_csv(RES/'detail.csv',index=False)
    keys=['dataset','group','scenario','condition','prior','arm','held','held_matches','budget']
    m=res.groupby(keys,as_index=False)[['matched','covered','coverage','whole']].mean()
    m.to_csv(RES/'detail_mean.csv',index=False)
    print(m[m.dataset=='Shoppers'].round(4).to_string(index=False))
if __name__=='__main__':run()
