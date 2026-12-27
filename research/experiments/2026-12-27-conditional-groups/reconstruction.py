"""Frozen geometry and held-out evaluation, independent from proposal/generation."""
from tables import *
from propose import getplans,library,states,outcomes,TESTS,FUTURE
from recovery import geometry,discretize,compare,LABELS,waitgen
from scipy.spatial import cKDTree
from sklearn.neighbors import NearestNeighbors
from multiprocessing import get_context
import time
ARMS=['Type 1','Type 2','조건 일치 재추출']

def run(job):
    name,g=job
    root=OUT/name
    folder=waitgen(root,g)
    start=time.time()
    t=raw(name)
    tr,plans=getplans(name,g)
    c=library(name,tr)
    hdata=pd.read_pickle(root/f'hidden{g}.pkl')
    labels=np.load(root/'labels1227.npy')
    assert t[labels!=g].reset_index(drop=True).equals(tr) and t[labels==g].reset_index(drop=True).equals(hdata)
    keys=[(s,k) for s in SEEDS for k in ['0','1','2','3','match1','match2','match3']]
    frames={k:pd.read_pickle(folder/f'{k[0]}_{k[1]}.pkl') for k in keys}
    metrics,x,admitted,h,r=geometry(name,root,t,g,list(frames.values()))
    ids={k:np.arange(i*N,(i+1)*N) for i,k in enumerate(keys)}
    geom=dict(zip(keys,metrics))
    cols=[k for k in tr if k not in [TARGET[name],'PageValues']+FUTURE]
    dh,*others=discretize(tr,[hdata,*frames.values()],cols)
    assert max(a.max() for a in [dh,*others])<256
    codes=dict(zip(keys,others))
    ytrain=outcomes(name,tr,tr).mean(0)
    yheld=outcomes(name,hdata,tr)
    checks=[];scores=[];fair=[]
    for rank,plan in enumerate(plans,1):
        p=plan['triple']
        fields=[c[key][1] for key in p.split('+')]
        ix=[i for i,k in enumerate(cols) if k not in fields]
        condition=states(hdata,c,p)==7
        nr=condition.sum()
        meta=dict(dataset=name,fold=g,group=LABELS[name][g],rank=rank,held=len(h),held_hits=int(nr),
                  scenario=' · '.join(c[key][0] for key in p.split('+')))
        if nr:tree=cKDTree(h[condition])
        def exact(pts):
            if not nr:return np.nan,np.nan
            if not len(pts):return 0,0
            d,i=tree.query(pts)
            return int((cKDTree(pts).query(h[condition])[0]<=r[condition]+1e-8).sum()),int((d<=r[condition][i]+1.e-8).sum())
        for seed in SEEDS:
            for arm,k in zip(ARMS,['0',str(rank),'match'+str(rank)]):
                j=(seed,k)
                f=frames[j]
                yes=states(f,c,p)==7
                if k!='0':assert yes.all()
                idx=ids[j][yes]
                hits,close=exact(x[idx[admitted[idx]]])
                m1,m2=compare(codes[j],dh,ix)
                a,b=compare(codes[j][yes],dh[condition],ix) if nr and yes.any() else (np.nan,np.nan)
                scores.append(dict(**meta,seed=seed,arm=arm,**geom[j],single=m1,pair=m2,
                   target_rows=len(idx),target_hits=hits,target_close=close,target_coverage=hits/nr if nr else np.nan,
                   target_precision=close/len(idx) if len(idx) else np.nan,target_single=a,target_pair=b))
                if k=='0':continue
                pred=outcomes(name,f,tr).mean(0)
                actual=yheld[condition].mean(0) if nr else [np.nan]*2
                for i,key in enumerate(['first','second']):
                    target=plan[key]
                    def correct(q):
                        return float((q>ytrain[i]) if target=='higher' else (q<ytrain[i])) if np.isfinite(q) else np.nan
                    checks.append(dict(**meta,arm=arm,seed=seed,check=TESTS[name][i],forecast=target,training_rate=ytrain[i],
                        generated_rate=pred[i],held_rate=actual[i],forecast_correct=correct(actual[i]),generated_direction=correct(pred[i]),
                        absolute_error=abs(pred[i]-actual[i])))
        if rank!=1:continue
        # Equal numbers of source draws without replacement, avoiding a duplicate-count advantage.
        ref=pd.read_pickle(folder/'matches1.pkl')
        k=min(len(ref),N)
        assert k>0
        v=observed(name,t)
        sp=Space(v)
        z=sp.encode(v).astype(float)
        rp=sp.encode(observed(name,ref)).astype(float)
        uniq,inv=np.unique(rp,axis=0,return_inverse=True)
        if name=='Adult':
            nn=NearestNeighbors(n_neighbors=15,algorithm='brute',n_jobs=1).fit(z).kneighbors(uniq,return_distance=False)
        else:nn=cKDTree(z).query(uniq,k=15)[1]
        good=((labels[nn]==g).sum(1)>=8)[inv]
        for seed in SEEDS:
            idx=ids[seed,'1']
            new=frames[seed,'1']
            dh2,cr,cn=discretize(tr,[hdata,ref,new],cols)
            rng=np.random.default_rng(12000+seed)
            for rep in range(10):
                for arm,data,ok,code in [('조건 일치 비복원',rp,good,cr),('Type 2',x[idx],admitted[idx],cn)]:
                    ii=rng.choice(len(data),size=k,replace=False)
                    kept=ii[ok[ii]]
                    hits,close=exact(data[kept])
                    one,pair=compare(code[ii],dh2[condition],ix) if nr else (np.nan,np.nan)
                    fair.append(dict(**meta,seed=seed,iteration=rep,arm=arm,n=k,target_hits=hits,target_close=close,
                        target_coverage=hits/nr if nr else np.nan,target_precision=close/k,
                        target_single=one,target_pair=pair,unique=len(np.unique(data[ii],axis=0))/k))
    for file,rows in [('scores',scores),('checks',checks),('fair',fair)]:
        pd.DataFrame(rows).to_csv(folder/f'{file}.csv',index=False)
    print(name,g,'seconds',round(time.time()-start),flush=True)
if __name__=='__main__':
    jobs=[(n,g) for g in range(5) for n in NAMES if not sys.argv[1:] or n+str(g) in sys.argv[1:]]
    with get_context('fork').Pool(2) as pool:list(pool.imap_unordered(run,jobs))
