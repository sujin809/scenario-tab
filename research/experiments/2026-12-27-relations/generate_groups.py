"""Train-only reference construction, relation calibration and 3-way mixtures."""
from proposal import *
from conditional import Cohort
from tables import N,SEEDS
import time,shutil
from multiprocessing import get_context

def weights(plans):
    # Support from partial training observations and the expected deficit only.
    v=np.array([np.sqrt(max(.01,a['expected']-a['observed']))*np.sqrt(min(a['partial'])/(min(a['partial'])+20)) for a in plans])
    w=N*v/v.sum()
    sizes=w.astype(int)
    sizes[np.argsort(-(w-sizes))[:N-sizes.sum()]]+=1
    assert sizes.sum()==N and sizes.min()>0
    return sizes

def spec(a):
    b,r,m=a['relations'][a['model_pair']]
    sign=1 if a['model_change']=='higher' else -1
    return np.clip((b+sign*abs(r-b)*m/(m+50))/100,-1,1)
def cap(weights,limits,total):
    # Allocate integer cell quotas, filling from feasible cells only.
    w=np.array(weights,dtype=float)
    limits=np.array(limits)
    best=np.zeros(len(w),dtype=int)
    while best.sum()<total:
        rem=total-best.sum()
        space=limits-best
        assert space.sum()>=rem
        v=np.where(space>0,w,0)
        if v.sum()==0:v=space
        q=rem*v/v.sum()
        add=np.minimum(np.floor(q).astype(int),space)
        if not add.sum():add[q.argmax()]=1
        best+=add
    return best
def constrained(z,d,a,count,rng):
    # Keep X and Y margins near the conditional DAG's margins. Project D onto feasible 2x2 cells.
    bins=code(z,d,a['model_pair'])
    h=cells(bins)
    nr=h.sum(1)/len(z)
    p=h[:,1].sum()/len(z)
    target=spec(a)
    p1=p+target*nr[0]
    joint=np.clip(nr[1]*p1,max(0,p-nr[0]),min(nr[1],p))
    prob=np.maximum([nr[0]-p+joint,p-joint,nr[1]-joint,joint],0.)
    quota=cap(prob,h.flatten(),count)
    take=np.concatenate([rng.choice(np.flatnonzero(bins==i),v,replace=False) for i,v in enumerate(quota)])
    rng.shuffle(take)
    return z.iloc[take].reset_index(drop=True)
def setup(n,g):
    dr=OUT/n/f'fold{g}'
    dr.mkdir(parents=True,exist_ok=True)
    for s in SEEDS:shutil.copyfile(SRC/n/f'fold{g}/{s}_0.pkl',dr/f'{s}_0.pkl')
    return dr

def generate(job):
    n,g=job
    folder=setup(n,g)
    start=time.time()
    plans=proposals(n,g)
    sizes=weights(plans)
    t=load(n,g)
    c=library(n,t)
    d=levels(n,t)
    ref=pd.read_pickle(SRC/n/f'fold{g}/reference.pkl')
    assert len(ref)==90000
    gen=Cohort(n,t)
    logs=[]
    for rank,(a,count) in enumerate(zip(plans,sizes),1):
        p=a['triple']
        gen.fit(p)
        sub=ref[states(ref,c,p)==7].reset_index(drop=True)
        sub.to_pickle(folder/f'matches{rank}.pkl')
        assert len(sub)>0,(n,g,p,'no matched controls')
        assert (states(t,c,p)==7).sum()==a['observed']
        for seed in SEEDS:
            rng=np.random.default_rng([seed,rank,9301])
            z,log=gen.sample(seed+8100,rank)
            ans=constrained(z,d,a,count,rng)
            same=sub.iloc[rng.integers(0,len(sub),size=count)].reset_index(drop=True)
            assert (states(ans,c,p)==7).all()
            ans.to_pickle(folder/f'{seed}_part{rank}.pkl')
            same.to_pickle(folder/f'{seed}_control{rank}.pkl')
            logs.append(dict(dataset=n,fold=g,rank=rank,seed=seed,scenario=' · '.join(a['events']),triple=p,
                n=count,training=len(t),train_hits=a['observed'],reference_hits=len(sub),model=a['model_pair'],test=a['test_pair'],
                target=spec(a),before=delta(cells(code(z,d,a['model_pair']))),after=delta(cells(code(ans,d,a['model_pair']))),**log))
        print(n,g,rank,p,count,len(sub),int(time.time()-start),flush=True)
    for seed in SEEDS:
        for tag,target in [('part','1'),('control','match1')]:
            dat=pd.concat([pd.read_pickle(folder/f'{seed}_{tag}{r}.pkl') for r in (1,2,3)],ignore_index=True)
            assert len(dat)==N
            dat.sample(frac=1,random_state=seed+111).reset_index(drop=True).to_pickle(folder/f'{seed}_{target}.pkl')
    pd.DataFrame(logs).to_csv(folder/'gen.csv',index=False)
if __name__=='__main__':
    import sys
    jobs=[(n,g) for n in ['Credit','Shoppers','Adult'] for g in range(5) if not sys.argv[1:] or n+str(g) in sys.argv[1:]]
    with get_context('fork').Pool(3) as pool:list(pool.imap_unordered(generate,jobs))
