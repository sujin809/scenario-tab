"""One conditional sampler for both information settings. Uses only training rows."""
from multiprocessing import get_context
import time
from sklearn.neighbors import NearestNeighbors
from design import *
from reconsider import inspect
from generate_types import draw, keyed
from aligned import direct, contrast_sample, matched_sample, evidence, PLANS as DIRECT
from specification import make_view

class Density:
    def __init__(self,n,t,ref):
        self.n=n
        self.space=Space(view(n,t))
        self.nn=NearestNeighbors(n_neighbors=30,algorithm='brute',n_jobs=1).fit(self.encode(ref))
        self.threshold=np.quantile(self.nn.kneighbors()[0][:,-1],.90)
    def encode(self,z):
        return self.space.encode(view(self.n,z)).astype(float)
    def low(self,z):
        if not len(z):return np.zeros(0,bool)
        return self.nn.kneighbors(self.encode(z))[0][:,-1]>=self.threshold

def prioritize(low,initial,groups,rng):
    # Within each calibration cell, exchange ordinary items for low-density ones.
    # Ties are random. No preference for extreme outliers within the tail.
    keep=np.zeros(len(low),bool)
    keep[initial]=True
    for group in np.unique(groups):
        a=np.flatnonzero((groups==group)&keep&~low)
        b=np.flatnonzero((groups==group)&~keep&low)
        m=min(len(a),len(b))
        if m:
            keep[rng.choice(a,m,replace=False)]=False
            keep[rng.choice(b,m,replace=False)]=True
    ids=np.flatnonzero(keep)
    assert np.array_equal(np.sort(groups[initial]),np.sort(groups[ids]))
    assert low[ids].sum()>=low[initial].sum()
    return rng.permutation(ids)

def cells(n,p,z,d):
    if not direct(p):
        return h.code(z,d,p['relation'])
    a=make_view(z,DIRECT[n])
    ids=np.full(len(z),-1,dtype=int)
    ids[a.index]=pd.factorize(pd.MultiIndex.from_frame(a[['stratum','target','y']]))[0]
    return ids

def proof(n,t,p,query,d):
    # Score training direction independently of textual plausibility.
    if not direct(p) and (not np.isfinite(p['local']) or p['smaller']<10):return '비교 부족'
    if p['skip_change']=='관계 비교 부족':return '비교 부족'
    c=h.lexicon(n,t)[0]
    c.update(query)
    return evidence(n,t,c,d,{**p,'skip_change':''})[2]

def generate(key):
    n,g,j=key
    src=dest(key)
    if (src/'draw.done').exists():return
    for _ in range(1200):
        if (src/'t1.done').exists():break
        time.sleep(2)
    train=fit_table(key)
    t=h.clean(n,train)
    ref=pd.read_pickle(src/'selection.pkl')
    metric=Density(n,train,ref)
    seeds=[*SEEDS,404] if not j and REP[n]==g else SEEDS
    detail=[]
    for seed in SEEDS:
        z=pd.read_pickle(src/f'candidates_{seed}.pkl')
        low=metric.low(z)
        rng=np.random.default_rng(seed+1181)
        ix=rng.permutation(len(z))[:3000]
        ids=prioritize(low,ix,np.zeros(len(z),int),rng)
        for label,u in [('ordinary',ix),('tail',ids)]:
            z.iloc[u].reset_index(drop=True).to_pickle(src/f'{label}_{seed}.pkl')
    for card in cards(key).itertuples():
        p,q,r=inspect(key,train,card)
        lock=pd.read_csv(R/'review.csv')
        row=lock.query('dataset==@n and fold==@g and mask_rank==@j and rank==@card.rank')
        assert len(row)==1 and row.iloc[0].to_dict()==r
        model,action,d,status=pilot.refit(n,train,q,p)
        direction=proof(n,t,p,q,d)
        keys=keyed(model.train)
        k=int(r['size'])
        for seed in seeds:
            rng=np.random.default_rng([seed,2901,card.rank])
            z=draw(model,card.rank,seed+29000,keys,2*k)
            if len(z)<2*k:
                # Fill only the remaining candidate quota from a second stream.
                ext=draw(model,card.rank,seed+39000,keys,2*k-len(z))
                z=pd.concat([z,ext],ignore_index=True)
            assert len(z)==2*k,(key,len(z),k)
            low=metric.low(z)
            if direct(p):
                ix,info=matched_sample(t,z,p,k,rng,status)
            else:
                ix,info=contrast_sample(z,d,p,k,rng,status)
            ids=prioritize(low,ix,cells(n,p,z,d),rng)
            for label,u in [('plain',ix),('scenario',ids)]:
                z.iloc[u].reset_index(drop=True).to_pickle(src/f'{label}_{seed}_{card.rank}.pkl')
            if seed in SEEDS:
                detail.append(dict(**r,seed=seed,action=action,fit_status=status,train_direction=direction,
                         calibration=info['process'],candidates=len(z),before=low[ix].mean(),after=low[ids].mean()))
    for seed in seeds:
        for name in ['plain','scenario']:
            df=pd.concat([pd.read_pickle(src/f'{name}_{seed}_{rank}.pkl') for rank in cards(key)['rank']],ignore_index=True)
            assert len(df)==3000
            df.sample(frac=1,random_state=seed+111).reset_index(drop=True).to_pickle(src/f'{name}_{seed}.pkl')
    pd.DataFrame(detail).to_csv(src/'selection.csv',index=False)
    (src/'draw.done').touch()
    print(*key,flush=True)

if __name__=='__main__':
    with get_context('fork').Pool(int(os.getenv('DRAW_WORKERS',2))) as pool:
        list(pool.imap_unordered(generate,JOBS))
