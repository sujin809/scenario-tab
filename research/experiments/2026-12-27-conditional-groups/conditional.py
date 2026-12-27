"""Generate a full cohort from the Adaptive DAG. Only the observed training partition enters."""
from multiprocessing import get_context
import time,sys
import numpy as np
import pandas as pd
import synthesis
from synthesis import Sampler
from sjds.common import Discretizer,column_types,violations
from tables import SEEDS,DB,TARGET,POS,PARENTS,metadata,N,NAMES,OUT
from propose import getplans,library,states,mask

def windows(t):
    x=np.stack([t['PAY_'+str(i)].map({'no consumption':0,'paid in full':1,
        'revolving credit (minimum paid)':2}).fillna(3).to_numpy(int) for i in range(6,1,-1)],axis=1)
    return x[:,:-2]*16+x[:,1:-1]*4+x[:,2:]

class Cohort:
    def __init__(self,name,t):
        self.label=name
        self.name=DB[name]
        self.target=TARGET[name]
        self.train=t.drop(columns='PageValues',errors='ignore')
        self.parents={k:v for k,v in PARENTS[self.name].items() if k in self.train}
        self.disc=Discretizer(self.train,column_types(self.train))
        self.rules=metadata(name)['rules']
        self.cat=library(name,t)
        synthesis.SEED=1227
        self.s=Sampler(self)
        if name=='Credit':self.sequences=np.unique(windows(t))

    def fit(self,key):
        self.key=key
        self.events={self.cat[k][1]:self.cat[k][2] for k in key.split('+')}
        bits=states(self.train,self.cat,key)
        refs=[np.flatnonzero(bits==v) for v in (6,5,3)]
        assert min(map(len,refs))>=10
        # Two validation folds, stratified by the missing condition. Exclude all three-event rows from local references.
        rng=np.random.default_rng(1227)
        folds=[]
        parts=[np.array_split(rng.permutation(r),5) for r in refs]
        for j in [0,1]:
            test=np.concatenate([p[j] for p in parts])
            folds.append((test,[np.setdiff1d(r,test) for r in refs]))
        self.models={}
        self.weights=[]
        for k,pa in self.parents.items():
            w,self.models[k]=self.s.state.fit(k,pa,2,refs,folds,self.s.mi,self.events)
            self.weights.append(dict(node=k,ab=w[0],ac=w[1],bc=w[2]))
        self.bins={}
        for col,v in self.events.items():
            y=self.train[col].to_numpy()[np.concatenate(refs)]
            self.bins[col]=y[mask(y,v)]
            assert len(self.bins[col])

    def batch(self,n):
        s=self.s
        rng=s.rng
        x,inp={},{}
        for k,draw in self.models.items():
            y=draw(inp,x,n,rng)
            if k in self.events:
                # Truncate the node draw. If its parents give insufficient support,
                # fall back to the observed conditional values in the two relevant pairs.
                for turn in range(4):
                    miss=np.flatnonzero(~mask(y,self.events[k]))
                    if not len(miss):break
                    if turn==3:
                        y[miss]=rng.choice(self.bins[k],size=len(miss))
                        self.fallback+=len(miss)
                    else:
                        y[miss]=draw({j:u[miss] for j,u in inp.items()},{j:u[miss] for j,u in x.items()},len(miss),rng)
            x[k]=y
            if k in s.state.ratio:y=y/np.maximum(1,x[s.state.ratio[k]])
            inp[k]=s.state.encode(k,y)
        z=pd.DataFrame(x)
        if self.label=='Credit':s.money(z,{})
        valid=(states(z,self.cat,self.key)==7)&~violations(z,self.rules)
        if self.label=='Credit':valid&=np.isin(windows(z),self.sequences).all(1)
        return z.loc[valid].reset_index(drop=True)

    def sample(self,seed,rank):
        rng=self.s.rng
        rng.bit_generator.state=np.random.default_rng([seed,rank,630]).bit_generator.state
        total=accepted=self.fallback=0
        parts=[]
        while accepted<N:
            if total>=3000000:raise ValueError(('no viable draw',self.key,total,accepted))
            count=4000 if not total else min(24000,max(500,int(1.12*(N-accepted)*total/max(1,accepted))))
            z=self.batch(count)
            total+=count
            accepted+=len(z)
            parts.append(z)
        z=pd.concat(parts,ignore_index=True).iloc[:N].copy()
        z[self.target]=POS[self.label]
        z=z[list(self.train)]
        p=self.s.lr.predict_proba(self.s.enc.transform(self.disc(z).drop(columns=self.target)))[:,1]
        z[self.target]=self.s.lr.classes_[(rng.random(N)<p).astype(int)]
        assert (states(z,self.cat,self.key)==7).all() and not violations(z,self.rules).any() and not z.isna().any().any()
        return z,dict(proposed=total,eligible=accepted,backoff_nodes=self.fallback,generated=len(z))

def job(args,only=None):
    name,g=args
    folder=OUT/name/f'fold{g}'
    train,plans=getplans(name,g)
    start=time.time()
    gen=Cohort(name,train)
    weights=[];logs=[]
    for rank,plan in enumerate(plans,1):
        key=plan['triple']
        gen.fit(key)
        meta=dict(dataset=name,fold=g,rank=rank,scenario=' · '.join(gen.cat[k][0] for k in key.split('+')))
        weights.extend(dict(**meta,**w) for w in gen.weights)
        for seed in (SEEDS if only is None else [only]):
            z,log=gen.sample(seed,rank)
            z.to_pickle(folder/f'{seed}_{rank}.pkl')
            logs.append(dict(**meta,seed=seed,**log))
    if only is not None:
        pd.DataFrame(weights).to_csv(folder/f'mix_{only}.csv',index=False)
        pd.DataFrame(logs).to_csv(folder/f'logs_{only}.csv',index=False)
        return
    pd.DataFrame(weights).to_csv(folder/'mix.csv',index=False)
    pd.DataFrame(logs).to_csv(folder/'gen.csv',index=False)
    print(name,g,round(time.time()-start),max(r['proposed'] for r in logs),flush=True)

if __name__=='__main__':
    jobs=[(n,g) for g in range(5) for n in NAMES if not sys.argv[1:] or n+str(g) in sys.argv[1:]]
    with get_context('fork').Pool(3) as pool:list(pool.imap_unordered(job,jobs))
