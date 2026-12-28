"""Fit the existing adaptive DAG separately within each selected observed scenario."""
import os,time
from multiprocessing import get_context
from candidates import WORK, TOP, keys, pd, np, json
from specification_id import bind,ids,quota
from tables import SEEDS, DB, POS, TARGET, PARENTS, metadata
from sjds.common import Discretizer, column_types, violations
import synthesis
from synthesis import Dataset,Sampler

class Conditional:
    def __init__(self,n,t,events):
        self.name=DB[n]
        self.train=t.drop(columns='PageValues',errors='ignore')
        self.parents={c:p for c,p in PARENTS[self.name].items() if c in self.train}
        self.target,self.pos=TARGET[n],POS[n]
        self.disc=Discretizer(self.train,column_types(self.train))
        self.rules=metadata(n)['rules']
        self.events=events
        self.labels=ids(self.train,events)
        self.counts=np.bincount(self.labels,minlength=4)
        assert self.counts.min()>=20
        synthesis.SEED=1227
        s=self.s=Sampler(self)
        self.model=[]
        self.weights=[]
        c={e[0]:None for e in events}
        for i in range(4):
            refs=[np.flatnonzero(self.labels==i), np.arange(len(t))]
            folds=list(Dataset.folds(self,1,c,refs))
            methods={}
            for k,pa in self.parents.items():
                w,methods[k]=s.state.fit(k,pa,1,refs,folds,s.mi,c)
                self.weights.append(dict(cell=i,variable=k,global_weight=w[1]))
            self.model.append(methods)

    def batch(self,i,n):
        s=self.s
        x,inp={},{}
        for k,draw in self.model[i].items():
            y=x[k]=draw(inp,x,n,s.rng)
            if k in s.state.ratio:
                y=y/np.maximum(1,x[s.state.ratio[k]])
            inp[k]=s.state.encode(k,y)
        z=pd.DataFrame(x)
        if self.name=='default':s.money(z,{})
        valid=(ids(z,self.events)==i)&~violations(z,self.rules)
        return z.loc[valid]

    def sample(self,num,seed):
        s=self.s
        rng=s.rng
        rng.bit_generator.state=np.random.default_rng(seed).bit_generator.state
        sizes=quota(self.counts,num)
        frames=[]
        for i,size in enumerate(sizes):
            remain=size
            for _ in range(50):
                if remain==0:break
                z=self.batch(i,min(10000,max(80,int(remain*1.05))))
                z=z.iloc[:remain]
                frames.append(z)
                remain-=len(z)
            assert remain==0
        z=pd.concat(frames,ignore_index=True).iloc[rng.permutation(num)].reset_index(drop=True)
        z[self.target]=self.pos
        z=z[list(self.train)]
        pred=s.lr.predict_proba(s.enc.transform(self.disc(z).drop(columns=self.target)))[:,1]
        z[self.target]=s.lr.classes_[(rng.random(num)<pred).astype(int)]
        assert not z.isna().any().any() and not violations(z,self.rules).any()
        assert np.array_equal(np.bincount(ids(z,self.events),minlength=4),sizes)
        return z

def draw(key):
    n,g,j=key.split('_')
    d=WORK/'data'/n/f'fold{g}'/j
    if (d/'type1.done').exists():return
    d.mkdir(exist_ok=True,parents=True)
    start=time.monotonic()
    t=pd.read_pickle(WORK/'train'/f'{key}.pkl')
    events,info=bind(key,t)
    print('fit',key,info['scenario'],flush=True)
    m=Conditional(n,t,events)
    pd.DataFrame(m.weights).to_csv(d/'weights.csv',index=False)
    if j=='0':
        m.sample(10000,81012).to_pickle(d/'base.pkl')
    else:
        pool=m.sample(30000,77123)
        pool.to_pickle(d/'reference.pkl')
        pool.iloc[:10000].reset_index(drop=True).to_pickle(d/'base.pkl')
    m.sample(10000,88770).to_pickle(d/'selection.pkl')
    for seed in SEEDS:
        z=m.sample(6000,89000+seed)
        z.to_pickle(d/f'candidates_{seed}.pkl')
        ix=np.random.default_rng(seed+1181).permutation(len(z))[:3000]
        z.iloc[ix].reset_index(drop=True).to_pickle(d/f'ordinary_{seed}.pkl')
    (d/'main.done').touch()
    print('main',key,round(time.monotonic()-start,1),flush=True)
    if j=='0':
        m.sample(10000,91012).to_pickle(d/'extra.pkl')
        m.sample(90000,77123).to_pickle(d/'reference.pkl')
    (d/'type1.done').touch()
    print('done',key,round(time.monotonic()-start,1),flush=True)

if __name__=='__main__':
    jobs=[k for k in keys() if not k.endswith('_bench')]
    assert len(jobs)==54
    # Interleave databases to avoid waiting on the slowest one at the very end.
    jobs.sort(key=lambda k:(0 if k in ('Credit_0_0','Adult_0_0','Shoppers_2_0') else 1 if k.endswith('_0') else 2,k.split('_')[1:],k))
    with get_context('fork').Pool(int(os.environ.get('WORKERS','3'))) as pool:
        list(pool.imap_unordered(draw,jobs))
