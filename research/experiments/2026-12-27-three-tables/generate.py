"""Direct conditional changes at sampling time. This module reads only training data and locked plans."""
from scenarios import *
from sjds.common import column_types, Discretizer, violations
import synthesis
from synthesis import Dataset, Sampler
from time import time

ODDS = 4.
STRATUM={'Adult':'sex','Shoppers':'Month','Credit':'PAY_6'}

def tilt(draw,inp,x,n,rng,condition,event):
    # Accept each node draw with probability 1 for an event, 1/ODDS otherwise.
    # The rest of the row is not resampled. Repeated trials have exactly the tilted law.
    y=draw(inp,x,n,rng)
    if condition is None: return y
    idx=np.flatnonzero(condition)
    while len(idx):
        miss=~mask(y[idx],event)
        idx=idx[miss & (rng.random(len(idx))>1/ODDS)]
        if not len(idx): break
        y[idx]=draw({k:a[idx] for k,a in inp.items()},{k:a[idx] for k,a in x.items()},len(idx),rng)
    return y

class Model:
    def __init__(self,name,t):
        self.label=name
        self.name=DB[name]
        self.target=TARGET[name]
        self.pos=POS[name]
        if name=='Shoppers':
            t=t.drop(columns='PageValues')
        self.train=t
        self.disc=Discretizer(t,column_types(t))
        self.parents={k:pa for k,pa in PARENTS[self.name].items() if k in t}
        self.cat=catalog(name,t)
        self.rules=metadata(name)['rules']
        self.first=STRATUM[name]
        synthesis.SEED=1227
        s=self.sampler=Sampler(self)
        self.models={}
        self.fitlog=[]
        for level in sorted(t[self.first].unique()):
            idx=np.flatnonzero(t[self.first].values==level)
            if len(idx)<40:idx=np.arange(len(t))
            refs=[idx,np.arange(len(t))]
            folds=list(Dataset.folds(self,1,{},refs))
            models={}
            for k,pa in self.parents.items():
                if k==self.first:continue
                w,models[k]=s.state.fit(k,pa,1,refs,folds,s.mi,{})
                self.fitlog.append([level,k,len(idx),float(w[1])])
            self.models[level]=models

    def generate(self,pair,seed):
        t=self.train
        s=self.sampler
        name=self.label
        # Reset in place so Credit payment models share the same stream.
        rng=s.rng
        rng.bit_generator.state=np.random.default_rng(seed).bit_generator.state
        if pair:
            (_,a,va,_),(_,b,vb,_)=map(self.cat.get,pair)
        P=t[self.first].value_counts(normalize=True).sort_index()
        if pair and self.first==a:
            P=P*np.where(mask(P.index,va),ODDS,1.)
            P=P/P.sum()
        parts=[]
        n_total=N+(1500 if name=='Adult' else 0)
        strata=rng.choice(P.index,size=n_total,p=P.to_numpy())
        for level,models in self.models.items():
            n=int((strata==level).sum())
            if not n: continue
            x={self.first:np.full(n,level,dtype=object)}
            inp={self.first:s.state.encode(self.first,x[self.first])}
            for k,draw in models.items():
                condition,event=None,None
                if pair:
                    if name=='Credit':
                        if k in ['PAY_5','PAY_4','PAY_3','PAY_2']:
                            condition=mask(x['PAY_'+str(int(k[-1])+1)],va)
                            event=vb
                    elif k==a:
                        condition,event=np.ones(n,dtype=bool),va
                    elif k==b:
                        condition,event=mask(x[a],va),vb
                y=x[k]=tilt(draw,inp,x,n,rng,condition,event)
                if k in s.state.ratio:
                    y=y/np.maximum(1,x[s.state.ratio[k]])
                inp[k]=s.state.encode(k,y)
            parts.append(pd.DataFrame(x))
        z=pd.concat(parts,ignore_index=True)
        if name=='Credit':s.money(z,{})
        valid=~violations(z,self.rules)
        assert valid.sum()>=N, (name,valid.mean())
        z=z.iloc[rng.permutation(np.flatnonzero(valid))[:N]].reset_index(drop=True)
        z[self.target]=self.pos
        z=z[list(t)]
        p=s.lr.predict_proba(s.enc.transform(self.disc(z).drop(columns=self.target)))[:,1]
        z[self.target]=s.lr.classes_[(rng.random(N)<p).astype(int)]
        assert not z.isna().any().any() and not violations(z,self.rules).any()
        return z, int(n_total-valid.sum())

def run(job):
    name,g=job
    start=time()
    folder=OUT/name/f'fold{g}'
    folder.mkdir(exist_ok=True)
    t,plans=getplans(name,g)
    m=Model(name,t)
    pd.DataFrame(m.fitlog,columns=['stratum','node','n','global_weight']).to_csv(folder/'weights.csv',index=False)
    log=[]
    for seed in SEEDS:
        for rank,p in enumerate([None]+plans):
            pair=p['pair'].split('+') if p else None
            z,bad=m.generate(pair,seed)
            z.to_pickle(folder/f'{seed}_{rank}.pkl')
            log.append(dict(dataset=name,fold=g,seed=seed,rank=rank,discarded=bad,generated=len(z)))
    pd.DataFrame(log).to_csv(folder/'gen.csv',index=False)
    print('done',name,g,round(time()-start,1),flush=True)

if __name__=='__main__':
    from multiprocessing import get_context
    jobs=[(n,g) for g in range(5) for n in NAMES if not sys.argv[1:] or n+str(g) in sys.argv[1:]]
    with get_context('fork').Pool(3) as pool:
        list(pool.imap_unordered(run,jobs))
