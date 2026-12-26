"""Scenario-conditioned sampling from smoothed DAG tables. Run in LLMTab/sjds_v3."""
import sys
import json
from pathlib import Path
from itertools import combinations
import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import normalized_mutual_info_score
def read(path):
    return json.loads(path.read_text())

from sjds.common import Discretizer, column_types, violations
from sjds.scenario import match

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO / "sjds_feedback"))
from targets import Feedback

SEED = 1214
title = {"default":"Credit", "adult":"Adult", "shoppers":"Shoppers"}


def save_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, default=lambda v:v.item(), ensure_ascii=False))


class Dataset:
    def __init__(self, name):
        self.name = name
        from v4.precision.data import ds, info, quota, cr
        d = ds[name]
        self.train, self.test = d.t.reset_index(drop=True), d.e.reset_index(drop=True)
        if name == "default":
            self.target, self.pos = name, "yes"
            self.disc = Discretizer(self.train,column_types(self.train))
            self.cards = {u:cr.plans[u]["conditions"] for u in cr.t1}
            self.pairs = [cr.plans[u]["conditions"] for u in ("T2_1","T2_2")]
            self.extra = [cr.plans[u]["conditions"] for u in ("T3_1","T3_2")]
            self.rules = []
            self.parents = {k:[p for p in v if "AMT" not in p]
                            for k,v in cr.plans["s0"]["parents"].items()
                            if k!=name and "AMT" not in k}
            self.axis = "AGE"
        else:
            self.target, self.pos, self.disc = d.target,d.pos,d.disc
            self.cards = {c["uid"]: c["conditions"] for c in info[name][-1]}
            self.pairs = [r["conditions"] for r in read(Path('final/adult/T2_accepted.json')
                          if name=='adult' else d.T2/'T2_accepted.json')]
            self.extra = [{**r["conditions"],r["axis"]:r["range"]}
                          for r in read(REPO/'sjds_v3_1217'/'cards'/f'{name}_T3_accepted.json')]
            self.rules, self.axis = d.rules,d.axis
            self.parents = {k:v for k,v in info[name][0].items() if k!=self.target}
        self.uid = self.labels(self.train)
        assert set(self.uid)==set(self.cards)==set(quota[name])
        assert not self.matches(self.train).any()
        self.specs = []
        for u,c in self.cards.items():
            self.specs.append((1,u,quota[name][u],c))
        for kind,conds in [(2,self.pairs),(3,self.extra)]:
            for j,c in enumerate(conds):
                n,r = divmod(10000,len(conds))
                self.specs.append((kind,f'T{kind}_{j+1}',n+int(j<r),c))
        assert len(self.extra)==2

    def labels(self,z):
        masks = np.column_stack([match(z,c) for c in self.cards.values()])
        assert masks.any(1).all()
        return np.array(list(self.cards))[masks.argmax(1)]

    def matches(self,z):
        return np.column_stack([np.logical_and.reduce([z[k].eq(v).values for k,v in c.items()])
                                for c in self.pairs])

    def valid(self,z,kind,u,c):
        ok = ~violations(z,self.rules)
        masks = self.matches(z)
        ok &= masks.sum(1)==int(kind==2)
        if kind == 1:
            ok &= self.labels(z)==u
        elif kind == 2:
            ok &= masks[:,int(u.split('_')[-1])-1]
        else:
            for k,v in c.items():
                if isinstance(v,list):
                    assert v[0]>self.train[k].max()
                    ok &= z[k].between(*v).values
                else:
                    ok &= z[k].eq(v).values
            if self.name=='default':
                if u=='T3_1':
                    ok &= (z.PAY_AMT2/z.LIMIT_BAL).between(0,.03621).values
                else:
                    ok &= (z.BILL_AMT3/z.LIMIT_BAL).between(.12973,.51729).values
        return ok

    def references(self,kind,u,c):
        t = self.train
        if kind==1:
            return [np.flatnonzero(self.uid==u),np.arange(len(t))]
        if kind==2:
            ix=[np.flatnonzero(t[a].eq(c[a]) & t[b].eq(c[b])) for a,b in combinations(c,2)]
            assert all(len(i)>0 for i in ix)
            return ix
        if self.name=='default':
            score=t[list(c)].rank(pct=True,method='max').min(axis=1)
            top=np.argsort(-score.to_numpy(),kind='stable')
            return [top[:300],top[:1200]]
        group=next(k for k in c if k!=self.axis)
        x=t[self.axis]
        valid=t[group].eq(c[group])
        width=4 if self.name=='shoppers' else 10
        return [np.flatnonzero(valid & (x>x.max()-w)) for w in [width,2*width]]

    def folds(self,kind,c,refs):
        # Within-training validation only. Never score a validation record against its own counts.
        if kind==2:
            t=self.train
            for j,(a,b) in enumerate(combinations(c,2)):
                h=next(k for k in c if k not in (a,b))
                v=t.iloc[refs[j]][h].value_counts()
                for level in v[v>=4].head(2).index:
                    tmp={**c,h:level}
                    test=refs[j][t.iloc[refs[j]][h].eq(level).values]
                    sub=[np.setdiff1d(ix,test) for ix in self.references_relaxed(tmp)]
                    if min(map(len,sub))>=4:
                        yield test,sub
        else:
            ix=refs[0].copy()
            if kind==1:
                np.random.default_rng(SEED).shuffle(ix)
            else:
                t=self.train
                axes=[k for k,r in c.items() if isinstance(r,list)]
                ix=ix[np.argsort(-t.iloc[ix][axes].rank(pct=True,method='max').min(axis=1).values)]
            for test in np.array_split(ix,5)[:2]:
                yield test,[np.setdiff1d(r,test) for r in refs]

    def references_relaxed(self,c):
        t=self.train
        return [np.flatnonzero(t[a].eq(c[a]) & t[b].eq(c[b])) for a,b in combinations(c,2)]


class States:
    def __init__(self,d):
        self.t=d.train
        self.y,self.x,self.level,self.q,self.cuts,self.ratio={},{},{},{},{},{}
        for k in d.parents:
            a=self.t[k].values
            if k.endswith('_Duration'):
                self.ratio[k]=k.split('_')[0]
                a=a/np.maximum(1,self.t[self.ratio[k]].values)
            if a.dtype.kind in 'OU' or (a.dtype.kind in 'iu' and len(np.unique(a))<110):
                self.level[k],self.y[k]=np.unique(a,return_inverse=True)
            else:
                edges=np.unique(np.r_[np.nextafter(0.,1.),np.quantile(a[a>0],np.arange(1,25)/25)])
                self.level[k]=np.arange(len(edges)+1)
                self.y[k]=np.searchsorted(edges,a,'right')
                self.q[k]=a
            if a.dtype.kind not in 'OU':
                self.cuts[k]=np.unique(np.r_[np.nextafter(0.,1.),np.quantile(a,np.arange(1,10)/10)])
            self.x[k]=self.encode(k,a)
        self.size={k:len(self.cuts[k])+1 if k in self.cuts else len(self.level[k]) for k in d.parents}

    def encode(self,k,a):
        if k in self.cuts:
            return np.searchsorted(self.cuts[k],a,'right')
        return np.searchsorted(self.level[k],a)

    def tables(self,k,pa,ix):
        code=np.zeros(len(ix),np.int64)
        tables=[]
        width=len(self.level[k])
        for p in [None]+pa:
            if p is not None: code=code*self.size[p]+self.x[p][ix]
            keys,idx=np.unique(code,return_inverse=True)
            hist=np.bincount(idx*width+self.y[k][ix],minlength=len(keys)*width).reshape(-1,width)
            tables.append((keys,hist))
        return tables

    def predict(self,tables,pa,x,n):
        prior=tables[0][1][0]
        pr=np.broadcast_to(prior/prior.sum(),(n,len(prior))).copy()
        code=np.zeros(n,np.int64)
        for p,(keys,hist) in zip(pa,tables[1:]):
            code=code*self.size[p]+x[p]
            idx=np.searchsorted(keys,code).clip(max=len(keys)-1)
            counts=hist[idx]
            totals=counts.sum(1)
            ok=(keys[idx]==code)&(totals>=5)
            pr[ok]=(counts[ok]+15*pr[ok])/(totals[ok,None]+15)
        return pr

    def fit(self,k,pa,kind,refs,folds,mi,c):
        if kind==1:
            grid=np.array([[1-w,w] for w in ([0] if k in c else [0,.05,.15,.3])])
        elif kind==2:
            support=np.sqrt(list(map(len,refs)))
            affinity=[sum(mi.get((k,p),0) for p in pair) for pair in combinations(c,2)]
            base=support*np.exp(2*np.array(affinity))
            base/=base.sum()
            grid=np.array([base]+[.5*base+.5*v for v in np.eye(3)])
        else:
            grid=np.array([[w,1-w] for w in [.8,.55,1,.25]])
        loss=np.zeros(len(grid))
        if len(grid)>1:
            for test,sub in folds:
                x={p:self.x[p][test] for p in pa}
                vals=np.array([self.predict(self.tables(k,pa,r),pa,x,len(test))[np.arange(len(test)),self.y[k][test]] for r in sub])
                loss-=np.log(grid@vals+1e-8).mean(1)
        weights=grid[loss.argmin()]
        fit=[(w,self.tables(k,pa,r)) for r,w in zip(refs,weights) if w>0]
        bins={}
        if k in self.q:
            ix=np.unique(np.concatenate(refs)) if kind==2 else refs[0]
            for j in np.unique(self.y[k]):
                use=ix[self.y[k][ix]==j]
                if len(use)<10: use=np.flatnonzero(self.y[k]==j)
                bins[j]=np.quantile(self.q[k][use],np.linspace(0,1,15))
        def draw(inp,x,n,rng):
            pr=sum(w*self.predict(tab,pa,inp,n) for w,tab in fit)
            z=(pr.cumsum(1)<rng.random((n,1))).sum(1).clip(max=len(self.level[k])-1)
            if not bins:return self.level[k][z]
            y=np.zeros(n)
            for j in np.unique(z):
                sel=z==j
                y[sel]=np.interp(rng.random(sel.sum())*14,np.arange(15),bins[j])
            if k in self.ratio:y*=x[self.ratio[k]]
            if self.t[k].dtype.kind in 'iu':y=np.rint(y)
            return y.clip(self.t[k].min(),self.t[k].max()).astype(self.t[k].dtype)
        return weights,draw


def calibrate(d,ref,pool):
    # Rake discrete marginals and card-specific joint summaries on the candidate pool.
    a,b=d.disc(ref),d.disc(pool)
    partitions=[]
    for k in a:
        idx,_=pd.factorize(pd.concat([a[k],b[k]],ignore_index=True))
        partitions.append((idx[:len(a)],idx[len(a):],.36))
    fb=Feedback(d.name,ref,dict(order=list(d.parents)+[k for k in ref if k not in d.parents and k!=d.target]+[d.target],
                               parents={**{k:[] for k in ref},**d.parents,d.target:list(d.parents)},
                               category_codes={d.target:{"1":d.pos}}))
    for part in fb.tables:
        partitions.append((part.classify(ref).to_numpy(int),part.classify(pool).to_numpy(int),.8))
    w=np.ones(len(b))
    for _ in range(3):
        for source,code,rate in partitions:
            n=max(source.max(),code.max())+1
            want=np.bincount(source,minlength=n)/len(source)
            have=np.bincount(code,weights=w,minlength=n)/w.sum()
            ratio=((want+1/len(a))/(have+1/len(a))).clip(.3,3)
            w*=ratio[code]**rate
        w=(w/w.mean()).clip(.08,8)
    return w


class Sampler:
    def __init__(self,d):
        self.d=d
        t=d.train
        self.rng=np.random.default_rng(SEED)
        self.state=States(d)
        z=d.disc(t)
        self.enc=OneHotEncoder(handle_unknown="ignore")
        self.lr=LogisticRegression(max_iter=600,solver='liblinear',random_state=0)
        self.lr.fit(self.enc.fit_transform(z.drop(columns=d.target)),t[d.target])
        self.mi={(a,b):normalized_mutual_info_score(z[a],z[b]) for a,b in combinations(z.columns,2)}
        self.mi.update({(b,a):v for (a,b),v in self.mi.items()})
        if d.name=="default":
            import adaptive_credit as credit
            self.money=credit.prepare(t,self.rng)

    def fixed_draw(self,c,ref,n):
        rng=self.rng
        values={}
        for k,v in c.items():
            if not isinstance(v,list):
                values[k]=np.full(n,v)
            elif self.d.name=="default":
                step=10000 if k=="LIMIT_BAL" else 1
                values[k]=v[0]+step*rng.integers((v[1]-v[0])//step+1,size=n)
            else:
                counts=ref[k].value_counts().sort_index()
                slope=np.polyfit(counts.index,np.log1p(counts.values),1)[0].clip(-.45,.15)
                levels=np.arange(v[0],v[1]+1)
                values[k]=rng.choice(levels,n,p=softmax(slope*(levels-v[0])))
        if self.d.name=="default" and len(c)==2:
            # Preserve rank dependence of the two extrapolated axes at the training boundary.
            a,b=list(c)
            rho=ref[[a,b]].corr(method='spearman').iloc[0,1]
            rho=float(2*np.sin(np.pi*rho/6)) if np.isfinite(rho) else 0.
            latent=rng.multivariate_normal([0,0],[[1,rho],[rho,1]],size=n)
            for j,k in enumerate([a,b]):
                values[k]=np.sort(values[k])[latent[:,j].argsort().argsort()]
        return values

    def sample(self,kind,u,n,c):
        d,rng,s=self.d,self.rng,self.state
        refs=d.references(kind,u,c)
        ref=d.train.iloc[refs[0]]
        folds=list(d.folds(kind,c,refs))
        fixed=c if kind>1 else {}
        models,parents,weights={},{},{}
        for k,base in d.parents.items():
            if k in fixed:continue
            pa=list(base)
            for p in sorted(fixed,key=lambda j:-self.mi[k,j]):
                if p in d.parents and p not in pa and self.mi[k,p]>.01:pa.append(p)
            assert set(pa)<=set(models)|set(fixed)
            parents[k]=pa
            weights[k],models[k]=s.fit(k,pa,kind,refs,folds,self.mi,c)
        def batch(m):
            x=self.fixed_draw(fixed,ref,m)
            inputs={k:s.encode(k,x[k]) for k in fixed if k in d.parents}
            for k,draw in models.items():
                x[k]=draw(inputs,x,m,rng)
                a=x[k]/np.maximum(1,x[s.ratio[k]]) if k in s.ratio else x[k]
                inputs[k]=s.encode(k,a)
            z=pd.DataFrame(x)
            if d.name=='default':self.money(z,fixed)
            z[d.target]=self.lr.classes_[0]
            z=z[list(d.train)]
            # The target is the last stochastic node of the graph.
            p=self.lr.predict_proba(self.enc.transform(d.disc(z).drop(columns=d.target)))[:,1]
            z[d.target]=self.lr.classes_[(rng.random(m)<p).astype(int)]
            return z[d.valid(z,kind,u,c)]
        collected=[]
        want=n*3 if kind==1 else int(1.6*n)
        raw=kept=0
        for _ in range(60):
            m=min(12000,max(256,int((want-kept)*min(8,1.12*raw/max(kept,1) if raw else 1.25))))
            a=batch(m)
            raw+=m
            collected.append(a)
            kept+=len(a)
            if kept>=want:break
        assert kept>=n,(u,raw,kept,n)
        pool=pd.concat(collected,ignore_index=True)
        w=calibrate(d,ref,pool) if kind==1 else np.ones(kept)
        if kind==3 and d.name=="default" and len(c)==2:
            ratio=pool.PAY_AMT1/pool.LIMIT_BAL
            center=.00614 if u=='T3_1' else .01547
            w*=np.exp(-np.minimum(np.abs(ratio-center)/max(.01,center),5))
        y=pool.iloc[rng.choice(kept,n,replace=False,p=w/w.sum())]
        assert d.valid(y,kind,u,c).all()
        summary=dict(uid=u,kind=kind,conditions=c,reference_n=list(map(len,refs)),folds=len(folds),
                     parents=parents,weights={k:v.tolist() for k,v in weights.items()},
                     candidates=raw,eligible=kept,n=n,unique=len(y.drop_duplicates()))
        print(d.name,u,n,raw,kept,flush=True)
        return y.assign(uid=u),summary


def generate(name,root):
    d=Dataset(name)
    out=root/title[name]
    out.mkdir(exist_ok=True,parents=True)
    sampler=Sampler(d)
    log=[]
    for j in [1,2,3]:
        frames=[]
        for spec in d.specs:
            if spec[0]==j:
                rows,summary=sampler.sample(*spec)
                frames.append(rows)
                log.append(summary)
        x=pd.concat(frames,ignore_index=True).sample(frac=1,random_state=SEED).reset_index(drop=True)
        ids=x.pop("uid")
        assert len(x)==10000 and not x.isna().any().any()
        x.to_csv(out/f'Type{j}.csv',index=False)
        ids.to_frame().to_csv(out/f'Type{j}_trace.csv',index=False)
        save_json(out/'cards.json',log)


if __name__=="__main__":
    generate(sys.argv[1],Path(sys.argv[2]))
