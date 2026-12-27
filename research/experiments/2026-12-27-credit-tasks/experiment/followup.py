"""Exploratory sensitivity checks only. No substitution for the primary evaluation."""
from utility import *
def rebill():
    tr=pd.read_pickle('train/2.pkl')
    te=pd.read_pickle('hidden/2.pkl')
    def xy(t,only_idle,omit):
        keep,b=events(t,2)['rebill']
        if only_idle:keep&=t.PAY_2.eq('no consumption').values
        v=features(t)
        if omit:v=np.delete(v,12,axis=1) # 5th status, 0-based column 12
        return v[keep],b[keep]
    out=[]
    for sub,omit in [(False,True),(True,False)]:
        x,b=xy(tr,sub,omit);tx,tb=xy(te,sub,omit)
        assert b.any() and (~b).any()
        probs={arm:[] for arm in arms[:4]}
        for s in cfg['seeds']:
            ex=[xy(q,sub,omit) for q in sample(2,s,tr)]
            n=min(len(a) for a,c in ex)
            rng=np.random.default_rng(s+1000*tasks.index('rebill'))
            add=[None]
            for a,c in [(x,b)]+ex:
                i=rng.choice(len(c),n,replace=a is x)
                add.append((a[i],c[i]))
            for arm,q in zip(arms[:4],add):probs[arm].append(fit(x,b,tx,s,q))
        ties=np.random.default_rng(443).random(len(tb))
        p={a:np.mean(r,axis=0) for a,r in probs.items()}
        hits={a:hit(tb,r,100,ties) for a,r in p.items()}
        sim=boot(tb,list(p.values()),ties)
        delta=sim[:,3]-sim[:,0]
        out.append(dict(subset='only_idle' if sub else 'omit_august_status',train=len(b),eligible=len(tb),positives=tb.sum(),**hits,
             lo=np.quantile(delta,.025,method='nearest'),hi=np.quantile(delta,.975,method='nearest')))
    pd.DataFrame(out).to_csv('audit/rebill_check.csv',index=False)
    print(out,flush=True)
    ok,b=events(te,2)['rebill']
    assert (b[ok & te.PAY_2.ne('no consumption').values]).all()
def diagnostic():
    a=table()
    y=np.load('hidden/cluster.npy')
    B=behavior(a);space=Space(B)
    tree=cKDTree(space.encode(B))
    rows=[]
    for g,name in [(1,'limit'),(3,'late'),(0,'carry'),(2,'rebill'),(4,'late')]:
        tr=a[y!=g]
        for seed in cfg['seeds']:
            for arm,q in zip(['type1','type2'],sample(g,seed,tr)):
                z=space.encode(behavior(q))
                good=(y[tree.query(z,k=15)[1]]==g).sum(1)>=8
                elig,ev=events(q,2)[name]
                ns=good&elig
                n=int(ns.sum()); e=int((ns&ev).sum())
                assert good.sum()==pd.read_csv('audit/coverage.csv').query('group==@g and seed==@seed and arm==@arm').classified.iloc[0]
                rows.append(dict(group=g,task=name,seed=seed,arm=arm,eligible_near=n,events_near=e,rate=e/n if n else np.nan))
    pd.DataFrame(rows).to_csv('audit/event_near.csv',index=False)
    print(pd.DataFrame(rows).groupby(['group','arm'])[['eligible_near','events_near','rate']].mean().round(4),flush=True)
if __name__=='__main__':
    rebill()
    diagnostic()
