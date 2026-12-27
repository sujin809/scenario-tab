"""Downstream tasks. Holdout type, outcomes and split labels never enter the generator.
First four arms are blind to the withheld X. The final arms are diagnostic only."""
from tasks import *
from method import cfg
from pairing import link
from xgboost import XGBClassifier
from scipy.spatial import cKDTree
from scipy.stats import fisher_exact
import json
import time
arms=['real','repeat','type1','type2','type1_all','type2_all','near','elsewhere']
def sample(g,seed,t):
    frames=[]
    for tp in ['type1','type2']:
        q=pd.read_csv(f'gen/{g}_{seed}_{tp}.csv',dtype={k:str for k in t.select_dtypes('object')})
        assert len(q)==10000 and list(q)==list(t) and q.notna().all().all()
        frames.append(q)
    return frames
def features(t):
    # status and amounts (raw and as proportions) up to Aug. No demographics or future months.
    a=behavior(t)
    cols=['LIMIT_BAL']+[f'{k}_AMT{i}' for k in ['BILL','PAY'] for i in months]
    return np.column_stack([a,t[cols]]).astype(np.float32)
def fit(x,b,tx,seed,append=None):
    if append is not None:
        ax,ab=append
        x,b=np.vstack((x,ax)),np.r_[b,ab]
    m=XGBClassifier(n_estimators=120,max_depth=4,learning_rate=.06,subsample=.85,colsample_bytree=.9,
        min_child_weight=10,reg_lambda=5,tree_method='hist',n_jobs=1,random_state=seed)
    assert np.unique(b).size==2
    return m.fit(x,b).predict_proba(tx)[:,1]
def hit(b,p,k,ties):
    return int(b[np.lexsort((ties,-p))[:k]].sum())
def boot(b,p,ties,k=100):
    # same customers resampled with replacement for each model, review list reranked.
    rng=np.random.default_rng(892)
    order=np.array([np.lexsort((ties,-q)) for q in p])
    out=[]
    for _ in range(20):
        cnt=rng.multinomial(len(b),np.ones(len(b))/len(b),size=100)
        a=[]
        for idx in order:
            running=cnt[:,idx].cumsum(axis=1).clip(max=k)
            a.append(np.diff(running,axis=1,prepend=0)@b[idx].astype(int))
        out.append(np.stack(a,1))
    return np.vstack(out)
def profile_geo(t2,judge,z,y,g):
    a=judge.encode(behavior(t2))
    # post hoc, evaluated in pre-UMAP coordinates with the real 15-neighbor majority
    ix=tree.query(a,k=15)[1]
    inside=(y[ix]==g).sum(1)>=8
    h=z[y==g]
    radius=cKDTree(h).query(h,k=6)[0][:,5]
    hits=cKDTree(a[inside]).query(h)[0] <= radius+1e-8
    return inside,hits
def evaluate(g):
    start=time.time()
    y=np.load('hidden/cluster.npy')
    t=table()
    tr=pd.read_pickle(f'train/{g}.pkl')
    te=pd.read_pickle(f'hidden/{g}.pkl')
    assert tr.equals(t[y!=g].reset_index(drop=True)) and te.equals(t[y==g].reset_index(drop=True))
    m=link(pd.read_csv('audit/history.csv'))
    assert m=={int(j):v for j,v in json.loads(Path('audit/mapping.json').read_text()).items()}
    hist=pd.read_csv('audit/history.csv')
    alt=hist[(hist.group==g)&(hist.people>=100)].sort_values('lift',ascending=False).iloc[0].task
    paired=m.get(g,alt)
    b=behavior(t)
    judge=Space(b);z=judge.encode(b)
    global tree
    tree=cKDTree(z)
    tx=features(te);x=features(tr)
    test=events(te,2);train=events(tr,2)
    allpairs=[]; runs=[]; coverage=[];preds={};sizes=[]
    for name in tasks:
        ok,b=test[name];use,v=train[name]
        l=(ok&b).sum();l0=(use&v).sum()
        enough=ok.sum()>=200 and min(l,ok.sum()-l)>=20
        allpairs.append(dict(group=g,task=name,primary=name==m.get(g),candidate=name==paired,held=len(te),eligible=ok.sum(),positives=l,
             other_eligible=use.sum(),other_positives=l0,other_total=len(tr),test_per_person=l/len(te),other_per_person=l0/len(tr),
             test_conditional=l/max(ok.sum(),1),other_conditional=l0/use.sum(),evaluable=enough,
             p_case=fisher_exact([[l,len(te)-l],[l0,len(tr)-l0]]).pvalue,
             p_eligible=fisher_exact([[l,ok.sum()-l],[l0,use.sum()-l0]]).pvalue))
        if enough:preds[name]={a:[] for a in arms}
    pd.DataFrame(allpairs).to_csv(f'saved/events{g}.csv',index=False)
    for s in cfg['seeds']:
        assert Path(f'audit/dag{g}_{s}.json').exists()
        synth=sample(g,s,tr)
        geo=[profile_geo(a,judge,z,y,g) for a in synth]
        qx=[features(a) for a in synth]
        ev=[events(a,2) for a in synth]
        ok,b=test[paired]
        for typ,(inside,covered) in zip(('type1','type2'),geo):
            coverage.append(dict(group=g,seed=s,arm=typ,classified=inside.sum(),covered=covered.sum(),held=len(te),covered_eligible=(covered&ok).sum(),eligible=ok.sum(),event_covered=(ok&b&covered).sum(),events=(ok&b).sum()))
            if s==101:np.save(f'saved/covered{g}_{typ}.npy',covered)
        for name in preds:
            ok,b=test[name];use,v=train[name]
            target=b[ok];tq=tx[ok];base=(x[use],v[use])
            eligible=[np.where(e[name][0])[0] for e in ev]
            n=min(map(len,eligible))
            rng=np.random.default_rng(s+1000*tasks.index(name))
            repeat=rng.integers(len(base[0]),size=n)
            def extra(u,idx):return (qx[u][idx],ev[u][name][1][idx])
            choices={'real':None,'repeat':(base[0][repeat],base[1][repeat])}
            for j,tp in enumerate(['type1','type2']):
                choices[tp]=extra(j,rng.choice(eligible[j],n,replace=False))
                choices[tp+'_all']=extra(j,eligible[j])
            ins=geo[1][0]
            near=np.where(ev[1][name][0]&ins)[0]
            far=np.where(ev[1][name][0]&~ins)[0]
            r=min(len(near),len(far))
            if r>0:
                choices['near']=extra(1,rng.choice(near,r,replace=False))
                choices['elsewhere']=extra(1,rng.choice(far,r,replace=False))
            sizes.append(dict(group=g,task=name,seed=s,real=len(base[0]),type1=len(eligible[0]),type2=len(eligible[1]),matched=n,local=len(near),local_comparison=r))
            ties=np.random.default_rng(443).random(len(target))
            for arm,add in choices.items():
                pred=fit(*base,tq,s,add)
                preds[name][arm].append(pred)
                runs.append(dict(group=g,task=name,seed=s,arm=arm,found=hit(target,pred,100,ties)))
        print('seed complete',g,s,round(time.time()-start),flush=True)
    for label,data in [('sizes',sizes),('runs',runs),('coverage',coverage)]:
        pd.DataFrame(data).to_csv(f'saved/{label}{g}.csv',index=False)
    results=[];intervals=[]
    for name,store in preds.items():
        ok,b=test[name];b=b[ok]
        ties=np.random.default_rng(443).random(len(b))
        p={k:np.mean(q,axis=0) for k,q in store.items() if len(q)==3}
        h={}
        for k in [50,100,200]:
            h[k]={arm:hit(b,q,k,ties) for arm,q in p.items()}
            results.append(dict(group=g,task=name,primary=name==m.get(g),candidate=name==paired,eligible=len(b),positives=b.sum(),review=k,random=k*b.mean(),**h[k]))
        if name==paired or (g==3 and name=='cure'):
            sims=boot(b,list(p.values()),ties)
            ix=list(p)
            for one,two in [('type2','real'),('type1','real'),('type2','type1'),('type2','repeat'),('near','elsewhere'),('type2_all','real')]:
                if one not in p or two not in p:continue
                vals=sims[:,ix.index(one)]-sims[:,ix.index(two)]
                limits=np.quantile(vals,[.025,.975],method='nearest')
                intervals.append(dict(group=g,task=name,arm=one,reference=two,delta=h[100][one]-h[100][two],lo=limits[0],hi=limits[1]))
    pd.DataFrame(results).to_csv(f'saved/hits{g}.csv',index=False)
    pd.DataFrame(intervals).to_csv(f'saved/intervals{g}.csv',index=False)
    print('group done',g,round(time.time()-start),flush=True)
if __name__=='__main__':
    from multiprocessing import get_context
    with get_context('fork').Pool(2) as pool:
        jobs=[]
        for j in [4,0,1,2,3]:
            for s in cfg['seeds']:
                for i in range(400):
                    if Path(f'audit/dag{j}_{s}.json').exists():break
                    time.sleep(2)
                assert Path(f'audit/dag{j}_{s}.json').exists()
            jobs.append(pool.apply_async(evaluate,(j,)))
        for job in jobs:job.get()
    for lab in ['events','sizes','runs','coverage','hits','intervals']:
        data=pd.concat([pd.read_csv(f'saved/{lab}{g}.csv') for g in range(5)],ignore_index=True)
        data.to_csv(f'audit/{lab}.csv',index=False)
