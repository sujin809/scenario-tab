"""Paired comparison against the old primary proposal. Same tasks and classifier."""
from downstream import *
from prepare import REF
ARMS=ARMS+['이전 방식 1순위']
def evaluate(job):
    name,g,focus=job
    start=time.time()
    root=OUT/name
    folder=waitgen(root,g)
    tr=pd.read_pickle(root/f'train{g}.pkl')
    te=pd.read_pickle(root/f'hidden{g}.pkl')
    results=[];detail=[]
    for scoped,context in [('全',None),('그룹',focus)]:
        task=TARGETS[name] if context is None else (TASKS[context] if name=='Credit' else context+' 중 '+TARGETS[name])
        d,y=design(name,tr,context)
        h,b=design(name,te,context)
        assert len(b)>=100 and len(y)>100
        cat=list(d.select_dtypes('object'))
        num=[k for k in d if k not in cat]
        if cat:enc=OneHotEncoder(handle_unknown='ignore',sparse_output=False,dtype=np.float32).fit(d[cat])
        def vector(x):
            a=x[num].to_numpy(np.float32)
            return np.column_stack([a,enc.transform(x[cat])]) if cat else a
        x,tx=vector(d),vector(h)
        ties=np.random.default_rng(443).random(len(b))
        meta=dict(dataset=name,fold=g,group=LABELS[name][g],scope='전체' if context is None else '집단별',
                  task=task,eligible=len(b),positive=b.sum(),training=len(y),test_share=len(b)/len(te),
                  train_share=len(y)/len(tr))
        scores=[[] for _ in ARMS]
        sizes=[]
        for seed in SEEDS:
            # Order by the same random row index before eligibility filtering.
            permutation=np.random.default_rng(seed+17700).permutation(N)
            sources=[folder/f'{seed}_{rank}.pkl' for rank in range(4)]+[REF/name/f'fold{g}/{seed}_1.pkl']
            z=[design(name,pd.read_pickle(path).iloc[permutation].reset_index(drop=True),context) for path in sources]
            m=min(len(a) for a,_ in z)
            sizes.append(m)
            rng=np.random.default_rng(seed+7700)
            idx=rng.integers(len(y),size=m)
            copies=[None,(x[idx],y[idx])]
            for a,r in z:
                j=np.arange(m)
                copies.append((vector(a.iloc[j]),r[j]) if m else None)
            for j,add in enumerate(copies):
                model=XGBClassifier(n_estimators=120,max_depth=4,learning_rate=.06,subsample=.85,colsample_bytree=.9,
                        min_child_weight=10,reg_lambda=5,tree_method='hist',n_jobs=1,random_state=seed)
                xx,yy=(x,y) if add is None else (np.vstack((x,add[0])),np.r_[y,add[1]])
                q=model.fit(xx,yy).predict_proba(tx)[:,1]
                scores[j].append(q)
                detail.append(dict(**meta,seed=seed,arm=ARMS[j],added=len(yy)-len(y),added_positive=yy.sum()-y.sum(),
                                   hits=int(b[np.lexsort((ties,-q))[:100]].sum())))
        p=np.array(scores).mean(axis=1)
        sim=bootstrap(b,p,ties)
        for i,s in enumerate(p):
            hits=int(b[np.lexsort((ties,-s))[:100]].sum())
            diffs={}
            for j,what in [(2,'type1'),(0,'real'),(1,'repeat'),(6,'previous')]:
                lo,hi=np.quantile(sim[:,i]-sim[:,j],[.025,.975])
                diffs.update({what+'_lo':lo,what+'_hi':hi})
            results.append(dict(**meta,arm=ARMS[i],add_min=min(sizes) if i else 0,add_max=max(sizes) if i else 0,
                hits=hits,auc=roc_auc_score(b,s) if len(np.unique(b))>1 else np.nan,
                average_precision=average_precision_score(b,s) if b.sum() else np.nan,**diffs))
        print(name,g,task,len(b),b.sum(),sizes,[r['hits'] for r in results[-7:]],round(time.time()-start),flush=True)
    pd.DataFrame(results).to_csv(folder/'utility.csv',index=False)
    pd.DataFrame(detail).to_csv(folder/'utility_seeds.csv',index=False)

if __name__=='__main__':
    from multiprocessing import get_context
    jobs=[]
    for n in NAMES:
        sel=assign(n)
        print(n,sel,flush=True)
        jobs.extend((n,g,s) for g,s in enumerate(sel) if not sys.argv[1:] or n+str(g) in sys.argv[1:])
    with get_context('fork').Pool(2) as pool:
        list(pool.imap_unordered(evaluate,jobs))
