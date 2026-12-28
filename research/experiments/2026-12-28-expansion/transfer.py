"""Utility on the preassigned outer tasks and the specifically removed real cases."""
from design import *
from utility_eval import design, XGBClassifier, OneHotEncoder, bootstrap, roc_auc_score, average_precision_score, TARGETS
import sys,time
from multiprocessing import get_context

LABELS=['실측만','실측 재추출','Type 1','저밀도 우선 Type 1','밀도 선택 전 시나리오','Type 2']
ARMS=['ordinary','tail','plain','scenario']
TASK=pd.read_csv(pilot.FROZEN/'assignment.csv').set_index(['dataset','fold'])
GROUP=pd.read_csv(pilot.FROZEN/'groups.csv').set_index(['dataset','fold']).group

def compare(key,inner=False):
    n,g,j=key
    folder=dest(key)
    path=folder/('inner.csv' if inner else 'outer.csv')
    if path.exists():return
    t=fit_table(key)
    if inner:
        test=pilot.split(next(c for c in A if (c['dataset'],c['fold'],c['rank'])==key))[1]
        context=None
        task=TARGETS[n]
    else:
        test=pd.read_pickle(h.SRC/n/f'hidden{g}.pkl')
        context=TASK.loc[n,g].context
        task=TASK.loc[n,g].task
    d,y=design(n,t,context)
    f,b=design(n,test,context)
    cats=list(d.select_dtypes('object'))
    nums=[k for k in d if k not in cats]
    if cats:
        enc=OneHotEncoder(handle_unknown='ignore',sparse_output=False,dtype=np.float32).fit(d[cats])
    def vec(z):
        v=z[nums].to_numpy(np.float32)
        return np.column_stack([v,enc.transform(z[cats])]) if cats else v
    x,tx=vec(d),vec(f)
    ties=np.random.default_rng(443).random(len(b))
    top=int(np.ceil(.10*len(b))) if inner else 100
    assert top<=len(b)
    probs=[[] for _ in LABELS]
    sizes=[]
    for seed in SEEDS:
        ix=np.random.default_rng(seed+17700).permutation(3000)
        data=[design(n,pd.read_pickle(folder/f'{a}_{seed}.pkl').iloc[ix].reset_index(drop=True),context)
              for a in ARMS]
        m=min(len(u) for u,_ in data)
        sizes.append(m)
        ids=np.random.default_rng(seed+7700).integers(len(y),size=m)
        aug=[None,(x[ids],y[ids])]+[(vec(u.iloc[:m]),r[:m]) if m else None for u,r in data]
        for i,add in enumerate(aug):
            if i and not m:
                probs[i].append(probs[0][-1])
                continue
            clf=XGBClassifier(n_estimators=120,max_depth=4,learning_rate=.06,subsample=.85,colsample_bytree=.9,
                              min_child_weight=10,reg_lambda=5,tree_method='hist',n_jobs=1,random_state=seed)
            xx,yy=(x,y) if add is None else (np.vstack([x,add[0]]),np.r_[y,add[1]])
            probs[i].append(clf.fit(xx,yy).predict_proba(tx)[:,1])
    p=np.array(probs).mean(1)
    sim=None if inner else bootstrap(b,p,ties)
    both=len(np.unique(b))==2
    rows=[]
    for i,s in enumerate(p):
        intervals={}
        for k,label in [(2,'type1'),(3,'tail'),(4,'plain')]:
            lo,hi=(np.nan,np.nan) if inner else np.quantile(sim[:,i]-sim[:,k],[.025,.975])
            intervals[label+'_lo']=lo
            intervals[label+'_hi']=hi
        rows.append(dict(**meta(key),group=GROUP[n,g],scope='지정 조합 내부' if inner else '가린 군집',
              condition=' / '.join(cards(key).condition),prediction=task,eligible=len(b),positive=b.sum(),
              training=len(y),arm=LABELS[i],add_min=min(sizes) if i else 0,add_max=max(sizes) if i else 0,
              comparable=min(sizes)>0 and both,top=top,hits=int(b[np.lexsort((ties,-s))[:top]].sum()),
              auc=roc_auc_score(b,s) if both else np.nan,ap=average_precision_score(b,s) if both else np.nan,
              **intervals))
    pd.DataFrame(rows).to_csv(path,index=False)
    print(*key,'inner' if inner else 'outer',sizes,flush=True)

if __name__=='__main__':
    inner='--inner' in sys.argv
    jobs=[k for k in JOBS if k[2] or not inner]
    with get_context('fork').Pool(int(os.getenv('UTILITY_WORKERS',1))) as pool:
        pending=list(jobs)
        tasks=[]
        while pending:
            for key in pending[:]:
                if not (dest(key)/'draw.done').exists():continue
                tasks.append(pool.apply_async(compare,(key,inner)))
                pending.remove(key)
            for future in tasks:
                if future.ready():future.get()
            if pending:time.sleep(3)
        for future in tasks:future.get()
    name='inner' if inner else 'outer'
    pd.concat([pd.read_csv(dest(k)/(name+'.csv')) for k in jobs]).to_csv(R/(name+'.csv'),index=False)
