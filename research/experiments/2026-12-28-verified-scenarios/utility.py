"""Equal-budget downstream transfer. Never select rules or thresholds from hidden labels."""
import sys,time
from frames import *
import utility_types as old
from utility_eval import design, XGBClassifier, OneHotEncoder, bootstrap, roc_auc_score, average_precision_score, TARGETS

ARM=['실측만','실측 재추출','Type 1','Type 2']
TASKS=pd.read_csv(pilot.FROZEN/'assignment.csv').set_index(['dataset','fold'])
GROUP=pd.read_csv(pilot.FROZEN/'groups.csv').set_index(['dataset','fold']).group

def masked(case):
    src=pilot.directory(case)
    n,g,j=case['dataset'],case['fold'],case['rank']
    reduced,held,_=pilot.split(case)
    outer=pd.read_pickle(h.SRC/n/f'hidden{g}.pkl')
    focus=TASKS.loc[n,g]
    rows=[]
    for test,context,scope,task in [(held,None,'가린 조합',TARGETS[n]),(outer,focus.context,'집단별',focus.task)]:
        d,y=design(n,reduced,context)
        f,b=design(n,test,context)
        cat=list(d.select_dtypes('object'))
        num=[k for k in d if k not in cat]
        if cat:enc=OneHotEncoder(handle_unknown='ignore',sparse_output=False,dtype=np.float32).fit(d[cat])
        def vector(z):
            v=z[num].to_numpy(np.float32)
            return np.column_stack([v,enc.transform(z[cat])]) if cat else v
        x,q=vector(d),vector(f)
        ties=np.random.default_rng(443).random(len(b))
        top=100 if context else int(np.ceil(.10*len(b)))
        assert top<=len(b)
        probs=[[] for _ in ARM]
        sizes=[]
        for seed in SEEDS:
            order=np.random.default_rng(seed+17700).permutation(3000)
            data=[design(n,pd.read_pickle(src/f'{kind}{seed}.pkl').iloc[order].reset_index(drop=True),context)
                  for kind in ('type1_','scenario')]
            m=min(len(a) for a,_ in data)
            sizes.append(m)
            ids=np.random.default_rng(seed+7700).integers(len(y),size=m)
            aug=[None,(x[ids],y[ids])]+[(vector(a.iloc[:m]),r[:m]) if m else None for a,r in data]
            for idx,add in enumerate(aug):
                if idx and m==0:
                    probs[idx].append(probs[0][-1])
                    continue
                model=XGBClassifier(n_estimators=120,max_depth=4,learning_rate=.06,subsample=.85,colsample_bytree=.9,
                    min_child_weight=10,reg_lambda=5,tree_method='hist',n_jobs=1,random_state=seed)
                xx,yy=(x,y) if add is None else (np.vstack((x,add[0])),np.r_[y,add[1]])
                probs[idx].append(model.fit(xx,yy).predict_proba(q)[:,1])
        p=np.asarray(probs).mean(axis=1)
        intervals=bootstrap(b,p,ties) if context else None
        for i,z in enumerate(p):
            lo,hi=np.quantile(intervals[:,i]-intervals[:,2],[.025,.975]) if context else (np.nan,np.nan)
            rows.append(dict(branch='A',dataset=n,fold=g,rank=j,condition=case['condition'],group=GROUP[n,g],
                        scope=scope,task=task,arm=ARM[i],eligible=len(b),positive=b.sum(),training=len(y),
                        add_min=min(sizes) if i else 0,add_max=max(sizes) if i else 0,
                        top=top,hits=int(b[np.lexsort((ties,-z))[:top]].sum()),
                        auc=roc_auc_score(b,z) if len(np.unique(b))>1 else np.nan,
                        average_precision=average_precision_score(b,z) if len(np.unique(b))>1 else np.nan,
                        type1_lo=lo,type1_hi=hi))
    pd.DataFrame(rows).to_csv(src/'transfer.csv',index=False)
    print(n,g,j,flush=True)

def main():
    pending=list(A)
    outer=list(TASKS.index)
    while pending or outer:
        for c in pending[:]:
            src=pilot.directory(c)
            if not (src/'complete.csv').exists():continue
            if not (src/'transfer.csv').exists():masked(c)
            pending.remove(c)
        for n,g in outer[:]:
            if not (folder(n,g)/'B/done').exists():continue
            old.job((n,g,TASKS.loc[n,g].context,'B'))
            outer.remove((n,g))
        if pending or outer:
            if '--follow' not in sys.argv:raise RuntimeError('unfinished generation')
            time.sleep(3)
    b=pd.concat([pd.read_csv(folder(n,g)/'B/utility.csv').assign(branch='B',top=100,condition='가설 혼합')
                 for n,g in TASKS.index],ignore_index=True)
    a=pd.concat([pd.read_csv(pilot.directory(c)/'transfer.csv') for c in A],ignore_index=True)
    df=pd.concat([a,b[a.columns]],ignore_index=True)
    df.to_csv(R/'utility.csv',index=False)
    ix=['branch','dataset','fold','group','scope','rank','condition','task','eligible','positive','top']
    score=df.pivot(index=ix,columns='arm',values='hits').reset_index()
    fields=['add_min','add_max','type1_lo','type1_hi','auc','average_precision']
    score=score.merge(df.loc[df.arm=='Type 2',ix+fields],on=ix,validate='1:1')
    score['gain']=score['Type 2']-score['Type 1']
    score['usable']=(score.add_min>0)&(score.positive>0)&(score.positive<score.eligible)
    score.to_csv(R/'tasks.csv',index=False)

if __name__=='__main__':main()
