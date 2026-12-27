"""Evaluate models on real withheld rows. No scoring feedback is sent to the generator."""
from recovery import LABELS, waitgen
from tables import *
from tasks import events
from scipy.optimize import linear_sum_assignment
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import average_precision_score,roc_auc_score
from xgboost import XGBClassifier
import time
ARMS=['실측만','실측 복원추출 추가','Type 1 추가','Type 2 사전 1순위','Type 2 사전 2순위','Type 2 사전 3순위']
TARGETS={'Adult':'연소득 5만 달러 초과','Credit':'다음 달 채무불이행','Shoppers':'구매'}
CREDIT=['carry','limit','rebill','late','late']
TASKS={'carry':'8월 전액 납부 후 9월 이월·연체','limit':'8월 한도 미만 양수 청구 후 9월 한도 도달',
       'rebill':'8월 청구 0 이하에서 9월 양수로 전환','late':'8월 이월 후 9월 연체'}

def contexts(name,t):
    if name=='Adult':
        d={'기혼·배우자 동거':t['marital-status'].eq('Married-civ-spouse'),
           '미혼':t['marital-status'].eq('Never-married'),'이혼':t['marital-status'].eq('Divorced'),
           '고용 형태 미기재':t.workclass.eq('?'),'민간 고용':t.workclass.eq('Private'),
           '기능직':t.occupation.eq('Craft-repair'),'고졸':t.education.eq('HS-grad'),
           '전문직':t.occupation.eq('Prof-specialty'),'주 40시간 초과':t['hours-per-week']>40}
    else:
        d={'신규 방문':t.VisitorType.eq('New_Visitor'),'재방문':t.VisitorType.eq('Returning_Visitor'),
           '이탈률 양수':t.BounceRates>0,'이탈률 0':t.BounceRates==0,
           '정보 페이지 방문':t.Informational>0,'계정 페이지 방문':t.Administrative>0,
           '계정 페이지 미방문':t.Administrative==0,'상품 페이지 방문':t.ProductRelated>0}
    return {k:v.to_numpy() for k,v in d.items()}

def assign(name):
    if name=='Credit':return CREDIT
    t=raw(name).drop(columns=TARGET[name])
    labels=np.load(OUT/name/'labels1227.npy')
    masks=contexts(name,t)
    # Distinct contexts, chosen only from X by excess prevalence, with eligibility support.
    diff=np.array([[a[labels==g].mean()-a[labels!=g].mean()
                    if min(a[labels==g].sum(),a[labels!=g].sum())>=100 else -100
                    for a in masks.values()] for g in range(5)])
    i,j=linear_sum_assignment(diff,maximize=True)
    assert min(diff[i,j])>0
    return [list(masks)[x] for x in j]

def design(name,t,context):
    if name=='Credit' and context:
        ok,y=events(t,2)[context]
        amount=['LIMIT_BAL']+[f'{k}_AMT{i}' for k in ['BILL','PAY'] for i in range(6,1,-1)]
        x=pd.concat([behavior(t),t[amount]],axis=1)
    else:
        ok=contexts(name,t)[context] if context else np.ones(len(t),dtype=bool)
        y=t[TARGET[name]].eq(POS[name]).to_numpy()
        x=t.drop(columns=[TARGET[name],'PageValues'],errors='ignore')
    return x.loc[ok].reset_index(drop=True),np.asarray(y[ok],dtype=int)

def bootstrap(y,p,ties):
    # Resample the real evaluation population jointly. The aggregate outside the union
    # of the leading 250 rows cannot matter if all resampled lists already cover 100.
    rng=np.random.default_rng(892)
    order=np.array([np.lexsort((ties,-q))[:250] for q in p])
    inside,ix=np.unique(order,return_inverse=True)
    ix=ix.reshape(order.shape)
    prob=np.r_[np.ones(len(inside)),len(y)-len(inside)]/len(y)
    counts=rng.multinomial(len(y),prob,size=2000)
    out=[]
    for o,k in zip(order,ix):
        c=counts[:,k].cumsum(axis=1)
        assert np.all(c[:,-1]>=100)
        out.append(np.diff(c.clip(max=100),axis=1,prepend=0)@y[o])
    return np.stack(out,axis=1)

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
            z=[design(name,pd.read_pickle(folder/f'{seed}_{rank}.pkl'),context) for rank in range(4)]
            m=min(len(a) for a,_ in z)
            sizes.append(m)
            rng=np.random.default_rng(seed+7700)
            idx=rng.integers(len(y),size=m)
            copies=[None,(x[idx],y[idx])]
            for a,r in z:
                j=rng.permutation(len(a))[:m]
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
            for j,what in [(2,'type1'),(0,'real'),(1,'repeat')]:
                lo,hi=np.quantile(sim[:,i]-sim[:,j],[.025,.975])
                diffs.update({what+'_lo':lo,what+'_hi':hi})
            results.append(dict(**meta,arm=ARMS[i],add_min=min(sizes) if i else 0,add_max=max(sizes) if i else 0,
                hits=hits,auc=roc_auc_score(b,s) if len(np.unique(b))>1 else np.nan,
                average_precision=average_precision_score(b,s) if b.sum() else np.nan,**diffs))
        print(name,g,task,len(b),b.sum(),sizes,[r['hits'] for r in results[-6:]],round(time.time()-start),flush=True)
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
