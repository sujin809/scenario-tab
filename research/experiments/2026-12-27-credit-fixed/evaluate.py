from geometry import *
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import roc_auc_score,average_precision_score,f1_score
from xgboost import XGBClassifier
from sklearn.neighbors import NearestNeighbors
from scipy.stats import ks_2samp
import sys,time
def features(a,enc):
    nominal=['SEX','MARRIAGE','EDUCATION']
    p=a.drop(columns=['default']+nominal).copy()
    for k in ('PAY_0','PAY_2','PAY_3','PAY_4','PAY_5','PAY_6'):
        num=p[k].str.extract(r'^(\d+)',expand=False)
        p[k]=num.fillna(p[k].map({'no consumption':'-2','paid in full':'-1','revolving credit (minimum paid)':'0'})).astype(float)
    summary=view('default',a.drop(columns='default')).drop(columns=['age','limit'])
    x=np.column_stack([p,enc.transform(a[nominal]),summary]).astype(np.float32)
    assert np.isfinite(x).all()
    return x,a['default'].eq('yes').to_numpy().astype(np.int32)
def metrics(y,p):
    k=len(y)//10
    top=np.argsort(-p,kind='stable')[:k]
    h=int(y[top].sum())
    return dict(auc=roc_auc_score(y,p),ap=average_precision_score(y,p),f1=f1_score(y,p>=.5),review=k,
        found=h,precision=h/k,recall=h/y.sum(),total=len(y),positive=int(y.sum()))
def learner(seed):
    return XGBClassifier(n_estimators=120,max_depth=4,learning_rate=.06,subsample=.85,
                         colsample_bytree=.9,min_child_weight=10,reg_lambda=5,
                         tree_method='hist',n_jobs=1,random_state=seed)
def profile(a,cut):
    score=transitions(a,cut)
    v=view('default',a.drop(columns='default'))
    return {**v.median().to_dict(), 'mean_transitions':score.mean(),'at_least_three':(score>=3).mean(),
        'zero':(score==0).mean(),'positive_rate':a.default.eq('yes').mean()}
def full_space(tr,te):
    # Sensitivity in the 23 original predictors. Training CDF for numeric variables,
    # distance 1 for nominal mismatch, no derived features.
    fs=Space(tr.drop(columns='default'))
    h=fs.encode(te.drop(columns='default'))
    r=NearestNeighbors(n_neighbors=6,algorithm='brute',n_jobs=1).fit(h).kneighbors(h)[0][:,5]
    def score(a):
        x=fs.encode(a.drop(columns='default'))
        d=NearestNeighbors(n_neighbors=1,algorithm='brute',n_jobs=1).fit(x).kneighbors(h)[0][:,0]
        return (d<=r+1e-7).mean()
    return score

def run(g):
    tm=time.time()
    tr=pd.read_pickle(f'train/{g}.pkl')
    te=pd.read_pickle(f'hidden/{g}.pkl')
    h=z[y==g]; cut=threshold(tr)
    assert te.equals(t[y==g].reset_index(drop=True)) and tr.equals(t[y!=g].reset_index(drop=True))
    enc=OneHotEncoder(handle_unknown='ignore',sparse_output=False).fit(tr[['SEX','MARRIAGE','EDUCATION']])
    x,b=features(tr,enc);qx,qy=features(te,enc)
    scores=[];geom=[];prof=[];pred={}
    for a,d in [('train',tr),('test',te)]:prof.append(dict(group=g,arm=a,seed=0,**profile(d,cut)))
    if g==primary:full=full_space(tr,te)
    for s in cfg['seeds']:
        extra=[None,tr.sample(n=cfg['budget'],replace=True,random_state=s),*load_synthetic(g,s,tr)]
        for arm,q in zip(['real','resample','type1','type2'],extra):
            if arm=='real':X,Y=x,b
            else:
                ex,ey=features(q,enc)
                X,Y=np.vstack([x,ex]),np.r_[b,ey]
                assert len(ey)==cfg['budget']
                if arm.startswith('type'):
                    a=embed(space,q)
                    inside=k.predict(a)==g
                    metrics_geo,covered=measure(h,a,inside)
                    if g==primary:
                        metrics_geo['full23']=full(q)
                        np.save(f'scores/covered_{s}_{arm}.npy',covered)
                    geom.append(dict(group=g,arm=arm,seed=s,total=len(te),unique=len(q.drop_duplicates()),
                        **metrics_geo))
                    prof.append(dict(group=g,arm=arm,seed=s,**profile(q,cut)))
            p=learner(s).fit(X,Y).predict_proba(qx)[:,1].astype(float)
            scores.append(dict(group=g,arm=arm,seed=s,**metrics(qy,p)))
            pred.setdefault(arm,[]).append(p)
    for a in pred:scores.append(dict(group=g,arm=a,seed=0,**metrics(qy,np.mean(pred[a],axis=0))))
    for name,r in [('task',scores),('geometry',geom),('profile',prof)]:
        pd.DataFrame(r).to_csv(f'scores/{name}{g}.csv',index=False)
    np.savez(f'hidden/probs{g}.npz',truth=qy,**{a:np.mean(pred[a],axis=0) for a in pred})
    print('evaluation',g,round(time.time()-tm,2),flush=True)
if __name__=='__main__':
    from multiprocessing import get_context
    t,space,z,k,y=load_real()
    primary=int(np.random.default_rng(cfg['primary_split_seed']).integers(5))
    todo=[primary]+[i for i in range(5) if i!=primary]
    with get_context('fork').Pool(2) as pool:
        jobs=[]
        for j in todo:
            for s in cfg['seeds']:
                path=Path(f'audit/dag{j}_{s}.json')
                for _ in range(200):
                    if path.exists():break
                    time.sleep(2)
                assert path.exists()
            jobs.append(pool.apply_async(run,(j,)))
        for job in jobs:job.get()
    for name in ['task','geometry','profile']:
        frames=pd.concat([pd.read_csv(f'scores/{name}{g}.csv') for g in todo])
        frames.to_csv(f'audit/{name}.csv',index=False)
