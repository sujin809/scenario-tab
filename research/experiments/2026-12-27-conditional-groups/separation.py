"""Quantify separation without changing the embedding or selecting a favorable plot."""
from tables import *
from prepare import RES
from recovery import LABELS
from propose import library,FUTURE
from sklearn.neighbors import NearestNeighbors
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
import time
def mixing(a,b):
    z=np.concatenate((a,b)).astype(float)
    order=np.random.default_rng(326).permutation(len(z))
    labels=order>=len(a)
    near=NearestNeighbors(n_neighbors=15,algorithm='brute' if z.shape[1]>10 else 'kd_tree',n_jobs=1)
    ix=near.fit(z[order]).kneighbors(return_distance=False)
    return 2*(labels[:,None]!=labels[ix]).mean()

def auc(a,b,cols):
    t=pd.concat([a[cols],b[cols]],ignore_index=True)
    # Same feature profiles are always assigned to the same evaluation fold.
    split=pd.util.hash_pandas_object(t,index=False).to_numpy()%3
    z=pd.get_dummies(t,dtype=float).to_numpy(float)
    target=(np.arange(len(z))>=len(a)).astype(int)
    result=[]
    for j in range(3):
        test=split==j
        if min(len(np.unique(target[m])) for m in (test,~test))<2:return np.nan
        model=HistGradientBoostingClassifier(max_iter=50,max_leaf_nodes=12,learning_rate=.08,random_state=15)
        pred=model.fit(z[~test],target[~test]).predict_proba(z[test])[:,1]
        result.append(roc_auc_score(target[test],pred))
    return np.mean(result)

def compute(n):
    root=OUT/n
    t=raw(n)
    sp=Space(observed(n,t))
    rows=[]
    for j in range(900):
        if (root/'shared.npy').exists():break
        time.sleep(2)
    xy=np.load(root/'shared.npy')
    support=pd.read_csv(RES/'support.csv')
    for g in range(5):
        folder=root/f'fold{g}'
        train=pd.read_pickle(root/f'train{g}.pkl')
        c=library(n,train)
        rec=support.query('dataset==@n and fold==@g and rank==1').iloc[0]
        excluded=[c[k][1] for k in rec.triple.split('+')]+[TARGET[n],'PageValues']+FUTURE
        data=[pd.read_pickle(f) for f in [folder/'101_0.pkl',folder/'101_1.pkl',
            Path(os.environ['PRIOR'])/n/f'fold{g}/101_1.pkl',folder/'101_match1.pkl']]
        cols=[k for k in data[0] if k not in excluded]
        x=[sp.encode(observed(n,f)) for f in data]
        for i,j,title in [(0,2,'기본과 직전 방식'),(0,1,'기본과 이번 방식'),(0,3,'기본과 조건 일치 재추출'),(3,1,'조건 일치 재추출과 이번 방식')]:
            l=[0,1,4,5]
            rows.append(dict(dataset=n,fold=g,group=LABELS[n][g],scenario=rec.scenario,comparison=title,
                        feature_mix=mixing(x[i],x[j]),umap_mix=mixing(xy[g,l[i]],xy[g,l[j]]),
                        unforced_auc=auc(data[i],data[j],cols)))
    return rows
if __name__=='__main__':
    rows=[]
    for n in ['Shoppers','Adult','Credit']:
        rows.extend(compute(n))
        print(n,flush=True)
    data=pd.DataFrame(rows)
    data.to_csv(RES/'separation.csv',index=False)
    print(data.groupby(['dataset','comparison'])[['feature_mix','umap_mix','unforced_auc']].mean())
