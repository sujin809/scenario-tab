"""Design-only benchmark builder. No outcome may enter encode(), clustering or rule selection."""
import json,sys
from pathlib import Path
from itertools import combinations
import numpy as np, pandas as pd
from sklearn.preprocessing import OneHotEncoder
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.tree import DecisionTreeClassifier
from sjds.common import load_table,load_meta

names=['adult','default','shoppers']
labels=dict(zip(names,['Adult','Credit','Shoppers']))
K=5
seed=1215
def load(name):
    if name=='shoppers':
        base=Path('../scenario-tab-1215')
        m=json.loads((base/'sjds2/meta/shoppers.json').read_text())
    else:
        base=Path('.')
        m=load_meta(name)
    t=load_table(base/m['file'],m)
    return m,t
def view(name,x):
    if name=='adult':
        # No income, capital amounts, relationship label or sex in segmentation.
        return x[['age','hours-per-week','marital-status','education','workclass','occupation']].copy()
    if name=='default':
        status=x[['PAY_0','PAY_2','PAY_3','PAY_4','PAY_5','PAY_6']]
        bills=x.filter(regex='^BILL_AMT')
        payments=x.filter(regex='^PAY_AMT')
        return pd.DataFrame(dict(age=x.AGE,limit=x.LIMIT_BAL,delays=status.apply(lambda v:v.str.contains('delay')).sum(1),
              full=status.eq('paid in full').sum(1),util=bills.median(axis=1)/x.LIMIT_BAL,
              activity=bills.gt(0).sum(1),paid=payments.median(axis=1)/x.LIMIT_BAL))
    return x[['Administrative','Informational','ProductRelated','ProductRelated_Duration','BounceRates','ExitRates','VisitorType']].copy()

class Space:
    # Numeric empirical CDF; categorical mismatch has d^2=1. No field gets weight for its cardinality.
    def __init__(self,v):
        self.cols=list(v)
        self.nums={k:np.sort(v[k].to_numpy()) for k in v if v[k].dtype!=object}
        self.cat=[k for k in v if k not in self.nums]
        if self.cat:self.enc=OneHotEncoder(sparse_output=False,handle_unknown='ignore').fit(v[self.cat])
    def encode(self,v):
        parts=[(np.searchsorted(a,v[k],'left')+np.searchsorted(a,v[k],'right'))/(2*len(a)) for k,a in self.nums.items()]
        if self.cat:parts.append(self.enc.transform(v[self.cat])/np.sqrt(2))
        return np.ascontiguousarray(np.column_stack(parts),dtype=np.float32)

def fit(z,k,s):
    return KMeans(n_clusters=k,n_init=6,max_iter=200,random_state=s).fit(z)
def describe(v,y,n_clusters=K):
    a=pd.get_dummies(v,prefix_sep='=',dtype=float)
    out=[]
    for c in range(n_clusters):
        good=y==c
        tree=DecisionTreeClassifier(max_depth=3,min_samples_leaf=max(30,len(y)//200),random_state=seed).fit(a,good)
        t=tree.tree_
        results=[]
        def visit(i,mask,rule):
            if rule:
                tp=(good&mask).sum()
                results.append(dict(cluster=c+1,n=int(good.sum()),rule=' & '.join(rule),precision=tp/mask.sum(),recall=tp/good.sum(),f1=2*tp/(mask.sum()+good.sum())))
            if t.children_left[i]<0:return
            k=a.columns[t.feature[i]];val=t.threshold[i];go=a[k].values<=val
            for left,child in zip([True,False],[t.children_left[i],t.children_right[i]]):
                txt=(('NOT ' if left else '')+k) if '=' in k else f"{k} {'<=' if left else '>'} {val:.6g}"
                visit(child,mask&(go if left else ~go),rule+[txt])
        visit(0,np.ones(len(y),bool),[])
        out.append(max(results,key=lambda r:r['f1']))
    return pd.DataFrame(out)
def build(name,root):
    root.mkdir(parents=True,exist_ok=True)
    meta,t=load(name)
    v=view(name,t.drop(columns=meta['target']))
    z=Space(v).encode(v)
    rnd=np.random.default_rng(seed)
    ix=rnd.choice(len(z),min(len(z),2500),replace=False)
    subs=[rnd.choice(len(v),int(.8*len(v)),replace=False) for _ in range(4)]
    stability=[]
    for k in [5,3,4,6,7,8]:
        model=fit(z,k,seed)
        y=model.labels_
        if k==K:
            np.save(root/'group.npy',y)
            profile=describe(v,y)
            for col in v:
                profile[col]=[v[col][y==c].median() if v[col].dtype!=object else v[col][y==c].mode().iat[0] for c in range(k)]
            profile.to_csv(root/'descriptions.csv',index=False)
            print(name,profile.to_string(index=False),flush=True)
        ari=[]
        for j,sub in enumerate(subs):
            space=Space(v.iloc[sub])
            zsub=space.encode(v)
            other=fit(zsub[sub],k,seed+1+j)
            ari.append(adjusted_rand_score(y,other.predict(zsub)))
        stability.append(dict(k=k,ari=np.mean(ari),ari_min=min(ari),silhouette=silhouette_score(z[ix],y[ix]),min_share=np.bincount(y).min()/len(y)))
        pd.DataFrame(stability).sort_values("k").to_csv(root/'stability.csv',index=False)
    print(name,stability[0],flush=True)
if __name__=='__main__':
    build(sys.argv[1],Path(sys.argv[2])/sys.argv[1])
