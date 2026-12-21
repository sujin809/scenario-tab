from .design import *
import sys,xgboost as xgb
from sklearn.metrics import roc_auc_score
from sklearn.ensemble import ExtraTreesRegressor,ExtraTreesClassifier
from sklearn.preprocessing import OneHotEncoder
from sklearn.model_selection import cross_val_predict,StratifiedKFold
m=sys.argv[1];p=root/m;meta,t,e,g=splitdata(m);a,y,pos,_=spec[m]
assert read(p/'audit.json')['train']==digest(t)
cat=[c for c in t if t[c].dtype==object and c!=y];num=[c for c in t if c not in cat+[y]]
enc=OneHotEncoder(handle_unknown='ignore',sparse_output=False,dtype=np.float32).fit(t[cat])
def mat(d):return np.column_stack([d[num].to_numpy(np.float32),enc.transform(d[cat])])
def label(d):return d[y].eq(pos).to_numpy(int)
X=mat(t);Y=label(t)
params=read(Path('v4/y_weight')/m/'1214/3/info.json')['params']
teacher=xgb.train(params,xgb.QuantileDMatrix(X,label=Y,nthread=1),num_boost_round=200)
def fit(x,y):return ExtraTreesRegressor(n_estimators=128,min_samples_leaf=5,max_features='sqrt',random_state=seed,n_jobs=1).fit(x,y)
raw=fit(X,Y)
def auc(cl,d):return roc_auc_score(label(d),cl.predict(mat(d))) if d[y].nunique()==2 else np.nan
def evaluate(real,z):
 arr=pd.concat([real,z],ignore_index=True);n=len(real);cols=cat+num;codes={}
 for c in cols:
  if c in cat:codes[c]=pd.factorize(arr[c])[0]
  else:
   edges=np.unique(t[c].quantile(np.arange(1,10)/10))
   if c in bands[m]:
    l,h,_=bands[m][c];edges=np.unique(np.r_[edges,np.linspace(l,h,6)])
   codes[c]=np.searchsorted(edges,arr[c].values,side='left')
 def tv(x):
  return .5*np.abs(np.bincount(x,weights=np.r_[np.full(n,1/n),np.full(len(z),-1/len(z))])).sum()
 marg=[tv(q) for q in codes.values()]
 pair={(a,b):tv(codes[a]*(codes[b].max()+1)+codes[b]) for a,b in it.combinations(cols,2)}
 free=[v for (a,b),v in pair.items() if a not in bands[m] and b not in bands[m]]
 scores=[]
 for j in range(3):
  data=pd.concat([real,z.sample(n,random_state=seed+j)])
  yy=np.repeat([0,1],n)
  pred=cross_val_predict(ExtraTreesClassifier(n_estimators=64,min_samples_leaf=10,random_state=seed+j,n_jobs=1),mat(data),yy,cv=StratifiedKFold(3,shuffle=True,random_state=seed+j),method='predict_proba')[:,1]
  scores.append(roc_auc_score(yy,pred))
 return np.mean(marg),np.mean(list(pair.values())),np.mean(free),np.mean(scores)
rows=[]
for k,d in g.items():
 z=pd.read_csv(p/f'axis{k}.csv',dtype={a:str for a in cat+[y]},float_precision='round_trip')
 assert list(z)==list(t) and len(z)==10000 and not z.isna().any().any() and not violations(z,meta['rules']).any()
 for j,(col,(lo,hi,step)) in enumerate(bands[m].items()):
  for x in [z,d]:assert (x[col].between(lo,hi,inclusive='right') if j<k else x[col].le(lo)).all()
 assert ((z[num]>t[num].max())|(z[num]<t[num].min())).sum(axis=1).eq(k).all()
 Z=mat(z);soft=teacher.inplace_predict(Z)
 aug=fit(np.vstack([X,Z]),np.r_[Y,soft])
 marg,pair,free,c2=evaluate(d,z)
 row=dict(dataset=m,k=k,train=len(t),id_n=len(e),ood_n=len(d),positive=int(label(d).sum()),real_rate=label(d).mean(),gen_rate=label(z).mean(),soft_rate=soft.mean(),marginal=marg,pair=pair,free_pair=free,c2st=c2,unique=len(z.drop_duplicates()),valid=1.,raw=auc(raw,d),aug=auc(aug,d),id_raw=auc(raw,e),id_aug=auc(aug,e))
 row['delta']=row['aug']-row['raw'];rows.append(row);print(m,k,len(d),row['positive'],pair,free,c2,row['delta'],flush=True)
pd.DataFrame(rows).to_csv(p/'scores.csv',index=False)
