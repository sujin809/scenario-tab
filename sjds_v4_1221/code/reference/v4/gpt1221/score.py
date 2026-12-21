from v4.gpt1221.profile import *
from sjds.evaluate import c2st,tstr,exact_copy_rate,pair_tvd
import collections
base=Path('v4/c1_payment') if name=='default' else Path('v4/s8_shared')/name
q=pd.read_csv(base/'Type1_benchmark.csv')[['method','pair','c2st','auc','f1','copy']]
audit=[]
for k in (1,2,3):
 x=read(R/f'C_T{k}_1214.csv')
 ids=pd.read_csv(R/f'T{k}_trace.csv').uid.values
 assert len(x)==len(ids)==10000 and not x.isna().any().any() and list(t)==list(x)
 assert not violations(x,dataset.rules).any() and (match(x).sum(1)==int(k==2)).all()
 if k==1:
  assert np.array_equal(dataset.labels(x,cards),ids)
  a=dataset.disc(x);b=dataset.disc(e)
  auc,f1=tstr(a,b,target,dataset.pos)
  pair=dataset.pair(x,e)
  assert abs(pair-pair_tvd(a,b,list(t)))<1e-8
  row=['Method C',pair,c2st(a.sample(len(e),random_state=1214),b),auc,f1,exact_copy_rate(x,t)]
  q.loc[len(q)]=row
  assert collections.Counter(ids)==collections.Counter(pd.read_csv(base/('trace.csv' if name=='default' else 'T1_trace.csv')).uid)
  q.to_csv(R/'benchmark.csv',index=False)
  print(name,len(t),len(e),row,flush=True)
 for u in np.unique(ids):
  z=x[ids==u];kind,c,_=scopes_c[u];assert k==kind
  if k>1:
   for col,v in c.items():
    if isinstance(v,list):assert z[col].between(*v).all() and (z[col]>t[col].max()).all()
    else:assert z[col].eq(v).all()
  audit.append(dict(kind=k,uid=u,n=len(z),unique=len(z.drop_duplicates())))
 print(k,len(x.drop_duplicates()),flush=True)
pd.DataFrame(audit).to_csv(R/'audit.csv',index=False)
