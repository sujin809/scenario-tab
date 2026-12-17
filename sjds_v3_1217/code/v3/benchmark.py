import v3.run as run
run.configure()
from v3.run import *
old=pd.read_csv(pilot/'benchmark.csv')
rows=[]
for m in ['v3','v1','raw','statLocal','statRaw','statGlobal','v2']:
 for s in seeds:
  if m in ['v1','raw','statLocal']:
   x=pd.read_csv(pilot/f'{m}_T1_{s}.csv').astype(t.dtypes)
  else:x=read(m,1,s)
  bad=mask(x).any(1)
  if bad.any():
   x.loc[bad]=x[~bad].sample(int(bad.sum()),random_state=s).to_numpy()
  cached=old[(old.method==m)&(old.seed==s)]
  if m=='v3' and not x.equals(pd.read_csv(pilot/f'v3_T1_{s}.csv').astype(t.dtypes)):cached=cached.iloc[:0]
  if not bad.any() and len(cached):
   rows.append(dict(cached.iloc[0],removed=0,cached=True));continue
  A,B=disc(x),disc(e)
  auc,f1=tstr(A,B,target,pos)
  rows.append(dict(dataset=name,method=m,seed=s,pair=pair(x,e),c2st=c2st(A.sample(len(e),random_state=s),B),auc=auc,f1=f1,copy=exact_copy_rate(x,t),rules=violations(x,rules).mean() if rules else np.nan,removed=int(bad.sum()),cached=False))
 print(m,flush=True)
df=pd.concat([pd.DataFrame(rows),old[~old.method.isin([r['method'] for r in rows])]])
df.to_csv(out/'benchmark.csv',index=False)
df.groupby('method')[['pair','c2st','auc','f1','copy','rules']].agg(['mean','std']).to_csv(out/'benchmark_summary.csv')
