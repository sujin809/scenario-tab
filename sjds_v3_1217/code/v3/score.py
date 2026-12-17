import v3.run as run
run.configure()
from v3.run import *
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr
from sklearn.preprocessing import OrdinalEncoder
enc=OrdinalEncoder(handle_unknown='use_encoded_value',unknown_value=-1).fit(disc(t))
ref=enc.transform(disc(e))
r=np.concatenate([np.partition(cdist(q,ref,'hamming'),5,axis=1)[:,5] for q in np.array_split(ref,16)])
def cover(x):
 z=enc.transform(disc(x))
 return 100*(np.concatenate([cdist(q,z,'hamming').min(1) for q in np.array_split(ref,16)])<=r).mean()
def stats(x):
 a=x[axis];b=x[core];y=x[target].eq(pos).astype(float)
 return np.array([np.polyfit(a,b,1)[0],np.polyfit(a,y,1)[0]*100,spearmanr(b,y).statistic,b.mean(),y.mean()*100])
rows=[];detail=[];new=[]
for s in seeds:
 a,b,main=[read('v3',k,s) for k in (1,2,3)]
 mix=[];track=[]
 for k,(x,n) in enumerate(zip([a,b,main],[9800,100,100]),1):
  z=x.sample(n,random_state=s)
  mix.append(z)
  track.append(pd.read_csv(out/f'v3_T{k}_{s}.trace.csv').loc[z.index])
 ix=np.random.default_rng(s).permutation(10000)
 y=pd.concat(mix).iloc[ix]
 assert mask(y).sum()==100 and (y[axis]>t[axis].max()).sum()==100
 y.to_csv(out/f'mixed_{s}.csv',index=False)
 pd.concat(track).iloc[ix].assign(mixed_row=np.arange(1,10001)).to_csv(out/f'mixed_{s}.trace.csv',index=False)
 ab=pd.concat([a.sample(9900,random_state=s),b.sample(100,random_state=s)])
 new.append(dict(seed=s,pair1=pair(a,e),pair12=pair(ab,e),unique=100*len(b.drop_duplicates())/len(b),cov2=cover(b),cov12=cover(ab),cov1=cover(a),pair_mix=pair(y,e)))
 for mode in ['off','v3','reverse']:
  c=read(mode,3,s)
  assert c[[group,axis]].equals(main[[group,axis]])
  for g in groups:
   x=c[c[group]==g];real=h[h[group]==g]
   u,v=stats(x),stats(real)
   detail.append([mode,s,g,len(real),pair(x,real,True),*abs(u-v),*u,*v])
 print(s,flush=True)
df=pd.DataFrame(detail,columns='mode seed group n tv slope rate rho core_error positive_error core_slope rate_slope corr mean positive true_slope true_rate true_corr true_mean true_positive'.split())
df.to_csv(out/'trend.csv',index=False)
agg=df.groupby(['mode','seed']).mean(numeric_only=True)
diff=agg.loc['v3']-agg.loc['off']
diff.to_csv(out/'paired.csv')
pd.DataFrame(new).to_csv(out/'expand.csv',index=False)
for key,frame in [('new',pd.DataFrame(new).set_index('seed')),('paired',diff),*((m,agg.loc[m]) for m in ['v3','off','reverse'])]:
 frame.agg(['mean','std']).T.to_csv(out/f'{key}_summary.csv')
print(mask(e).sum(0),agg.groupby(level=0).mean().iloc[:,:7])
