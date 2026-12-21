from v4.expand import *
from sjds.common import column_types
from scipy.spatial.distance import cdist
P=Path('v4/gpt1221')/name
d=pd.concat([t,read(P/'C_T1_1214.csv'),read(P/'C_T3_1214.csv')],ignore_index=True)
a=pd.read_csv(P/'points.csv');xy=a[a.kind!=2][['x','y']].values
types=column_types(t);types[axis]='num'
cat=[k for k in t if types[k]=='cat'];num=[k for k in t if k not in cat]
q=t[num].quantile(.05);s=t[num].quantile(.95)-q;s=s.where(s>0,t[num].max()-t[num].min()).clip(lower=1)
z=((d[num]-q)/s).values;h=np.column_stack([pd.factorize(d[f])[0] for f in cat]);n=len(t)
u=pd.read_csv(P/'T3_trace.csv').uid.values
axes=[axis] if name!='default' else ['AGE','LIMIT_BAL','BILL_AMT1']
O=Path('v4/density1221')/name
out=[]
for start in range(0,len(d),128):
 i=np.arange(start,min(start+128,len(d)))
 a=cdist(z[i],z[:n],'cityblock')
 a+=np.rint(cdist(h[i],h[:n],'hamming')*len(cat))
 mask=i<n;a[np.flatnonzero(mask),i[mask]]=np.inf
 a.partition([9,29,49],axis=1);out.append(a[:,[9,29,49]])
 if start%6400==0:print(start,len(d),flush=True)
res=pd.DataFrame(np.vstack(out),columns=['d10','d30','d50'])
res['group']=np.repeat([0,1,3],[n,10000,10000]);res['card']=np.r_[np.full(n+10000,'-'),u]
assert np.isfinite(res.d30).all() and (res.d10<=res.d30).all() and (res.d30<=res.d50).all()
res.to_csv(O/'knn.csv',index=False)
print(res.groupby('group').d30.median())
