from v4.expand import *
from scipy.stats import ks_2samp
from sjds.common import load,column_types
from scipy.spatial.distance import cdist
raw,test=(dataset.raw_train,dataset.raw_test) if name=='shoppers' else load(name)[1:]
P=Path('v4/gpt1221')/name
O=Path('v4/density1221')/name
syn=read(P/'C_T3_1214.csv')
u=pd.read_csv(P/'T3_trace.csv').uid
def masks(x):
 if name=='adult':return [x.age.between(59,66)&x.workclass.eq(v) for v in ['Private','Self-emp-not-inc']]
 if name=='shoppers':return [x.Administrative.between(8,15)&x.Informational.eq(v) for v in [0,1]]
 return [x.LIMIT_BAL.between(810000,1000000)&v for v in [x.AGE.between(50,57),x.BILL_AMT1.between(627000,726000)]]
print(name,len(raw),len(test),len(t),axis,t[axis].min(),t[axis].max(),len(dataset.h))
for x in [raw,test,syn]:print([int(a.sum()) for a in masks(x)])
types=column_types(t);types[axis]='num'
cat=[k for k in t if types[k]=='cat'];num=[k for k in t if k not in cat]
q=t[num].quantile(.05);s=t[num].quantile(.95)-q;s=s.where(s>0,t[num].max()-t[num].min()).clip(lower=1)
kn=pd.read_csv(O/'knn.csv');cut=kn[kn.group==0].d30.quantile(.95)
rows=[]
for i,(m,g) in enumerate(zip(masks(test),masks(syn))):
 print(u[g].value_counts())
 d=pd.concat([t,test[m]],ignore_index=True);n=len(t)
 z=((d[num]-q)/s).values;h=np.column_stack([pd.factorize(d[f])[0] for f in cat])
 a=cdist(z[n:],z[:n],'cityblock')+np.rint(cdist(h[n:],h[:n],'hamming')*len(cat))
 r=np.partition(a,29,axis=1)[:,29];b=kn[kn.group==3].d30.values[g]
 rows.append([i,ks_2samp(r,b).statistic if len(r) else None,len(r),np.median(r) if len(r) else None,(r>cut).mean() if len(r) else None,len(b),np.median(b),(b>cut).mean()])
df=pd.DataFrame(rows,columns=['condition','ks','test_n','test_med','test_sparse','syn_n','syn_med','syn_sparse']);print(df);df.to_csv(O/'held.csv',index=False)
