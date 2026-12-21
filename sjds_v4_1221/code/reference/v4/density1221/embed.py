from v4.expand import *
from sjds.common import column_types
from sklearn.preprocessing import OneHotEncoder
from umap import UMAP
P=Path('v4/s8_shared')/name
title={'default':'Credit','adult':'Adult','shoppers':'Shoppers'}[name]
dim=2
P=Path('v4/gpt1221')/name;P.mkdir(exist_ok=True)
assert len(t)=={'adult':35390,'default':21847,'shoppers':8990}[name]
assert not match(t).any()
real=t.copy()
ids=np.arange(len(t))
real['kind']=0
pieces=[]
for k in [1,2,3]:
 path=P/f'C_T{k}_1214.csv'
 z=read(path);assert len(z)==10000 and list(z)==list(t) and not z.isna().any().any()
 assert (match(z).sum(1)==int(k==2)).all()
 pieces.append(z.assign(kind=k))
syn=pd.concat(pieces,ignore_index=True)
d=pd.concat([real.assign(source='Real'),syn.assign(source='Method C')],ignore_index=True)
types=column_types(t);types[axis]='num'
cat=[k for k in t if types[k]=='cat'];num=[k for k in t if k not in cat]
q=t[num].quantile(.05);s=t[num].quantile(.95)-q;s=s.where(s>0,t[num].max()-t[num].min()).clip(lower=1)
enc=OneHotEncoder(sparse_output=False,handle_unknown='ignore',dtype=np.float32).fit(t[cat])
x=np.column_stack([enc.transform(d[cat])*.5,((d[num]-q)/s).to_numpy(dtype=np.float32)])
idx=np.random.default_rng(1215).permutation(len(x))
print(title,d.groupby(['source','kind']).size(),flush=True)
p=UMAP(densmap=True,dens_lambda=2.0,dens_frac=.3,dens_var_shift=.1,n_components=dim,n_neighbors=30,min_dist=.12,metric='manhattan',random_state=1215,n_jobs=1,verbose=False).fit_transform(x[idx])[np.argsort(idx)]
assert np.isfinite(p).all()
if dim==2 and np.ptp(p[:,0])<np.ptp(p[:,1]):p=p[:,::-1]
cols=list('xyz')[:dim]
d[cols]=p
d['row_id']=np.r_[ids,np.arange(30000)]
assert d.source.value_counts().to_dict()=={'Real':len(t),'Method C':30000}
assert d.iloc[:len(t)][list(t)].equals(t.reset_index(drop=True))
d[['source','kind','row_id']+cols].to_csv(Path('v4/density1221')/name/'densmap.csv',index=False)
