from v2.setup_data import *
from sjds import sampler as P,scenario as S
from sjds.profile import build_card
from sjds.evaluate import exact_copy_rate,c2st,tstr
import sys,itertools as it
name=sys.argv[1]
meta,t,e,h,axis,high,o=setup(name)
out=Path('v3')/name
out.mkdir(exist_ok=True)
design=json.load(open(o/'design.json'))
group,groups,target,core,cards=[design[k] for k in ('group','groups','target','core','type2')]
pos=sorted(t[target].unique())[-1]
disc=Discretizer(t,column_types(t))
cols=list(t)
rules=meta['rules']
def mask(x):
 return np.column_stack([(x[list(c)]==pd.Series(c)).all(axis=1) for c in cards])
def labels(x,ss):
 l=np.full(len(x),'s0',object)
 for s in ss:l[(l=='s0')&S.match(x,s['conditions'])]=s['uid']
 return l
def scenarios(llm=True):
 if not llm:
  ss=design['type1'];return labels(t,ss),ss
 if name=='adult':
  ss=json.load(open('v3/cards/scenarios.json'))
  for s in ss:
   c=s['conditions']
   if axis in c:c[axis]['range'][1]=min(t[axis].max().item(),c[axis]['range'][1])
   s['n']=int(S.match(t,c).sum())
 else:
  ss,audit=S.gate1(json.load(open('v3/cards/responses.json')),t,column_types(t),meta,1)
 return S.partition(t,ss)
def matrix(x):
 a=np.column_stack([pd.factorize(x[c])[0] for c in cols])
 def H(u):
  p=np.bincount(u);p=p[p>0]/len(u);return -(p*np.log(p)).sum()
 hh=[H(u) for u in a.T]
 m=pd.DataFrame(0.,index=cols,columns=cols)
 for i,j in it.combinations(range(len(cols)),2):
  if hh[i]*hh[j]>0:
   v=(hh[i]+hh[j]-H(a[:,i]*(a[:,j].max()+1)+a[:,j]))/np.sqrt(hh[i]*hh[j])
   m.iat[i,j]=m.iat[j,i]=v
 return m
def order(f,m):
 g=list(f);r=[c for c in cols if c not in g]
 if m is None:return g+r
 a=m.to_numpy(); idx=list(map(cols.index,g))
 while r:
  c=max(r,key=lambda c:sum(a[cols.index(c),j] for j in idx) if g else sum(a[cols.index(c)]))
  g.append(c);idx.append(cols.index(c));r.remove(c)
 return g
def blend(M,z):
 w=len(z)/(len(z)+500)
 return (1-w)*M+w*matrix(z) if len(z) else M
def save(x,method,k,s):
 assert len(x)==10000 and not violations(x,rules).any()
 assert (mask(x).sum(1)==(k==2)).all()
 assert (x[axis].gt(t[axis].max())==(k==3)).all()
 x[cols].to_csv(out/f'{method}_T{k}_{s}.csv',index=False)
def read(m,k,s):
 p=o/f'tables/T{k}_{s}.csv' if m=='v2' else out/f'{m}_T{k}_{s}.csv'
 return pd.read_csv(p).astype(t.dtypes)
def pair(a, b, tail=False):
    x, y = disc(a), disc(b)
    if tail:
        x[axis] = a[axis].astype(str)
        y[axis] = b[axis].astype(str)
    v = np.column_stack([pd.factorize(pd.concat([x[c], y[c]]))[0] for c in x])
    tv = []
    for i, j in it.combinations(range(v.shape[1]), 2):
        z = v[:, i] * (v[:, j].max() + 1) + v[:, j]
        tv.append(
            0.5
            * np.abs(
                np.bincount(
                    z,
                    weights=np.r_[
                        np.full(len(a), 1 / len(a)), np.full(len(b), -1 / len(b))
                    ],
                )
            ).sum()
        )
    return np.mean(tv)


