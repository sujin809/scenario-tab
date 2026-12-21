"""Aggregate categorical payment events and conditional ratio distributions."""
import numpy as np
class Table:
 def __init__(self,x,y):
  self.tables=[];width=int(y.max()+1)
  key=np.zeros(len(y),dtype=np.int64)
  for v in [np.zeros(len(y),int)]+x:
   assert v.min()>=0 and v.max()<64
   key=key*64+v
   keys,idx,n=np.unique(key,return_inverse=True,return_counts=True)
   good=n>=25
   if not good.any():break
   use=good[idx];g=(good.cumsum()-1)[idx[use]]
   hist=np.bincount(g*width+y[use],minlength=good.sum()*width).reshape(-1,width)
   self.tables.append((keys[good],hist.cumsum(axis=1,dtype=np.int32)))
 def sample(self,x,rng):
  n=len(x[0]);out=np.full(n,-1);key=np.zeros(n,dtype=np.int64)
  for col,(keys,cdf) in zip([np.zeros(n,int)]+x,self.tables):
   key=key*64+col
   j=np.searchsorted(keys,key).clip(max=len(keys)-1)
   count=cdf[j,-1]
   use=(keys[j]==key)&((out<0)|(rng.random(n)<count/(count+8)))
   out[use]=(cdf[j[use]]<=rng.random((use.sum(),1))*count[use,None]).sum(axis=1)
  assert (out>=0).all()
  return out
def inputs(df,i,bills,pays,stat,status,bucket):
 st=status(df[stat[i]].values);last=df[bills[i-1]].values if i else np.zeros(len(df),int)
 prior=df[pays[i-1]].values if i else np.zeros(len(df),int)
 prev=status(df[stat[max(i-1,0)]].values)
 nxt=status(df[stat[min(5,i+1)]].values)
 lim=df.LIMIT_BAL.values
 return dict(st=st,last=last,prior=prior,prev=prev,nxt=nxt,sign=(last>0).astype(int),
   b=bucket(last if i else df[bills[i]].values),p=bucket(prior),util=np.digitize(last/lim,[.05,.3,.7,.95,1.01]),
   lim=np.digitize(lim,[30000,60000,110000,160000,210000,310000,410000]),repeatable=(prior>0).astype(int),
   rnd=((prior%100==0)&(prior>0)).astype(int))
class Payments:
 def __init__(self,t,initial,bills,pays,stat,status,bucket,rng):
  self.args=(bills,pays,stat,status,bucket);self.rng=rng
  idx=[0] if initial else list(range(1,6))
  f=[inputs(t,i,*self.args) for i in idx]
  a={k:np.concatenate([v[k] for v in f]) for k in f[0]}
  y=np.concatenate([t[pays[i]].values for i in idx])
  self.maxima=[t[k].max() for k in pays]
  # Precedence: zero, full, fixed repeat, frequent denomination, no positive base, low/partial/over.
  q=a['last'];prior=a['prior'];frac=y/np.maximum(q,1)
  remain=(y>0)&(y!=q)&(y!=prior)
  vals,cnt=np.unique(y[remain],return_counts=True)
  self.spikes=vals[cnt>=max(35,int(.0008*len(y)))]
  m=np.select([y==0,y==q,y==prior,np.isin(y,self.spikes),q<=0,frac<=.1,frac<1],[0,1,2,3,4,5,6],7)
  self.order=['sign','st','b','nxt','lim'] if initial else ['sign','st','repeatable','prev','b','p','nxt','rnd','util']
  self.pattern=Table([a[k] for k in self.order],m)
  self.tables={}
  for j in [3,4,5,6,7]:
   mask=m==j
   if not mask.any():continue
   if j==3:labels=np.searchsorted(self.spikes,y[mask]);edges=None
   else:
    v=np.log(y[mask] if j==4 else frac[mask])
    edges=np.unique(np.quantile(v,np.linspace(0,1,121)))
    labels=np.searchsorted(edges[1:-1],v,side='right')
   keys=['b','st','lim'] if initial else ['b','st','p','util','prev','nxt']
   self.tables[j]=(keys,Table([a[k][mask] for k in keys],labels),edges)
 def draw(self,x,i):
  a=inputs(x,i,*self.args);rng=self.rng
  m=self.pattern.sample([a[k] for k in self.order],rng)
  q=a['last'];y=np.zeros(len(x))
  y[m==1]=q[m==1];y[m==2]=a['prior'][m==2]
  for j,(keys,table,edges) in self.tables.items():
   keep=m==j
   if not keep.any():continue
   z=table.sample([a[k][keep] for k in keys],rng)
   if j==3:y[keep]=self.spikes[z]
   else:
    value=np.exp(rng.uniform(edges[z],edges[z+1]))
    y[keep]=np.maximum(1,np.rint(value*(1 if j==4 else q[keep])))
  return y.clip(0,self.maxima[i]).astype(int)
