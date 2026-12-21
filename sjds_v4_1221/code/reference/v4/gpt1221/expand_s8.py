"""Credit S8: aggregate transition histograms, no donor lookup."""
from v4.c1_time.run import *
from v4.gpt1221.mix import finish,R
import v4.gpt1221.credit_graph as cg
G.synthesizer=cg.synthesizer
O=R
rng=np.random.default_rng(1214)
def F(a):return np.arcsinh(a/100)
def inv(z):return 100*np.sinh(z)
def status(x):
 return np.select([x=='no consumption',x=='paid in full',x=='revolving credit (minimum paid)',x=='1 month(s) delay'],[0,1,2,3],4)
def bucket(x):return np.digitize(x,[0,1,200,500,1000,1500,2000,3000,4000,5000,7500,10000,15000,20000,30000,45000,60000,80000,100000,130000,160000,200000,250000,300000,400000])
def features(x,i,bill):
 limit=x.LIMIT_BAL.values;st=status(x[stat[i]].values);lim=np.digitize(limit,[30000,60000,110000,160000,210000,310000,410000])
 nxt=status(x[stat[min(i+1,5)]].values)
 if not i:
  if bill:return [st,nxt,lim]
  return [st,bucket(x[bills[i]].values),nxt,lim]
 last=x[bills[i-1]].values;pay=x[pays[i-1]].values
 prev=status(x[stat[i-1]].values)
 ratio=np.digitize(last/limit,[0,.001,.1,.5,.8,.95,1.01])
 if bill:
  paid=x[pays[i]].values
  mode=np.select([paid==0,paid==last,paid<last*.2,paid<last*.9],[0,1,2,3],4)
  return [st,mode,bucket(last),nxt,ratio,prev,lim]
 return [st,bucket(last),prev,bucket(pay),ratio,nxt,lim]
class Dist:
 def __init__(self,indices,bill):
  # state 0 zero, 1 carry, 2 full repayment, 3.. relative change, then new level
  self.bill=bill
  self.delta=np.linspace(-1.5,1.5,121);self.level=np.linspace(-10,11,421)
  self.off=3+len(self.delta)-1;self.n=self.off+len(self.level)-1
  xs=[];ys=[]
  for i in indices:
   xs.append(features(t,i,bill))
   a=t[(bills if bill else pays)[i]].values
   prev=t[(bills if bill else pays)[i-1]].values if i else np.zeros(len(t))
   diff=F(a)-F(prev)
   y=self.off+np.searchsorted(self.level,F(a),'right').clip(1,len(self.level)-1)-1
   if i:
    sel=(np.abs(diff)<1.5)&(prev!=0)
    y[sel]=3+np.searchsorted(self.delta,diff[sel],'right')-1
    y[a==prev]=1
    if not bill:y[a==t[bills[i-1]].values]=2
   y[a==0]=0;ys.append(y)
  y=np.concatenate(ys);self.tabs=[];key=np.zeros(len(y),np.int64)
  for col in zip(*xs):
   key=key*40+np.concatenate(col)
   keys,ix,cnt=np.unique(key,return_inverse=True,return_counts=True)
   keep=cnt>=25;mapping=keep.cumsum()-1;ok=keep[ix]
   rows=np.bincount(mapping[ix[ok]]*self.n+y[ok],minlength=keep.sum()*self.n).reshape(-1,self.n)
   self.tabs.append((keys[keep],np.cumsum(rows,axis=1,dtype=np.int32)))
 def draw(self,x,i):
  n=len(x);key=np.zeros(n,np.int64);choice=np.full(n,-1)
  for col,(keys,cdf) in zip(features(x,i,self.bill),self.tabs):
   key=key*40+col
   if not len(keys):continue
   idx=np.searchsorted(keys,key).clip(max=len(keys)-1);cnt=cdf[idx,-1]
   take=np.where((keys[idx]==key)&((choice<0)|(rng.random(n)<cnt/(cnt+12))))[0]
   rows=cdf[idx[take]]
   choice[take]=(rows<=rng.random((len(take),1))*cnt[take,None]).sum(1)
  assert min(choice)>=0
  cols=bills if self.bill else pays;prev=x[cols[i-1]].values if i else np.zeros(n)
  u=rng.random(n);z=np.where(choice>=self.off,-10+.05*(choice-self.off+u),F(prev)-1.5+.025*(choice-3+u))
  y=np.rint(inv(z))
  y[choice==0]=0;y[choice==1]=prev[choice==1]
  if not self.bill and i:y[choice==2]=x[bills[i-1]].values[choice==2]
  k=cols[i];return y.clip(t[k].min(),t[k].max()).astype(int)
from v4.c1_payment.payment import Payments
models={(init,True):Dist([0] if init else range(1,6),True) for init in [True,False]}
for init in (True,False):models[init,False]=Payments(t,init,bills,pays,stat,status,bucket,rng)
from v4.credit_multi import ratios,validate
import v4.graph_generate as engine
disc=dataset.disc;a=disc(t);enc=OneHotEncoder(handle_unknown='ignore')
lr=LogisticRegression(max_iter=600,solver='liblinear',random_state=0).fit(enc.fit_transform(a.drop(columns=target)),a[target]==dataset.pos)
kind=int(sys.argv[2]);assert kind in [2,3]
engine.rng=np.random.default_rng(1214)
frames=[];audit=[]
assert not match(t).any()
for u,k,c,refs in scopes():
 if k!=kind:continue
 j=int(u[-1])-1
 assert plans[u]['conditions']==c
 draw=engine.synthesizer(u,k,c,refs,plans[u]['parents'])
 chunks=[];raw=kept=0
 for _ in range(60):
  z=draw(8000);raw+=len(z)
  for col in moneycols:
   if col not in c:z[col]=0
  for i in range(6):
   for bill in ([True,False] if not i else [False,True]):
    col=(bills if bill else pays)[i]
    if col not in c:z[col]=models[i==0,bill].draw(z,i)
  if k==2:ok=(match(z).sum(1)==1)&match(z)[:,j]&~violations(z,dataset.rules)
  else:
   ok=valid(z)&ratios(z,third[j])[0]
   for col in t.select_dtypes(include='number'):
    if col not in c:ok &= z[col].between(t[col].min(),t[col].max()).values
  chunks.append(z[ok]);kept+=int(ok.sum())
  print(u,raw,kept,flush=True)
  if kept>=(5000 if k==2 else 10000):break
 assert kept>=(5000 if k==2 else 10000)
 pool=pd.concat(chunks,ignore_index=True)
 pr=None if k==2 else softmax(-np.minimum(ratios(pool,third[j])[1],5))
 y=pool.iloc[rng.choice(len(pool),5000,replace=False,p=pr)].copy()
 frames.append(y.assign(uid=u));audit.append(dict(uid=u,candidates=raw,eligible=kept,n=len(y)))
x=pd.concat(frames).sample(frac=1,random_state=1214).reset_index(drop=True)
ids=x.pop('uid')
p=lr.predict_proba(enc.transform(disc(x).drop(columns=target)))[:,1]
x[target]=np.where(np.random.default_rng(1214).random(len(x))<p,dataset.pos,'no')
assert x.shape==(10000,24) and not x.isna().any().any() and not violations(x,dataset.rules).any()
assert list(t)==list(x) and (match(x).sum(1)==int(kind==2)).all()
for j,r in enumerate(audit):
 y=x[ids==r['uid']];c=plans[r['uid']]['conditions']
 if kind==2:assert len(y)==5000 and y[list(c)].eq(pd.Series(c)).all().all()
 else:validate(y,third[j])
 for col in t.select_dtypes(include='number'):
  if col not in c:assert y[col].between(t[col].min(),t[col].max()).all()
 free=[col for col in t if col not in c]
 r.update(unique=len(y.drop_duplicates()),positive=y[target].eq('yes').mean(),free_match=pd.MultiIndex.from_frame(y[free]).isin(pd.MultiIndex.from_frame(t[free])).sum())
 print(r)
x.to_csv(O/f'C_T{kind}_1214.csv',index=False)
ids.to_frame().to_csv(O/f'T{kind}_trace.csv',index=False)
pd.DataFrame(audit).to_csv(O/f'T{kind}_audit.csv',index=False)

from v4.gpt1221.mix import audit,dump
dump('calibration_'+sys.argv[-1]+'.json',audit)
