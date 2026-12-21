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
x,ids=base(t,1214)
x[moneycols]=0
left=np.arange(len(x))
for r in range(2500):
 z=x.iloc[left].copy()
 for i in range(6):
  for bill in ([True,False] if not i else [False,True]):
   z[(bills if bill else pays)[i]]=models[i==0,bill].draw(z,i)
 ok=valid(z)&(dataset.labels(z,cards)==ids[left])
 x.loc[left[ok],moneycols]=z.loc[ok,moneycols].values
 left=left[~ok]
 if r%10==0:print(r,len(left),flush=True)
 if not len(left):break
assert not len(left)
disc=dataset.disc;a=disc(t);enc=OneHotEncoder(handle_unknown='ignore')
lr=LogisticRegression(max_iter=600,solver='liblinear',random_state=0).fit(enc.fit_transform(a.drop(columns=target)),a[target]==dataset.pos)
p=lr.predict_proba(enc.transform(disc(x).drop(columns=target)))[:,1]
x[target]=np.where(np.random.default_rng(1214).random(len(x))<p,dataset.pos,'no')
assert len(x)==10000 and valid(x).all() and np.array_equal(dataset.labels(x,cards),ids)
x.to_csv(O/'C_T1_1214.csv',index=False);pd.DataFrame({'uid':ids}).to_csv(O/'T1_trace.csv',index=False)

from v4.gpt1221.mix import audit,dump
dump('calibration_'+sys.argv[-1]+'.json',audit)
