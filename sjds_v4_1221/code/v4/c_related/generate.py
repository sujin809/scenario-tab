from v4.c_related.profile import *
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import normalized_mutual_info_score
from itertools import combinations
from scipy.special import softmax
import sys
m,s,K=sys.argv[1],int(sys.argv[2]),int(sys.argv[3])
p,t,scopes_c,req=setup(m,s,K)
meta=data(m)[0]
assert hashlib.sha256(json.dumps(req,sort_keys=True).encode()).hexdigest()==read(p/'config.json')['request_digest']
axis,target,_,cut=spec[m]
rng=np.random.default_rng(s)
excluded=read(loc(m,s)/'gate.json')['cards'] if K==2 else []
def match(x):return np.column_stack([mask(x,c) for c in excluded])
features=json.loads(req['messages'][1]['content'])['features']
R=p
def dump(f,x):save(p/f,x)
raw=json.loads((R/'answer.json').read_text())

assert json.loads((R/'config.json').read_text())['model']==req['model']=='openai/gpt-4.1-mini'
inp=json.loads(req['messages'][1]['content'])
assert features==inp['features'] and inp['train']['n']==len(t)
def parse(a,allowed):
 assert len(a)==len(features) and all(type(i)==int and i in allowed for i in a)
 return dict(zip(features,a,strict=True))
plan=dict(type1={},cards={},source=req['model'])
raw['cards']={u:v for u,v in raw['cards'].items() if u in scopes_c}
assert set(raw['cards'])=={u for u,(k,c,r) in scopes_c.items() if k>1}
for u,v in raw['cards'].items():
 k,c,r=scopes_c[u]
 shifts=parse(v['shift'],[-1,0,1])
 plan['cards'][u]=dict(ref=parse(v['ref'],range(len(r))),shift={f:x for f,x in shifts.items() if f in inp['numeric'] and f not in c and x},why=v['why'])
dump('plan.json',plan)
audit=[]
def folds(u):
 kind,c,refs=scopes_c[u]
 if kind==2:
  a,b,h=list(c);v=t.iloc[refs[0]][h].value_counts()
  for val in v[v>=3].head(3).index:
   cond={**c,h:val};z=t[list(c)].eq(pd.Series(cond));test=np.flatnonzero(z.all(axis=1))
   r=[np.flatnonzero(z[list(q)].all(axis=1)&~z.all(axis=1)) for q in combinations(c,2)]
   if min(map(len,r))>=3:yield test,r
 else:
  ix=refs[0].copy()
  if kind==1:np.random.default_rng(1214).shuffle(ix)
  for part in np.array_split(ix,5)[:3]:
   yield part,[np.setdiff1d(v,part) for v in refs]
cv_folds={u:list(folds(u)) for u in scopes_c}
def mixfit(u,k,pa,rep,fit,predict):
 kind,c,refs=scopes_c[u];states,levels,values,inputs,sizes,code=rep
 key=plan['cards'].get(u,{})
 pref=key.get('ref',{}).get(k,0);direction=key.get('shift',{}).get(k,0)
 if kind==1:
  cap=[.05,.15,.3][plan['type1'][k]]
  if k in c:cap=0
  weights=np.array([[1-v,v] for v in (0,cap/2,cap)])
 else:
  base=np.array(list(map(len,refs)),float);base/=base.sum()
  if kind==3:base=np.array([.85,.15])
  weights=np.array([base*(1-a)+a*np.eye(len(refs))[pref] for a in [.15,.45,.75]])
 tilt=np.linspace(-1,1,len(levels[k]))*direction
 grid=[(w,lam) for w in weights for lam in ([0,.15,.35] if direction else [0])]
 loss=np.zeros(len(grid))
 def combine(ps,w,lam):
  p=sum(a*b for a,b in zip(ps,w))*np.exp(lam*tilt)
  return p/p.sum(axis=1,keepdims=True)
 for test,sub in cv_folds[u]:
  inp={j:inputs[j][test] for j in pa}
  ps=[predict(fit(k,pa,i,rep),pa,inp,sizes,len(test)) for i in sub]
  for j,(w,l) in enumerate(grid):
   p=combine(ps,w,l)
   loss[j]-=np.log(p[np.arange(len(test)),states[k][test]]+1e-8).mean()
 w,l=grid[int(loss.argmin())] if cv_folds[u] else grid[len(grid)//2]
 audit.append(dict(uid=u,feature=k,folds=len(cv_folds[u]),weights=w.tolist(),tilt=l*direction))
 tables=[fit(k,pa,i,rep) for i in refs]
 def draw(inp,n):
  return combine([predict(tb,pa,inp,sizes,n) for tb in tables],w,l)
 return draw
def finish():dump('calibration.json',audit)
disc=Discretizer(t,column_types(t));tr=disc(t)
enc=OneHotEncoder(handle_unknown='ignore')
lr=LogisticRegression(max_iter=600,solver='liblinear',random_state=0).fit(enc.fit_transform(tr.drop(columns=target)),t[target])
def fit_cpt(k,parents,ix,rep):
 states,levels,values,inputs,sizes,code=rep
 y=states[k][ix];L=len(levels[k]);ixcode=np.zeros(len(ix),int);tabs=[]
 for f in [None]+parents:
  if f is not None:ixcode=ixcode*sizes[f]+inputs[f][ix]
  keys,idx=np.unique(ixcode,return_inverse=True)
  counts=np.bincount(idx*L+y,minlength=len(keys)*L).reshape(-1,L)
  tabs.append((keys,counts))
 return tabs
def predict(tabs,parents,inputs,sizes,n,smooth=15):
 cur=np.zeros(n,int);pr=np.broadcast_to(tabs[0][1][0]/tabs[0][1].sum(),(n,tabs[0][1].shape[1])).copy()
 for f,(keys,count) in zip(parents,tabs[1:]):
  cur=cur*sizes[f]+inputs[f]
  idx=np.searchsorted(keys,cur).clip(max=len(keys)-1);v=count[idx];nn=v.sum(1)
  ok=(keys[idx]==cur)&(nn>=5)
  pr[ok]=(v[ok]+smooth*pr[ok])/(nn[ok,None]+smooth)
 return pr
if m!='default':
 shop=m=='shoppers'
 if not shop:
  parents={'sex':[],'race':['sex'],'native-country':['race'],'age':['sex','race'],'education':['age','native-country','sex'],'marital-status':['age','sex','education'],'relationship':['marital-status','sex','age'],'workclass':['education','age','sex'],'occupation':['workclass','education','sex','age'],'hours-per-week':['occupation','workclass','sex','age'],'capital-gain':['education','hours-per-week','age','occupation'],'capital-loss':['capital-gain','education','age','hours-per-week']}
  ratio={}
 else:
  parents={'Month':[],'SpecialDay':['Month'],'Weekend':['Month','SpecialDay'],'VisitorType':['Month','Weekend'],'OperatingSystems':['VisitorType'],'Browser':['OperatingSystems','VisitorType'],'Region':['OperatingSystems','Browser'],'TrafficType':['Month','VisitorType','Browser'],'Informational':['VisitorType','Month'],'Administrative':['Informational','VisitorType','Month'],'ProductRelated':['Administrative','Informational','VisitorType','Month'],'Informational_Duration':['Informational','ProductRelated'],'Administrative_Duration':['Administrative','Informational','ProductRelated'],'ProductRelated_Duration':['ProductRelated','Administrative_Duration','VisitorType'],'ExitRates':['ProductRelated','ProductRelated_Duration','Administrative'],'BounceRates':['ExitRates','ProductRelated','VisitorType'],'PageValues':['ExitRates','ProductRelated_Duration','Month','VisitorType']}
  ratio={k:k.split('_')[0] for k in parents if k.endswith('_Duration')}
 assert set(parents)==set(t)-{target}
 mi={k:{l:normalized_mutual_info_score(tr[k],tr[l]) for l in parents if k!=l} for k in parents}
 # Exact levels for categorical or small integer columns. Zero is a separate state.
 levels={};grid={};states={};inputs={};sizes={};values={};cuts={}
 for k in parents:
  a=t[k].values
  if k in ratio:a=a/np.maximum(t[ratio[k]].values,1)
  values[k]=a
  if t[k].dtype==object or (t[k].dtype.kind in 'iu' and t[k].nunique()<110):
   levels[k],states[k]=np.unique(a,return_inverse=True)
  else:
   pos=a[a>0];grid[k]=np.unique(np.r_[np.nextafter(0.,1.),np.quantile(pos,np.arange(1,25)/25)])
   states[k]=np.searchsorted(grid[k],a,'right');levels[k]=np.arange(len(grid[k])+1)
  if t[k].dtype!=object:cuts[k]=np.unique(np.r_[np.nextafter(0.,1.),np.quantile(a,np.arange(1,10)/10)])
 def code(k,a):
  if k in ratio:a=a # input is rate
  if k in cuts:return np.searchsorted(cuts[k],a,'right')
  return np.searchsorted(levels[k],a)
 for k in parents:
  inputs[k]=code(k,values[k]);sizes[k]=len(cuts[k])+1 if k in cuts else len(levels[k])
 rep=states,levels,values,inputs,sizes,code
 def make(kind,u,n,c,ix,scenario):
  assert len(ix)>0
  fixed=list(c)+([axis] if kind==3 else [])
  tabs={};qs={};pa={}
  for k,base in parents.items():
   if k in fixed:continue
   keys=list(base)
   for l in sorted(fixed,key=lambda l:-mi[k][l]):
    if l not in keys and mi[k][l]>.01:keys.append(l)
   pa[k]=keys;tabs[k]=mixfit(u,k,keys,rep,fit_cpt,predict)
   if k in grid:
    qs[k]={}
    for j in np.unique(states[k]):
     use=ix[states[k][ix]==j]
     if len(use)<10:use=np.flatnonzero(states[k]==j)
     if not len(use):continue
     qs[k][j]=np.quantile(values[k][use],np.linspace(0,1,15))
  if kind==3:
   lo,hi=scenario['range'];assert lo>t[axis].max()
   limits=np.arange(lo,hi+1);count=t.iloc[ix][axis].value_counts().sort_index()
   slope=np.polyfit(count.index,np.log(count.values+1),1)[0].clip(-.45,.15)
   prob=softmax(slope*(limits-lo))
  def sample_batch(m):
   x={k:np.full(m,v) for k,v in c.items()}
   if kind==3:x[axis]=rng.choice(limits,m,p=prob)
   inp={k:code(k,v) for k,v in x.items()}
   for k in parents:
    if k in fixed:continue
    p=tabs[k](inp,m)
    z=np.minimum((p.cumsum(1)<rng.random((m,1))).sum(1),len(levels[k])-1)
    if k in grid:
     y=np.zeros(m)
     for j in np.unique(z):
      sel=z==j;y[sel]=np.interp(rng.random(sel.sum())*14,np.arange(15),qs[k][j])
     if k in ratio:y*=x[ratio[k]]
     if t[k].dtype.kind in 'iu':y=np.rint(y)
     x[k]=y.clip(t[k].min(),t[k].max()).astype(t[k].dtype)
    else:x[k]=levels[k][z]
    inp[k]=code(k,x[k]/np.maximum(1,x[ratio[k]]) if k in ratio else x[k])
   x[target]=np.full(m,lr.classes_[0]);return pd.DataFrame(x)[list(t)]
  chunks=[];kept=raw=0
  for _ in range(60):
   z=sample_batch(max(128,int((n-kept)*1.65)));raw+=len(z)
   if kind==1 and not shop:
    prob_y=lr.predict_proba(enc.transform(disc(z).drop(columns=target)))[:,1]
    z[target]=lr.classes_[(rng.random(len(z))<prob_y).astype(int)]
   if kind==1:ok=valid(z)&(dataset.labels(z,cards)==u)
   elif kind==2:ok=(match(z).sum(1)==1)&~violations(z,meta['rules'])
   else:ok=~violations(z,meta['rules'])
   chunks.append(z[ok]);kept+=ok.sum()
   if kept>=n:break
  assert kept>=n,(u,n,kept)
  y=pd.concat(chunks,ignore_index=True).sample(n,random_state=s)
  print(u,len(ix),raw,n,flush=True)
  return y.assign(uid=u),dict(uid=u,kind=kind,support=len(ix),raw=raw,eligible=int(kept),rows=int(n),conditions=c,parents=pa)
else:
 bills=['BILL_AMT'+str(j) for j in range(6,0,-1)]
 pays=['PAY_AMT'+str(j) for j in range(6,0,-1)]
 stat=['PAY_'+str(j) for j in (6,5,4,3,2,0)]
 order=['SEX','EDUCATION','MARRIAGE','AGE','LIMIT_BAL']+stat+bills+pays+[target]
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
 def family(k):
  if k==target:return 'outcome'
  if k.startswith('PAY_AMT'):return 'payment'
  if k.startswith('BILL'):return 'bill'
  return 'status' if k.startswith('PAY_') else 'demo'
 def money(k):return family(k) in ('bill','payment')
 def build(ratio=False):
  states={};levels={};cuts={};values={}
  for k in order:
   a=t[k].to_numpy()
   if money(k):
    if ratio:a=a/t.LIMIT_BAL.to_numpy()
    # Separate zero, negative balances, and positive amount quantiles.
    grid=np.unique(np.r_[np.quantile(a[a<0],[.5]) if (a<0).any() else [],0.,np.nextafter(0.,1.),np.quantile(a[a>0],np.arange(1,16)/16)])
    cuts[k]=grid;z=np.searchsorted(grid,a,side='right')
    levels[k]=np.arange(len(grid)+1);states[k]=z;values[k]=a
   else:levels[k],states[k]=np.unique(a,return_inverse=True)
   if k in ['AGE','LIMIT_BAL']:cuts[k]=np.unique(t[k].quantile(np.arange(1,9)/9).values)
  def code(k,a):
   if k in cuts:return np.searchsorted(cuts[k],a,side='right')
   return np.searchsorted(levels[k],a)
  inputs={k:code(k,values.get(k,t[k].to_numpy())) for k in order}
  sizes={k:len(cuts[k])+1 if k in cuts else len(levels[k]) for k in order}
  return states,levels,values,inputs,sizes,code

 rep=build();states,levels,values,inputs,sizes,code=rep
 demo=order[:11]
 mi={k:{j:nmi(tr[k],tr[j]) for j in t if j!=k} for k in demo}
 def make(kind,u,n,c,ix,scenario):
  # Method C mixes pair references or narrow/broad tails for non-monetary states.
  if kind==3:
   near=t.iloc[ix];lo,hi=np.quantile(near.PAY_AMT2/near.LIMIT_BAL,[.1,.9]);a0,mid,b0=np.quantile(near.BILL_AMT1/near.LIMIT_BAL,[.1,.5,.9])
  pa={};tabs={}
  for i,k in enumerate(demo):
   if k in c:continue
   pool=[l for l in demo[:i] if l not in c and mi[k][l]>=.005]
   pa[k]=sorted(pool,key=lambda l:-mi[k][l])[:4]+[l for l in c if mi[k][l]>.015]
   tabs[k]=mixfit(u,k,pa[k],rep,fit_cpt,predict)
  chunks=[];kept=raw=0
  for r in range(60):
   size=8000;raw+=size
   x={k:np.full(size,v) for k,v in c.items()} if kind==2 else {"AGE":rng.integers(50,58,size)};inp={k:code(k,v) for k,v in x.items()}
   for k in demo:
    if k in c:continue
    pr=tabs[k](inp,size)
    sel=(pr.cumsum(1)<rng.random((size,1))).sum(1).clip(max=len(levels[k])-1)
    x[k]=levels[k][sel];inp[k]=code(k,x[k])
   z=pd.DataFrame(x);z[target]=lr.classes_[0]
   for i in range(6):
    for bill in ([True,False] if not i else [False,True]):
     col=(bills if bill else pays)[i]
     if col not in c:z[col]=models[i==0,bill].draw(z,i)
   ok=(match(z).sum(1)==1)&~violations(z,meta['rules']) if kind==2 else (z.PAY_AMT2/z.LIMIT_BAL).between(lo,hi).values
   chunks.append(z.loc[ok,list(t)]);kept+=ok.sum()
   if kept>=(1 if kind==2 else 2)*n:break
  if kind==2:
   assert kept>=n
   y=pd.concat(chunks,ignore_index=True).sample(n,random_state=s)
  else:
   assert kept>=2*n
   pool=pd.concat(chunks,ignore_index=True)
   weights=softmax(-np.minimum(np.abs(pool.BILL_AMT1.values/pool.LIMIT_BAL.values-mid)/(b0-a0),5))
   y=pool.iloc[rng.choice(len(pool),n,replace=False,p=weights)]
  return y.assign(uid=u),dict(uid=u,support=len(ix),raw=raw,eligible=int(kept),rows=n,conditions=c,parents=pa)
if K==2:
 parts_out=[];logs=[]
 for j,c in enumerate(excluded):
  n=10000//len(excluded)+int(j<10000%len(excluded))
  ix=np.flatnonzero(t[list(c)].eq(pd.Series(c)).sum(axis=1)==2)
  z,log=make(2,'T2_'+str(j+1),n,c,ix,None)
  assert match(z)[:,j].all()
  parts_out.append(z);logs.append(log)
 x=pd.concat(parts_out).sample(frac=1,random_state=s).reset_index(drop=True);x.pop('uid')
 pr=lr.predict_proba(enc.transform(disc(x).drop(columns=target)))[:,1]
 x[target]=lr.classes_[(rng.random(len(x))<pr).astype(int)]
 assert len(x)==10000 and (match(x).sum(1)==1).all() and not violations(x,meta['rules']).any() and not x.isna().any().any()
 save(p/'plans.json',logs);x.to_csv(p/'generated.csv',index=False)
 print(m,s,len(x),len(x.drop_duplicates()),flush=True)
else:

 if m=='default':
  groups=[{'AGE':[50,57]}]
 else:
  groups=[{'workclass':v} for v in ['Private','Self-emp-not-inc']] if m=='adult' else [{'Informational':i} for i in [0,1]]
 frames=[];log=[]
 for i,c in enumerate(groups):
  if m=='default':ix=np.argsort(-t.AGE.to_numpy(),kind='stable')[:300]
  else:ix=np.flatnonzero(mask(t,c)&(t[axis]>cut-(4 if shop else 10)))
  z,info=make(3,'T3_'+str(i+1),10000//len(groups),c,ix,{'range':[cut+1,cut+8]})
  if m!='default':assert mask(z,c).all()
  frames.append(z);log.append(info)
 x=pd.concat(frames).sample(frac=1,random_state=s).reset_index(drop=True);x.pop('uid')
 pr=lr.predict_proba(enc.transform(disc(x).drop(columns=target)))[:,1]
 x[target]=lr.classes_[(rng.random(len(x))<pr).astype(int)]
 assert len(x)==10000 and x[axis].between(cut+1,cut+8).all() and not x.isna().any().any() and not violations(x,meta['rules']).any()
 x.to_csv(p/'generated.csv',index=False);save(p/'plans.json',dict(hash=digest(t),plans=log))
 print(m,s,len(x),x[target].value_counts().to_dict(),flush=True)
finish()
