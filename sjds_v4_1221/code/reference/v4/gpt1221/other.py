"""S8 cross-domain adaptation: fixed scenario cards, grouped conditional states, rate/level interpolation."""
from v4.expand import *
from sklearn.preprocessing import OneHotEncoder
from sklearn.linear_model import LogisticRegression
from itertools import combinations
from sklearn.metrics import normalized_mutual_info_score
from v4.gpt1221.mix import mixfit,finish,R
P=R
assert name in ['adult','shoppers']
shop=name=='shoppers'
rng=np.random.default_rng(1214)
if not shop:
 parents={'sex':[],'race':['sex'],'native-country':['race'],'age':['sex','race'],'education':['age','native-country','sex'],'marital-status':['age','sex','education'],'relationship':['marital-status','sex','age'],'workclass':['education','age','sex'],'occupation':['workclass','education','sex','age'],'hours-per-week':['occupation','workclass','sex','age'],'capital-gain':['education','hours-per-week','age','occupation'],'capital-loss':['capital-gain','education','age','hours-per-week']}
 ratio={}
else:
 parents={'Month':[],'SpecialDay':['Month'],'Weekend':['Month','SpecialDay'],'VisitorType':['Month','Weekend'],'OperatingSystems':['VisitorType'],'Browser':['OperatingSystems','VisitorType'],'Region':['OperatingSystems','Browser'],'TrafficType':['Month','VisitorType','Browser'],'Informational':['VisitorType','Month'],'Administrative':['Informational','VisitorType','Month'],'ProductRelated':['Administrative','Informational','VisitorType','Month'],'Informational_Duration':['Informational','ProductRelated'],'Administrative_Duration':['Administrative','Informational','ProductRelated'],'ProductRelated_Duration':['ProductRelated','Administrative_Duration','VisitorType'],'ExitRates':['ProductRelated','ProductRelated_Duration','Administrative'],'BounceRates':['ExitRates','ProductRelated','VisitorType'],'PageValues':['ExitRates','ProductRelated_Duration','Month','VisitorType']}
 ratio={k:k.split('_')[0] for k in parents if k.endswith('_Duration')}
assert set(parents)==set(t)-{target}
disc=dataset.disc;tr=disc(t)
enc=OneHotEncoder(handle_unknown='ignore')
lr=LogisticRegression(max_iter=600,solver='liblinear',random_state=0).fit(enc.fit_transform(tr.drop(columns=target)),t[target])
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
rep=states,levels,values,inputs,sizes,code
alloc=json.loads((out/'run.json').read_text())['allocation']
def scopes():
 for u,n in alloc.items():
  if n:yield 1,u,n,{},np.flatnonzero(lab==u),None
 for j,(c,n) in enumerate(zip(excluded,allocate(np.ones(len(excluded)),10000))):
  count=t[list(c)].eq(pd.Series(c)).sum(axis=1)
  assert count.max()==2
  yield 2,f'T2_{j+1}',n,c,np.flatnonzero(count==2),None
 for j,s in enumerate(three):
  c=s['conditions'];mask=t[group].eq(c[group])
  ix=np.flatnonzero(mask&(t[axis]>t[axis].max()-(4 if shop else 10)))
  yield 3,f'T3_{j+1}',5000,c,ix,s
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
  elif kind==2:ok=(match(z).sum(1)==1)&~violations(z,dataset.rules)
  else:ok=valid(z)
  chunks.append(z[ok]);kept+=ok.sum()
  if kept>=n:break
 assert kept>=n,(u,n,kept)
 y=pd.concat(chunks,ignore_index=True).sample(n,random_state=1214)
 print(u,len(ix),raw,n,flush=True)
 return y.assign(uid=u),dict(uid=u,kind=kind,support=len(ix),raw=raw,eligible=int(kept),rows=int(n),conditions=c,parents=pa)
frames={1:[],2:[],3:[]};log=[]
for args in scopes():
 y,r=make(*args);frames[args[0]].append(y);log.append(r)
(P/'plans.json').write_text(json.dumps(log,indent=2))
for k,parts in frames.items():
 x=pd.concat(parts).sample(frac=1,random_state=1214).reset_index(drop=True);ids=x.pop('uid')
 p=lr.predict_proba(enc.transform(disc(x).drop(columns=target)))[:,1]
 if k!=1 or shop:x[target]=lr.classes_[(rng.random(len(x))<p).astype(int)]
 assert len(x)==10000 and not x.isna().any().any() and not violations(x,dataset.rules).any()
 assert (match(x).sum(1)==int(k==2)).all()
 if k==1:assert np.array_equal(ids,dataset.labels(x,cards))
 if k==3:assert x[axis].gt(t[axis].max()).all()
 for col in t:
  if t[col].dtype==object:assert x[col].isin(t[col]).all()
  elif not (k==3 and col==axis):assert x[col].between(t[col].min(),t[col].max()).all()
 x.to_csv(P/f'C_T{k}_1214.csv',index=False)
 ids.to_frame().to_csv(P/f'T{k}_trace.csv',index=False)
 print(k,len(x.drop_duplicates()),x[target].value_counts().to_dict())

finish()
