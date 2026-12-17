import v3.run as run
run.configure()
from v3.run import pilot
from v3.extend import *
# Select 3 disjoint pseudo-missing cells on same triples using train counts only.
cs=[];held=np.zeros(len(t),bool)
for card in cards:
 keys=list(card)
 for vals,n in t.value_counts(keys).items():
  if n<100:break
  c=dict(zip(keys,vals));hit=(t[keys]==pd.Series(c)).all(axis=1).values
  if (held&hit).any():continue
  x=t[~(held|hit)]
  if min((x[list(q)]==pd.Series({j:c[j] for j in q})).all(axis=1).sum() for q in it.combinations(keys,2))<50:continue
  cs.append(c);held|=hit;break
print(cs,held.sum(),flush=True)
train=t[~held].reset_index(drop=True)
acc=json.load(open('v3/cards/scenarios.json')) if name=='adult' else S.gate1(json.load(open('v3/cards/responses.json')),train,column_types(train),meta,1)[0]
for s in acc:s['n']=int(S.match(train,s['conditions']).sum())
lab,ss=S.partition(train,acc)
bins=Discretizer(train,column_types(train))
def loss(a,b,c):
 x,y=[bins(u).drop(columns=list(c)) for u in [a,b]]
 def tv(p,q):
  return p.value_counts(normalize=True).subtract(q.value_counts(normalize=True),fill_value=0).abs().sum()/2
 return np.mean([tv(x[i],y[i]) for i in x]),np.mean([tv(x[list(q)],y[list(q)]) for q in it.combinations(x,2)])
rows=[]
for mode in ['v1','v3','noLLM']:
 ms,_=two(train,cs,lab,mode)
 for s in seeds:
  fake=two_draw(ms,cs,s,P.allocate(np.ones(len(cs)),10000))
  for j,c in enumerate(cs):
   a,b=[x[(x[list(c)]==pd.Series(c)).all(axis=1)] for x in [fake,t]]
   assert not (train[list(c)]==pd.Series(c)).all(axis=1).any()
   u,v=loss(a,b,c)
   rows.append(dict(method=mode,seed=s,card=j,conditions=json.dumps(c,default=str),n=len(b),marginal=u,pair=v))
 pd.DataFrame(rows).to_csv(out/'hold.csv',index=False);print(mode,flush=True)
