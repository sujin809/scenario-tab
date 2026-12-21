from v4.ood_xgb.common import *
root=Path(__file__).parent
seed=1214
bands={'adult':{'age':(45,65,1),'hours-per-week':(40,60,1),'capital-gain':(3000,15000,1)},'default':{'AGE':(42,60,1),'LIMIT_BAL':(200000,500000,10000),'BILL_AMT1':(70000,350000,1)},'shoppers':{'Administrative':(3,12,1),'ProductRelated':(40,150,1),'ProductRelated_Duration':(1500,6000,0)}}
def splitdata(m):
 meta,d=data(m);lo=pd.Series({k:v[0] for k,v in bands[m].items()});cols=list(lo.index)
 mask0=d[cols].le(lo).all(axis=1);inside=d[mask0];t,e=split(inside,round(.8*len(inside)),seed)
 groups={}
 for k in [1,2,3]:
  ok=np.ones(len(d),bool)
  for j,(v,(a,b,_)) in enumerate(bands[m].items()):
   ok&=d[v].between(a,b,inclusive='right').values if j<k else d[v].le(a).values
  groups[k]=d[ok].reset_index(drop=True)
  assert not (mask0&ok).any()
 return meta,t.reset_index(drop=True),e.reset_index(drop=True),groups
def reference(t,axes):
 ranks=t[axes].rank(pct=True,method='average').values
 idx=np.lexsort((np.random.default_rng(seed).random(len(t)),-ranks.mean(1),-ranks.min(1)))
 return [idx[:300],idx[:1200]]
def fields(t,m):
 return [v for v in t if v!=spec[m][1] and not (m=='default' and v.startswith(('PAY_AMT','BILL_AMT')))]
if __name__=='__main__':
 for m in bands:
  meta,t,e,groups=splitdata(m);features=fields(t,m);nums=[v for v in features if t[v].dtype!=object]
  def stat(z):return dict(n=len(z),means=z[nums].mean().round(3).to_dict())
  cards=[]
  for k in groups:
   axes=list(bands[m])[:k];refs=reference(t,axes)
   cards.append(dict(id=f'T3_{k}',conditions={v:list(bands[m][v][:2]) for v in axes},refs=[stat(t.iloc[i]) for i in refs]))
  print(m,len(t),len(e),[len(v) for v in groups.values()],t[list(bands[m])].max().to_dict(),meta['rules'])
  payload=dict(dataset=m,features=features,numeric=nums,train=stat(t),type1=[],cards=cards)
  task="""Design Method C reference choices for three synthetic Type 3 extrapolation scenarios. Only aggregate summaries. Each card fixes the axes in conditions, (lower,upper]. Select per remaining feature which reference is more informative: 0 for narrow upper tail, 1 for broader upper tail. For free numeric features suggest conservative marginal shifts beyond the training boundary (-1 lower, 0 no change, 1 higher). Avoid unsupported shifts. Output JSON only {"cards":{"T3_1":{"ref":[...],"shift":[...],"why":"brief"},"T3_2":{...},"T3_3":{...}}}. Both arrays must contain one integer for EVERY feature in the given feature order, including zero placeholders for fixed features. No predictions or individual rows. Statistical calibration determines strengths."""
  save(root/m/'request.json',dict(model='openai/gpt-4.1-mini',temperature=0,response_format={'type':'json_object'},messages=[dict(role='system',content=task),dict(role='user',content=json.dumps(payload))]))
