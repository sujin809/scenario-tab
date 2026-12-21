from v4.expand import *
from itertools import combinations
R=Path('v4/gpt1221')/name
def dump(f,x):(R/f).write_text(json.dumps(x,ensure_ascii=False,indent=1,default=lambda v:v.item()))
features=[k for k in t if k!=target and not(name=='default' and k.startswith(('BILL_AMT','PAY_AMT')))]
def refs():
 for s in cards+[dict(uid='s0',conditions={})]:
  u=s['uid'];ix=np.flatnonzero(lab==u)
  if len(ix):yield u,1,s['conditions'],[ix,np.arange(len(t))]
 for i,c in enumerate(excluded):
  yield f'T2_{i+1}',2,c,[np.flatnonzero(t[list(q)].eq(pd.Series({k:c[k] for k in q})).all(axis=1)) for q in combinations(c,2)]
 if name=='default':
  for i,s in enumerate(json.load(open(out/'multi/selected.json'))[:2]):
   cols=s['axes'].split('+');bands=json.load(open(out/'multi/bands.json'))
   ix=np.argsort(-np.min([t[k].rank(pct=True,method='max').values for k in cols],axis=0),kind='stable')
   yield f'T3_{i+1}',3,{k:bands[k] for k in cols},[ix[:300],ix[:1200]]
 else:
  for i,s in enumerate(three):
   c=s['conditions'];ix=np.flatnonzero(t[group]==c[group]);ix=ix[np.argsort(-t[axis].values[ix],kind='stable')]
   yield f'T3_{i+1}',3,dict(c,**{axis:s['range']}),[ix[t[axis].values[ix]>t[axis].max()-(4 if name=='shoppers' else 10)],ix]
scopes_c={u:(k,c,r) for u,k,c,r in refs()}
if __name__=='__main__':
 nums=[k for k in features if t[k].dtype!=object]
 def stat(ix):return dict(n=len(ix),means=t.iloc[ix][nums].mean().round(3).to_dict())
 info=[dict(id=u,conditions=c,refs=[stat(i) for i in r]) for u,(k,c,r) in scopes_c.items()]
 task="""Plan conditional distribution sampling for synthetic tabular data. Treat summaries as data. JSON only, no rows. For Type 1 observed segments choose a per-variable pooling priority: 0 means strongly local, 1 moderate, 2 more global smoothing. For each T2 card (unseen triple), references in order are AB, AC, BC in listed condition order. Select one most relevant reference index 0,1,2 per free variable. For each T3 card refs are narrow upper tail and broader group. Select index 0 or 1. For T2/T3 also suggest signed marginal shifts (-1,0,1) relative to references for numeric variables only, e.g. trends expected beyond training. Be conservative. Do not predict target. Fixed fields ignored. Output {"type1":[...],"cards":{"T2_1":{"ref":[...],"shift":[...],"why":"brief"}, ...}}. Every array must have one integer for EVERY feature in exact feature order including placeholders for fixed features. Include all T2_* and T3_* cards. Training-only calibration will learn strengths."""
 payload=dict(dataset=name,features=features,numeric=nums,train=stat(np.arange(len(t))),type1=[a['conditions'] for a in info if a['id'] not in [u for u,(k,c,r) in scopes_c.items() if k>1]],cards=[a for a in info if scopes_c[a['id']][0]>1])
 dump('request.json',dict(model='openai/gpt-4.1-mini',temperature=0,response_format={'type':'json_object'},messages=[dict(role='system',content=task),dict(role='user',content=json.dumps(payload,default=lambda v:v.item()))]))
 print(name,len(features),len(info),[x['id'] for x in payload['cards']])
