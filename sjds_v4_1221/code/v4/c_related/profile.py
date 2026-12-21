from v4.ood_xgb.common import *
R=Path(__file__).parent
def setup(m,s,k):
 meta,_,t,_,_,_,card=get(m,s,k)
 axis,target,_,cut=spec[m]
 p=R/m/str(s)/str(k);p.mkdir(exist_ok=True,parents=True)
 assert digest(t)==read(R.parent/'y_weight'/m/str(s)/str(k)/'info.json')['train_hash']
 fs=[a for a in t if a!=target and not(m=='default' and a.startswith(('BILL_AMT','PAY_AMT')))]
 nums=[a for a in fs if t[a].dtype!=object]
 def stat(ix):
  assert len(ix)>=20
  return dict(n=len(ix),means=t.iloc[ix][nums].mean().round(3).to_dict())
 if k==2:
  groups=[card];refs=[[np.flatnonzero(mask(t,{f:card[f] for f in q})) for q in it.combinations(card,2)]]
 elif m=='default':
  groups=[{'AGE':[50,57]}];ix=np.argsort(-t.AGE.to_numpy(),kind='stable');refs=[[ix[:300],ix[:1200]]]
 else:
  groups=[{'workclass':v} for v in ['Private','Self-emp-not-inc']] if m=='adult' else [{'Informational':i} for i in [0,1]]
  refs=[[np.flatnonzero(mask(t,c)&(t[axis]>cut-(4 if m=='shoppers' else 10))),np.flatnonzero(mask(t,c))] for c in groups]
  groups=[dict(c,**{axis:[cut+1,cut+8]}) for c in groups]
 scopes={f'T{k}_{i+1}':(k,c,r) for i,(c,r) in enumerate(zip(groups,refs))}
 payload=dict(dataset=m,features=fs,numeric=nums,train=stat(np.arange(len(t))),type1=[],cards=[dict(id=u,conditions=c,refs=[stat(ix) for ix in r]) for u,(_,c,r) in scopes.items()])
 req=read(R/'template.json')
 req['messages'][1]['content']=json.dumps(payload,default=lambda a:a.item())
 assert len(req['messages'])==2
 return p,t,scopes,req
