from v4.gpt1221.profile import *
raw=json.loads((R/'answer.json').read_text())
req=json.loads((R/'request.json').read_text())
assert json.loads((R/'receipt.json').read_text())['model']==req['model']=='openai/gpt-4.1-mini'
inp=json.loads(req['messages'][1]['content'])
assert features==inp['features'] and inp['train']['n']==len(t)
def parse(a,allowed):
 assert len(a)==len(features) and all(type(i)==int and i in allowed for i in a)
 return dict(zip(features,a,strict=True))
plan=dict(type1=parse(raw['type1'],range(3)),cards={},source=req['model'])
assert set(raw['cards'])=={u for u,(k,c,r) in scopes_c.items() if k>1}
for u,v in raw['cards'].items():
 k,c,r=scopes_c[u]
 shifts=parse(v['shift'],[-1,0,1])
 plan['cards'][u]=dict(ref=parse(v['ref'],range(len(r))),shift={f:x for f,x in shifts.items() if f in inp['numeric'] and f not in c and x},why=v['why'])
dump('plan.json',plan)
