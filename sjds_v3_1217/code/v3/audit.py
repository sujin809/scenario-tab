import v3.run as run
run.configure()
from v3.run import *
from collections import Counter
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
hist=__import__('paths').SCENARIO_TAB/'responses/1215'/f'type1_{name}_gpt41mini.json'
r=json.load(open(hist))
meta1=json.load(open(pilot/'v3_labels.json'))
for x in meta1['scenarios']:
 rnd=int(x['uid'].split('_')[0][1:])
 raw=json.loads(r['responses'][rnd]['answer'])['scenarios']
 i=next(i for i,y in enumerate(raw) if y['id']==x['id'])
 assert raw[i]['name']==x['name']
 x.update(response=rnd,index=i,model=r['responses'][rnd]['model'])
write('T1_sources.json',dict(path=str(hist),sha256=sha(hist),**meta1))
usage=[];proposals=[]
for path in sorted(root.rglob('*.response.json')):
 d=json.load(open(path));q=path.with_name(path.name.replace('response','request'))
 usage.append(dict(file=str(path.relative_to(root)),request_hash=sha(q),response_hash=sha(path),id=d['id'],model=d['model'],created=d['created'],cost=d['usage']['cost'],tokens=d['usage']['total_tokens']))
 if path.name.startswith('T3'):continue
 response=json.loads(d['choices'][0]['message']['content'])
 if 'scenarios' in response:
  candidates=[x['conditions'] for x in response['scenarios']]
 else:
  graph=json.loads(json.load(open(q))['messages'][1]['content'])['graph']
  def decode(ids):return dict(graph[str(j)][0] for j in ids if str(j) in graph)
  candidates=[]
  if 'triples' in response:candidates=list(map(decode,response['triples']))
  for i,row in enumerate(response.get('families',[])):
   if len(row)==1:row=row[0]
   a,b,values=row
   for j,c in enumerate(values):
    cond=decode([a,b,c]);candidates.append(cond)
    for card in two_cards:
     if path.name==card['response'] and i==card['index'] and j==card['option']:assert cond==card['conditions']
 for card in two_cards:
  if path.name==card['response']:
   assert sha(path)==card['sha256']
   if 'option' not in card:assert candidates[card['index']]==card['conditions']
 proposals.extend(json.dumps(c,sort_keys=True) for c in candidates)
for card in three:
 path=root/card['response']
 assert sha(path)==card['sha256']
 raw=json.loads(json.load(open(path))['choices'][0]['message']['content'])['scenarios'][card['index']]
 assert all(card[k]==v for k,v in raw.items())
for s in seeds:
 tables=[]
 for k in [1,2,3]:
  x=read('v3',k,s);tables.append(x)
  assert len(x)==10000 and not violations(x,rules).any()
  assert (mask(x).sum(1)==(k==2)).all() and (x[axis].gt(high-8)==(k==3)).all()
  ids=pd.read_csv(out/f'v3_T{k}_{s}.trace.csv').uid
  expect=labels(x,ss) if k==1 else np.array([c['uid'] for c in two_cards])[mask(x).argmax(1)] if k==2 else x[group].map(dict(zip(groups,[c['uid'] for c in three])))
  assert (ids==expect).all()
 mix=pd.read_csv(out/f'mixed_{s}.csv').astype(t.dtypes)
 trace=pd.read_csv(out/f'mixed_{s}.trace.csv')
 assert trace.kind.value_counts().to_dict()=={1:9800,2:100,3:100}
 for k,x in enumerate(tables,1):
  rows=trace[trace.kind==k]
  assert x.iloc[rows.row_id-1].reset_index(drop=True).equals(mix.loc[rows.index].reset_index(drop=True))
for path in out.glob('prob_*.jsonl'):
 lines=list(map(json.loads,path.read_text().splitlines()))
 assert len(lines)==8
 for x in lines:
  assert np.isclose(sum(x['after']),1)
  if path.name.endswith('_0.jsonl'):assert x['after']==x['base']
summary=dict(run_id='sjds_v3_'+name,dataset=name,train_hash=hashlib.sha256(t.to_csv(index=False).encode()).hexdigest(),split=[len(t),len(e),len(h)],target=target,axis=axis,core=core,groups=groups,external_n=[int(h[group].eq(g).sum()) for g in groups],calls=len(usage),cost=sum(d['cost'] for d in usage),proposed=len(proposals),distinct=len(set(proposals)),registered=len(cards),distinct_columns=len({tuple(sorted(c)) for c in cards}),observed_test=mask(e).sum(0).tolist(),v2_overlap=[c in design['type2'] for c in cards],verified_rows=200000)
write('manifest.json',summary);pd.DataFrame(usage).to_csv(root/'requests.csv',index=False)
print(summary)
