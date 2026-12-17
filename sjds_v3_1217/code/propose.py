from pairs import *
import os,requests,hashlib
from v3.discover import validate,work,dump
from paths import openrouter_key
token=openrouter_key()
graph=context()
task="""Design novel yet plausible subpopulations for this dataset. Earlier attempts failed because triples were common or pair counts below 50. Choose 220 distinct triples of IDs. Each ID stands for one column/value. Graph rows are id: [column/value, support, {neighborID: pair support}]. Select three different columns where ALL THREE pairs have edges, ideally all counts close to 50, so the triple might be absent. Favor unexpected combinations of occupational, educational, demographic and work intensity attributes or conflicting repayment histories with different credit limits or payments. Look for strong negative pair associations relative to independent counts. Vary values and columns, use broad coverage. No target. Only compact JSON {"triples":[[id,id,id],...]}. Use integer IDs. No text."""
bank=[];feedback=[]
for step in range(3):
 prefix=work/f'graph{step}'
 req=dict(model='openai/gpt-4.1-mini',temperature=.4,max_tokens=4200,response_format={'type':'json_object'},messages=[dict(role='system',content=task),dict(role='user',content=json.dumps(dict(dataset=name,rows=len(t),graph=graph,feedback=feedback),separators=(',',':')))])
 path=prefix.with_suffix('.response.json');q=prefix.with_suffix('.request.json')
 if q.exists():assert json.loads(q.read_text())==req
 else:dump(q,req)
 if not path.exists():
  assert sum(json.load(open(f))['usage']['cost'] for f in Path('final').rglob('*.response.json'))<.8
  r=requests.post('https://openrouter.ai/api/v1/chat/completions',headers={'Authorization':'Bearer '+token},json=req,timeout=180)
  r.raise_for_status();path.write_bytes(r.content)
 choice=json.loads(path.read_bytes())['choices'][0]
 items=json.loads(choice['message']['content'])['triples'] if choice['finish_reason']=='stop' else []
 audit=[]
 for i,ids in enumerate(items):
  try:
   assert len(ids)==3
   c=dict(nodes[j] for j in ids if j in graph)
   stats=validate(2,dict(conditions=c))
   assert max(M.loc[a,b] for a,b in it.combinations(c,2))<=.35,'NMI'
   assert all(sum(a['conditions'].get(j)==v for j,v in c.items())<2 for a in bank),'similar'
   bank.append(dict(conditions=c,stats=stats,origin='LLM',uid=f'graph{step}_{i}',response=path.name,index=i,sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
  except (AssertionError,ValueError,TypeError,KeyError) as ex:audit.append([ids,str(ex) or 'invalid columns'])
 dump(prefix.with_suffix('.audit.json'),audit)
 dump(work/'graph_bank.json',bank)
 print(name,step,len(items),len(bank),flush=True)
 if len(bank)>=3:
  dump(work/'T2_accepted.json',bank[:3]);break
 feedback=dict(avoid=[a['conditions'] for a in bank],errors=audit[:16],instruction='Explore DIFFERENT triangles, vary anchors and check all three pair counts.')
