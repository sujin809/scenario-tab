from pairs import *
import os,requests,hashlib
from v3.discover import validate,work,dump
from paths import openrouter_key
token=openrouter_key()
graph=context()
task="""You are a domain expert designing hypothetical rare populations. Select PAIRS of different attributes that have unexpectedly low cooccurrence despite large supports, then choose several specific third values for EACH pair. Each row ID in graph means [attribute/value, support, {other ID:pair count}]. Pick pairs A,B linked in this graph. For each propose 6-12 C IDs linked to both, or likely to have >=50 observations each with A and B. Each (A,B,C) must be meaningful and potentially absent. You choose all three values. Return JSON {"families":[[A,B,[C1,C2,...]],...]} using integer IDs only. Aim for 65 diverse families. Avoid repeating pairs. """ 
if name=='default':
 task+="Prior attempts failed by repeating payment amounts. For A,B use ONLY contrasting paid in full vs 2 months delay repayment statuses across ALL different months in BOTH temporal directions. For C choose ONLY LIMIT_BAL IDs 0 through 24. Include many different low and middle credit limits for every pair, prioritize supports over 800. Propose 15-20 credit limits per pair. No payment amounts."
else:
 task+="Prior attempts failed by repeating hours as third choices. As A,B pick diverse occupation or education or relationship AND specific work hours, include long hours, 45, 50 and short hours. For C select only non-numeric demographic and education, occupation, race, workclass or relationship IDs. Try 12-18 diverse common C choices for each pair including large supports."
bank=json.load(open(work/'family_bank.json'))
feedback=[]
for step in range(1):
 prefix=work/f'conditional{step}'
 req=dict(model='openai/gpt-4.1-mini',temperature=.4,max_tokens=4200,response_format={'type':'json_object'},messages=[dict(role='system',content=task),dict(role='user',content=json.dumps(dict(dataset=name,rows=len(t),graph=graph,feedback=feedback),separators=(',',':')))])
 path=prefix.with_suffix('.response.json');q=prefix.with_suffix('.request.json')
 if q.exists():assert json.loads(q.read_text())==req
 else:dump(q,req)
 if not path.exists():
  assert sum(json.load(open(f))['usage']['cost'] for f in Path('final').rglob('*.response.json'))<.8
  r=requests.post('https://openrouter.ai/api/v1/chat/completions',headers={'Authorization':'Bearer '+token},json=req,timeout=180)
  r.raise_for_status();path.write_bytes(r.content)
 choice=json.loads(path.read_bytes())['choices'][0]
 items=json.loads(choice['message']['content'])['families'] if choice['finish_reason']=='stop' else []
 audit=[]
 for i,row in enumerate(items):
  if len(row)==1:row=row[0]
  a,b,options=row
  for j,third in enumerate(options):
   ids=[a,b,third]
   try:
    assert len(ids)==3
    c=dict(nodes[j] for j in ids if j in graph)
    assert len(c)==3,'invalid columns'
    assert all(counts[x,y]>=50 for x,y in it.combinations(ids,2)),'pair below 50'
    assert not (arr[a]*arr[b]*arr[third]).any(),'observed'
    stats=validate(2,dict(conditions=c))
    assert max(M.loc[a,b] for a,b in it.combinations(c,2))<=.35,'NMI'
    assert all(sum(a['conditions'].get(j)==v for j,v in c.items())<2 for a in bank),'similar'
    bank.append(dict(conditions=c,stats=stats,origin='LLM',uid=f'conditional{step}_{i}_{j}',option=j,response=path.name,index=i,sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
   except (AssertionError,ValueError,TypeError,KeyError) as ex:audit.append([ids,str(ex) or 'invalid columns'])
 dump(prefix.with_suffix('.audit.json'),audit)
 dump(work/'conditional_bank.json',bank)
 print(name,step,len(items),len(bank),flush=True)
 if len(bank)>=3:
  dump(work/'T2_accepted.json',bank[:3]);break
 feedback=dict(avoid=[a['conditions'] for a in bank],errors=audit[:16],instruction='Explore DIFFERENT triangles, vary anchors and check all three pair counts.')
