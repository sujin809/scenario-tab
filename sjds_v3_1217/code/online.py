import os,sys,json,itertools,hashlib
from pathlib import Path
from v3 import discover as d
from v3.core import *
from paths import openrouter_key
os.environ['OPENROUTER_API_KEY']=openrouter_key()
base=d.profile
p=base()
types=column_types(t)
M=matrix(disc(t))
def graph():
 values=[]
 for c,x in p['columns'].items():
  if c not in (axis,target):
   values.extend((c,v) for v,n in x['frequent'] if n<=.55*len(t))
 edges={}
 indicators=[t[c].eq(v).to_numpy() for c,v in values]
 for i,j in it.combinations(range(len(values)),2):
  a,b=values[i][0],values[j][0]
  if a==b or M.loc[a,b]>.35 or types[a]==types[b]=='num':continue
  n=int((indicators[i]&indicators[j]).sum())
  if 50<=n<=350:edges.setdefault(i,[]).append([j,n])
 return dict(nodes=dict(enumerate(values)),links=edges)
p['positive_target']=str(pos)
p['boundary_levels']={c:t[t[axis]>high-18][c].value_counts().head(5).to_dict() for c in cols if types[c]=='cat' and c!=target}
p['cores']=[c for c in cols if types[c]=='num' and c!=axis and len(np.unique(t[c].quantile([.25,.5,.75])))>=2]
d.instructions[3]+=' Choose core from cores. Use exact frequent categorical values with boundary_levels counts above 300. Prefer an interpretable financial or labor measure. Avoid missing values.'
d.instructions[3]+=f' REQUIRED: axis must equal "{axis}", range MUST be exactly [{high-7},{high}] for BOTH cards. This is FUTURE extrapolation beyond {high-8}.'
d.instructions[2]+=' Use pair_graph: nodes are column/value labels, links map smaller ID to [larger ID, pair count] edges for counts 50..350. Find triangles with three edges, prioritize counts 50-95 and moderate individual supports (500-4000). Prefer pairs with conflicting associations. Return exact column/value conditions, no IDs. Keep reasons under 6 words. Avoid repeating two exact conditions across proposals.'
validate=d.validate
def check(k,s):
 stats=validate(k,s)
 if k==2:
  assert max(M.loc[a,b] for a,b in it.combinations(s['conditions'],2))<=.35,'high NMI'
 if k==3:assert s['core'] in p['cores'],'degenerate core'
 return stats
d.validate=check
for k in map(int,sys.argv[2:]):
 profile=dict(p)
 if k==2:profile['pair_graph']=graph()
 d.profile=lambda:profile
 print(name,k,len(json.dumps(profile)),flush=True)
 d.run(k,True)
