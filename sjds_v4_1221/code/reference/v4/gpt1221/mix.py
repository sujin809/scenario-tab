from v4.gpt1221.plan import *
audit=[]
def folds(u):
 kind,c,refs=scopes_c[u]
 if kind==2:
  a,b,h=list(c);v=t.iloc[refs[0]][h].value_counts()
  for val in v[v>=3].head(3).index:
   cond={**c,h:val};z=t[list(c)].eq(pd.Series(cond));test=np.flatnonzero(z.all(axis=1))
   r=[np.flatnonzero(z[list(q)].all(axis=1)&~z.all(axis=1)) for q in combinations(c,2)]
   if min(map(len,r))>=3:yield test,r
 else:
  ix=refs[0].copy()
  if kind==1:np.random.default_rng(1214).shuffle(ix)
  for part in np.array_split(ix,5)[:3]:
   yield part,[np.setdiff1d(v,part) for v in refs]
F={u:list(folds(u)) for u in scopes_c}
def mixfit(u,k,pa,rep,fit,predict):
 kind,c,refs=scopes_c[u];states,levels,values,inputs,sizes,code=rep
 key=plan['cards'].get(u,{})
 pref=key.get('ref',{}).get(k,0);direction=key.get('shift',{}).get(k,0)
 if kind==1:
  cap=[.05,.15,.3][plan['type1'][k]]
  if k in c:cap=0
  weights=np.array([[1-v,v] for v in (0,cap/2,cap)])
 else:
  base=np.array(list(map(len,refs)),float);base/=base.sum()
  if kind==3:base=np.array([.85,.15])
  weights=np.array([base*(1-a)+a*np.eye(len(refs))[pref] for a in [.15,.45,.75]])
 tilt=np.linspace(-1,1,len(levels[k]))*direction
 grid=[(w,lam) for w in weights for lam in ([0,.15,.35] if direction else [0])]
 loss=np.zeros(len(grid))
 def combine(ps,w,lam):
  p=sum(a*b for a,b in zip(ps,w))*np.exp(lam*tilt)
  return p/p.sum(axis=1,keepdims=True)
 for test,sub in F[u]:
  inp={j:inputs[j][test] for j in pa}
  ps=[predict(fit(k,pa,i,rep),pa,inp,sizes,len(test)) for i in sub]
  for j,(w,l) in enumerate(grid):
   p=combine(ps,w,l)
   loss[j]-=np.log(p[np.arange(len(test)),states[k][test]]+1e-8).mean()
 w,l=grid[int(loss.argmin())] if F[u] else grid[len(grid)//2]
 audit.append(dict(uid=u,feature=k,folds=len(F[u]),weights=w.tolist(),tilt=l*direction))
 tables=[fit(k,pa,i,rep) for i in refs]
 def draw(inp,n):
  return combine([predict(tb,pa,inp,sizes,n) for tb in tables],w,l)
 return draw
def finish():dump('calibration.json',audit)
