from v4.graph_generate import *
from v4.gpt1221.mix import mixfit,features as features_c
def synthesizer(u,kind,c,refs,pa):
 rep=scaled if kind==3 else std
 states,levels,values,inputs,sizes,code=rep
 fixed=c if kind>1 else {}
 tables={};grids={}
 for k in order:
  if k in fixed:continue
  keys=pa[k];ix=refs[edits[u]['refs'][family(k)]] if kind==2 else next(iter(refs.values()))
  tables[k]=mixfit(u,k,keys,rep,fit_cpt,predict) if k in features_c else fit_cpt(k,keys,ix,rep)
  if money(k):
   grids[k]={}
   for j in np.unique(states[k][ix]):
    use=ix[states[k][ix]==j]
    if len(use)<10:use=np.flatnonzero(states[k]==j)
    grids[k][j]=np.quantile(values[k][use],np.linspace(0,1,13))
 def generate(n):
  x={};inp={}
  if kind==2:
   for k,v in c.items():x[k]=np.full(n,v);inp[k]=code(k,x[k])
  if kind==3:
   a,b=list(c);near=t.iloc[refs['tail']]
   rho=float(2*np.sin(np.pi*spearmanr(near[a],near[b]).statistic/6))
   z=ndtr(rng.multivariate_normal([0.,0.],[[1,rho],[rho,1]],size=n))
   for j,k in enumerate(c):
    lo,hi=c[k];step=10000 if k=='LIMIT_BAL' else 1
    x[k]=(lo+step*np.floor(z[:,j]*((hi-lo)//step+1))).astype(int)
   for k in c:inp[k]=code(k,x[k]/x['LIMIT_BAL'] if money(k) else x[k])
  for k in order:
   if k in fixed:continue
   pr=tables[k](inp,n) if k in features_c else predict(tables[k],pa[k],inp,sizes,n)
   sel=(pr.cumsum(1)<rng.random((n,1))).sum(1).clip(max=len(levels[k])-1)
   if money(k):
    r=np.empty(n)
    for j in np.unique(sel):
     h=sel==j;r[h]=np.interp(rng.random(h.sum())*12,np.arange(13),grids[k][j])
    if kind==3:r=r*x['LIMIT_BAL']
    x[k]=np.rint(r).astype(int)
   else:x[k]=levels[k][sel]
   inp[k]=code(k,x[k]/x['LIMIT_BAL'] if kind==3 and money(k) else x[k])
  return pd.DataFrame(x)[t.columns]
 return generate
