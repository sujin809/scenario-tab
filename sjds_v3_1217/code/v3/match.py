from v3.run import *
from scipy.optimize import linear_sum_assignment
stat,st=scenarios(False)
def selected(x,l):
 return [(s['uid'],int((l==s['uid']).sum())) for s in x if len(s['conditions'])==2]
a,b=selected(ss,lab),selected(st,stat)
cost=np.abs(np.log(np.array([n for u,n in a])[:,None]/np.array([n for u,n in b])))
edges=[(a[i],b[j]) for i,j in zip(*linear_sum_assignment(np.where(cost>np.log(1.5),100,cost))) if cost[i,j]<=np.log(1.5)]
print(name,edges,flush=True)
rows=[]
for method in ['raw','v1','v3','statRaw','statGlobal','statLocal']:
 use=method.startswith('stat')
 l=stat if use else lab
 for s in seeds:
  path=(out if method in ['statRaw','statGlobal'] else pilot)/f'{method}_T1_{s}.csv'
  x=pd.read_csv(path).astype(t.dtypes)
  x=x[~mask(x).any(1)]
  ids=labels(x,st if use else ss)
  for i,edge in enumerate(edges):
   u,n=edge[use]
   k=int(min(edge[0][1],edge[1][1])*10000/len(t)*.9)
   z=x[ids==u].sample(k,random_state=s)
   rows.append(dict(method=method,seed=s,pair_id=i,uid=u,support=n,n=k,pair_train=pair(z,t[l==u])))
pd.DataFrame(rows).to_csv(out/'matched.csv',index=False)
