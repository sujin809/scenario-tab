from v3.core import *
method=sys.argv[2]
lab,ss=scenarios(not method.startswith('stat'))
conds={s['uid']:list(s['conditions']) for s in ss};conds['s0']=[]
counts=P.allocate([(lab==u).mean() for u in conds],10000)
z=build_card(t,meta)[1](t);M=matrix(z)
def fixed_sample(m,u,n,rng,k):
 if not k:return m.sample(u,n,rng)[cols]
 x=m.X[rng.choice(np.flatnonzero(lab==u),n)].copy()
 for j,(tree,idx,freq,starts) in enumerate(m.trees[k:],k+1):
  leaf=tree.apply(x[:,:j]);pick=idx[starts[leaf]+rng.integers(freq[leaf])]
  x[:,j]=m.X[pick,j]
 return pd.DataFrame({c:x[:,j] if c in m.numeric else np.asarray(m.codes[c])[x[:,j].astype(int)] for j,c in enumerate(m.cols) if j})[cols].astype(t.dtypes)
rngs={s:np.random.default_rng(s) for s in seeds};parts={s:[] for s in seeds};log=[]
for (u,f),n in zip(conds.items(),counts):
 mat=None if method=='statRaw' else M if method=='statGlobal' else blend(M,z[lab==u])
 seq=order(f,mat)
 model=P.CARTSynth().fit(t[seq],lab)
 log.append(dict(id=u,n=int(n),support=int((lab==u).sum()),order=seq))
 for s,rng in rngs.items():
  x,_=P.with_rules(lambda k:fixed_sample(model,u,k,rng,len(f)),n,rules,rng,keep=lambda x:(labels(x,ss)==u)&~mask(x).any(1))
  parts[s].append(x)
 print(u,n,flush=True)
json.dump(dict(scenarios=ss,log=log),open(out/f'{method}_labels.json','w'),default=str,indent=2)
for s in seeds:save(pd.concat(parts[s]).sample(frac=1,random_state=s),method,1,s)
