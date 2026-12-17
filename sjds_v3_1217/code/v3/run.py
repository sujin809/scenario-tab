import v3.core as base
from v3.core import *
import hashlib
root=Path('final')/name
loadjson=lambda file:json.loads((root/file).read_text())
def write(file,data):
 (root/file).write_text(json.dumps(data,indent=2,default=lambda x:x.item()))
three=loadjson('T3_accepted.json')
group=next(iter(three[0]['conditions']))
groups=[c['conditions'][group] for c in three]
core=three[0]['core']
base.group,base.groups,base.core=group,groups,core
lab,ss=scenarios()
pilot=__import__('paths').PILOT/name
def configure():
 global cards,two_cards
 two_cards=loadjson('T2_accepted.json')
 cards=base.cards=[c['conditions'] for c in two_cards]
def trace(x,k,s,ids,mode='v3'):
 x=x.reset_index(drop=True)
 base.save(x,mode,k,s)
 pd.DataFrame(dict(row_id=np.arange(1,len(x)+1),uid=ids,seed=s,kind=k,mode=mode)).to_csv(out/f'{mode}_T{k}_{s}.trace.csv',index=False)
if __name__=='__main__':
 configure()
 from v3.extend import contextual,fit,collect,two,decoder,fixed,cut,build
 orders={}
 for s in seeds:
  a=pd.read_csv(pilot/f'v3_T1_{s}.csv').astype(t.dtypes)
  ids=labels(a,ss)
  bad=mask(a).any(1)
  print('T1 mask',s,bad.sum(),flush=True)
  orders[str(s)]={'removed_T1':int(bad.sum())}
  for i in np.flatnonzero(bad):
   pool=np.flatnonzero((ids==ids[i])&~bad)
   a.iloc[i]=a.iloc[np.random.default_rng(s+i).choice(pool)]
  trace(a,1,s,ids)
 ms,seqs=two(t,cards,lab,'v3')
 orders['T2']=[dict(order=q,near=int(((t[list(c)]==pd.Series(c)).sum(axis=1)>=2).sum())) for q,c in zip(seqs,cards)]
 for s in seeds:
  rng=np.random.default_rng(s)
  parts=[]
  for c,m,n in zip(cards,ms,P.allocate(np.ones(len(cards)),10000)):
   x,raw,bad=collect(n,lambda size:m(pd.DataFrame(c,index=range(size)),rng),lambda x:mask(x).sum(1)==1)
   orders[str(s)].setdefault('T2',[]).append([raw,bad])
   parts.append(x)
  x=pd.concat(parts).sample(frac=1,random_state=s)
  assert all(x[j].isin(t[j]).all() for j in cols)
  trace(x,2,s,np.array([c['uid'] for c in two_cards])[mask(x).argmax(1)])
 src=t[(t[axis]>cut-10)&t[group].isin(groups)&~violations(t,rules)]
 parts={}
 for j,(g,card) in enumerate(zip(groups,three)):
  seq=order(fixed,contextual(src,src[group]==g,lab[src.index],True))
  orders[g]=seq
  decode=decoder(src,50,seq)[0]
  generate=build(t,cut,g,10,False,card['shifts'][0])
  for s in seeds:
   for mode,strength in [('off',0),('v3',.25),('reverse',-.25)]:
    proto=generate(strength,s+j*100,5000)
    rng=np.random.default_rng(s+j*100+500)
    idx=proto.index;res=[];removed=0
    for _ in range(40):
     y=decode(proto.loc[idx],rng)
     bad=violations(y,rules)|mask(y).any(1)
     removed+=int(bad.sum())
     res.append(y[~bad]);idx=y.index[bad]
     if not len(idx):break
    x=pd.concat(res).sort_index()
    assert x[fixed].equals(proto[fixed])
    orders[str(s)][mode+g]=removed
    parts.setdefault((s,mode),[]).append(x)
 for (s,mode),xs in parts.items():
  trace(pd.concat(xs),3,s,np.repeat([c['uid'] for c in three],5000),mode)
 write('orders.json',orders)
