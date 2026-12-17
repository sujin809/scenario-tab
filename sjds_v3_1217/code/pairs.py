from v3.core import *
types=column_types(t)
M=matrix(disc(t))
nodes=[]
for c in cols:
 if c in (target,axis):continue
 for v,n in t[c].value_counts().head(25).items():
  if 350<=n<=.55*len(t) and str(v) not in ['?','unknown']:nodes.append((c,v))
arr=np.array([t[c].eq(v).to_numpy() for c,v in nodes],dtype=float)
counts=arr@arr.T
def context():
 links={}
 for i,j in it.combinations(range(len(nodes)),2):
  a,b=nodes[i][0],nodes[j][0]
  if a==b or M.loc[a,b]>.35 or types[a]==types[b]=='num':continue
  if 50<=counts[i,j]<=200:
   links.setdefault(i,{})[j]=int(counts[i,j])
   links.setdefault(j,{})[i]=int(counts[i,j])
 return {i:[nodes[i],int(counts[i,i]),dict(sorted(x.items(),key=lambda z:z[1]))] for i,x in links.items()}
if __name__=='__main__':
 z=context()
 print(len(z),len(json.dumps(z)))
 print([(i,x[:2]) for i,x in z.items()][:65])
 print('cost',sum(json.load(open(f))['usage']['cost'] for f in Path('final').rglob('*.response.json')))
