"""One blind training fold using the existing Adaptive DAG generator."""
from cards import *
N=1200
def generate(name,t,meta,folder,reg):
    d=Training(name,t,meta)
    assert reg['n_eligible']>=3 and len(reg['t2'])==3
    sampler=Sampler(d)
    logs=[]
    for kind in [1,2,3]:
        if kind==1:
            counts=np.bincount(d.uid)*N/len(d.train)
            n=counts.astype(int)
            n[np.argsort(n-counts)[:N-n.sum()]]+=1
            specs=[(j,int(n[j]),{}) for j in range(4)]
        if kind==2:
            specs=[(f'pair{j+1}',N//3,r['conditions']) for j,r in enumerate(reg['t2'])]
        if kind==3:
            if reg['t3'] is None:continue
            specs=[("upper",N,reg['t3'])]
        pieces=[]
        for u,count,c in specs:
            if kind==2:
                assert d.train[list(c)].eq(pd.Series(c)).all(axis=1).sum()==0
                assert min(map(len,d.references(kind,u,c)))>=MIN
            y,log=sampler.sample(kind,u,count,c)
            logs.append(log)
            pieces.append(y)
        x=pd.concat(pieces,ignore_index=True)
        assert len(x)==N and not x.isna().any().any()
        x.to_csv(folder/f'T{kind}.csv',index=False)
    save_json(folder/'sampling.json',logs)
if __name__=='__main__':
    name=sys.argv[1]
    root=Path(sys.argv[2])/name
    meta,t=load(name)
    y=np.load(root/'group.npy')
    for g in range(K):
        folder=root/f'C{g+1}'
        folder.mkdir(exist_ok=True)
        if (folder/'sampling.json').exists():continue
        reg=json.loads((root/f'train_{g+1}.json').read_text())
        print('Generating fold',g+1,flush=True)
        generate(name,t[y!=g],meta,folder,reg)
