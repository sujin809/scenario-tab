"""Balanced exchanges on frozen Type 1 tables, with DAG descendant resampling."""
from hypotheses import *
from generate import Model,SEEDS,N,violations
from multiprocessing import get_context
import sys,time

def descendants(m,z,rows,edited,rng):
    s=m.sampler
    affected={edited}
    for k,pa in m.parents.items():
        if affected.intersection(pa):affected.add(k)
    for level,models in m.models.items():
        idx=rows[z[m.first].to_numpy()[rows]==level]
        if not len(idx):continue
        block=z.iloc[idx].reset_index(drop=True).copy()
        x={m.first:block[m.first].to_numpy()}
        inp={m.first:s.state.encode(m.first,x[m.first])}
        for k,draw in models.items():
            if k in affected and k!=edited:
                block[k]=draw(inp,x,len(idx),rng)
                if k=='capital-loss':block.loc[block['capital-gain']>0,k]=0
            v=x[k]=block[k].to_numpy()
            if k in s.state.ratio:v=v/np.maximum(1,x[s.state.ratio[k]])
            inp[k]=s.state.encode(k,v)
        if m.label=='Credit':
            fixed={f'{k}_AMT{i}' for k in ('PAY','BILL') for i in range(int(edited[-1])+1,7)}
            s.money(block,fixed)
        p=s.lr.predict_proba(s.enc.transform(m.disc(block).drop(columns=m.target)))[:,1]
        block[m.target]=s.lr.classes_[(rng.random(len(idx))<p).astype(int)]
        for k in block:z.loc[idx,k]=block[k].values

def exchange(m,base,c,p,seed,rank):
    z=base.copy()
    edited=c[p.split('+')[-1]][1]
    rng=m.sampler.rng
    rng.bit_generator.state=np.random.default_rng([seed,rank,1227]).bit_generator.state
    old=states(z,c,p)
    ok=(z.occupation!='?').to_numpy() if edited=='occupation' else np.ones(N,dtype=bool)
    pools=[np.flatnonzero((old==v)&ok) for v in [0,6,3,5]]
    train_counts=np.bincount(states(m.train,c,p),minlength=8)
    deficit=float(entropy_gap(train_counts))
    requested=round(N*deficit/len(m.train))
    assert requested>=1
    k=min(requested,*map(len,pools))
    a,b,d,e=[rng.choice(pool,k,replace=False) for pool in pools]
    up,down=np.r_[a,b],rng.permutation(np.r_[d,e])
    rows=np.r_[up,down]
    if k:
        z.loc[rows,edited]=z[edited].to_numpy()[np.r_[down,up]]
        descendants(m,z,rows,edited,rng)
    after=states(z,c,p)
    v,w=[np.bincount(x,minlength=8) for x in [old,after]]
    np.testing.assert_array_equal(w-v,k*SIGN)
    np.testing.assert_array_equal(np.sort(z[edited].values),np.sort(base[edited].values))
    assert (old!=after).sum()==4*k and np.all(old//2==after//2)
    assert not violations(z,m.rules).any() and not z.isna().any().any()
    return z,dict(train_count=train_counts[7],gap=deficit,requested=requested,moved=k,
                  edited=4*k,before=v[7],after=w[7],column=edited)

def generate(job):
    name,g=job
    start=time.time()
    folder=OUT/name/f'fold{g}'
    t,plans=getplans(name,g)
    m=Model(name,t)
    c=library(name,t)
    logs=[]
    for seed in SEEDS:
        base=pd.read_pickle(folder/f'{seed}_0.pkl')
        for rank,plan in enumerate(plans,1):
            p=plan['triple']
            z,counts=exchange(m,base,c,p,seed,rank)
            z.to_pickle(folder/f'{seed}_{rank}.pkl')
            logs.append(dict(dataset=name,fold=g,seed=seed,rank=rank,scenario=' · '.join(c[i][0] for i in p.split('+')),**counts))
    pd.DataFrame(logs).to_csv(folder/'gen.csv',index=False)
    print(name,g,round(time.time()-start),[x['moved'] for x in logs],flush=True)

if __name__=='__main__':
    jobs=[(n,g) for g in range(5) for n in NAMES if not sys.argv[1:] or n+str(g) in sys.argv[1:]]
    with get_context('fork').Pool(3) as pool:
        list(pool.imap_unordered(generate,jobs))
