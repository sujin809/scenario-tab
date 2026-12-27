"""Post-hoc diagnostic. Match the exact selection-summary histogram, without replacement."""
from recovery import *

def run(job):
    name,g=job
    root=OUT/name
    folder=root/f'fold{g}'
    tr,plans=getplans(name,g)
    cat=catalog(name,tr)
    keys=list(product(SEEDS,range(4)))
    tables={k:pd.read_pickle(folder/f'{k[0]}_{k[1]}.pkl') for k in keys}
    _,pts,valid,h,r=geometry(name,root,raw(name),g,list(tables.values()))
    out=[]
    for seed in SEEDS:
        for rank,plan in enumerate(plans,1):
            pair=plan['pair'].split('+')
            k=[(seed,0),(seed,rank)]
            codes=[latent(name,tables[j],cat,pair) for j in k]
            m=np.minimum(*[np.bincount(c,minlength=50) for c in codes])
            rng=np.random.default_rng(seed+g+rank)
            assert m.sum()>0
            for key,c in zip(k,codes):
                start=keys.index(key)*N
                counts=[];precision=[]
                for _ in range(10):
                    ii=np.concatenate([rng.choice(np.flatnonzero(c==v),size=m[v],replace=False) for v in np.flatnonzero(m)])
                    assert np.array_equal(np.bincount(c[ii],minlength=50),m)
                    ii+=start
                    grid=pts[ii[valid[ii]]]
                    counts.append((cKDTree(grid).query(h)[0]<=r+1.e-8).sum() if len(grid) else 0)
                    if len(grid):
                        d,i=cKDTree(h).query(grid)
                        precision.append((d<=r[i]+1.e-8).sum()/len(ii))
                    else:precision.append(0.)
                out.append(dict(dataset=name,fold=g,group=LABELS[name][g],seed=seed,rank=rank,
                                scenario=describe(name,cat,pair),arm='Type 1' if key[1]==0 else 'Type 2',
                                matched=m.sum(),coverage=np.mean(counts)/len(h),precision=np.mean(precision)))
    pd.DataFrame(out).to_csv(folder/'matched.csv',index=False)
    print(name,g,flush=True)

if __name__=='__main__':
    from multiprocessing import get_context
    from collect import gather
    with get_context('fork').Pool(2) as pool:
        list(pool.imap_unordered(run,product(NAMES,range(5))))
    d=gather('matched')
    print(d[d['rank']==1].groupby(['dataset','arm'])[['matched','coverage','precision']].mean())
    print(d.query('dataset=="Credit" and fold==2').groupby(['rank','arm'])[['matched','coverage','precision']].mean())
