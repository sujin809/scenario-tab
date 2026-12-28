"""Separate 20k display arm, using the earlier low-density rule before any joint UMAP."""
from synth import plans,pool,take,conditional,h,keyed,flags,SEEDS,pd,np,get_context
from common_split import view
from fixed_base import frozen,project
import pickle,os
from scipy.spatial import cKDTree

def select(job):
    n,g=job
    folder=h.OUT/n/f'fold{g}'
    if (folder/'sparse.pkl').exists():return
    t=h.train(n,g)
    specs=plans(n,g)
    active=[p for p in specs if p['train_hits']==0] or specs
    c,d=h.lexicon(n,t)
    model=conditional.Cohort(n,t)
    model.cat=c
    keys=keyed(model.train)
    base=pd.read_pickle(folder/'base.pkl')
    coords=np.load(folder/'fixed.npy')
    kd=cKDTree(coords)
    boundary=np.quantile(kd.query(coords,k=[31])[0],.9)
    sp,xy,idx=frozen(base,n)
    with (folder/'map.pkl').open('rb') as f:mapper=pickle.load(f)
    np.testing.assert_array_equal(xy,mapper._raw_data)
    rows=[];plain=[];log=[]
    for i,p in enumerate(active):
        j=p['rank']
        size=10000//len(active)+int(i<10000%len(active))
        model.fit(p['triple'])
        z=pool(model,p,81012,30000,size,keys)
        rng=np.random.default_rng([81012,j,g])
        selected=take(z.assign(src=np.arange(len(z))),d,p,size,rng).src.to_numpy()
        plain.append(z.iloc[selected])
        bins=h.code(z,d,p['relation'])
        quotas=np.bincount(bins[selected],minlength=4)
        encoded=sp.encode(view(n,z))
        _,ids=np.unique(encoded,axis=0,return_inverse=True)
        dst=kd.query(project(xy,encoded,mapper),k=[30])[0].ravel()
        chosen=[]
        for k,q in enumerate(quotas):
            if not q:continue
            ix=rng.permutation(np.flatnonzero(bins==k))
            rep=np.ones(len(ix),int)
            rep[np.unique(ids[ix],return_index=True)[1]]=0
            chosen.extend(ix[np.lexsort((-dst[ix],rep,dst[ix]<boundary))[:q]])
        np.testing.assert_array_equal(np.bincount(bins[chosen],minlength=4),quotas)
        block=z.iloc[chosen]
        assert (h.states(block,c,p['triple'])==7).all()
        rows.append(block)
        log.append(dict(dataset=n,fold=g,rank=j,scenario=p['scenario'],train=p['train_hits'],
                        size=size,candidates=len(z),low=int((dst[chosen]>=boundary).sum())))
        print(n,g,j,size,len(z),flush=True)
    pd.DataFrame(log).to_csv(folder/'display.csv',index=False)
    for tag,parts in [('plain',plain),('sparse',rows)]:
        z=pd.concat(parts,ignore_index=True).iloc[np.random.default_rng(81013).permutation(10000)].reset_index(drop=True)
        assert len(z)==10000 and not flags(z,keys).any() and not z.isna().any().any()
        z.to_pickle(folder/(tag+'.tmp'))
        (folder/(tag+'.tmp')).replace(folder/(tag+'.pkl'))

if __name__=='__main__':
    jobs=sorted(h.JOBS,key=lambda a:(-sum(p['allocation'] for p in plans(*a) if p['train_hits']==0),a[1],a[0]))
    with get_context('fork').Pool(int(os.getenv('WORKERS',3))) as p:list(p.imap_unordered(select,jobs))
