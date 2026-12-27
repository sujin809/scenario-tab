"""Paired proposal pool, training-only calibration and scenario sampling."""
from method import *
from sjds.common import Discretizer,column_types
from synthesis import Dataset, Sampler,calibrate
import synthesis
import sys,time
class Data:
    name='default'
    target='default'
    pos='yes'
    def __init__(self,t):
        self.train=t
        self.disc=Discretizer(t,column_types(t))
        self.parents=json.loads((Path(os.environ['R'])/'sjds_cluster/parents.json').read_text())['default']

def generate(t,seed):
    d=Data(t)
    synthesis.SEED=seed
    sampler=Sampler(d)
    N=cfg['pool']
    # The observed status for the oldest month defines reference rows, not a learned cluster.
    src=sampler.rng.integers(0,len(t),N)
    start=t.PAY_6.values[src]
    chunks=[];weights={}
    for value in sorted(set(start)):
        ix=np.flatnonzero(t.PAY_6.values==value)
        refs=[ix,np.arange(len(t))]
        folds=list(Dataset.folds(d,1,{},refs)) if len(ix)>=40 else []
        if not folds:refs=[np.arange(len(t))]*2
        x={};inp={};n=int((start==value).sum()); weights[value]={}
        for k,parents in d.parents.items():
            if k=='PAY_6':
                x[k]=np.full(n,value,dtype=object)
            else:
                w,draw=sampler.state.fit(k,parents,1,refs,folds,sampler.mi,{})
                weights[value][k]=w.tolist()
                x[k]=draw(inp,x,n,sampler.rng)
            inp[k]=sampler.state.encode(k,x[k])
        chunks.append(pd.DataFrame(x))
    z=pd.concat(chunks,ignore_index=True)
    sampler.money(z,{})
    z[d.target]='no'
    z=z[list(t)]
    # Use constant dummy labels for the shared calibration; no outcome is selected on.
    w=calibrate(d,t.assign(default='no'),z)
    cut=threshold(t)
    score=transitions(z.drop(columns=d.target),cut)
    w2=w*cfg['odds_multiplier_per_transition']**score
    # Fixed coupled exponential clocks yield weighted sampling without replacement.
    key=sampler.rng.exponential(size=N)
    ids=[np.argsort(key/u)[:cfg['budget']] for u in [w,w2]]
    p=sampler.lr.predict_proba(sampler.enc.transform(d.disc(z).drop(columns=d.target)))[:,1]
    z[d.target]=sampler.lr.classes_[(sampler.rng.random(N)<p).astype(np.int32)]
    assert z.notna().all().all() and (z.LIMIT_BAL>0).all() and (z.filter(regex='^PAY_AMT')>=0).all().all()
    assert all(set(z[k])<=set(t[k]) for k in t.select_dtypes('object'))
    samples=[z.iloc[idx].reset_index(drop=True) for idx in ids]
    detail=dict(seed=seed,threshold=cut,pool=N,shared_proposals=len(np.intersect1d(*ids)),
        dag_local_global_weights=weights,mean_score_train=transitions(t,cut).mean(),
        mean_scores=[score[ix].mean() for ix in ids],unique=[len(a.drop_duplicates()) for a in samples])
    return samples, detail, z, key, w

def run(arg):
    g,seed=arg; start=time.time()
    tr=pd.read_pickle(f'train/{g}.pkl')
    samples,log,z,key,w=generate(tr,seed)
    z.to_pickle(f'pools/{g}_{seed}.pkl')
    np.savez(f'pools/{g}_{seed}.npz',key=key,w=w)
    for j,q in enumerate(samples,1):
        assert len(q)==cfg['budget']
        q.to_csv(f'gen/{g}_{seed}_type{j}.csv',index=False)
    Path(f'audit/dag{g}_{seed}.json').write_text(json.dumps(log,indent=1))
    print(g,seed,log['mean_scores'],log['unique'],round(time.time()-start,1),flush=True)

if __name__=='__main__':
    from multiprocessing import get_context
    main=int(np.random.default_rng(cfg['primary_split_seed']).integers(5))
    order=[main]+[j for j in range(5) if j!=main]
    with get_context('fork').Pool(3) as pool:
        list(pool.imap_unordered(run,[(g,seed) for g in order for seed in cfg['seeds']]))
