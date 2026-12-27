"""Evaluation only. Compare identical row budgets, the target subset and matched histograms."""
import sys
from itertools import product
from multiprocessing import get_context
from scipy.spatial import cKDTree
from hypotheses import *
from tables import SEEDS,N,raw
from recovery import LABELS,geometry,discretize,compare,waitgen

def run(job):
    name,g=job
    root=OUT/name
    folder=waitgen(root,g)
    tr,plans=getplans(name,g)
    hidden=pd.read_pickle(root/f'hidden{g}.pkl')
    t=raw(name)
    labels=np.load(root/'labels1227.npy')
    pd.testing.assert_frame_equal(t.loc[labels!=g].reset_index(drop=True),tr)
    pd.testing.assert_frame_equal(t.loc[labels==g].reset_index(drop=True),hidden)
    keys=list(product(SEEDS,range(4)))
    frames={key:pd.read_pickle(folder/f'{key[0]}_{key[1]}.pkl') for key in keys}
    assert all(len(x)==N for x in frames.values())
    metrics,points,admitted,h,r=geometry(name,root,t,g,list(frames.values()))
    geom=dict(zip(keys,metrics))
    tree=cKDTree(h)
    near,ix=tree.query(points)
    close=admitted & (near<=r[ix]+1.e-8)
    def covered(idx):
        keep=idx[admitted[idx]]
        return (cKDTree(points[keep]).query(h)[0]<=r+1e-8) if len(keep) else np.zeros(len(h),bool)
    ids={k:np.arange(j*N,(j+1)*N) for j,k in enumerate(keys)}
    hits={k:covered(j) for k,j in ids.items()}
    cat=library(name,tr)
    cut=extra_cut(name,tr)
    cols=[k for k in tr if k not in [TARGET[name],'PageValues']+FUTURE]
    dt,dh,*others=discretize(tr,[tr,hidden,*frames.values()],cols)
    assert all(arr.max()<256 for arr in [dt,dh]+others)
    codes=dict(zip(keys,others))
    cases=[];matched=[];scenarios=[]
    intro=dict(dataset=name,fold=g,group=LABELS[name][g],training=len(tr),held=len(h))
    for rank,plan in enumerate(plans,1):
        p=plan['triple']
        triple=p.split('+')
        exclude=[cat[k][1] for k in triple]
        ix=[i for i,k in enumerate(cols) if k not in exclude]
        meta=dict(**intro,rank=rank,scenario=' · '.join(cat[k][0] for k in triple))
        def facts(f):
            a=states(f,cat,p)
            y=check_event(name,f,cut)
            return dict(event=(a==7).mean(),count=int((a==7).sum()),extra=y.mean(),
                        group_extra=y[a==7].mean() if (a==7).any() else np.nan)
        tf,hf=facts(tr),facts(hidden)
        ht=states(tr,cat,p)
        correct=np.nan if not hf['count'] else int((hf['group_extra']>tf['extra']) if plan['forecast']=='higher'
                                                   else (hf['group_extra']<tf['extra']))
        scenarios.append(dict(**meta,train_count=tf['count'],held_count=hf['count'],**plan,
            reference=tf['extra'],held_group_extra=hf['group_extra'],correct=correct))
        for seed in SEEDS:
            base=frames[seed,0]
            new=frames[seed,rank]
            hb,hn=[states(f,cat,p) for f in [base,new]]
            share=np.intersect1d(np.intersect1d(ht,hb),hn)
            used=np.isin(hn,share).sum()
            dnew=dbase=expect=actual=basic=0.
            for key in share:
                i,j,l=[np.flatnonzero(a==key) for a in [ht,hb,hn]]
                w=len(l)/used
                def marginal(x,y):
                    return np.mean([np.abs(np.bincount(x[:,v],minlength=256)/len(x)-
                                           np.bincount(y[:,v],minlength=256)/len(y)).sum()/2 for v in ix])
                dnew+=w*marginal(codes[seed,rank][l],dt[i])
                dbase+=w*marginal(codes[seed,0][j],dt[i])
                expect+=w*check_event(name,tr.iloc[i],cut).mean()
                actual+=w*check_event(name,new.iloc[l],cut).mean()
                basic+=w*check_event(name,base.iloc[j],cut).mean()
            m=np.minimum(*[np.bincount(x,minlength=8) for x in (hb,hn)])
            for arm,a in [(0,hb),(rank,hn)]:
                k=seed,arm
                area=ids[k]
                focus=area[a==7]
                one,joint=compare(codes[k],dh,ix)
                ff=facts(frames[k])
                add=hits[k]&~hits[seed,0]
                loss=hits[seed,0]&~hits[k]
                pos=focus[hb[focus%N]!=7]
                changed=area[a!=hb]
                label='Type 1' if not arm else 'Type 2'
                assert hits[k].sum()==geom[k]['hit'] and close[area].sum()==geom[k]['close']
                cases.append(dict(**meta,seed=seed,arm=label,**geom[k],
                    gained=int(add.sum()),lost=int(loss.sum()),changed=len(changed),gained_from_target=int((add&covered(pos)).sum()),
                    target_close=int(close[focus].sum()),changed_close=int(close[changed].sum()),
                    focused=covered(focus).mean(),single_tvd=one,pair_tvd=joint,**ff,
                    **{'train_'+k:v for k,v in tf.items()},**{'held_'+k:v for k,v in hf.items()},
                    common=used/N,matched_real_extra=expect,matched_extra=actual if arm else basic,
                    conditional_tvd=dnew if arm else dbase,forecast=plan['forecast'],forecast_correct=correct))
                rng=np.random.default_rng(seed+g+rank)
                counts=[];precision=[]
                for _ in range(10):
                    # Same random priority by original row index across the two arms.
                    perm=rng.permutation(N)
                    ii=np.concatenate([perm[a[perm]==v][:m[v]] for v in np.flatnonzero(m)])
                    assert np.array_equal(np.bincount(a[ii],minlength=8),m)
                    counts.append(covered(area[ii]).mean())
                    precision.append(close[area[ii]].mean())
                matched.append(dict(**meta,seed=seed,arm=label,matched=m.sum(),
                                    coverage=np.mean(counts),precision=np.mean(precision)))
    for key,rows in [('recovery',cases),('matched',matched),('scenarios',scenarios)]:
        pd.DataFrame(rows).to_csv(folder/f'{key}.csv',index=False)
    print('evaluated',name,g,flush=True)

if __name__=='__main__':
    jobs=[(n,g) for g in range(5) for n in NAMES if not sys.argv[1:] or n+str(g) in sys.argv[1:]]
    with get_context('fork').Pool(2) as pool:
        list(pool.imap_unordered(run,jobs))
