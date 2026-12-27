"""Frozen cluster-dependent tests. No proposal chosen by test performance."""
from utility import features,fit,boot,hit
from tasks import events
from sample_multi import *
from multiprocessing import get_context
import time
allarms=['real','repeat',*sarms]
def one(g):
    t=time.time()
    tr=pd.read_pickle(f'train/{g}.pkl')
    te=pd.read_pickle(f'hidden/{g}.pkl')
    task=['carry','limit','rebill','late','late'][g]
    primary=g!=4
    def pair(z):
        ok,b=events(z,2)[task]
        return features(z),b,ok
    x,b,ok=pair(tr);x,b=x[ok],b[ok]
    tx,tb,valid=pair(te);tx,tb=tx[valid],tb[valid]
    ties=np.random.default_rng(443).random(len(tb))
    pred={a:[] for a in allarms}; full={a:[] for a in sarms}
    run=[]
    for seed in cfg['seeds']:
        for _ in range(400):
            if Path(f'saved/draw{g}_{seed}.npz').exists():break
            sleep(2)
        ids=np.load(f'saved/draw{g}_{seed}.npz')
        z=pd.read_pickle(f'pools/{g}_{seed}.pkl')
        qx,qy,qok=pair(z)
        eligible={a:ids[a][qok[ids[a]]] for a in sarms}
        budget=min(len(i) for i in eligible.values())
        assert budget>0
        rng=np.random.default_rng(seed+7700)
        key=rng.random(len(z));ii=rng.integers(len(b),size=budget)
        for a in allarms:
            add=None
            if a=='repeat':add=(x[ii],b[ii])
            if a in sarms:
                e=eligible[a];rank=e[np.argsort(key[e])]
                sub=rank[:budget];add=(qx[sub],qy[sub])
            s=fit(x,b,tx,seed,add)
            pred[a].append(s)
            one=dict(group=g,task=task,seed=seed,arm=a,eligible=len(tb),base_n=len(b),matched=budget,top100=hit(tb,s,100,ties))
            if a in sarms:
                alt=s if len(rank)==budget else fit(x,b,tx,seed,(qx[rank],qy[rank]))
                full[a].append(alt)
                one.update(usable=len(rank),added_positive=qy[sub].sum(),full_top100=hit(tb,alt,100,ties))
            run.append(one)
        print('pred',g,seed,round(time.time()-t,1),flush=True)
    means={a:np.mean(q,axis=0) for a,q in pred.items()}
    sims=boot(tb,list(means.values()),ties)
    rows=[]
    for i,a in enumerate(allarms):
        m=means[a]
        out=dict(group=g,task=task,primary=primary,arm=a,eligible=len(tb),positive=tb.sum(),top50=hit(tb,m,50,ties),top100=hit(tb,m,100,ties),
            top200=hit(tb,m,200,ties),full_top100=hit(tb,np.mean(full[a],axis=0),100,ties) if a in full else None)
        for ref in ['real','type1','fixed']:
            vals=sims[:,i]-sims[:,allarms.index(ref)]
            lo,hi=np.quantile(vals,[.025,.975],method='nearest')
            out.update({ref+'_lo':lo,ref+'_hi':hi,ref+'_delta':out['top100']-hit(tb,means[ref],100,ties)})
        rows.append(out)
    pd.DataFrame(rows).to_csv(f'saved/perf{g}.csv',index=False)
    pd.DataFrame(run).to_csv(f'saved/run{g}.csv',index=False)
    np.savez(f'saved/bands{g}.npz',**{a:sims[:,i] for i,a in enumerate(allarms)})
    print('done',g,round(time.time()-t,1),flush=True)
if __name__=='__main__':
    with get_context('fork').Pool(2) as pool:pool.map(one,[1,3,0,2,4])
    for label in ['perf','run']:
        pd.concat([pd.read_csv(f'saved/{label}{g}.csv') for g in range(5)]).to_csv(f'audit/{label}.csv',index=False)
