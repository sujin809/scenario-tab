"""Check whether the rows that actually fit the hypothesized pattern help on their own."""
from assess import *
def one(g):
    tr=pd.read_pickle(f'train/{g}.pkl')
    te=pd.read_pickle(f'hidden/{g}.pkl')
    task=['carry','limit','rebill','late','late'][g]
    def pair(z):
        ok,b=events(z,2)[task]
        return features(z),b,ok
    x,b,ok=pair(tr);x,b=x[ok],b[ok]
    tx,tb,valid=pair(te);tx,tb=tx[valid],tb[valid]
    ties=np.random.default_rng(443).random(len(tb))
    out={arm:[] for arm in ranks}
    for seed in cfg['seeds']:
        ids=np.load(f'saved/draw{g}_{seed}.npz')
        z=pd.read_pickle(f'pools/{g}_{seed}.pkl')
        qx,qy,qok=pair(z)
        feat=measurements(z)
        key=np.random.default_rng(seed+7700).random(len(z))
        base=ids['type1'];base=base[qok[base]];base=base[np.argsort(key[base])]
        for arm,p in zip(ranks,read_designs(g)):
            _,match=stats(p,feat)
            i=ids[arm];i=i[qok[i]&match[i]];i=i[np.argsort(key[i])]
            n=min(len(i),len(base))
            if n==0:
                out[arm].append((0,None,None))
                continue
            scores=[fit(x,b,tx,seed,(qx[l[:n]],qy[l[:n]])) for l in (i,base)]
            out[arm].append((n,*scores))
    vals=[]
    for arm in ranks:
        size,p,q=zip(*out[arm])
        row=dict(group=g,arm=arm,low_n=min(size),mean_n=np.mean(size),high_n=max(size))
        if min(size)>0:
            a=np.mean(p,axis=0);d=np.mean(q,axis=0)
            bb=boot(tb,[a,d],ties);dif=bb[:,0]-bb[:,1]
            row.update(fit_hits=hit(tb,a,100,ties),reference_hits=hit(tb,d,100,ties),lo=np.quantile(dif,.025,method='nearest'),hi=np.quantile(dif,.975,method='nearest'))
        vals.append(row)
    print('isolated',g,flush=True)
    return pd.DataFrame(vals)
if __name__=='__main__':
    with get_context('fork').Pool(2) as pool:out=pool.map(one,[3,1,0,2,4])
    pd.concat(out).to_csv('audit/isolate.csv',index=False)
