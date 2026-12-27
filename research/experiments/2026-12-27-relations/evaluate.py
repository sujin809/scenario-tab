"""Read held-out rows only after generation. Population-level and condition-level denominators differ."""
from proposal import *
from tables import N,SEEDS,raw
from recovery import discretize,compare,LABELS,waitgen
from collisions import schema,keyed,flags
from scipy.spatial import cKDTree
from tables import Space, observed
from sklearn.neighbors import NearestNeighbors
import sys,time
from multiprocessing import get_context
# Adapted from three-tables/recovery.py. Offsets track variable component sizes.
def geometry(name,root,t,g,frames):
    v=observed(name,t)
    sp=Space(v)
    z=sp.encode(v).astype(float)
    label=np.load(root/'labels1227.npy')
    y=label==g
    h=z[y]
    tree=cKDTree(h)
    r=tree.query(h,k=6)[0][:,5]
    X=np.vstack([sp.encode(observed(name,x)) for x in frames]).astype(float)
    W,inv=np.unique(X,axis=0,return_inverse=True)
    if name=='Adult':
        idx=NearestNeighbors(n_neighbors=15,algorithm='brute',n_jobs=1).fit(z).kneighbors(W,return_distance=False)
    else:
        idx=cKDTree(z).query(W,k=15)[1]
    admitted=(y[idx].sum(1)>=8)[inv]
    d,i=tree.query(W)
    precise=admitted & (d<=r[i]+1e-8)[inv]
    groups=[]
    end=0
    for x in frames:
        ind=slice(end,end+len(x))
        end+=len(x)
        if len(x)!=N:
            groups.append({})
            continue
        a=X[ind]
        valid=admitted[ind]
        def cover(mask):
            if not mask.any():return np.zeros(len(h),dtype=bool)
            distance=cKDTree(a[mask]).query(h)[0]
            return distance<=r+1e-8
        hit=cover(valid)
        def spread(pts):
            rng=np.random.default_rng(1227)
            i=rng.integers(len(pts),size=(2,10000))
            return np.linalg.norm(pts[i[0]]-pts[i[1]],axis=1).mean()
        groups.append(dict(coverage=hit.mean(),precision=precise[ind].mean(),members=valid.mean(),
                           hit=int(hit.sum()),close=int(precise[ind].sum()),
                           unique=len(np.unique(inv[ind]))/len(a),distance=spread(a),real_distance=spread(h),
                           distinct_rows=len(x.drop_duplicates())/len(x)))
    return groups,X,admitted,h,r

def dfast(h):
    return h[...,1,1]/h[...,1,:].sum(-1)-h[...,0,1]/h[...,0,:].sum(-1)
def uncertainty(h,t,rng):
    # Fixed X sample sizes within each group. Independent resampling of binary Y in each X stratum.
    if h.sum(1).min()<10:return [np.nan]*2
    a=h.sum(1)
    ps=rng.binomial(a,h[:,1]/a,size=(4000,2))/a
    b=t.sum(1)
    bs=rng.binomial(b,t[:,1]/b,size=(4000,2))/b
    return np.quantile(ps[:,1]-ps[:,0]-bs[:,1]+bs[:,0],[.025,.975])
def relation(a,d,t,h,s,r,mode,rng):
    pair=a[mode+'_pair']
    x,y=[d[k][0] for k in pair.split('/')]
    u,v,q,e=[cells(code(z,d,pair)) for z in (t,h,s,r)]
    direction=1 if a[mode+'_change']=='higher' else -1
    base,real,syn,ref=map(delta,[u,v,q,e])
    ample=bool(min(v.sum(1))>=10)
    fair=bool(ample and min(q.sum(1))>=10 and min(e.sum(1))>=10)
    lo,hi=uncertainty(v,u,rng)
    cal=np.nan
    if mode=='test':
        first=a['model_pair']
        ss=np.bincount(code(s,d,first),minlength=4)
        z=code(r,d,first)
        rr=np.bincount(z,minlength=4)
        if not ((rr==0)&(ss>0)).any():
            w=ss[z]/rr[z]
            joint=np.bincount(code(r,d,pair),weights=w,minlength=4).reshape(2,2)
            cal=delta(joint)
    return dict(mode=mode,x=x,y=y,forecast=a[mode+'_change'],base=base,real=real,generated=syn,matched=ref,rebalanced=cal,
        hidden_x0=v[0].sum(),hidden_x1=v[1].sum(),hidden_y0=v[0,1],hidden_y1=v[1,1],matched_min=min(e.sum(1)),generated_min=min(q.sum(1)),
        sufficient=ample,comparable=fair,correct=(real-base)*direction>0 if ample else np.nan,
        lower=lo,upper=hi,change=real-base,generated_correct=(syn-base)*direction>0 if fair else np.nan,
        abs_generated=abs(syn-real),abs_matched=abs(ref-real),abs_rebalanced=abs(cal-real))

def run(job):
    name,g=job
    folder=waitgen(OUT/name,g)
    start=time.time()
    train=load(name,g)
    hidden=pd.read_pickle(SRC/name/f'hidden{g}.pkl')
    total=raw(name)
    labels=np.load(OUT/name/'labels1227.npy')
    assert train.equals(total[labels!=g].reset_index(drop=True)) and hidden.equals(total[labels==g].reset_index(drop=True))
    plans=proposals(name,g)
    c=library(name,train)
    d=levels(name,train)
    old={p['triple'] for p in json.loads((LAST/'plans'/f'{name}_{g}.output.json').read_text())['plans']}
    frames={}
    for seed in SEEDS:
        for arm,suffix in [('basic','0'),('previous','1'),('matched','match1'),('ours','1')]:
            base=SRC/name/f'fold{g}' if arm=='previous' else folder
            frames[seed,arm]=pd.read_pickle(base/f'{seed}_{suffix}.pkl')
        for j in range(1,4):
            for typ in ('part','control'):frames[seed,typ+str(j)]=pd.read_pickle(folder/f'{seed}_{typ}{j}.pkl')
    for j in range(1,4):frames[0,str(j)]=pd.read_pickle(folder/f'matches{j}.pkl')
    # One common lookup for all methods, including each component and the full matched pool.
    geo,z,ok,real,radius=geometry(name,OUT/name,total,g,list(frames.values()))
    info=dict(zip(frames,geo))
    idx=dict(zip(frames,np.split(np.arange(len(z)),np.cumsum([len(a) for a in frames.values()])[:-1])))
    cols=[k for k in train if k not in [TARGET[name],'PageValues',*FUTURE]]
    realcode,*others=discretize(train,[hidden,*frames.values()],cols)
    codes=dict(zip(frames,others))
    assert max(item.max() for item in [realcode]+others)<256
    cuts=np.random.default_rng(1227).permutation(len(hidden))<len(hidden)//2
    meta=dict(dataset=name,fold=g,group=LABELS[name][g],training=len(train),held=len(hidden))
    measured=[];cases=[];effects=[];balanced=[];overlap=[]
    rng=np.random.default_rng(9832)
    allreal=schema(name)
    pred=[k for k in allreal if k!=TARGET[name]]
    ft=keyed(allreal[pred])
    whole=keyed(allreal)
    hist=keyed(train[allreal.columns])
    heldset=keyed(hidden[allreal.columns])
    for seed in SEEDS:
        for arm in ['basic','previous','matched','ours']:
            key=(seed,arm)
            _,tvd=compare(codes[key],realcode,range(len(cols)))
            measured.append(dict(**meta,arm=arm,seed=seed,pair=tvd,**info[key]))
        tab=frames[seed,'ours']
        assert list(tab)==list(allreal)
        overlap.append(dict(**meta,seed=seed,n=len(tab),full_match=flags(tab,whole).sum(),input_match=flags(tab[pred],ft).sum(),
               train_match=flags(tab,hist).sum(),hidden_match=flags(tab,heldset).sum(),repeat=tab.duplicated(pred).sum()))
    for j,a in enumerate(plans,1):
        key=a['triple']
        cond=states(hidden,c,key)==7
        pos=np.flatnonzero(cond)
        ref=(0,str(j))
        h=hidden.loc[cond]
        s=pd.concat([frames[seed,'part'+str(j)] for seed in SEEDS],ignore_index=True)
        r=frames[ref]
        assert (states(s,c,key)==7).all() and (states(r,c,key)==7).all()
        avoid={c[k][1] for k in key.split('+')}|{d[k][1] for k in a['model_pair'].split('/')}
        ix=[i for i,k in enumerate(cols) if k not in avoid]
        assert not avoid&{d[k][1] for k in a['test_pair'].split('/')}
        rec=dict(**meta,rank=j,scenario=' · '.join(a['events']),triple=key,previously_selected=key in old,n=len(s)//3,
              train_hits=a['observed'],reference_hits=len(r),held_hits=len(h),half_a=(cond&cuts).sum(),half_b=(cond&~cuts).sum())
        cases.append(rec)
        for mode in ['model','test']:effects.append(dict(**rec,**relation(a,d,train,h,s,r,mode,rng)))
        if not len(h):continue
        def score(k,ids):
            subset=idx[k][ids]
            good=z[subset[ok[subset]]]
            cov=(cKDTree(good).query(real[pos])[0]<=radius[pos]+1e-8).mean() if len(good) else 0
            _,tv=compare(codes[k][ids],realcode[pos],ix)
            return cov,tv
        for seed in SEEDS:
            part=(seed,'part'+str(j))
            control=(seed,'control'+str(j))
            m=min(len(frames[part]),len(r))
            for arm,k in [('ours',part),('matched',control)]:
                cov,tvd=score(k,np.arange(len(frames[k])))
                source=part if arm=='ours' else ref
                samples=np.array([score(source,rng.choice(len(frames[source]),m,replace=False)) for _ in range(10)])
                balanced.append(dict(**rec,seed=seed,arm=arm,coverage=cov,pair=tvd,equal_n=m,equal_coverage=samples[:,0].mean(),equal_pair=samples[:,1].mean()))
    for tag,rows in [('scores',measured),('cases',cases),('effects',effects),('equal',balanced),('duplicates',overlap)]:
        pd.DataFrame(rows).to_csv(folder/(tag+'.csv'),index=False)
    print(name,g,int(time.time()-start),flush=True)

if __name__=='__main__':
    evaluation_files()
    jobs=[(n,g) for n in ['Credit','Shoppers','Adult'] for g in range(5) if not sys.argv[1:] or n+str(g) in sys.argv[1:]]
    with get_context('fork').Pool(2) as pool:list(pool.imap_unordered(run,jobs))
