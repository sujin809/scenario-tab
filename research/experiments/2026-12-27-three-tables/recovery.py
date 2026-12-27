"""Independent evaluation. No evaluator outputs are used by scenarios.py or generate.py."""
from scenarios import *
from scipy.spatial import cKDTree
from sklearn.neighbors import NearestNeighbors
from itertools import combinations
import time

LABELS={'Adult':['기혼 비중이 높고 직종이 다양한 집단','미혼 중심 집단','민간 고용·기능직이 많은 기혼 집단',
                 '고용 형태·직종 미기재가 많은 집단','이혼 비중이 높은 집단'],
        'Credit':['전액 납부와 이월 혼재','높은 사용률과 반복 이월','미사용·전액 납부 빈번','반복 연체','낮은 사용률과 반복 이월'],
        'Shoppers':['이탈률 0 중심의 짧은 재방문','계정 페이지를 이용하는 재방문','이탈률이 높은 재방문',
                    '신규 방문 중심','정보·상품 열람이 많은 재방문']}

def waitgen(root,g):
    path=root/f'fold{g}'
    for _ in range(600):
        if (path/'gen.csv').exists():return path
        time.sleep(2)
    raise TimeoutError(path)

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
    for j,x in enumerate(frames):
        ind=slice(j*N,(j+1)*N)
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

def discretize(t,frames,cols):
    data=pd.concat([f[cols] for f in frames],ignore_index=True)
    codes=[]
    for k in cols:
        if t[k].dtype=='object' or t[k].nunique()<=15:
            codes.append(pd.factorize(data[k],sort=True)[0])
        else:
            q=np.unique(t[k].quantile(np.arange(1,8)/8).values)
            if (t[k]==0).any():q=np.unique(np.r_[q,0,np.nextafter(0.,1.)])
            codes.append(np.searchsorted(q,data[k],side='right'))
    out=np.stack(codes,axis=1)
    return np.split(out,np.cumsum([len(f) for f in frames[:-1]]))

def compare(x,y,ix):
    def tv(u,v):
        n=max(u.max(),v.max())+1
        return abs(np.bincount(u,minlength=n)/len(x)-np.bincount(v,minlength=n)/len(y)).sum()/2
    one=np.mean([tv(x[:,j],y[:,j]) for j in ix])
    joint=np.mean([tv(x[:,j]*256+x[:,k], y[:,j]*256+y[:,k]) for j,k in combinations(ix,2)])
    return one,joint

def forecast_test(name,cut,cat,pair,new,base):
    # Condition on exact stratum totals and the pooled count of unforced events.
    a,b=[latent(name,t,cat,pair) for t in (new,base)]
    y,z=[check_event(name,t,cut) for t in (new,base)]
    rng=np.random.default_rng(1227)
    obs=0.
    null=np.zeros(20000)
    used=0
    for k in np.intersect1d(a,b):
        m,n=int((a==k).sum()),int((b==k).sum())
        i,j=int(y[a==k].sum()),int(z[b==k].sum())
        used+=m
        obs+=i-m*j/n
        u=rng.hypergeometric(i+j,m+n-i-j,m,len(null))
        null+=u-m*(i+j-u)/n
    return dict(p=(1+(np.abs(null)>=abs(obs)-1e-9).sum())/(1+len(null)),
                conditional_difference=obs/used,overlap=used/len(new))

def evaluate(job):
    name,g=job
    start=time.time()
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
    cat=catalog(name,tr)
    cut=extra_cut(name,tr)
    cols=[k for k in tr if k not in [TARGET[name],'PageValues']+FUTURE]
    dt,dh,*others=discretize(tr,[tr,hidden,*frames.values()],cols)
    assert all(arr.max()<256 for arr in [dt,dh]+others)
    codes=dict(zip(keys,others))
    cases=[];tests=[]
    intro=dict(dataset=name,fold=g,group=LABELS[name][g],training=len(tr),held=len(h))
    for rank,plan in enumerate(plans,1):
        pair=plan['pair'].split('+')
        title=describe(name,cat,pair)
        exclude=[cat[v][1] for v in pair] if name!='Credit' else [f'PAY_{i}' for i in range(2,7)]
        ix=[i for i,k in enumerate(cols) if k not in exclude]
        tests.append(dict(**intro,rank=rank,scenario=title,**forecast_test(name,cut,cat,pair,frames[101,rank],frames[202,0])))
        def facts(f):
            a,b=flags(name,f,cat,pair)
            return dict(event=(a&b).any(1).mean(),condition=a.mean(),response=b[a].mean() if a.any() else np.nan,
                        extra=check_event(name,f,cut).mean())
        tf,hf=facts(tr),facts(hidden)
        ht=latent(name,tr,cat,pair)
        for seed in SEEDS:
            base=frames[seed,0]
            new=frames[seed,rank]
            hb,hn=[latent(name,f,cat,pair) for f in [base,new]]
            share=np.intersect1d(np.intersect1d(ht,hb),hn)
            used=np.isin(hn,share).sum()
            # Same stratum weights on the overlap of training, Type 1 and Type 2.
            dnew=dbase=expect=actual=basic=0.
            for key in share:
                i,j,l=[np.flatnonzero(a==key) for a in [ht,hb,hn]]
                w=len(l)/used
                # The conditional single-column distance is descriptive; sparse strata are noisy.
                def marginal(x,y):
                    return np.mean([np.abs(np.bincount(x[:,p],minlength=256)/len(x)-
                                           np.bincount(y[:,p],minlength=256)/len(y)).sum()/2 for p in ix])
                dnew+=w*marginal(codes[seed,rank][l],dt[i])
                dbase+=w*marginal(codes[seed,0][j],dt[i])
                expect+=w*check_event(name,tr.iloc[i],cut).mean()
                actual+=w*check_event(name,new.iloc[l],cut).mean()
                basic+=w*check_event(name,base.iloc[j],cut).mean()
            for arm in [0,rank]:
                pos=keys.index((seed,arm))
                idx=slice(N*pos,N*(pos+1))
                f=frames[seed,arm]
                a,b=flags(name,f,cat,pair)
                good=admitted[idx] & (a&b).any(1)
                focused=(cKDTree(points[idx][good]).query(h)[0]<=r+1e-8).mean() if good.any() else 0.
                one,joint=compare(codes[seed,arm],dh,ix)
                ff=facts(f)
                cases.append(dict(**intro,seed=seed,rank=rank,scenario=title,arm='Type 1' if not arm else 'Type 2',
                    **geom[seed,arm],focused=focused,single_tvd=one,pair_tvd=joint,**ff,
                    **{'train_'+k:v for k,v in tf.items()},**{'held_'+k:v for k,v in hf.items()},
                    common=used/N,matched_real_extra=expect,matched_extra=actual if arm else basic,
                    conditional_tvd=dnew if arm else dbase,forecast=plan['forecast'],
                    forecast_correct=(hf['extra']>tf['extra']) if plan['forecast']=='higher' else (hf['extra']<tf['extra'])))
    pd.DataFrame(cases).to_csv(folder/'recovery.csv',index=False)
    pd.DataFrame(tests).to_csv(folder/'test.csv',index=False)
    print(name,g,'recovery',round(time.time()-start,1),flush=True)

if __name__=='__main__':
    from multiprocessing import get_context
    jobs=[(n,g) for g in range(5) for n in NAMES if not sys.argv[1:] or n+str(g) in sys.argv[1:]]
    with get_context('fork').Pool(2) as pool:
        list(pool.imap_unordered(evaluate,jobs))
