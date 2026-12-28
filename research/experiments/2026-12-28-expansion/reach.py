"""External evaluation in the original feature representation. No selection here."""
import time
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from sklearn.neighbors import NearestNeighbors
from design import *
from expansion import Density
from verification import effect
from tables import raw
from score import Discretizer,column_types,pair_tvd
from reconsider import inspect

def rows(d,name):
    return [pd.read_pickle(d/f'{name}_{s}.pkl') for s in SEEDS]

def join(arr):
    return pd.concat(arr,ignore_index=True)

def given_test(key):
    n,g,j=key
    case=next(c for c in A if (c['dataset'],c['fold'],c['rank'])==key)
    t,held,q=pilot.split(case)
    original=join([held,t])
    sp=Space(view(n,original))
    vec=lambda f:sp.encode(view(n,f)).astype(float)
    x=vec(held)
    radii=NearestNeighbors(n_neighbors=6,algorithm='brute',n_jobs=1).fit(vec(original)).kneighbors(x)[0][:,-1]+1e-8
    def hit(z,ids):
        dist=NearestNeighbors(n_neighbors=1,algorithm='brute',n_jobs=1).fit(vec(z)).kneighbors(x[ids])[0][:,0]
        return dist<=radii[ids],None
    return held,hit

def blind_test(key):
    n,g,_=key
    actual=raw(n)
    mask=np.load(h.SRC/n/'labels1227.npy')==g
    test=actual[mask].reset_index(drop=True)
    sp=Space(view(n,actual))
    vec=lambda f:sp.encode(view(n,f)).astype(float)
    full=vec(actual)
    x=full[mask]
    radii=cKDTree(x).query(x,k=[6])[0][:,0]+1e-8
    tree=cKDTree(full) if n!='Adult' else NearestNeighbors(n_neighbors=15,algorithm='brute',n_jobs=1).fit(full)
    def hit(z,ids):
        if not len(ids):return np.zeros(0,bool),0
        m=vec(z)
        near=cKDTree(m).query_ball_point(x[ids],radii[ids])
        eligible=np.zeros(len(m),bool)
        loc=np.unique(np.concatenate(near).astype(int))
        if len(loc):
            vals,rev=np.unique(m[loc],axis=0,return_inverse=True)
            k=tree.query(vals,k=15)[1] if n!='Adult' else tree.kneighbors(vals,return_distance=False)
            eligible[loc]=(mask[k].sum(axis=1)>=8)[rev]
        return np.array([eligible[idx].any() for idx in near]),int(eligible.sum())
    return test,hit

def free_compare(t,held,q,n,parts,matched):
    # Match the previous metric that removes all three named attributes.
    def free(f):
        return h.clean(n,f).drop(columns=[v[1] for v in q.values()])
    train,test=free(t),free(held)
    disc=Discretizer(train,column_types(train))
    sp=Space(join([train,test]))
    x=sp.encode(test)
    r=np.partition(cdist(x,x),5,axis=1)[:,5]+1e-8
    hits=[]
    precision=[]
    uniq=[]
    left=[]
    right=[]
    m=min(len(matched),len(parts[0]))
    for z,seed in zip(parts,SEEDS):
        a=free(z)
        d=cdist(x,sp.encode(a))
        hits.append(d.min(1)<=r)
        precision.append((d.min(0)<=r[d.argmin(0)]).mean())
        uniq.append(len(a.drop_duplicates())/len(a))
        if m>=20:
            left.append(pair_tvd(disc,test,a.sample(m,random_state=seed+7)))
            right.append(pair_tvd(disc,test,free(matched).sample(m,random_state=seed)))
    return dict(free_repeat=np.logical_and.reduce(hits).sum(),precision=np.mean(precision),
                distinct=np.mean(uniq),matched_size=m,scenario_tvd=np.mean(left) if left else np.nan,
                matched_tvd=np.mean(right) if right else np.nan)

def assess(key):
    n,g,j=key
    d=dest(key)
    t=fit_table(key)
    base=evaluation_base(key)
    density=Density(n,t,base)
    if j:
        test,hit=given_test(key)
        pool=pd.read_pickle(OLD/'a'/n/f'fold{g}_rule{j}'/'type1_77123.pkl')
    else:
        test,hit=blind_test(key)
        src=h.SRC/n/f'fold{g}'
        pool=pd.read_pickle(src/'reference.pkl')
        big=join([base,pd.read_pickle(src/'fresh.pkl').iloc[7000:],pool])
        assert len(big)==110000
    masks={}
    for a in cards(key).itertuples():
        p,q,r=inspect(key,t,a)
        ids=np.flatnonzero(h.states(test,q,a.triple)==7)
        masks[a.rank]=(p,q,ids)
        if j:assert len(ids)==len(test)==a.train
    targets=np.unique(np.concatenate([info[2] for info in masks.values()]))
    rare=np.zeros(len(test),bool)
    rare[targets]=density.low(test.iloc[targets])
    def cover(f):
        u=np.zeros(len(test),bool)
        u[targets]=hit(f,targets)[0]
        return u
    seen=cover(base)
    big_seen=seen if j else cover(big)
    assert not (seen&~big_seen).any()
    mis=np.zeros(len(test),bool)
    mis[targets]=True
    miss=mis&~seen
    hard=mis&~big_seen
    summary=dict(**meta(key),group=pd.read_csv(pilot.FROZEN/'groups.csv').set_index(['dataset','fold']).loc[n,g].group,
                 condition=' / '.join(cards(key).condition),held=len(targets),missed=miss.sum(),
                 low_missed=(rare&miss).sum(),missed_110k=hard.sum() if not j else np.nan)
    for name in ('ordinary','tail'):
        z=join(rows(d,name))
        assert len(z)==9000
        got=cover(z)
        summary.update({name+'_low':density.low(z).mean(),name+'_added':(miss&got).sum(),
                        name+'_rare':(rare&miss&got).sum()})
    case_results=[]
    for name in ('plain','scenario'):
        supported_hit=np.zeros(len(test),bool)
        got=np.zeros(len(test),bool)
        repeat=np.zeros(len(test),bool)
        all_low=[]
        for a in cards(key).itertuples():
            p,q,ids=masks[a.rank]
            zs=[pd.read_pickle(d/f'{name}_{s}_{a.rank}.pkl') for s in SEEDS]
            low=density.low(join(zs))
            all_low.extend(low)
            near=[hit(df,ids) for df in zs]
            marks=np.stack([row[0] for row in near])
            done=marks.all(axis=0)
            once=marks.any(axis=0)
            got[ids]|=once
            repeat[ids]|=done
            if name=='plain':continue
            matched=pool[h.states(pool,q,a.triple)==7].reset_index(drop=True)
            v=pd.read_csv(d/'valid.csv').set_index('rank').loc[a.rank]
            if v.supported:supported_hit[ids]|=done
            m,e=effect(n,h.clean(n,t),test.iloc[ids].reset_index(drop=True),p)
            info=dict(**meta(key),rank=a.rank,condition=a.condition,held=len(ids),
                      generated=len(low),low=low.mean(),once=once.sum(),repeat=done.sum(),
                      added=(once&miss[ids]).sum(),repeat_110k=(done&hard[ids]).sum() if not j else np.nan,
                      matches=len(matched),actual_main=m,actual_extra=e,supported=v.supported)
            if j:
                info.update(free_compare(t,test,q,n,zs,matched))
            else:
                info.update(precision=sum(b[1] for b in near)/len(low),
                    distinct=np.mean([len(h.clean(n,z).drop_duplicates())/len(z) for z in zs]))
                if len(matched):
                    # Sample the same number of conditional Type 1 rows, with replacement.
                    ctrl=[matched.sample(len(z),replace=True,random_state=s) for z,s in zip(zs,SEEDS)]
                    info['matched_repeat']=np.logical_and.reduce([hit(z,ids)[0] for z in ctrl]).sum()
            case_results.append(info)
        assert len(all_low)==9000
        summary.update({name+'_low':np.mean(all_low),name+'_added':(miss&got).sum(),
                        name+'_rare':(rare&miss&got).sum(),name+'_repeat':repeat.sum()})
        if not j:
            summary.update({name+'_added_110k':(got&hard).sum(),name+'_repeat_110k':(repeat&hard).sum()})
            if name=='scenario':summary['supported_repeat_110k']=(supported_hit&hard).sum()
    pd.DataFrame(case_results).to_csv(d/'conditions.csv',index=False)
    pd.DataFrame([summary]).to_csv(d/'regions.csv',index=False)
    print(*key,summary['low_missed'],summary['scenario_rare'],round(summary['scenario_low'],3),flush=True)

if __name__=='__main__':
    todo=JOBS.copy()
    while todo:
        for key in todo[:]:
            folder=dest(key)
            if not (folder/'valid_seeds.csv').exists():continue
            if not (folder/'regions.csv').exists():assess(key)
            todo.remove(key)
        if todo:time.sleep(3)
    for label in ('conditions','regions'):
        pd.concat([pd.read_csv(dest(k)/(label+'.csv')) for k in JOBS]).to_csv(R/(label+'.csv'),index=False)
