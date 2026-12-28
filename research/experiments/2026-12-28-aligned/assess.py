"""Evaluate frozen samples. Count distinct real cases and generated neighbors separately."""
import os
from multiprocessing import get_context
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from aligned import h,DEST,rules,direct,pair_scores,SEEDS,PLANS,usable
import audit
import evaluate
from common_split import view
from tables import raw
from collisions import flags, keyed
from recovery import discretize,compare

evaluate.observed=view
labels=pd.read_csv(DEST/'groups.csv').set_index(['dataset','fold']).group
def analyze(job):
    n,g=job
    folder=h.OUT/n/f'fold{g}'
    assert (folder/'primary_done').exists()
    t=h.train(n,g)
    real=raw(n)
    sel=np.load(h.SRC/n/'labels1227.npy')==g
    held=real.loc[sel].reset_index(drop=True)
    pd.testing.assert_frame_equal(t,real.loc[~sel].reset_index(drop=True))
    pd.testing.assert_frame_equal(held,pd.read_pickle(h.SRC/n/f'hidden{g}.pkl'))
    c,d=h.lexicon(n,t)
    meta=dict(dataset=n,fold=g,group=labels[n,g])
    inputs=list(h.clean(n,t))
    sets=rules(n,g)
    frames={}
    for a,tag in audit.ARMS.items():
        for seed in SEEDS:frames[a,seed]=pd.read_pickle(folder/f'{seed}_{tag}.pkl')
    for p in sets:
        if p['omit']:continue
        j=p['rank']
        if usable(p):
            frames[j,0]=pd.read_pickle(folder/f'matches{j}.pkl')
            for seed in SEEDS:
                frames[j,seed]=pd.read_pickle(folder/f'{seed}_part{j}.pkl')
                frames[-j,seed]=pd.read_pickle(folder/f'{seed}_control{j}.pkl')
        else:
            for seed in SEEDS:frames[j,seed]=pd.read_pickle(folder/f'{seed}_trial.pkl')
    geo,z,valid,people,radius=evaluate.geometry(n,h.SRC/n,real,g,list(frames.values()))
    geo=dict(zip(frames,geo))
    bounds=np.cumsum([0]+[len(f) for f in frames.values()])
    spans={k:slice(i,j) for k,i,j in zip(frames,bounds,bounds[1:])}
    patterns=[dict(**meta,**r) for r in audit.pattern_visits(n,g,held,frames,spans,z,valid,people,radius)]
    xref,*codes=discretize(t,[held,*frames.values()],inputs)
    codes=dict(zip(frames,codes))
    checks,_=audit.support(n,t,held)
    train=t.drop(columns='PageValues',errors='ignore')
    old=keyed(train)
    test=keyed(held[list(train)])
    data=[]; cases=[]; rows=[];fair=[]; extra=[]; manual=[]
    for arm in audit.ARMS:
        for seed in SEEDS:
            k=arm,seed
            f=frames[k]
            assert len(f)==3000 and list(f)==list(train)
            dup=flags(f,old).sum()
            if arm=='ours':assert not dup
            data.append(dict(**meta,arm=arm,seed=seed,**geo[k],pair=compare(codes[k],xref,range(len(inputs)))[1],
                             copies_train=dup,copies_held=flags(f,test).sum()))
    rng=np.random.default_rng(1227)
    def hit(key,idx,positions,precision=False):
        v=z[spans[key]][idx][valid[spans[key]][idx]]
        if not len(v) or not len(positions):return np.zeros(len(positions),bool),0
        tree=cKDTree(v)
        matched=tree.query(people[positions])[0]<=radius[positions]+1e-8
        # Count a synthetic row once even if it falls in several radii.
        total=0
        if precision and matched.any():
            indices=tree.query_ball_point(people[positions[matched]],radius[positions[matched]]+1e-8)
            total=len(set(i for group in indices for i in group))
        return matched,total

    for p in sets:
        j=p['rank']
        def same(f):return h.states(f,c,p['triple'])==7
        pos=np.flatnonzero(same(held))
        hidden=held.iloc[pos]
        info=dict(**meta,rank=j,context=p['scenario'],train=p['train_hits'],type1_pool=p['reference_hits'],
                  hidden=len(pos),distinct_held=len(hidden[inputs].drop_duplicates()),
                  all_values_seen=int(checks['exact'][pos].sum()),all_pairs=min(p['ab'],p['ac'],p['bc']),
                  budget='검토 보류' if p['omit'] else '본 실험' if usable(p) else '소량 진단')
        cases.append(info)
        if p['omit']:continue
        active=usable(p)
        keys={'기본 Type 1':lambda s:('basic',s),'조건부 생성' if active else '소량 진단':lambda s:(j,s)}
        if active:keys['조건 일치 재추출']=lambda s:(-j,s)
        for arm,get in keys.items():
            visits=[]; entries=[]
            for seed in SEEDS:
                key=get(seed)
                f=frames[key]
                indices=np.flatnonzero(same(f))
                if key[0]!='basic':
                    assert len(indices)==len(f)
                    if key[0]==j:assert not flags(f,old).any()
                covered,near=hit(key,indices,pos,True)
                visits.append(covered)
                entries.append(dict(**info,arm=arm,seed=seed,generated=len(indices),unique_x=len(f.loc[indices,inputs].drop_duplicates()),
                    real_hit=int(covered.sum()),synthetic_near=near,precision=near/len(indices) if len(indices) else np.nan))
            for r in entries:
                r.update(once=int(np.any(visits,axis=0).sum()),always=int(np.all(visits,axis=0).sum()))
                rows.append(r)
        if not active:continue
        ignore={c[k][1] for k in p['triple'].split('+')}
        if direct(p):
            plan=PLANS[n]
            ignore.update({plan['target'][0],plan['match'],plan['measure'][0],*(v[0] for v in plan['scope'])})
        else:ignore.update({d[p[k]][1] for k in 'xy'})
        keep=[i for i,key in enumerate(inputs) if key not in ignore]
        def values(f):
            if direct(p):
                plan=PLANS[n]
                vals=list(pair_scores(t,f.reset_index(drop=True),plan))
                if not vals:return 0,np.nan,np.nan
                ids=np.concatenate([ix for ix,_,_ in vals])
                name,op,v=plan['forecast']
                b=f.iloc[ids][name]
                return len(ids),np.concatenate([u for _,u,_ in vals]).mean(),float((b.isin(v) if op=='in' else b>v).mean())
            _,col,cut=d[p['z']]
            return len(f),h.delta(h.cells(h.code(f,d,p['relation']))),h.mask(f[col],cut).mean() if len(f) else np.nan
        count,measure,forecast=values(hidden)
        if direct(p):
            for desc,f in [('가린 실측',hidden),('조건 일치 Type 1',frames[j,0])]+[(str(s),frames[j,s]) for s in SEEDS]:
                size,metric,aux=values(f)
                manual.append(dict(**info,sample=desc,eligible=size,measure=metric,forecast=aux))
        if not len(pos):continue
        for s in SEEDS:
            # Deduplicate on pre-prediction variables, then equalize both budgets.
            ids={k:np.flatnonzero(~frames[k].duplicated(inputs)) for k in [(j,0),(j,s)]}
            m=min(map(len,ids.values()))
            for key,ix in ids.items():
                stats=[]
                for _ in range(10):
                    sample=rng.choice(ix,m,replace=False)
                    cover=hit(key,sample,pos)[0].mean()
                    tv=compare(codes[key][sample],xref[pos],keep)[1]
                    stats.append([cover,tv])
                fair.append(dict(**info,seed=s,arm='조건부 생성' if key[1] else '조건 일치 Type 1',
                                 equal_n=m,coverage=np.mean(stats,axis=0)[0],pair=np.mean(stats,axis=0)[1]))
        full=pd.concat([frames[j,s] for s in SEEDS],ignore_index=True)
        nr,mr,fr=values(frames[j,0])
        ns,ms,fs=values(full)
        extra.append(dict(**info,observations=count,control_n=nr,synthetic_n=ns,real_main=measure,
                    control_main=mr,synthetic_main=ms,real_extra=forecast,control_extra=fr,synthetic_extra=fs,
                    abs_control=abs(fr-forecast),abs_synthetic=abs(fs-forecast),assessable=min(count,nr,ns)>=20))
    print(n,g,'done',flush=True)
    return data,cases,rows,patterns,fair,extra,manual

if __name__=='__main__':
    jobs=sorted(h.JOBS,key=lambda x:(x[1]!=4,x[0]=='Adult'))
    with get_context('fork').Pool(int(os.getenv('EVAL_WORKERS',2))) as pool:
        batches=pool.map(analyze,jobs,chunksize=1)
    for i,key in enumerate(['scores','funnel','cases','intersections','equal','behavior','matched']):
        pd.DataFrame([r for b in batches for r in b[i]]).to_csv(DEST/f'{key}.csv',index=False)
