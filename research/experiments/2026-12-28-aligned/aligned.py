"""Specification and finite sampling. Inputs are frozen text, training rows and DAG draws only."""
from pathlib import Path
import shutil, os
import numpy as np
import pandas as pd
from draw import h,rules,usable,SEEDS
from specification import PLANS,make_view,by_stratum,avg,summarize,confirm_binding,gate

DEST=Path(__file__).parent/'results'
def direct(p):
    return p['situation']==PLANS[p['dataset']]['source']

def evidence(n,t,c,d,p):
    half=np.random.default_rng(1227).permutation(len(t))<len(t)//2
    pieces=[t,t.loc[half],t.loc[~half]]
    if direct(p):
        a=PLANS[n]
        confirm_binding(n,a)
        measures=[avg(summarize(by_stratum(make_view(z,a)))) for z in pieces]
        return a['question'],measures,gate(measures,1)
    def excess(z):
        near=z.loc[np.isin(h.states(z,c,p['triple']),[3,5,6])]
        def rate(x):return h.delta(h.cells(h.code(x,d,p['relation'])))
        return rate(near)-rate(z)
    measures=[excess(z) for z in pieces]
    assert np.isclose(measures[0],p['local']-p['base'])
    answer=gate(np.asarray(measures)+.5,1 if p['direction']=='higher' else -1)
    return p['reason'],measures,p['skip_change'] or answer

def contrast_sample(z,d,p,k,rng,status):
    cells=h.code(z,d,p['relation'])
    def effect(ids):return h.delta(h.cells(cells[ids]))
    init=rng.permutation(len(z))[:k]
    after=init
    target=np.nan
    message=status
    if status=='방향 일치':
        target=p['base']+(p['local']-p['base'])*p['smaller']/(p['smaller']+50)
        assert np.isclose(target,p['target'])
        # Fixed marginal totals, feasible 2x2 contingency table without replacement.
        u=np.bincount(cells,minlength=4)
        x,y=np.rint(np.array([u[2]+u[3],u[1]+u[3]])*k/len(z)).astype(int)
        lo=max(0,x+y-k,y-u[1],x-u[2])
        hi=min(x,y,u[3],u[0]-k+x+y)
        goal=(y+target*(k-x))*x/k
        if 0<x<k and lo<=goal<=hi:
            joint=round(goal)
            counts=[k-x-y+joint,y-joint,x-joint,joint]
            after=np.concatenate([rng.choice(np.flatnonzero(cells==i),v,replace=False)
                                  for i,v in enumerate(counts)])
            message='조정'
        else:message='후보 범위 밖'
    return after,dict(goal=target,pre=effect(init),post=effect(after),process=message,eligible=k)

def pair_scores(tr,z,plan):
    # Fix comparator to training records, independent of the held-out composition.
    v=make_view(tr,plan)
    q=make_view(z,plan)
    q=q[q.target]
    parts=by_stratum(v)
    for key,block in q.groupby('stratum'):
        if key not in parts:continue
        ref=v.loc[(v.stratum==key)&~v.target,'y'].sort_values().to_numpy()
        score=(np.searchsorted(ref,block.y,'left')+np.searchsorted(ref,block.y,'right'))/(2*len(ref))
        yield block.index.to_numpy(),score,parts[key][0].mean()

def matched_sample(t,z,p,k,rng,status):
    plan=PLANS[p['dataset']]
    init=rng.permutation(len(z))[:k]
    chosen=np.zeros(len(z),bool)
    chosen[init]=True
    score=np.full(len(z),np.nan)
    swaps=[]
    goal=0.
    for ix,u,val in pair_scores(t,z,plan):
        score[ix]=u
        m=chosen[ix].sum()
        if not m:continue
        goal+=m*val
        swaps.append(ix)
    ids=init[np.isfinite(score[init])]
    if not len(ids):return init,dict(process='비교 불가',eligible=0,pre=np.nan,post=np.nan,goal=np.nan)
    pre=score[ids].mean()
    goal/=len(ids)
    msg=status
    if msg=='방향 일치':
        if goal<=.5:msg='해당 범위 방향 충돌'
        else:
            # Exchange the fewest rows within matched strata to approach the target.
            sign=1 if goal>pre else -1
            pairs=[]
            for ix in swaps:
                inside=ix[chosen[ix]]
                outside=ix[~chosen[ix]]
                a=inside[np.argsort(sign*score[inside])]
                b=outside[np.argsort(-sign*score[outside])]
                pairs.extend((sign*(score[j]-score[i]),i,j) for i,j in zip(a,b) if sign*(score[j]-score[i])>0)
            rng.shuffle(pairs)
            pairs.sort(reverse=True,key=lambda x:x[0])
            gains=np.cumsum([0.]+[x[0] for x in pairs])
            needed=abs(goal-pre)*len(ids)
            if gains[-1]+1e-10<needed:msg='후보 범위 밖'
            else:
                count=np.abs(gains-needed).argmin()
                for _,i,j in pairs[:count]:
                    chosen[i]=False
                    chosen[j]=True
                msg='조정' if count else '이미 근접'
    out=np.flatnonzero(chosen)
    return out,dict(goal=goal,pre=pre,post=np.nanmean(score[out]),process=msg,eligible=len(ids))

def run(n,g):
    folder=h.OUT/n/f'fold{g}'
    src=h.SRC/n/f'fold{g}'
    assert (folder/'drawn').exists()
    t=h.train(n,g)
    c,d=h.lexicon(n,t)
    ref=pd.read_pickle(src/'reference.pkl')
    active=[p for p in rules(n,g) if usable(p)]
    display=[p for p in active if p['train_hits']==0] or active
    details=[]; contract=[]; extras=[]
    for p in rules(n,g):
        j=p['rank']
        question,v,status=evidence(n,t,c,d,p)
        if not usable(p):status=p['omit'] or '기존 배정 실패'
        k=3000//len(active) if usable(p) else 0
        populations=h.states(t,c,p['triple'])
        assert sum(populations==7)==p['train_hits']
        assert [int(sum(populations==i)) for i in [6,5,3]]==[p['ab'],p['ac'],p['bc']]
        meta=dict(dataset=n,fold=g,rank=j)
        contract.append(dict(**meta,source=p['situation'],question=question,context=p['scenario'],
                        measure='같은 조건에서 우위 확률' if direct(p) else '두 조건 충족군과 학습 전체의 비율 차이 비교',
                        train=p['train_hits'],ab=p['ab'],ac=p['ac'],bc=p['bc'],reference=p['reference_hits'],
                        full=v[0],half1=v[1],half2=v[2],status=status,n=k))
        if not k:continue
        ctrl=ref[h.states(ref,c,p['triple'])==7].reset_index(drop=True)
        assert len(ctrl)==p['reference_hits']>0
        ctrl.to_pickle(folder/f'matches{j}.pkl')
        for s in SEEDS+([81012] if (folder/f'81012_pool{j}.pkl').exists() else []):
            z=pd.read_pickle(folder/f'{s}_pool{j}.pkl')
            rows=k if s!=81012 else 10000//len(display)+int(display.index(p)<10000%len(display))
            rng=np.random.default_rng([s,4303,j])
            if direct(p):ids,res=matched_sample(t,z,p,rows,rng,status)
            else:ids,res=contrast_sample(z,d,p,rows,rng,status)
            assert len(ids)==len(set(ids))==rows
            generated=z.iloc[rng.permutation(ids)].reset_index(drop=True)
            assert (h.states(generated,c,p['triple'])==7).all()
            if s==81012:
                extras.append(generated)
                continue
            details.append(dict(**meta,seed=s,n=k,**res))
            generated.to_pickle(folder/f'{s}_part{j}.pkl')
            # Replay the exact archived control draw by index lookup in the recomputed Type 1 pool.
            matched=pd.read_pickle(Path(os.environ['PRIOR_W'])/'output'/n/f'fold{g}'/f'{s}_control{j}.pkl')
            assert len(matched)==k and matched.merge(ctrl.drop_duplicates(),how='left',indicator=True)._merge.eq('both').all()
            matched.to_pickle(folder/f'{s}_control{j}.pkl')
    if extras:
        mixed=pd.concat(extras,ignore_index=True).sample(frac=1,random_state=81013).reset_index(drop=True)
        assert len(mixed)==10000
        mixed.to_pickle(folder/'sparse.pkl')
    for s in SEEDS:
        shutil.copyfile(src/f'{s}_0.pkl',folder/f'{s}_0.pkl')
        for tag,tail in [('part','1'),('control','match1')]:
            z=pd.concat([pd.read_pickle(folder/f"{s}_{tag}{p['rank']}.pkl") for p in active],ignore_index=True)
            assert len(z)==3000
            z.sample(frac=1,random_state=s+111).reset_index(drop=True).to_pickle(folder/f'{s}_{tail}.pkl')
    pd.DataFrame(contract).to_csv(folder/'contract.csv',index=False)
    pd.DataFrame(details).to_csv(folder/'changes.csv',index=False)
    rows=[]
    for p in active:
        p['allocation']=3000//len(active)
        for key in ['rule_ko','target','valid_check','check','skip_change']:p.pop(key,None)
        rows.append(p)
    pd.DataFrame(rows).to_csv(folder/'gen.csv',index=False)
    (folder/'primary_done').touch()
    print(n,g,flush=True)

if __name__=='__main__':
    for n,g in h.JOBS:run(n,g)
    for tag in ['changes','contract']:
        pd.concat([pd.read_csv(h.OUT/n/f'fold{g}'/f'{tag}.csv') for n,g in h.JOBS],ignore_index=True).to_csv(DEST/f'{tag}.csv',index=False)
