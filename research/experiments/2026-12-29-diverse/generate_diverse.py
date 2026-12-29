"""Fit new scenarios using four groups only. Frozen first 15k Type 2 + 15k new."""
import os
from multiprocessing import get_context
import numpy as np
import pandas as pd
from diversify import choices,read_plans,catalog,h,ROOT,HERE,ex,NAMES
from verification import verify
from more import SEEDS

ORDER=[(n,g) for g in (0,2,1,3,4) for n in NAMES]
ORDER.sort(key=lambda pair:pair[1]!=ex.REP[pair[0]])
NEW=SEEDS[-5:]
MAX_SCENARIOS=6


def fit(n,g):
    out=ROOT/f'{n}_{g}'
    out.mkdir(exist_ok=True)
    if (out/'complete').exists():
        return
    key=(n,g,0)
    train=ex.fit_table(key)
    t=h.clean(n,train)
    cards=ex.cards(key)
    assert cards['size'].sum()==3000
    plans=read_plans(n,g)
    c,_=catalog(n,t)
    keys=ex.keyed(train.drop(columns='PageValues',errors='ignore'))
    ref=pd.read_pickle(ex.dest(key)/'type2_reference.pkl')
    density=ex.Density(n,train,ref)
    trials=[]
    accepted=[]
    gen=choices(n,t,plans,cards.triple)
    item=next(gen,None)
    attempts={}
    while item and len(accepted)<MAX_SCENARIOS:
        j=item['rank']
        attempts[j]=attempts.get(j,0)+1
        if attempts[j]>4:
            try:
                item=gen.send(False)
            except StopIteration:
                break
            continue
        p=dict(item,dataset=n,fold=g,scenario=item['condition'],reasoned=bool(item['reason']),
               compatible=True,plausible=False,caution='별도 의미 검토 없음')
        query={k:c[k] for k in item['triple'].split('+')}
        state=h.states(t,c,p['triple'])
        ct=np.bincount(state,minlength=8)
        assert ct[7]==0 and ct[[3,5,6]].min()>=10
        model,action,d,status=ex.pilot.refit(n,train,query,p)
        test=ex.draw(model,j,71021,keys,4000)
        ok=len(test)>=200
        trials.append(dict(dataset=n,fold=g,rank=j,condition=item['condition'],pilot=len(test),
                           approved=ok,options=item['options']))
        if ok:
            accepted.append((p,query,model,action,d,status,ct))
        try:
            item=gen.send(ok)
        except StopIteration:
            break
    assert accepted, (n,g,'no feasible new scenarios')
    rows=[]
    groups=[[] for _ in NEW]
    nums=np.full(len(accepted),3000//len(accepted))
    nums[:3000%len(nums)]+=1
    for k,(p,q,model,action,d,status,ct) in zip(nums,accepted):
        k=int(k)
        j=p['rank']
        chosen=[]
        calibrated=0
        for i,s in enumerate(NEW):
            rng=np.random.default_rng([s,2901,j])
            z=ex.draw(model,j,s+29000,keys,2*k)
            if len(z)<2*k:
                z=pd.concat([z,ex.draw(model,j,s+39000,keys,2*k-len(z))],ignore_index=True)
            assert len(z)==2*k
            ix,info=ex.contrast_sample(z,d,p,k,rng,status)
            calibrated+=int(info['process']=='조정')
            ids=ex.prioritize(density.low(z),ix,ex.cells(n,p,z,d),rng)
            frame=z.iloc[ids].reset_index(drop=True)
            chosen.append(frame)
            groups[i].append(frame)
        reports=[]
        # The original verifier accepts three batches. Check both triples, count the middle once.
        for a in (0,2):
            rec,logs=verify(n,train,q,chosen[a:a+3],status,p)
            assert rec['structural'] and rec['train_hits']==0 and rec['independent']
            reports.extend(logs if a==0 else logs[1:])
        assert len(reports)==5
        rows.append(dict(dataset=n,fold=g,rank=j,condition=p['scenario'],triple=p['triple'],
                         anchor=p['anchor'],situation=p['situation'],reason=p['reason'],stakes=p['stakes'],
                         pair1=ct[6],pair2=ct[5],pair3=ct[3],joint=ct[7],smallest_half=p['smallest_half'],
                         relation=rec['relation'],extra=rec['extra'],training=status,action=action,
                         calibrated=calibrated,relation_matches=sum(r['relation_change']>0 for r in reports),
                         extra_matches=sum(r['extra_change']>0 for r in reports),size=k*len(chosen),
                         copies=sum(r['copies'] for r in reports),invalid=sum(r['invalid'] for r in reports),
                         review='보류 · 별도 의미 검토 없음'))
        print(n,g,j,k,p['scenario'],status,flush=True)
    for s,parts in zip(NEW,groups):
        z=pd.concat(parts,ignore_index=True)
        assert len(z)==3000
        z.to_pickle(out/f'new_{s}.pkl')
    pd.DataFrame(rows).to_csv(out/'selected.csv',index=False)
    pd.DataFrame(trials).to_csv(out/'pilot.csv',index=False)
    (out/'complete').touch()


def combine(file):
    all_data=[pd.read_csv(ROOT/f'{n}_{g}'/file) for n,g in ORDER]
    pd.concat(all_data,ignore_index=True).sort_values(['dataset','fold','rank']).to_csv(
        HERE/'results'/file,index=False)


if __name__=='__main__':
    with get_context('fork').Pool(int(os.environ.get('WORKERS_DIVERSE',3))) as pool:
        for _ in pool.starmap(fit,ORDER,chunksize=1):
            pass
    for file in ('selected.csv','pilot.csv'):
        combine(file)
