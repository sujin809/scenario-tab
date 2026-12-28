"""Independent A / B quotas using only frozen proposals, the training fold and its Type 1 pool."""
from discover import catalog, R, OUT, h, rules
from aligned import direct,evidence,matched_sample,contrast_sample
from draw import conditional, SEEDS, keyed, flags
from tables import POS
from multiprocessing import get_context
import pandas as pd
import numpy as np
from pathlib import Path
import shutil,os

def inputs(t,c,p):
    return h.states(t,c,p['triple'])==7

def draw(model,j,seed,keys,n):
    rng=model.s.rng
    rng.bit_generator.state=np.random.default_rng([seed,j,630]).bit_generator.state
    model.fallback=0
    parts=[]; count=0
    for _ in range(30):
        f=model.batch(4000)
        count+=len(f)
        parts.append(f)
        if count>=n or seed==71021:break
    z=pd.concat(parts,ignore_index=True)
    if not len(z):return z
    z[model.target]=POS[model.label]
    z=z[list(model.train)]
    prob=model.s.lr.predict_proba(model.s.enc.transform(model.disc(z).drop(columns=model.target)))[:,1]
    z[model.target]=model.s.lr.classes_[(rng.random(len(z))<prob).astype(int)]
    z=z.loc[~flags(z,keys)].reset_index(drop=True)
    # Top up after exact training copies are removed, within the original 120k budget.
    for _ in range(30-len(parts)):
        if seed==71021 or len(z)>=3000:break
        more=model.batch(4000)
        if not len(more):continue
        more[model.target]=POS[model.label]
        more=more[list(model.train)]
        prob=model.s.lr.predict_proba(model.s.enc.transform(model.disc(more).drop(columns=model.target)))[:,1]
        more[model.target]=model.s.lr.classes_[(rng.random(len(more))<prob).astype(int)]
        z=pd.concat([z,more.loc[~flags(more,keys)]],ignore_index=True)
    return z.iloc[:n].copy()

def setup(n,g):
    folder=OUT/n/f'fold{g}'
    src=h.SRC/n/f'fold{g}'
    data=h.train(n,g)
    t=h.clean(n,data)
    c,d=catalog(n,t)
    old,_=h.lexicon(n,t)
    c.update(old)
    model=conditional.Cohort(n,data)
    model.cat=c
    keys=keyed(model.train)
    ref=pd.read_pickle(src/'reference.pkl')
    search=pd.read_csv(R/'search.csv')
    search=search[(search.dataset==n)&(search.fold==g)]
    logs=[]; all_tables=[]; reports=[]
    for label in ['A','B']:
        used=set()
        path=folder/label
        path.mkdir(exist_ok=True)
        active=[]
        for p in rules(n,g):
            j=p['rank']
            meta=dict(dataset=n,fold=g,rank=j,branch=label,source=p['situation'])
            if label=='A':
                options=[] if p['omit'] or not p['train_hits'] else [p['triple']]
            else:
                options=search.loc[search['rank']==j,'triple'].dropna().tolist()
            if not options:
                logs.append(dict(**meta,result=p['omit'] or '적격 후보 없음'))
                continue
            for trial,token in enumerate(options,1):
                p['triple']=token
                p['scenario']=' · '.join(c[a][0] for a in token.split('+'))
                bits=h.states(t,c,token)
                counts=np.bincount(bits,minlength=8)
                p['train_hits']=int(counts[7])
                assert (p['train_hits']>0)==(label=='A')
                assert min(counts[[3,5,6]])>=10
                attempt=dict(**meta,position=trial,condition=p['scenario'],triple=token,train=p['train_hits'])
                if frozenset(token.split('+')) in used:
                    logs.append(dict(**attempt,result='같은 분할에 중복'))
                    continue
                model.fit(token)
                test=draw(model,j,71021,keys,4000)
                attempt['pilot']=len(test)
                if label=='B' and len(test)<200:
                    logs.append(dict(**attempt,result='4천 후보에서 200행 미달'))
                    continue
                pools=[draw(model,j,s,keys,3400) for s in SEEDS]
                if min(map(len,pools))<3000:
                    logs.append(dict(**attempt,result='후보 예산 초과'))
                    continue
                for seed,z in zip(SEEDS,pools):
                    assert inputs(z,c,p).all()
                    z.to_pickle(path/f'{seed}_pool{j}.pkl')
                code=h.code(t,d,p['relation'])
                local=h.cells(code[np.isin(bits,[3,5,6])])
                p['local']=h.delta(local)
                p['smaller']=int(local.sum(1).min())
                p['skip_change']='' if p['reasoned'] else '관계 설명 부족'
                if not direct(p) and (p['smaller']<10 or local.sum(0).min()<5):
                    p['skip_change']='관계 비교 부족'
                p['target']=p['base']+(p['local']-p['base'])*p['smaller']/(p['smaller']+50)
                if np.isnan(p['local']) and not direct(p):
                    question,v,status=p['reason'],[np.nan]*3,'관계 비교 부족'
                else:
                    question,v,status=evidence(n,t,c,d,p)
                ctrl=ref.loc[inputs(ref,c,p)].reset_index(drop=True)
                ctrl.to_pickle(path/f'matches{j}.pkl')
                rec=dict(**meta,triple=token,condition=p['scenario'],train=p['train_hits'],ab=counts[6],ac=counts[5],
                         bc=counts[3],type1_pool=len(ctrl),question=question,full=v[0],half_a=v[1],half_b=v[2],status=status)
                logs.append(dict(**attempt,result='선택'))
                active.append((p,rec))
                used.add(frozenset(token.split('+')))
                break
        if not active:
            (path/'unavailable').touch()
            continue
        for p,rec in active:
            size=3000//len(active)
            rec['size']=size
            j=p['rank']
            ctrl=pd.read_pickle(path/f'matches{j}.pkl')
            for seed in SEEDS:
                rng=np.random.default_rng([seed,4303,j])
                z=pd.read_pickle(path/f'{seed}_pool{j}.pkl')
                fn=matched_sample(t,z,p,size,rng,rec['status']) if direct(p) else contrast_sample(z,d,p,size,rng,rec['status'])
                ids,change=fn
                gen=z.iloc[rng.permutation(ids)].reset_index(drop=True)
                assert len(set(ids))==size and inputs(gen,c,p).all() and not flags(gen,keys).any()
                gen.to_pickle(path/f'{seed}_part{j}.pkl')
                if len(ctrl):
                    res=ctrl.iloc[rng.integers(len(ctrl),size=size)].reset_index(drop=True)
                    res.to_pickle(path/f'{seed}_control{j}.pkl')
                reports.append(dict(dataset=n,fold=g,branch=label,rank=j,seed=seed,**change))
            all_tables.append(rec)
        info=pd.DataFrame([r for _,r in active])
        info.to_csv(path/'gen.csv',index=False)
        for s in SEEDS:
            shutil.copyfile(src/f'{s}_0.pkl',path/f'{s}_0.pkl')
            for kind,suffix in [('part','1'),('control','match1')]:
                if kind=='control' and (info.type1_pool==0).any():continue
                rows=pd.concat([pd.read_pickle(path/f"{s}_{kind}{p['rank']}.pkl") for p,_ in active],ignore_index=True)
                assert len(rows)==3000
                rows.sample(frac=1,random_state=s+111).reset_index(drop=True).to_pickle(path/f'{s}_{suffix}.pkl')
        (path/'primary_done').touch()
    for rows,name in [(all_tables,'selected'),(logs,'attempts'),(reports,'adjustment')]:
        pd.DataFrame(rows).to_csv(folder/f'{name}.csv',index=False)
    print(n,g,len(all_tables),[r['type1_pool'] for r in all_tables if r['branch']=='B'],flush=True)

def collect():
    for name in ['selected','attempts','adjustment']:
        pd.concat([pd.read_csv(OUT/n/f'fold{g}'/f'{name}.csv') for n,g in h.JOBS],ignore_index=True).to_csv(R/f'{name}.csv',index=False)

if __name__=='__main__':
    with get_context('fork').Pool(3) as pl:
        pl.starmap(setup,sorted(h.JOBS,key=lambda j:(j[1]!=0,j[0]!='Credit')),chunksize=1)
    collect()
