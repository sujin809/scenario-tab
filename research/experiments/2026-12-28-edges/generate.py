"""Reuse the frozen experiment and replace only approved node kernels, before downstream draws."""
import os
import shutil
from pathlib import Path
from multiprocessing import get_context
import pandas as pd
import numpy as np

from generate_types import draw,inputs,conditional,keyed,flags,contrast_sample,SEEDS
from discover import catalog,rules,h,OUT
from policy import R,OLD,KEY,legal
from node_tilt import tilt_node

BASE=Path(os.environ['S0'])/'output'

def install(model,edge,d,p):
    x,y=edge.parent,edge.child
    assert legal(model.label,x,y) and y not in model.events
    assert d[p['x']][1]==x and d[p['y']][1]==y
    def update(raw,frame):
        return tilt_node(raw,h.mask(frame[x],d[p['x']][2]),
                         lambda vals:h.mask(vals,d[p['y']][2]),
                         edge.center,edge.shift,model.s.rng)
    if model.label=='Credit':
        original=model.s.money
        def step(col,frame,month,raw):
            if col!=y:
                return raw(frame,month)
            return update(lambda ids:raw(frame.iloc[ids],month),frame)
        model.s.money=lambda frame,fixed:original(frame,fixed,payment_step=step)
    else:
        old=model.models[y]
        def node(inp,frame,n,rng):
            def sample(ids):
                return old({k:v[ids] for k,v in inp.items()},
                           {k:v[ids] for k,v in frame.items()},len(ids),rng)
            return update(sample,frame)
        model.models[y]=node

def part(job):
    n,g=job
    src=BASE/n/f'fold{g}'
    dst=OUT/n/f'fold{g}'
    dst.mkdir(exist_ok=True,parents=True)
    shutil.copyfile(src/'base.pkl',dst/'base.pkl')
    plans=pd.read_csv(OLD/'selected.csv').merge(pd.read_csv(R/'edge_decisions.csv')[KEY+[
        'action','parent','child','center','shift']],on=KEY,validate='1:1')
    logs=[]
    train=h.train(n,g)
    t=h.clean(n,train)
    c,d=catalog(n,t)
    c.update(h.lexicon(n,t)[0])
    keys=keyed(train.drop(columns='PageValues',errors='ignore'))
    for side in ['A','B']:
        old=src/side
        new=dst/side
        new.mkdir(exist_ok=True)
        branch=plans[(plans.dataset==n)&(plans.fold==g)&(plans.branch==side)]
        for f in old.glob('*.pkl'):
            if '_pool' not in f.name and '_part' not in f.name and not f.name.endswith('_1.pkl'):
                shutil.copyfile(f,new/f.name)
        for a in branch.itertuples():
            j=a.rank
            p=rules(n,g)[j-1]
            p['triple']=a.triple
            bits=h.states(t,c,a.triple)
            assert int(sum(bits==7))==a.train and (a.train==0)==(side=='B')
            if a.shift:
                model=conditional.Cohort(n,train)
                model.cat=c
                model.fit(a.triple)
                # Lock the replay: check old node sampler before installing the scenario rule.
                check=draw(model,j,101,keys,3400)
                pd.testing.assert_frame_equal(check,pd.read_pickle(old/f'101_pool{j}.pkl'),check_exact=True)
                install(model,a,d,p)
                ctr=h.cells(h.code(t,d,p['relation'])[np.isin(bits,[3,5,6])])
                p.update(local=h.delta(ctr),smaller=int(ctr.sum(axis=1).min()))
                p['target']=p['base']+(p['local']-p['base'])*p['smaller']/(p['smaller']+50)
                assert a.status=='방향 일치'
            for s in SEEDS:
                filename=f'{s}_part{j}.pkl'
                if a.shift:
                    z=draw(model,j,s,keys,3400)
                    assert len(z)>=3000 and inputs(z,c,p).all()
                    rng=np.random.default_rng([s,4303,j])
                    ix,info=contrast_sample(z,d,p,a.size,rng,a.status)
                    assert len(set(ix))==a.size
                    gen=z.iloc[rng.permutation(ix)].reset_index(drop=True)
                    gen.to_pickle(new/filename)
                    logs.append(dict(dataset=n,fold=g,branch=side,rank=j,seed=s,**info))
                else:
                    shutil.copyfile(old/filename,new/filename)
                    gen=pd.read_pickle(new/filename)
                assert len(gen)==a.size and inputs(gen,c,p).all() and not flags(gen,keys).any()
        for s in SEEDS:
            z=pd.concat([pd.read_pickle(new/f'{s}_part{j}.pkl') for j in branch['rank']],ignore_index=True)
            assert len(z)==3000
            z=z.sample(frac=1,random_state=s+111).reset_index(drop=True)
            if not branch['shift'].any():
                pd.testing.assert_frame_equal(z,pd.read_pickle(old/f'{s}_1.pkl'),check_exact=True)
            z.to_pickle(new/f'{s}_1.pkl')
        (new/'primary_done').touch()
    (dst/'complete').touch()
    print(n,g,'changed:',len(logs)//3,flush=True)
    return logs

def generate():
    for tag in ['selected','attempts','groups','assignment','benchmark','benchmark_folds','splits']:
        shutil.copyfile(OLD/f'{tag}.csv',R/f'{tag}.csv')
    jobs=sorted(h.JOBS,key=lambda pair:pair not in [('Credit',0),('Adult',0),('Shoppers',2)])
    with get_context('fork').Pool(3) as workers:
        log=pd.DataFrame([a for batch in workers.map(part,jobs,chunksize=1) for a in batch])
    before=pd.read_csv(OLD/'adjustment.csv')
    idx=KEY+['seed']
    delta=before.merge(log,on=idx,suffixes=('_previous',''),validate='1:1')
    assert len(delta)==3*pd.read_csv(R/'edge_decisions.csv')['shift'].ne(0).sum()
    np.testing.assert_allclose(delta.goal_previous,delta.goal)
    delta.to_csv(R/'node_effects.csv',index=False)
    keep=before.merge(log[idx],on=idx,how='left',indicator=True)._merge=='left_only'
    pd.concat([before[keep],log],ignore_index=True).sort_values(idx).to_csv(R/'adjustment.csv',index=False)

if __name__=='__main__':generate()
