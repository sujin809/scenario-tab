"""Train-only specification, sampling and verification on the four retained regions."""
import os, traceback
from copy import copy
from unittest.mock import patch
from multiprocessing import get_context
from split_data import FOLDS, pd, np
from specify import HERE, WORK as ROOT, SOURCE, bind, stream
from diversify import catalog, h, ex
from verification import verify

SEEDS=(101,202,303)


def generate(job):
    n,g=job
    out=ROOT/f'{n}_{g}'
    out.mkdir(exist_ok=True)
    src=SOURCE/f'{n}_{g}'
    if (out/'two.done').exists():return
    print('Train',n,g,flush=True)
    train=pd.read_pickle(src/'train.pkl')
    t=h.clean(n,train)
    c,_=catalog(n,t)
    valid,proposed=bind(n,train)
    candidates=len(valid)
    gen=stream(valid)
    item=next(gen,None)
    keys=ex.keyed(train.drop(columns='PageValues',errors='ignore'))
    accepted=[]
    # Same training rows for every trial in this fold. Fit the label model and
    # money transitions once. Each scenario gets fresh conditional node models
    # and its own sampler wrapper so a changed edge cannot affect the next fit.
    # draw() resets the shared RNG for every batch and trials run serially.
    prototype=ex.pilot.conditional.Cohort(n,train)
    def clone(label,data):
        assert label==n and data is train
        cohort=copy(prototype)
        cohort.s=copy(prototype.s)
        cohort.s.d=cohort
        return cohort
    attempts={}
    trials=[]
    while item and len(accepted)<6:
        j=item['rank']
        take=False
        if attempts.get(j,0)<8:
            attempts[j]=attempts.get(j,0)+1
            p=dict(item,dataset=n,fold=g,scenario=item['condition'],reasoned=bool(item['reason']),
                   compatible=True,plausible=False,caution='별도 의미 검토 없음')
            q={k:c[k] for k in p['triple'].split('+')}
            ct=np.bincount(h.states(t,c,p['triple']),minlength=8)
            assert ct[7]==0 and ct[[3,5,6]].min()>=10
            with patch.object(ex.pilot.conditional,'Cohort',clone):
                model,action,d,status=ex.pilot.refit(n,train,q,p)
            test=ex.draw(model,j,71021,keys,4000)
            assert status=='방향 일치',status
            gap=np.nan
            if len(test)>=200:
                _,trial=ex.contrast_sample(test,d,p,len(test)//2,np.random.default_rng(71021),status)
                gap=(trial['post']-p['base'])*(1 if p['direction']=='higher' else -1)
            take=bool(np.isfinite(gap) and gap>0)
            trials.append(dict(dataset=n,fold=g,condition=p['scenario'],proposal=j,generated=len(test),signed_change=gap,selected=take))
            print('Trial',n,g,len(test),p['scenario'],flush=True)
            if take:accepted.append((p,q,model,action,d,status,ct))
        try:item=gen.send(take)
        except StopIteration:break
    assert accepted, (n,g,'no admissible plan')
    pd.DataFrame(trials).to_csv(out/'pilot.csv',index=False)
    density=ex.Density(n,train,pd.read_pickle(src/'ref.pkl'))
    reports=[]
    parts=[]
    quota=np.full(len(accepted),10000//len(accepted))
    quota[:10000%len(accepted)]+=1
    for count,entry in zip(quota,accepted):
        k=int(count)
        p,q,model,action,d,status,ct=entry
        j=p['rank']+100*len(reports)
        batches=[]
        calibrated=0
        for seed in SEEDS:
            # Independent draws, calibrate within each scenario before low-density selection.
            rng=np.random.default_rng([seed,2901,j])
            z=ex.draw(model,j,seed+29000,keys,2*k)
            if len(z)<2*k:
                top=ex.draw(model,j,seed+39000,keys,2*k-len(z))
                z=pd.concat([z,top],ignore_index=True)
            assert len(z)==2*k
            ix,info=ex.contrast_sample(z,d,p,k,rng,status)
            calibrated+=int(info['process']=='조정')
            pick=ex.prioritize(density.low(z),ix,ex.cells(n,p,z,d),rng)
            batches.append(z.iloc[pick].reset_index(drop=True))
        rec,logs=verify(n,train,q,batches,status,p)
        assert rec['structural'] and rec['independent'] and rec['train_hits']==0
        reports.append(dict(dataset=n,fold=g,proposal=p['rank'],draw_id=j,triple=p['triple'],generated=3*k,
                            pair_a=ct[6],pair_b=ct[5],pair_c=ct[3],action=action,calibrated=calibrated,
                            copies=sum(r['copies'] for r in logs),invalid=sum(r['invalid'] for r in logs),
                            source=p['source'],anchor_key=p['anchor_key'],context_key=p['context_key'],
                            proposed=proposed,candidates=candidates,agree=p['agree'],robust=p['robust'],
                            base=p['base'],local=p['local'],target=p['target'],direction=p['direction'],
                            prediction=p['prediction'],relation_key=p['relation'],extra_key=p['z'],
                            **rec))
        parts.extend(batches)
        print('Generated',n,g,p['scenario'],3*k,flush=True)
    z=pd.concat(parts,ignore_index=True)
    assert len(z)==30000
    z.to_pickle(out/'two.pkl')
    pd.DataFrame(reports).to_csv(out/'plans.csv',index=False)
    (out/'two.done').touch()
    print('Complete',n,g,flush=True)


def guarded(job):
    try:generate(job)
    except Exception:
        print(job,traceback.format_exc(),flush=True)
        return False
    return True


if __name__=='__main__':
    jobs=sorted(FOLDS,key=lambda k:(k[1]//2,k[0]!='Credit',k[1]))
    with get_context('fork').Pool(int(os.getenv('GEN_PROCS','4'))) as pool:
        ok=list(pool.imap_unordered(guarded,jobs,chunksize=1))
    assert all(ok)
    for key in ('plans','pilot'):
        pd.concat([pd.read_csv(ROOT/f'{n}_{i}'/(key+'.csv')) for n,i in FOLDS]).sort_values(
            ['dataset','fold'],kind='stable').to_csv(HERE/'results'/(key+'.csv'),index=False)
