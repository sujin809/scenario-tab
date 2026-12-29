"""Draw two more blocks under the exact same declarations. No evaluation inputs."""
from multiprocessing import get_context
from copy import copy
from unittest.mock import patch
import os
from sample_two import ex, h, bind, catalog, ROOT, SOURCE, FOLDS, np, pd, HERE, verify

BLOCKS=((404,505,606),(707,808,909))


def generate(job):
    n,g=job
    out=ROOT/f'{n}_{g}'
    src=SOURCE/out.name
    if (out/'increase.done').exists():return
    train=pd.read_pickle(src/'train.pkl')
    t=h.clean(n,train)
    c,_=catalog(n,t)
    keys=ex.keyed(train.drop(columns='PageValues',errors='ignore'))
    declarations=pd.read_csv(out/'plans.csv')
    valid,_=bind(n,train)
    density=ex.Density(n,train,pd.read_pickle(src/'ref.pkl'))
    prototype=ex.pilot.conditional.Cohort(n,train)
    def clone(label,data):
        assert label==n and data is train
        cohort=copy(prototype)
        cohort.s=copy(prototype.s)
        cohort.s.d=cohort
        return cohort
    blocks=[[],[]]
    checks=[]
    for row in declarations.itertuples():
        item,=[p for p in valid if p['rank']==row.proposal and p['triple']==row.triple]
        p=dict(item,dataset=n,fold=g,scenario=item['condition'],reasoned=bool(item['reason']),
               compatible=True,plausible=False,caution='별도 의미 검토 없음')
        q={k:c[k] for k in p['triple'].split('+')}
        with patch.object(ex.pilot.conditional,'Cohort',clone):
            model,action,d,status=ex.pilot.refit(n,train,q,p)
        assert status=='방향 일치' and np.isclose(p['target'],row.target) and action==row.action
        k,j=row.generated//3,row.draw_id
        for i,seeds in enumerate(BLOCKS):
            batches=[]
            for seed in seeds:
                rng=np.random.default_rng([seed,2901,j])
                z=ex.draw(model,j,seed+29000,keys,2*k)
                if len(z)<2*k:
                    top=ex.draw(model,j,seed+39000,keys,2*k-len(z))
                    z=pd.concat([z,top],ignore_index=True)
                assert len(z)==2*k
                ix,info=ex.contrast_sample(z,d,p,k,rng,status)
                pick=ex.prioritize(density.low(z),ix,ex.cells(n,p,z,d),rng)
                batches.append(z.iloc[pick].reset_index(drop=True))
            rec,logs=verify(n,train,q,batches,status,p)
            assert rec['structural'] and rec['independent'] and rec['train_hits']==0
            checks.append(dict(dataset=n,fold=g,condition=row.condition,block=i+2,generated=k*3,
                               copies=sum(r['copies'] for r in logs),invalid=sum(r['invalid'] for r in logs),
                               relation_matches=rec['relation_matches'],extra_matches=rec['extra_matches']))
            blocks[i].extend(batches)
    for i,parts in enumerate(blocks):
        result=pd.concat(parts,ignore_index=True)
        assert len(result)==30000
        result.to_pickle(out/f'more{i+2}.pkl')
    pd.DataFrame(checks).to_csv(out/'increase.csv',index=False)
    (out/'increase.done').touch()
    print('Ready',n,g,flush=True)


if __name__=='__main__':
    jobs=sorted(FOLDS,key=lambda j:(j[1]//2,j[0]!='Adult',j[1]))
    with get_context('fork').Pool(int(os.getenv('GEN_PROCS','3'))) as pool:
        list(pool.imap_unordered(generate,jobs,chunksize=1))
    pd.concat([pd.read_csv(ROOT/f'{n}_{g}/increase.csv') for n,g in FOLDS]).to_csv(
        HERE/'results/increase.csv',index=False)
