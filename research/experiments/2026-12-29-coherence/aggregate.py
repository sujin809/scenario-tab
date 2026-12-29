"""Fold-paired comparisons. Sum disjoint hidden targets, average equal-size draws."""
from pathlib import Path
import os
import pandas as pd
import numpy as np

ROOT=Path(__file__).resolve().parent
CURRENT=ROOT/'results'
PREVIOUS=ROOT.parent/'2026-12-29-joint-mask/results'
DIAG=ROOT.parent/'2026-12-29-train-overlap/results'
WORK=Path(os.environ['COH'])
KEY=['dataset','fold']


def paired():
    a=pd.read_csv(CURRENT/'scores.csv').set_index(KEY)
    old=pd.read_csv(PREVIOUS/'scores.csv').set_index(KEY).loc[a.index]
    earlier=pd.read_csv(DIAG/'folds.csv').set_index(KEY).loc[a.index]
    assert (old.held==a.held).all() and (old.one_hit==a.one_hit).all()
    assert (old.two_hit==a.previous_hit).all() and (old['only']==a.previous_only).all()
    assert (a.two_hit-a.previous_hit==a.gain-a.loss).all()
    for k in ('conditions_found','matched','direct','direct_only','scenarios','two_unique','two_same_trait'):
        a['previous_'+k]=old[k]
    for k,t in [('mixing','features_mixing'),('joint_mixing','joint_mixing'),('eligible','close'),
                ('sparse_close','sparse_close')]:
        a['previous_'+k]=earlier[t]
    a['previous_sparse']=earlier.features_sparse/30000
    sensitivity=[]
    for n,i in a.index:
        for kind in ('features','joint'):
            with np.load(WORK/f'{n}_{i}_{kind}_metrics.npz') as m:
                a.loc[(n,i),'mixing' if kind=='features' else 'joint_mixing']=float(m['mixing'])
                if kind=='features':a.loc[(n,i),'sparse']=float(m['k30_p90_two'])
                for k in (5,30):
                    for q in (90,95):
                        sensitivity.append(dict(dataset=n,fold=i,space=kind,k=k,percentile=q,
                            two=float(m[f'k{k}_p{q}_two'])))
    old_sens=pd.read_csv(DIAG/'sensitivity.csv').rename(columns={'two':'previous_two'})
    sens=pd.DataFrame(sensitivity).merge(old_sens,validate='1:1')
    assert len(sens)==120
    sens.to_csv(CURRENT/'sensitivity.csv',index=False)
    tvd=pd.read_csv(CURRENT/'distribution.csv').groupby(KEY+['stage']).held_tvd.first().unstack()
    a['previous_tvd']=tvd.previous
    a['tvd']=tvd.coherence
    for prefix in ('previous_',''):
        a[prefix+'coverage']=a[prefix+('hit' if prefix else 'two_hit')]/a.held
    a['recovery_up']=a.two_hit>a.previous_hit
    a['less_mixed']=a.mixing<a.previous_mixing
    a['both_better']=a.recovery_up&a.less_mixed
    a.reset_index().to_csv(CURRENT/'comparison.csv',index=False)
    avg=['mixing','sparse','joint_mixing','tvd','coverage']
    means=avg+['previous_'+x for x in avg]
    out=a.drop(columns=['trait']+means).groupby('dataset').sum().join(a[means].groupby('dataset').mean())
    out.rename(columns={'coverage':'macro','previous_coverage':'previous_macro'},inplace=True)
    out['coverage']=out.two_hit/out.held
    out['previous_coverage']=out.previous_hit/out.held
    out.to_csv(CURRENT/'summary.csv')
    print(out[['held','previous_hit','two_hit','previous_only','only','previous_mixing','mixing','sparse',
               'previous_joint_mixing','joint_mixing','both_better']].to_string())


def hypotheses():
    df=pd.read_csv(CURRENT/'distribution.csv')
    rows=[]
    for stage,folder in [('previous',PREVIOUS),('coherence',CURRENT)]:
        p=pd.read_csv(folder/'plans.csv').merge(df[df.stage==stage],on=KEY+['condition'],validate='1:1')
        for n,r in p.groupby('dataset'):
            primary=r.relation_matches.eq(3)
            extra=r.extra_matches.eq(3)
            real=r.hidden_matches.gt(0)
            rows.append(dict(stage=stage,dataset=n,plans=len(r),train_ok=r.training.eq('방향 일치').sum(),
                         relation=primary.sum(),extra=extra.sum(),both=(primary&extra).sum(),
                         confirmed_conditions=real.sum(),both_with_real=(primary&extra&real).sum(),
                         type1_present=r.type1_matches.gt(0).sum(),
                         real_not_in_type1=(real&r.type1_matches.eq(0)).sum(),
                         free_evaluated=r.free_tvd.count(),mean_free_tvd=r.free_tvd.mean(),
                         draws=r.generated.sum(),copies=r.copies.sum(),invalid=r.invalid.sum()))
    stats=pd.DataFrame(rows)
    stats.to_csv(CURRENT/'coherence.csv',index=False)
    assert stats.draws.eq(150000).all()
    print(stats.to_string(index=False))


if __name__=='__main__':
    hypotheses()
    paired()
