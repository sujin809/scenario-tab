"""Open held clusters only after training-side choices have been frozen."""
import os
from pathlib import Path
import pandas as pd
import numpy as np
from specification import HERE, PREV, PLANS, make_view, by_stratum, summarize, avg, common


def assess(h,t,sy,plan,beta):
    v=make_view(h,plan)
    hidden=by_stratum(v)
    real=by_stratum(make_view(t,plan))
    candidates=by_stratum(make_view(sy,plan))
    aligned=common(common(hidden,real),candidates)
    stats=summarize(aligned)
    out=dict(held_target=int(v.target.sum()),held_reference=int((~v.target).sum()),
             held_both=sum(len(z[0]) for z in hidden.values()),held_common=int(stats.n.sum()),
             ref_common=int(stats.control_n.sum()),n_levels=len(stats))
    if stats.empty:
        out['assessment']='공통 비교 불가'
        return out
    signed=avg(stats)
    check=avg(stats,'extra')
    out.update(held_prob=signed,held_extra=check,assessment='비교 가능',
               core_correct=(signed-.5)*plan['expected']>0,
               extra_correct=check*plan['forecast_direction']>0)
    for tag,table,b in [('train',real,0.),('before',candidates,0.),('after',candidates,beta)]:
        other=summarize(common(table,aligned),b)
        comp=stats[['stratum','n']].merge(other[['stratum','prob','extra']],on='stratum',validate='1:1')
        assert len(comp)==len(stats)
        prob=avg(comp)
        extra=avg(comp,'extra')
        out.update({tag+'_prob':prob,tag+'_extra':extra,
                    tag+'_err':abs(prob-signed),tag+'_extra_err':abs(extra-check)})
    return out


if __name__=='__main__':
    root=Path(os.environ['W'])/'input'
    plans=pd.read_csv(HERE/'training.csv')
    assert len(plans)==15 and not plans.duplicated(['dataset','fold']).any()
    rows=[]
    for r in plans.itertuples():
        src=root/r.dataset
        t=pd.read_pickle(src/f'train{r.fold}.pkl')
        sy=pd.read_pickle(src/f'fold{r.fold}'/'reference.pkl')
        h=pd.read_pickle(src/f'hidden{r.fold}.pkl')
        summary=assess(h,t,sy,PLANS[r.dataset],r.beta)
        rows.append(dict(dataset=r.dataset,fold=r.fold,process=r.process,**summary))
    result=pd.read_csv(PREV/'results/groups.csv').merge(pd.DataFrame(rows),on=['dataset','fold'],validate='1:1')
    assert len(result)==15
    result.to_csv(HERE/'evaluation.csv',index=False)
    print(result[['dataset','group','held_target','held_reference','held_common','ref_common',
                  'held_prob','train_prob','before_prob','after_prob','held_extra','after_extra']].round(4).to_string(index=False))
