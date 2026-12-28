"""Tables for the report. Only aggregate files are needed."""
from pathlib import Path
import pandas as pd

R=Path(__file__).resolve().parent/'results'
OUTPUT=R

def read(stem):
    return pd.read_csv(R/(stem+'.csv'))

def save(stem,data):
    pd.DataFrame(data).to_csv(OUTPUT/(stem+'.csv'),index=False)

def by_data(df):
    for n in ('Credit','Adult','Shoppers'):
        yield n,df.loc[df.dataset==n]
    yield '전체',df

def regions():
    v=read('verification')
    a=read('a_regions').merge(read('a_conditions'),validate='1:1')
    assert (a.withheld==a.held).all()
    b=read('b_conditions')
    audit=[]
    for side,x in [('A',a),('B',b)]:
        r=x.merge(v.query('branch==@side'),validate='1:1')
        assert len(r)==len(x)
        r['evaluable']=r.actual_relation.notna()&r.actual_extra.notna()
        r['confirmed_signs']=(r.actual_relation>0)&(r.actual_extra>0)
        audit.append(r[['branch','dataset','fold','rank','condition','decision','held','actual_relation',
                        'actual_extra','evaluable','confirmed_signs']])
    save('held_checks',pd.concat(audit,ignore_index=True))
    rows=[]
    for name,x in by_data(a.merge(v,validate='1:1')):
        m=x[x.matched_size>=20]
        ok=x[x.decision=='통과']
        rows.append(dict(dataset=name,cases=len(x),held=x.held.sum(),low_control_rate=x.low_control_rate.mean(),
               low_generated_rate=x.low_generated_rate.mean(),low_missed=x.low_missed.sum(),
               low_control=x.low_control.sum(),low_generated=x.low_generated.sum(),
               low_generated_from_low=x.low_generated_from_low.sum(),low_control_from_low=x.low_control_from_low.sum(),
               with_misses=(x.low_missed>0).sum(),better=(x.low_generated>x.low_control).sum(),
               worse=(x.low_generated<x.low_control).sum(),repeat_type1=x.type1_all_three.sum(),
               repeat_type2=x.type2_all_three.sum(),precision=x.type2_precision.mean(),
               distinct_free=x.type2_distinct_free.mean()/3000,matched_cases=len(m),
               matched_tvd=m.matched_type1_tvd.mean(),scenario_tvd=m.type2_vs_matched_type1_tvd.mean(),
               tvd_wins=(m.type2_vs_matched_type1_tvd<m.matched_type1_tvd).sum(),
               passed=len(ok),passed_low_missed=ok.low_missed.sum(),passed_low_generated=ok.low_generated.sum(),
               passed_low_control=ok.low_control.sum()))
    save('a_summary',rows)
    rows=[]
    reg=read('b_regions')
    prior=read('b_previous_metrics')
    for name,x in by_data(b.merge(v,validate='1:1')):
        r=reg if name=='전체' else reg.loc[reg.dataset==name]
        m=prior if name=='전체' else prior.loc[prior.dataset==name]
        ok=x[x.decision=='통과']
        rows.append(dict(dataset=name,cases=len(x),present=(x.held>0).sum(),repeat=(x.hits_repeat>0).sum(),
               type1_90k=(x.pool_condition>0).sum(),held=r.held.sum(),low_generated_rate=r.low_generated_rate.mean(),
               missed=r.missed.sum(),added_control=r.added_control.sum(),added_generated=r.added_generated.sum(),
               missed_110k=r.missed_110k.sum(),added_110k=r.added_110k.sum(),repeat_110k=r.repeat_110k.sum(),
               precision=m.ours_near.sum()/m.ours_generated.sum(),passed=len(ok),passed_present=(ok.held>0).sum(),
               passed_repeat=(ok.hits_repeat>0).sum(),passed_repeat_110k=ok.repeat_110k.sum()))
    save('b_summary',rows)

def utility():
    tasks=read('tasks')
    rows=[]
    for side in ('A','B'):
        for name,all_tasks in by_data(tasks.query("scope=='집단별' and branch==@side")):
            x=all_tasks[all_tasks.usable]
            rows.append(dict(branch=side,dataset=name,tasks=len(all_tasks),usable=len(x),
                 real=x['실측만'].mean(),resample=x['실측 재추출'].mean(),
                 basic=x['Type 1'].mean(),scenario=x['Type 2'].mean(),gain=x.gain.mean(),
                 wins=(x.gain>0).sum(),ties=(x.gain==0).sum(),losses=(x.gain<0).sum(),
                 ci_above=(x.type1_lo>0).sum(),ci_below=(x.type1_hi<0).sum()))
    save('utility_summary',rows)
    aug=read('utility').query("scope=='가린 조합'")
    cols=['branch','dataset','fold','rank']
    use=tasks.query("scope=='가린 조합' and usable")[cols]
    save('utility_masked',aug.merge(use,on=cols,validate='m:1').groupby(['dataset','arm'],as_index=False)
        .agg(cases=('rank','size'),auc=('auc','mean'),ap=('average_precision','mean'),hits=('hits','mean')))

if __name__=='__main__':
    regions()
    utility()
