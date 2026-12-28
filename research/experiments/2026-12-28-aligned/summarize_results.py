"""Case-level denominators and paired utility, without private files."""
from pathlib import Path
import pandas as pd
import numpy as np
R=Path(__file__).parent/'results'
def read(tag):return pd.read_csv(R/f'{tag}.csv')

def build():
    src=read('utility')
    u=src[src.scope=='집단별']
    tasks=u.pivot(index=['dataset','group','fold','task'],columns='arm',values='hits').reset_index()
    tasks=tasks.merge(u.loc[u.arm=='Type 2',['dataset','fold','eligible','add_min','add_max','type1_lo','type1_hi']])
    tasks['gain']=tasks['Type 2']-tasks['Type 1']
    tasks['best']=tasks['Type 2']>tasks[['실측만','실측 재추출','조건 일치 재추출','Type 1']].max(axis=1)
    tasks.sort_values(['dataset','fold']).to_csv(R/'tasks.csv',index=False)
    keys=['dataset','fold','rank']
    f=read('funnel')
    c=read('cases')
    plans=read('contract')
    report=f.merge(plans[keys+['source','question','status','n']],on=keys,validate='1:1')
    for name,arms in [('type2',['조건부 생성','소량 진단']),('type1',['기본 Type 1']),('resample',['조건 일치 재추출'])]:
        part=c[c.arm.isin(arms)]
        agg=part.groupby(keys).agg(once=('once','first'),always=('always','first'),hits=('real_hit',lambda x:' / '.join(map(str,x))),
                unique_x=('unique_x','mean'),generated=('generated','sum'),near=('synthetic_near','sum')).add_prefix(name+'_')
        report=report.join(agg,on=keys)
        report[name+'_precision']=report[name+'_near']/report[name+'_generated'].replace(0,np.nan)
    report.sort_values(['dataset','fold','rank']).to_csv(R/'overview.csv',index=False)
    print(report[report.train==0].T.to_string())
    print(report.groupby(['dataset','budget','status']).size())
    print(report[report.budget=='본 실험'].groupby(['dataset',report.train==0]).agg(total=('hidden','size'),seen=('hidden',lambda x:sum(x>0)),
        once=('type2_once',lambda x:sum(x>0)),always=('type2_always',lambda x:sum(x>0)),two=('type2_always',lambda x:sum(x>=2)),ctrl=('resample_always',lambda x:sum(x>0))))
    print(read('scores').groupby(['dataset','arm'])[['coverage','precision','unique','distance','pair']].mean().round(4))
    print(read('scores').groupby(['arm'])[['copies_train','copies_held']].sum())
    print(read('intersections').groupby(['dataset','scope']).sum(numeric_only=True).to_string())
    print(read('equal').groupby('arm')[['coverage','pair']].mean())
    print(read('equal').query('train==0').groupby(['context','arm'])[['equal_n','coverage','pair']].mean())
    a=read('behavior').query('assessable')
    print('extra n',len(a),'wins',(a.abs_synthetic<a.abs_control).sum(),a[['abs_control','abs_synthetic']].mean())
    print(read('matched')[['dataset','sample','eligible','measure','forecast']].to_string(index=False))
    print(tasks[tasks.add_max>0].gain.value_counts(),sum(tasks.best))
    return report

if __name__=='__main__':build()
