"""Aggregate counts by information available to the generator. No pooling across tasks."""
from pathlib import Path
import numpy as np
import pandas as pd
R=Path(__file__).resolve().parent/'results'
KEY=['task','dataset','fold','mask_rank']
NAMES=['Credit','Adult','Shoppers','세 표 합계']
ARMS={'실측만':'real','실측 재추출':'resample','Type 1':'ordinary','저밀도 우선 Type 1':'tail',
      '밀도 선택 전 시나리오':'plain','Type 2':'scenario'}

def read(tag):
    return pd.read_csv(R/(tag+'.csv'))

def slices(x):
    for task,data in x.groupby('task',sort=False):
        for name in NAMES:
            yield task,name,data if name==NAMES[-1] else data[data.dataset==name]

def reasons(row):
    a=[]
    if not row.reviewed_ok:a.append('단서 또는 설명 부족')
    if row.train_direction!='방향 일치':a.append('학습 근거 '+row.train_direction)
    if row.main_matches!=3:a.append(f'관계 {row.main_matches}/3')
    if row.extra_matches!=3:a.append(f'추가 행동 {row.extra_matches}/3')
    return ' · '.join(a) if a else '모두 일치'

def evidence():
    specs=read('valid').merge(read('conditions'),on=KEY+['rank','condition','supported'],validate='1:1')
    specs['verdict']=np.where(specs.supported,'통과','보류')
    specs['reason']=specs.apply(reasons,axis=1)
    specs['actual_both']=(specs.actual_main>0)&(specs.actual_extra>0)
    specs.to_csv(R/'verification.csv',index=False)
    base=read('regions')
    add=read('low_only')
    joint=base.merge(add,on=sorted(set(base)&set(add)),validate='1:1')
    assert len(joint)==54
    desc=[]
    for task,name,x in slices(joint):
        y=specs[specs.task==task]
        if name!=NAMES[-1]:y=y[y.dataset==name]
        found=y[y.held>0]
        info=dict(task=task,dataset=name,jobs=len(x),specs=len(y),present=len(found),
                  both_type1=(found.matches>0).sum(),reviewed=y.reviewed_ok.sum(),
                  train_ok=(y.train_direction=='방향 일치').sum(),synth_both=y.both_directions.sum(),
                  verified=y.supported.sum(),verified_present=found.supported.sum(),
                  actual_tested=found[['actual_main','actual_extra']].notna().all(axis=1).sum(),
                  actual_both=found.actual_both.sum(),verified_actual=(found.supported&found.actual_both).sum(),
                  generated=y.generated.sum(),precision=y.precision.mean(),distinct=y.distinct.mean(),
                  better_low=(x.scenario_low>x.tail_low).sum())
        for k in ['ordinary_low','tail_low','plain_low','scenario_low']:info[k]=x[k].mean()
        for k in ['held','missed','low_missed','ordinary_added','tail_added','strict_added','all_sparse_added',
                  'plain_added','scenario_added','ordinary_rare','tail_rare','strict_rare','all_sparse_rare',
                  'plain_rare','scenario_rare','unique_added','unique_rare','controls_only','plain_repeat',
                  'scenario_repeat','missed_110k','plain_added_110k','scenario_added_110k','plain_repeat_110k',
                  'scenario_repeat_110k','supported_repeat_110k']:
            info[k]=x[k].sum(min_count=1)
        if task=='지정 복원':
            accepted=x.merge(y[y.supported][KEY],on=KEY)
            valid=y.dropna(subset=['scenario_tvd','matched_tvd'])
            info.update(verified_low=accepted.low_missed.sum(),verified_rare=accepted.scenario_rare.sum(),
                comparison=len(valid),tvd_win=(valid.scenario_tvd<valid.matched_tvd).sum(),
                scenario_tvd=valid.scenario_tvd.mean(),matched_tvd=valid.matched_tvd.mean(),
                free_repeat=y.free_repeat.sum())
        desc.append(info)
    pd.DataFrame(desc).to_csv(R/'summary.csv',index=False)

def utility(stem):
    df=read(stem)
    output=[]
    for task,name,all_rows in slices(df):
        x=all_rows[all_rows.comparable]
        cmp=x.pivot(index=KEY,columns='arm',values='hits').rename(columns=ARMS).reindex(columns=ARMS.values())
        gain=cmp.scenario-cmp.ordinary
        s=x[x.arm=='Type 2']
        output.append(dict(task=task,dataset=name,jobs=len(all_rows)//6,usable=len(cmp),
                      **cmp.mean().to_dict(),gain=gain.mean(),wins=(gain>0).sum(),ties=(gain==0).sum(),
                      losses=(gain<0).sum(),unique_win=(cmp.scenario>cmp.drop(columns='scenario').max(axis=1)).sum(),
                      ci_above=(s.type1_lo>0).sum() if stem=='outer' else None,
                      ci_below=(s.type1_hi<0).sum() if stem=='outer' else None))
    pd.DataFrame(output).to_csv(R/(stem+'_summary.csv'),index=False)
    means=df[df.comparable].groupby(['task','dataset','arm'],as_index=False)[['auc','ap']].mean()
    means.to_csv(R/(stem+'_auc.csv'),index=False)

if __name__=='__main__':
    evidence()
    utility('outer')
    utility('inner')
