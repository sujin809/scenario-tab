"""Describe actual rows after clustering. Never used by the generators."""
import os
from pathlib import Path
import numpy as np
import pandas as pd
from regions import LOCATIONS, OUTPUT, fit


def population(name):
    folder=Path(os.environ['REAL'])/name
    z=np.load(Path(os.environ['NEXT'])/'shared-masks'/f'{name}.npz')
    old=z['labels']
    np.testing.assert_array_equal(old,np.load(folder/'labels1227.npy'))
    chunks=[]
    for idx in range(5):
        subset=pd.read_pickle(folder/f'hidden{idx}.pkl').copy()
        subset.index=np.flatnonzero(old==idx)
        chunks.append(subset)
    full=pd.concat(chunks).sort_index()
    np.testing.assert_array_equal(full.index,np.arange(len(old)))
    ref=int(z['rep'])
    pd.testing.assert_frame_equal(full.loc[old!=ref].reset_index(drop=True),
                                  pd.read_pickle(folder/f'train{ref}.pkl'))
    km=fit(z['real'])
    rank=np.argsort(km.cluster_centers_[:,0])
    new=np.argsort(rank)[km.labels_]
    return full,old,new


def rules(name,t):
    """Labels selected descriptively after seeing real trait frequencies."""
    if name=='Credit':
        male=t.SEX.eq('male')
        female=t.SEX.eq('female')
        single=t.MARRIAGE.eq('single')
        married=t.MARRIAGE.eq('married')
        pay=t[['PAY_6','PAY_5','PAY_4','PAY_3','PAY_2']]
        def frequent(s):
            return pay.apply(lambda z:z.str.contains(s,regex=False)).sum(axis=1).ge(3)
        roll=frequent('revolving credit')
        return [
            ('대학 학력의 기혼 여성',female & married & t.EDUCATION.eq('university')),
            ('고등학교 학력의 여성',female & t.EDUCATION.eq('high school')),
            ('미혼 남성',male & single),
            ('대학원 학력의 미혼 여성',female & single & t.EDUCATION.eq('graduate school')),
            ('기혼 남성',male & married)
        ],[
            ('이월이 잦은 미혼 여성',roll & single & female),
            ('이월이 잦은 기혼 고객',roll & married),
            ('연체가 반복된 고객',frequent('delay')),
            ('전액 납부가 잦은 고객',frequent('paid in full')),
            ('카드 미사용이 잦은 고객',frequent('no consumption'))
        ]
    if name=='Adult':
        male=t.sex.eq('Male')
        female=t.sex.eq('Female')
        single=t['marital-status'].eq('Never-married')
        divorced=t['marital-status'].eq('Divorced')
        married=male & t['marital-status'].isin(['Married-civ-spouse','Married-AF-spouse'])
        missing=t.workclass.eq('?') & t.occupation.eq('?')
        skilled=t.occupation.isin(['Craft-repair','Machine-op-inspct'])
        return [
            ('관리·전문직 기혼 남성',married & t.occupation.isin(['Exec-managerial','Prof-specialty'])),
            ('미혼 남성',single & male),
            ('미혼 또는 이혼 여성',female & (single | divorced)),
            ('직종과 고용 형태 모두 미기재',missing),
            ('기능·기계 조작직 기혼 남성',married & skilled)
        ],[
            ('직종과 고용 형태 모두 미기재',missing),
            ('미혼 또는 이혼 여성',female & (single | divorced)),
            ('미혼 남성',single & male),
            ('배우자와 동거하는 기혼 남성',married),
            ('기능·기계 조작직 기혼 남성',married & skilled)
        ]
    returning=t.VisitorType.eq('Returning_Visitor')
    newcomer=t.VisitorType.eq('New_Visitor')
    weekend=t.Weekend.eq('True')
    return [
        ('운영체제 2의 평일 재방문',returning & t.OperatingSystems.eq('2') & ~weekend),
        ('브라우저 1을 쓴 재방문',returning & t.Browser.eq('1')),
        ('주말 재방문',returning & weekend),
        ('5월 평일 방문',t.Month.eq('May') & ~weekend),
        ('신규 방문',newcomer)
    ],[
        ('5월 재방문',returning & t.Month.eq('May')),
        ('11월 재방문',returning & t.Month.eq('Nov')),
        ('운영체제 3을 쓴 재방문',returning & t.OperatingSystems.eq('3')),
        ('신규 방문',newcomer),
        ('브라우저 1을 쓴 재방문',returning & t.Browser.eq('1'))
    ]


def profile():
    obs=pd.read_csv(Path(__file__).resolve().parent.parent/'2026-12-28-observed/results/folds.csv')
    rows=[]
    for name,positions in LOCATIONS.items():
        t,old,new=population(name)
        original=obs.query('dataset==@name').set_index('fold')
        for layout,ids,labels in zip(['original','joint'],[old,new],rules(name,t)):
            for i,(description,sel) in enumerate(labels):
                subgroup=ids==i
                group=positions[i] if layout=='joint' else original.loc[i].group
                assert len(t)==len(sel) and not sel.isna().any()
                rows.append(dict(dataset=name,layout=layout,region=group,
                                 common_feature=description,group_size=int(subgroup.sum()),
                                 group_matches=int(sel[subgroup].sum()),group_pct=100*sel[subgroup].mean(),
                                 all_rows=len(t),all_matches=int(sel.sum()),all_pct=100*sel.mean(),
                                 other_pct=100*sel[~subgroup].mean()))
    df=pd.DataFrame(rows)
    df.to_csv(OUTPUT/'features.csv',index=False,float_format='%.4f')
    print(df[['dataset','region','common_feature','group_size','group_matches','group_pct','all_pct']].round(2).to_string(index=False))


if __name__=='__main__':
    profile()
