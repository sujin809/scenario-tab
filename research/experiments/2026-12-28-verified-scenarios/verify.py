"""Audit the published figures, denominators and comparisons without any individual rows."""
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from openpyxl import load_workbook
import summarize as report

R=report.R
lab=R.parent
read=report.read

def check():
    v=read('verification')
    z=read('verification_seeds')
    m=read('release')
    keys=['branch','dataset','fold','rank']
    assert not v.duplicated(keys).any() and len(v)==72 and len(z)==216
    assert v.structural.all() and v.train_hits.eq(0).all() and v.support.ge(10).all()
    assert z.invalid.eq(0).all() and z.copies.eq(0).all()
    assert z.groupby(keys).seed.apply(lambda i:set(i)=={101,202,303}).all()
    assert z.groupby('branch').generated.sum().to_dict()=={'A':351000,'B':135000}
    passed=v.anchor & v.independent & v.training.eq('방향 일치') & v.relation_matches.eq(3) & v.extra_matches.eq(3)
    assert passed.equals(v.decision.eq('통과'))
    combined=v.merge(m,on=keys+['condition','decision'],validate='1:1')
    assert len(combined)==72 and (combined.released==combined.generated.where(combined.decision=='통과',0)).all()
    assert m.groupby('branch').released.sum().to_dict()=={'A':81000,'B':15000}
    stores=lab.parent
    a=read('a_conditions')
    old=pd.read_csv(stores/'2026-12-28-masked-type2a/results/conditions.csv')
    sort=lambda d:d.sort_values(keys[1:]).reset_index(drop=True)
    pd.testing.assert_frame_equal(sort(a),sort(old))
    b=read('b_conditions')
    assert b.loc[b.held.gt(0),'pool_condition'].gt(0).all()
    for x,expected in [(a,39),(b,33)]:
        assert len(x)==expected and x.groupby('dataset').fold.nunique().eq(5).all()
    assert len(read('a_seeds'))==117
    assert len(read('benchmark_folds'))==15
    assert len(read('benchmark'))==12
    assert read('benchmark').query("method=='Ours'").source.eq('rerun').all()
    with TemporaryDirectory() as tmp:
        report.OUTPUT=Path(tmp)
        try:
            report.regions()
            report.utility()
            for col in ('a_summary','b_summary','utility_summary','held_checks','utility_masked'):
                pd.testing.assert_frame_equal(pd.read_csv(Path(tmp)/(col+'.csv')),read(col))
        finally:
            report.OUTPUT=R
    assert list(read('a_summary').iloc[-1][['low_missed','low_control','low_generated']])==[602,209,564]
    assert list(read('b_summary').iloc[-1][['missed_110k','added_110k','repeat_110k']])==[41,34,15]
    s=read('sensitivity')
    assert len(s)==54 and (s.low_generated>s.low_control).all()
    assert len(read('sensitivity_cases'))==39*18
    tasks=read('tasks').query("scope=='집단별'")
    assert len(tasks)==54 and tasks.usable.sum()==45
    assert (tasks.type1_lo<=0).all() and (tasks.type1_hi>=0).all()
    old_b=pd.read_csv(stores/'2026-12-28-edges/results/tasks.csv').query("branch=='B'")
    for col in ['Type 1','Type 2','실측만','실측 재추출']:
        def comp(frame):return frame.set_index(['dataset','fold'])[col].sort_index()
        pd.testing.assert_series_equal(comp(tasks.query("branch=='B'")),comp(old_b))
    panel=read('panels')
    assert len(panel)==12 and len(read('map_metrics'))==3
    for _,g in panel.groupby(['dataset','features']):
        assert g[['left','right','top','bottom','real']].nunique().eq(1).all()
        assert g[['type1','type2A','type2B']].values.tolist()==[[0,0,0],[10000,5000,5000]]
    files=[*lab.glob('*.pdf'),*(lab/'figures').glob('*.png')]
    assert len(files)==12 and all(f.stat().st_size>100000 for f in files)
    assert len(load_workbook(lab/'Results.xlsx',read_only=True).sheetnames)==7
    print('Verified 15 splits, 39 specified masks, 33 proposals, 486000 rows, 54 utility comparisons and 12 figures.')

if __name__=='__main__':check()
