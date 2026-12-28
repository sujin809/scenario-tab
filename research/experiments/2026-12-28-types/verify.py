"""Cross-check public aggregate data. No raw inputs, network or model calls."""
from output_tables import K, read, R
import pandas as pd
import numpy as np
import fitz
from openpyxl import load_workbook
from pathlib import Path

def check():
    root=R.parent
    s=read('selected')
    prev=root.parent/'2026-12-28-aligned'/'results'
    for tag in ['assignment','groups','splits','benchmark','benchmark_folds']:
        pd.testing.assert_frame_equal(read(tag),pd.read_csv(prev/f'{tag}.csv'))
    assert s.groupby('branch').size().to_dict()=={'A':39,'B':33}
    assert (s.train.gt(0)==s.branch.eq('A')).all()
    assert (s[['ab','ac','bc']].min(axis=1)>=10).all()
    assert not s.duplicated(K).any() and not s.duplicated(['branch','dataset','fold','triple']).any()
    groups=s.groupby(['branch','dataset','fold'])['size'].sum()
    assert len(groups)==30 and groups.eq(3000).all()
    p=read('attempts')
    assert p.groupby(K).ngroups==90 and len(p[p.result=='선택'])==72
    assert not p.query("branch=='B' and result=='선택'").train.any()
    assert p.query("branch=='B' and result=='선택'").pilot.ge(200).all()
    a=read('scenario_evaluation')
    seeds=read('seeds')
    x=seeds[seeds.arm=='시나리오']
    assert (x.groupby(K).size()==3).all() and not x.train_copies.any()
    assert x.groupby('branch').generated.sum().to_dict()=={'A':135000,'B':135000}
    assert x.groupby('branch').hidden_copies.sum().to_dict()=={'A':227,'B':11}
    merged=a.set_index(K).join(x.groupby(K).agg(low=('real_hits','min'),high=('real_hits','max'),
                           synthetic=('near','sum'),total=('generated','sum')))
    assert (merged.ours_repeat<=merged.low).all() and (merged.ours_once>=merged.high).all()
    assert (merged.ours_once<=merged.hidden).all()
    assert (merged.ours_known_repeat<=merged.known).all()
    assert (merged.synthetic==merged.ours_near).all() and (merged.total==merged.ours_generated).all()
    assert (merged.matched_repeat.isna()==merged.type1_pool.eq(0)).all()
    for side,target in [('A',[39,34,29,28,23]),('B',[33,14,12,9,4])]:
        v=a[a.branch==side]
        got=[len(v),sum(v.hidden>0),sum(v.ours_once>0),sum(v.ours_repeat>0),sum(v.ours_repeat>=2)]
        assert got==target
        summary=read('summary').query("branch==@side and dataset=='All'").iloc[0]
        assert [summary.selected,summary.hidden_present,summary.reached_once,summary.repeated,summary.multiple_repeated]==target
        assert len(v[v.ours_repeat>0].query('adjusted>0'))=={'A':13,'B':2}[side]
    b=a[a.branch=='B']
    assert len(b[b.type1_pool==0])==2 and (b[b.type1_pool==0].hidden==0).all()
    assert (b.known>=2).sum()==6 and (b.ours_known_repeat>0).sum()==5
    assert ((b.known>=2)&(b.ours_known_repeat>0)).sum()==5
    assert len(b[b.ours_repeat>0].groupby(['dataset','fold']))==8
    assert len(b[b.ours_repeat>=2])==4 and (b[b.ours_repeat>=2].adjusted==0).all()
    assert b[b.hidden==650][['ours_repeat','matched_repeat','basic_repeat']].values.tolist()==[[502,534,11]]
    assert a[(a.train==8)&(a.hidden==37)][['ours_repeat','matched_repeat','real_repeat']].values.tolist()==[[36,7,0]]
    assert len(read('behavior').query("sufficient and branch=='B'"))==1
    assert len(read('tasks'))==30
    for side,counts in [('A',(3,5,6)),('B',(2,8,3))]:
        q=read('tasks').query("branch==@side and comparable")
        assert (sum(q.gain>0),sum(q.gain==0),sum(q.gain<0))==counts
        assert (q.type1_lo<=0).all() and (q.type1_hi>=0).all()
        z=read('utility_seeds').query('branch==@side and arm!="실측만"')
        assert z.groupby(['dataset','fold','scope','seed']).added.nunique().max()==1
    pdf=fitz.open(root/'Joint_UMAP_by_dataset.pdf')
    assert len(pdf)==3
    for page,n in zip(pdf,['Credit','Adult','Shoppers']):
        assert all(x in page.get_text() for x in [n,'Type 2-A','Type 2-B','10,000'])
    wb=load_workbook(root/'Results.xlsx',read_only=True)
    assert len(wb.sheetnames)==13
    assert [w.max_row for w in wb.worksheets[:5]]==[11,36,42,33,15]
    print('Verified 45 proposals per branch, all 30 budgets, 270,000 rows, outcome counts, utility, maps and workbook.')

if __name__=='__main__':check()
