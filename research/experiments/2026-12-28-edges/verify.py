"""Verify public aggregates and matching coordinates without the source data."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import fitz
from openpyxl import load_workbook

HERE=Path(__file__).resolve().parent
OLD=HERE.parent/'2026-12-28-types'
K=['dataset','fold','branch','rank']

def read(tag,base=HERE):
    return pd.read_csv(base/'results'/f'{tag}.csv')

def check():
    for tag in ['selected','assignment','splits','benchmark','benchmark_folds','groups','attempts']:
        pd.testing.assert_frame_equal(read(tag),read(tag,OLD))
    p=read('selected')
    e=read('edge_decisions')
    assert e.action.value_counts().to_dict()=={'유지':65,'기존 계수 조정':5,'직접 연결 추가':2}
    assert len(p.merge(e,on=K+['source','condition'],validate='1:1'))==72
    assert (p.train.gt(0)==p.branch.eq('A')).all()
    changes=e[e['shift']!=0]
    assert (changes[['gain_a','gain_b']]>0).all().all()
    assert np.allclose(changes['shift'],changes.diff_full.clip(-np.log(3),np.log(3)))
    assert changes.existing.eq(changes.action.eq('기존 계수 조정')).all()
    assert not changes.prior_inputs.str.contains('PAY_0|PAY_AMT1|BILL_AMT1|income|Revenue|default|PageValues').any()
    records=json.loads((HERE/'results'/'graphs.json').read_text())
    assert len(records)==72
    for r in records:
        before=set(r['parent_columns_before'])
        after=set(r['parent_columns_after'])
        assert before.issubset(after)
        if r['action']=='직접 연결 추가':
            assert after-before=={r['inspected_parent']} and r['child']=='PAY_AMT2'
        else:assert after==before
    q=read('node_effects')
    assert len(q)==21 and (q.groupby(K).size()==3).all()
    assert (q.process_previous=='조정').sum()==18 and (q.process=='조정').all()
    np.testing.assert_allclose(q.goal_previous,q.goal)
    detail=read('comparison')
    assert detail.eligible_for_transfer.sum()==3
    assert (detail[detail.branch=='B'].hidden==0).all()
    for key in ['pre','post','pre_previous','post_previous']:
        np.testing.assert_allclose(detail[key+'_mae'].mean(),(q[key]-q.goal).abs().mean())
    kept=e.loc[e['shift']==0,K]
    for tag in ['adjustment','seeds','behavior','cases','equal']:
        def subset(base):
            return kept.merge(read(tag,base),on=K).reset_index(drop=True)
        pd.testing.assert_frame_equal(subset(HERE),subset(OLD))
    s=read('seeds').query('arm=="시나리오"')
    assert not s.train_copies.any()
    assert s.groupby('branch').generated.sum().to_dict()=={'A':135000,'B':135000}
    assert s.groupby(['dataset','fold','branch','seed']).generated.sum().eq(3000).all()
    assert s.merge(changes[K],on=K).generated.sum()==24000
    cases=read('cases')
    for branch,expected in [('A',[39,34,29,28,23]),('B',[33,14,12,9,4])]:
        v=cases[cases.branch==branch]
        assert [len(v),sum(v.hidden>0),sum(v.ours_once>0),sum(v.ours_repeat>0),sum(v.ours_repeat>=2)]==expected
        row=read('summary').query('dataset=="All" and branch==@branch').iloc[0]
        assert [row.selected,row.hidden_present,row.reached_once,row.repeated,row.multiple_repeated]==expected
    tasks=read('tasks')
    assert len(tasks)==30 and tasks.comparable.sum()==27
    u=read('utility_seeds').query('arm!="실측만"')
    assert u.groupby(['dataset','branch','scope','fold','seed']).added.nunique().eq(1).all()
    panels=read('panels')
    assert len(panels)==12
    pdf=fitz.open(HERE/'Joint_UMAP_by_dataset.pdf')
    assert len(pdf)==3
    for page,(n,rows) in zip(pdf,[('Credit',30000),('Adult',48842),('Shoppers',12330)]):
        assert (HERE/'figures'/f'{n}.png').stat().st_size>100000
        assert all(k in page.get_text() for k in [n,'Clustering features','All shared attributes','Type 2-A','Type 2-B',f'{rows:,}'])
        for _,z in panels[panels.dataset==n].groupby('features'):
            assert len(z)==2 and z.real.eq(rows).all()
            assert z[['left','right','bottom','top']].nunique().eq(1).all()
            assert z[['type1','type2A','type2B']].values.tolist()==[[0,0,0],[10000,5000,5000]]
    book=load_workbook(HERE/'Results.xlsx',read_only=True)
    assert len(book.sheetnames)==16 and book.worksheets[0].max_row==8
    print('Verified 72 graph decisions, 21 paired draws, 270,000 rows, 30 task results and 12 panels.')

if __name__=='__main__':check()
