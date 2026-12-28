"""Offline checks for all aggregate results and public artefacts."""
from summarize_results import R, read
from openpyxl import load_workbook
import numpy as np
import pandas as pd
import fitz
def verify():
    data=read('overview')
    assert len(data)==45 and len(data[data.n>0])==41
    assert (data.groupby(['dataset','fold']).n.sum()==3000).all()
    assert len(data.query('train==0'))==3 and data.query('train==0').hidden.sum()==7
    assert data.query('train==0').eval('all_values_seen==hidden and hidden==distinct_held and all_pairs>0').all()
    new=data.query('train==0').sort_values(['dataset','fold'])
    assert new.type2_hits.tolist()==['0 / 0 / 0','0 / 1 / 0','2 / 1 / 1']
    assert new.type2_near.tolist()==[0,1,32] and new.type2_generated.tolist()==[104,3000,3000]
    assert new.type2_always.tolist()==[0,0,1] and not new.type1_once.any()
    assert (new[new.n>0].resample_once==0).all() and data.query('train>0').n.sum()*3==129000
    changes=read('changes')
    assert len(changes)==123 and changes.n.sum()==135000
    a=changes.process=='조정'
    assert a.sum()==44 and changes[a].groupby(['dataset','fold','rank']).ngroups==16
    np.testing.assert_allclose(changes[~a].pre,changes[~a].post,atol=1.e-12)
    assert not read('scores').query('arm=="ours"').copies_train.any()
    assert read('scores').query('arm=="ours"').copies_held.sum()==215
    assert len(read('benchmark'))==12 and len(read('benchmark_folds'))==15
    for key in ['benchmark','benchmark_folds']:
        pd.testing.assert_frame_equal(read(key),pd.read_csv(R.parent.parent/'2026-12-28-common'/'results'/f'{key}.csv'))
    p=read('paired')
    assert len(p)==41 and (p.query('train>0')[['before_repeat','after_repeat']]>0).sum().tolist()==[27,27]
    assert (p.query('train==0')[['before_once','after_once']]>0).sum().tolist()==[1,2]
    assert (p.query('train==0')[['before_repeat','after_repeat']]>0).sum().tolist()==[1,1]
    q=p[p.assessable==True]
    assert len(q)==18 and (q.train>0).all()
    assert np.round(q[['abs_previous','abs_synthetic','abs_control']].mean()*100,2).tolist()==[15.94,15.83,9.37]
    assert round(100*read('exact_budget').query('equal_n==4 and round=="이번"').expected_coverage.mean(),2)==2.19
    c=read('intersections').query('scope=="exact"').groupby('dataset').sum(numeric_only=True)
    assert c.type2_all.to_dict()=={'Credit':0,'Adult':247,'Shoppers':3}
    y=read('tasks').query('add_max>0')
    assert len(y)==14 and (y.gain>0).sum()==5 and (y.gain==0).sum()==5 and y.best.sum()==3
    assert (y.type1_lo<=0).all() and (y.type1_hi>=0).all()
    wb=load_workbook(R.parent/'Results.xlsx',read_only=True)
    assert len(wb.sheetnames)==16 and wb.worksheets[1].max_row==48
    for file,size in [('Type1_UMAP',1),('Joint_UMAP',1),('Joint_UMAP_by_dataset',3)]:
        assert len(fitz.open(R.parent/f'{file}.pdf'))==size
    print('Verified the three experiments, paired comparison, workbook, maps and denominators.')
if __name__=='__main__':verify()
