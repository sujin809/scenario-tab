"""Recompute consistency checks from aggregate outputs. No original rows required."""
from pathlib import Path
import sys
import pandas as pd
import numpy as np

def verify(directory):
    def read(key):
        return pd.read_csv(directory/(key+'.csv'))
    a=read('risk')
    sizes=[6001,5961,5160,5936,6942]
    assert a.arm.nunique()==7 and len(a)==105
    assert not a.duplicated(['scope','group','arm']).any()
    assert (a[a.scope=='all'].groupby('group').n.first()==sizes).all()
    assert (a[a.arm=='real'].added==0).all()
    assert (a[(a.scope=='all')&(a.arm=='context')].added.tolist()==[161,89,1200,1200,1200])
    assert (a[a.arm!='real'].groupby('group').added.nunique()==1).all()
    assert (a.cut_ties>=1).all()
    assert (a[(a.scope=='all') & a.arm.isin(['real','context'])].cut_ties==1).all()
    counts=read('risk_scopes')
    assert (counts.scope=='all').sum()==5 and counts.eligible.sum()==len(a)//7
    assert (counts[counts.scope=='matched'].n.tolist()==[10,0,452,1887,2920])
    assert len(read('risk_seeds'))==len(a)*5
    c=read('risk_uncertainty')
    assert len(c)==len(a)*6//7
    for row in c.itertuples():
        subset=a[(a.group==row.group)&(a.scope==row.scope)].set_index('arm')
        assert np.isclose(row.delta_hits,subset.loc['context','hits10']-subset.loc[row.reference,'hits10'])
        assert row.lo<=row.hi
    b=read('discovery')
    assert not b.duplicated(['scope','group','method','fold']).any()
    assert len(b)==200 and b.method.nunique()==4
    assert (b[b.scope=='all'].n==6000).all()
    audit=read('discovery_audit')
    assert len(audit)==25 and (audit.syn_n<=1200).all()
    assert (audit.groupby('group').positives.sum()==sizes).all()
    assert (audit.groupby('group').test.sum()==30000).all()
    for df in [a,b,read('risk_seeds')]:
        for pc in (5,10,20):
            assert np.allclose(df['k'+str(pc)],(df.n*pc//100).clip(lower=1))
            assert np.allclose(df['hits'+str(pc)],df['precision'+str(pc)]*df['k'+str(pc)])
            assert np.allclose(df['hits'+str(pc)],df['recall'+str(pc)]*df.positives)
    total=read('discovery_summary')
    assert len(total)==40
    for row in total.itertuples():
        folds=b[(b.scope==row.scope)&(b.group==row.group)&(b.method==row.method)]
        assert len(folds)==5 and np.isclose(folds.ap.mean(),row.ap)
        assert np.isclose(folds.hits10.sum(),row.hits)
        assert np.isclose(row.hits/row.budget,row.precision)
    print('Verified 5 missing groups, 25 disjoint mixed evaluation pools within group, 7 risk arms and 4 retrieval methods.')
if __name__=='__main__':
    verify(Path(sys.argv[1]))
