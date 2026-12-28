"""Check linked tables and publish aggregates, not individual examples."""
from pathlib import Path
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
OUT=HERE/'results'
NAMES=['Credit','Adult','Shoppers']
def load(tag,name='Credit'):
    return pd.read_csv(OUT/(('' if name=='Credit' else name+'_')+tag+'.csv'))

def main():
    entries=[]
    sizes=dict(zip(NAMES,[30000,48842,12330]))
    for n in NAMES:
        m=load('increment',n)
        ctrl=load('controls',n)
        full=load('all_real',n)
        assert len(ctrl)==450 and len(m)==15 and len(full)==5
        assert m.groupby('k').held.sum().eq(sizes[n]).all()
        assert (m.missed+m.covered==m.held).all()
        assert (m.add_a+m.add_b-m.both==m.either).all()
        assert (m.either-m.only_scenario==m.extra_1-m.only_extra).all()
        assert (m.either_after_110k<=m.only_scenario).all()
        for row in m.itertuples():
            block=ctrl[(ctrl.fold==row.fold)&(ctrl.k==row.k)&(ctrl.budget==10000)]
            assert block.loc[block.block==0,'added'].item()==row.extra_1
            assert block.added.min()==row.control_10000_min and block.added.max()==row.control_10000_max
        entries.append(m.assign(dataset=n))
    counts=pd.concat(entries,ignore_index=True)
    support=load('support')
    scenarios=load('matching_conditions')
    contexts=load('contexts')
    assert len(support)==15 and len(scenarios)==72 and len(contexts)==33
    assert (scenarios.train.eq(0)==scenarios.branch.eq('B')).all()
    assert contexts.train.eq(0).all()
    assert contexts.held.gt(0).sum()==14 and contexts.type1_90k.gt(0).sum()==31
    assert contexts.loc[contexts.held.gt(0),'type1_90k'].gt(0).all()
    assert (scenarios.added_same<=scenarios.missed).all()
    assert scenarios.groupby(['dataset','fold','branch']).allocated.sum().eq(5000).all()
    assert (support.same_condition<=support.either).all()
    assert (support.same_after_110k<=support.same_after_20k).all()
    assert (support.same_after_20k<=support.same_condition).all()
    assert (support.low_added_type2<=support.either).all()
    assert (support.low_added_extra<=support.extra_1).all()
    maps=load('map_density')
    pre=load('before_umap')
    assert len(maps)==198 and len(pre)==60
    for table in [maps,pre]:
        assert np.isfinite(table.select_dtypes('number')).all().all()
        np.testing.assert_allclose(table.combined,(table.type2a+table.type2b)/2)
    selected=pre.query('k==30 and quantile==.9')
    for name,g in zip(NAMES,[0,0,2]):
        cols=selected[(selected.dataset==name)&selected['view'].str.startswith('cluster')].iloc[0]
        rep=support.query('dataset==@name and fold==@g').iloc[0]
        np.testing.assert_allclose([cols.combined,cols.extra_1],[rep.low_type2,rep.low_type1_extra])
    df=counts.query('k==5').merge(support,validate='one_to_one')
    assert len(df)==15
    assert (df.same_after_110k<=df.either_after_110k).all()
    assert (df.same_after_20k<=df.only_scenario).all()
    assert (df.same_a_after_110k<=df.same_a).all() and (df.same_b_after_110k<=df.same_b).all()
    assert (df.same_after_110k<=df.same_a_after_110k+df.same_b_after_110k).all()
    cols=['dataset','group','held','missed','extra_1','either','add_a','add_b','both','same_a','same_b','same_condition',
          'only_scenario','either_after_110k','same_after_20k','same_after_110k','same_a_after_110k','same_b_after_110k','low_type1_extra','low_type2','low_type2a','low_type2b',
          'low_added_extra','low_added_type2','control_10000_min','control_10000_max','fold']
    df[cols].to_csv(OUT/'groups.csv',index=False)
    agg=df.assign(wins=df.either>df.extra_1,ties=df.either==df.extra_1).groupby('dataset',sort=False)
    table=agg[['held','missed','extra_1','either','add_a','add_b','both','same_a','same_b','same_condition',
               'only_scenario','missed_after_110k','either_after_110k','low_added_type2','low_added_extra','same_after_20k','same_after_110k','same_a_after_110k','same_b_after_110k','wins','ties']].sum()
    for k in ['low_type1_extra','low_type2','low_type2a','low_type2b']:
        table[k]=agg[k].mean()
    table.round(6).to_csv(OUT/'summary.csv')
    print(table.T.to_string())

if __name__=='__main__':main()
