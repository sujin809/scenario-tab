"""Reconcile all public counts and ensure the published figures are present."""
import re
from pathlib import Path
import pandas as pd

HERE=Path(__file__).resolve().parent
R=HERE/'results'
PREV=HERE.parent/'2026-12-29-volume/results'
KEY=['dataset','fold']
def read(name,base=R):
    return pd.read_csv(base/(name+'.csv'))
def indexed(df,keys=KEY):
    return df.set_index(keys,verify_integrity=True).sort_index()

def check():
    b=indexed(read('coverage',PREV).query('per_type==30000'))
    df=indexed(read('result'))
    assert len(df)==len(b)==15
    for col in ['type1','hidden','group']:
        assert (b[col]==df[col]).all()
    assert (b.type2_only==df.old_only).all()
    assert (b.type2==df.type2_old).all()
    assert (b.matched_reached==df.old_specific).all()
    assert (df.type2_only==df.type2-df.both).all()
    assert (df.union==df.type1+df.type2_only).all() and (df.union<=df.hidden).all()
    assert (df.net==df.type2_only-df.old_only).all() and (df.net==df.gained-df.lost).all()
    assert (df.lost<=df.old_only).all() and (df.gained<=df.type2_only).all()
    assert (df.added_strict_gain<=df.gained).all() and (df.added_strict_gain<=df.added_only).all()
    assert (df.specific<=df.matched).all() and (df.specific<=df.type2).all()
    assert df.type2_only.between(df.only_min,df.only_max).all()
    assert df.only_mean.between(df.only_min,df.only_max).all()
    assert df.train_copies.sum()==0 and df.scenarios_old.sum()==33
    totals=read('totals').set_index('dataset')
    pd.testing.assert_frame_equal(df[totals.columns].groupby(level='dataset').sum(),totals)
    specs=read('selected')
    assert not specs.duplicated(KEY+['anchor']).any()
    assert not specs.duplicated(KEY+['triple']).any()
    assert specs[['joint','copies','invalid']].eq(0).all().all()
    assert specs[['pair1','pair2','pair3']].ge(10).all().all() and specs.smallest_half.ge(5).all()
    assert specs.groupby(KEY)['size'].sum().eq(15000).all()
    assert (specs.groupby(KEY).size()==df.scenarios_added).all()
    assert specs.groupby(KEY).size().between(5,6).all()
    proposals=pd.read_csv(HERE/'proposals'/'model.tsv',sep='\t')
    assert proposals.groupby('dataset').size().to_dict()=={'Credit':7,'Shoppers':11,'Adult':13}
    assert len(specs.merge(proposals,on=['dataset','situation','reason','stakes','anchor'],
                           validate='many_to_one'))==len(specs)
    assert specs.review.str.startswith('보류').all()
    previous=pd.read_csv(HERE.parent/'2026-12-28-edges/results/selected.csv').query('branch=="B"')
    def ids(all_specs):
        return {(a.dataset,a.fold,tuple(sorted(a.triple.split('+')))) for a in all_specs.itertuples()}
    assert not (ids(previous)&ids(specs))
    pilot=read('pilot')
    assert (pilot.approved==pilot.pilot.ge(200)).all() and pilot.approved.sum()==len(specs)
    matches=read('specific')
    assert len(matches)==len(specs)
    assert (matches.new_vs_both<=matches.only_type2).all()
    assert (matches.only_type2<=matches.reached).all()
    assert (matches.reached<=matches.hidden_matching).all()
    assert len(matches.merge(specs,on=KEY+['rank','condition'],validate='one_to_one'))==len(specs)
    events=read('conditions')
    assert events.train.eq(0).all() and events.diverse.gt(0).all()
    assert len(events)==33+len(specs)
    extra=events.query('source=="추가"')
    joined=extra.merge(matches,on=KEY+['rank','condition'],validate='one_to_one')
    assert len(joined)==len(matches) and (joined.hidden==joined.hidden_matching).all()
    overlap=indexed(read('overlap'))
    assert (overlap.hidden_new_condition==df.added_matched).all()
    assert (overlap.hidden_new_condition_not_in_either<=df.added_matched).all()
    assert (overlap.type2_matching_any_type1.between(0,30000)).all()
    example=read('credit_example').set_index('source')
    assert example.loc['train','female_university_married']==0
    assert example.loc['type1','female_university_married']==1495
    assert example.loc['hidden_reached','rows']==df.loc[('Credit',0),'type1']
    base=indexed(read('type1'))
    assert (base.reached==df.type1).all()
    assert (base.reached==base.visible_and_reached+base.recovered_only).all()
    assert (base.visible==base.visible_and_reached+base.visible_only).all()
    assert base.type1.eq(30000).all()
    checks=indexed(read('projection_check'))
    assert (checks.visible==base.visible).all()
    assert (checks.confirmed==base.visible_and_reached).all()
    assert (checks.reached_elsewhere==base.recovered_only).all()
    assert (checks.outside_radius+checks.failed_majority==base.visible_only).all()
    assert (checks[['outside_radius','failed_majority']]>=0).all().all()
    cells=read('type1_cells')
    assert len(cells)==60 and cells.query('source=="train"')[['neither','a_only','b_only','both']].min().min()>=20
    assert (cells[['neither','a_only','b_only','both']].sum(axis=1)==cells.rows).all()
    proj=indexed(read('projection'))
    prev=indexed(read('projection',PREV).query('per_type==30000'))
    for k in ('type1','prior','diverse'):
        assert proj[k+'_near'].between(0,df.hidden).all() and proj[k+'_inside'].between(0,30000).all()
    assert (proj.type1_near==base.visible).all() and (proj.type1_inside==base.type1_in_cluster).all()
    assert (proj.prior_near==prev.near_type2).all() and (proj.prior_inside==prev.projected_type2).all()
    for dataset in totals.index:
        for tag in ('joint','clusters','comparison'):
            im=(HERE/'figures'/f'{dataset}_{tag}.png').read_bytes()
            assert im.startswith(b'\x89PNG') and len(im)>30000
    for name,pages in [('Joint_UMAP',3),('Clustering_UMAP',3),('Compare_clusters',15)]:
        doc=(HERE/(name+'.pdf')).read_bytes()
        assert len(re.findall(rb'/Type\s*/Page\b',doc))==pages
    print('Checked 15 folds, 33 original and',len(specs),'additional specifications, 9 figures, 21 PDF pages.')

if __name__=='__main__':
    check()
