"""Check published aggregates and artifacts without private rows or model access."""
from openpyxl import load_workbook
from pathlib import Path
import json
import re
import struct
import numpy as np
import pandas as pd

R=Path(__file__).resolve().parent/'results'
KEY=['task','dataset','fold','mask_rank']
NAMES=['Credit','Adult','Shoppers','세 표 합계']
def read(tag):
    return pd.read_csv(R/(tag+'.csv'))

def verify():
    root=R.parent
    old=root.parent/'2026-12-28-expansion'/'results'
    for k in ['selection','review','valid','valid_seeds']:
        assert (R/(k+'.csv')).read_bytes()==(old/(k+'.csv')).read_bytes()
    files=read('frozen_files')
    assert len(files)==996 and files.sha256.str.fullmatch('[0-9a-f]{64}').all()
    assert files.groupby(KEY).file.apply(lambda s: set(s)>={'type2_reference.pkl','scenario_101.pkl','scenario_202.pkl','scenario_303.pkl'}).all()
    z=pd.read_csv(R/'scenario_profiles.csv',dtype={'pair':str,'returned':str})
    g=read('scenario_groups')
    assert len(z)==57 and z.table.is_unique and len(g)==228
    assert z.corrected.sum()==38 and z.corrected.equals(z.pair!=z.returned)
    assert z.task.value_counts().to_dict()=={'자체 제안':15,'지정 복원':39,'기존 분포 재현':3}
    assert np.isclose(z.cost.sum(),.0473248) and z.cost.sum()<.25
    for row in z.itertuples():
        rec=json.loads((root/'plans'/(row.table+'.json')).read_text())
        prop=rec['proposal']
        assert rec['cost']==row.cost and row.selected==prop['selected']
        assert prop[row.selected]['both']==row.scenario and prop[row.selected]['pair']==row.returned
        group=g[g.table==row.table]
        assert len(group)==4 and group.observed.min()>=20 and group.generated.min()>0
        assert group.observed.sum()==row.train and group.generated.sum()==row.generated
        assert group.observed.iloc[-1]==row.train_both and group.generated.iloc[-1]==row.generated_both
        assert np.isclose((group.training_share-group.generated_share).abs().sum()/2,row.share_tvd)
        assert np.isclose((group.training_share*group.other_abs_gap).sum(),row.other_abs_gap)
    def external(x):
        return x.query('method!="Ours"').sort_values(['dataset','method']).reset_index(drop=True)
    pd.testing.assert_frame_equal(external(read('benchmark')),external(pd.read_csv(old/'benchmark.csv')))
    b=read('benchmark')
    assert len(b)==12 and set(b.method)=={'Ours','TVAE','CTGAN','TabDDPM'}
    assert b.method.eq('Ours').equals(b.source.eq('LLM + Adaptive DAG'))
    assert len(read('benchmark_folds'))==15
    v=read('verification')
    assert len(v)==72 and v.structural.all() and v.train_hits.eq(0).all() and v.min_pair.ge(10).all()
    assert v.supported.equals(v.reviewed_ok & v.train_direction.eq('방향 일치') & v.main_matches.eq(3) & v.extra_matches.eq(3))
    assert v.supported.equals(v.reason.eq('모두 일치'))
    assert (v.repeat<=v.once).all() and (v.once<=v.held).all()
    for x in ['precision','distinct','low']:assert v[x].between(0,1).all()
    seeds=read('valid_seeds')
    assert len(seeds)==216 and seeds.generated.sum()==486000 and seeds[['invalid','copies']].eq(0).all().all()
    assert seeds.groupby(KEY+['seed']).generated.sum().eq(3000).all()
    selected=read('selection')
    assert selected.candidates.sum()==972000 and selected.after.ge(selected.before).all()
    group=seeds.groupby(KEY+['rank'])
    for stem,k in [('relation_change','main_matches'),('extra_change','extra_matches')]:
        z=group[stem].apply(lambda col:(col>0).sum())
        assert z.equals(v.set_index(KEY+['rank'])[k].sort_index())
    d=read('regions').set_index(KEY)
    assert len(d)==54 and d.index.is_unique
    ext=read('low_only').set_index(KEY)
    for k in d.columns.intersection(ext.columns):assert d[k].equals(ext[k])
    sep=read('separation')
    assert len(sep)==216 and sep.mixing.between(0,1).all()
    assert ((sep.low20>=sep.low10)&(sep.low10>=sep.low05)).all()
    for arm,x in sep.groupby('arm'):
        np.testing.assert_allclose(x.set_index(KEY).low10.reindex(d.index),d[arm+'_low'])
        assert (d[arm+'_rare']<=d.low_missed).all() and (d[arm+'_added']<=d.missed).all()
    assert (ext.strict_rare<=d.tail_rare).all()
    assert (ext.scenario_added-ext.unique_added==ext.combined_added-ext.controls_only).all()
    s=read('summary')
    for row in s.itertuples():
        frame=d.loc[row.task]
        specs=v[v.task==row.task]
        if row.dataset!=NAMES[-1]:
            frame=frame.loc[[row.dataset]]
            specs=specs[specs.dataset==row.dataset]
        assert len(frame)==row.jobs and len(specs)==row.specs
        for k in ('held','missed','low_missed','scenario_rare','plain_rare','tail_rare','ordinary_rare','scenario_added'):
            assert frame[k].sum()==getattr(row,k)
        assert (specs.held>0).sum()==row.present and specs.supported.sum()==row.verified
    a=s.query('task=="자체 제안" and dataset=="세 표 합계"').iloc[0]
    assert [a.held,a.missed,a.low_missed,a.ordinary_rare,a.tail_rare,a.plain_rare,a.scenario_rare]==[674,657,382,13,26,371,367]
    assert a.present==a.both_type1==14 and a.verified==3 and a.verified_present==2
    assert a.scenario_repeat_110k==262 and a.supported_repeat_110k==0
    c=read('fixed_comparison')
    pd.testing.assert_frame_equal(c[KEY+['low_missed','previous','scenario']],
        pd.read_csv(old/'regions.csv')[KEY+['low_missed','ordinary_rare','scenario_rare']].rename(
        columns={'ordinary_rare':'previous','scenario_rare':'scenario'}))
    prev=root.parent/'2026-12-28-masked-umap'/'results'
    for k,m in [('folds',9000),('examples',10000)]:
        f=read(k)
        assert len(f)==(15 if k=='folds' else 3) and f.per_type.eq(m).all()
        cols=['dataset','fold','hidden','type2','group']
        if k=='folds':cols+=['matched','matched_reached']
        pd.testing.assert_frame_equal(f[cols],pd.read_csv(prev/(k+'.csv'))[cols])
        assert (f.both+f.type2_only==f.type2).all() and (f.both+f.type1_only==f.type1).all()
        assert (f.type1+f.type2_only+f.neither==f.hidden).all()
    f=read('folds')
    y=f.merge(read('on_same_targets'),on=['dataset','fold','group','matched_reached'],validate='1:1')
    assert len(y)==15 and y.target.equals(y.matched) and y.matched.sum()==674
    assert y.matched_reached.sum()==595 and y.current.sum()==33
    assert y.low_added.sum()==a.scenario_rare and y.matched_added.sum()==a.scenario_added
    mar=read('margins')
    assert len(mar)==132 and mar.query('terms==3').train.eq(0).all()
    zz=mar[mar.terms==3].merge(v[v.task=='자체 제안'],on=['dataset','fold','condition'],validate='1:1')
    assert len(zz)==33 and zz.new_90000.equals(zz.matches) and zz.hidden.equals(zz.held)
    for name,k in [('outer',54),('inner',39)]:
        x=read(name)
        assert len(x)==6*k and (x.hits<=x.top).all() and (x.hits<=x.positive).all()
        assert x.groupby(KEY).arm.nunique().eq(6).all()
        assert x[x.arm!='실측만'].groupby(KEY)[['add_min','add_max']].nunique().eq(1).all().all()
        res=read(name+'_summary')
        for row in res.itertuples():
            a=x[(x.task==row.task)&x.comparable]
            if row.dataset!=NAMES[-1]:a=a[a.dataset==row.dataset]
            table=a.pivot(index=KEY,columns='arm',values='hits')
            assert len(table)==row.usable==row.wins+row.ties+row.losses
            assert np.isclose(table['Type 2'].mean(),row.scenario)
            assert ((table['Type 2']-table['Type 1'])>0).sum()==row.wins
            if name=='outer':
                check=a[a.arm=='Type 2']
                assert row.ci_above==(check.type1_lo>0).sum() and row.ci_below==(check.type1_hi<0).sum()
    maps=read('map_metrics')
    assert len(maps)==12 and maps[['type1','type2']].eq(10000).all().all()
    assert (root/'figures/coverage.png').stat().st_size>20000
    for name in ['Type1']+[n+a for n in NAMES[:-1] for a in ('','_fixed','_all','_folds')]:
        img=(root/'figures'/(name+'.png')).read_bytes()
        assert img.startswith(b'\x89PNG') and min(struct.unpack('>II',img[16:24]))>=1000
    for name,count in [('Shared',7),('All_real',3),('Masked_real',3),('Five_masks',3),('Per_fold',15)]:
        data=(root/(name+'_UMAP.pdf')).read_bytes()
        assert data.startswith(b'%PDF') and len(re.findall(rb'/Type\s*/Page\b',data))==count
    book=load_workbook(root/'Results.xlsx',read_only=True)
    assert len(book.sheetnames)==20 and book['명세별 검증 근거'].max_row==75
    assert book['군집별 적중 수'].max_row==327 and book['네 집단과 생성량'].max_row==231
    book.close()
    print('Verified 57 observed plans, 228 groups, 54 settings, 72 fixed specifications, 31 UMAP pages and 20 worksheets.')

if __name__=='__main__':verify()
