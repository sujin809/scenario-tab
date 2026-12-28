"""Check published aggregates and artifacts without private rows or model access."""
from openpyxl import load_workbook
from summarize import *
import struct

def verify():
    root=R.parent
    old=root.parent/'2026-12-28-verified-scenarios'/'results'
    pd.testing.assert_frame_equal(read('benchmark'),pd.read_csv(old/'benchmark.csv'))
    b=read('benchmark')
    assert len(b)==12 and set(b.method)=={'Ours','TVAE','CTGAN','TabDDPM'}
    assert b.method.eq('Ours').equals(b.source.eq('rerun'))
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
    for task,expect in [('지정 복원',[39,39,39,11014,602,201,241,150,567,576,10]),
                        ('자체 제안',[15,33,14,674,140,53,65,50,136,139,3])]:
        m=s[(s.task==task)&(s.dataset==NAMES[-1])].iloc[0]
        vals='jobs specs present held low_missed ordinary_rare tail_rare strict_rare plain_rare scenario_rare verified'.split()
        assert m[vals].tolist()==expect
        assert m.jobs==len(d.loc[task]) and m.low_missed==d.loc[task].low_missed.sum()
        assert m.specs==len(v[v.task==task])
    assert [m.missed,m.plain_added,m.scenario_added,m.missed_110k,m.scenario_repeat_110k,m.supported_repeat_110k]==[332,310,280,41,15,0]
    assert m.both_type1==14 and m.actual_both==0 and m.actual_tested==4
    assert m.better_low==15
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
            if name=='outer':assert row.ci_above==row.ci_below==0
    maps=read('map_metrics')
    assert len(maps)==12 and maps[['type1','type2']].eq(10000).all().all()
    assert (root/'figures/coverage.png').stat().st_size>20000
    for name in ['Type1']+[n+a for n in NAMES[:-1] for a in ('','_fixed','_all')]:
        img=(root/'figures'/(name+'.png')).read_bytes()
        assert img.startswith(b'\x89PNG') and min(struct.unpack('>II',img[16:24]))>=1000
    for name in ['Shared_UMAP','All_real_UMAP']:
        assert (root/(name+'.pdf')).read_bytes().startswith(b'%PDF')
    book=load_workbook(root/'Results.xlsx',read_only=True)
    assert len(book.sheetnames)==14 and book['명세별 검증 근거'].max_row==75
    assert book['군집별 적중 수'].max_row==327
    book.close()
    print('Verified 3 datasets, 54 settings, 72 specifications, 486,000 Type 2 draws and 14 worksheets.')

if __name__=='__main__':verify()
