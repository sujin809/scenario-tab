"""Offline consistency checks for the public comparisons and figures."""
from pathlib import Path
import csv,re,math,struct
root=Path(__file__).resolve().parent
def rows(table):
    with (root/'results'/f'{table}.csv').open() as f:return list(csv.DictReader(f))
def number(r,k):return int(r[k])
def equal(x,y):assert math.isclose(float(x),float(y),abs_tol=1e-10)
select=rows('selection')
result=rows('coverage')
alloc=rows('allocation')
gain=rows('contribution')
assert (len(select),len(result),len(alloc),len(gain))==(12,12,16,6)
for n in ('Credit','Adult','Shoppers'):
    methods={a['arm']:a for a in result if a['dataset']==n}
    assert set(methods)=={'extra','uniform','absent','sparse'}
    for arm,r in methods.items():
        for k,v in next(a for a in select if a['dataset']==n and a['arm']==arm).items():
            if k=='radius':equal(r[k],v)
            else:assert r[k]==v
        assert number(r,'added')==10000
        assert number(r,'base_hits')+number(r,'missed')==number(r,'held')
        assert number(r,'total_hits')==number(r,'base_hits')+number(r,'gained')
        equal(r['total_coverage'],number(r,'total_hits')/number(r,'held'))
        equal(r['recovered'],number(r,'gained')/number(r,'missed'))
        equal(r['low_rate'],number(r,'low_count')/10000)
        if arm!='extra':
            assert number(r,'train_exact')==0
            parts=[p for p in alloc if p['dataset']==n and p['method']==r['method']]
            assert sum(number(p,'count') for p in parts)==10000
            assert sum(number(p,'selected_sparse') for p in parts)==number(r,'low_count')
            for p in parts:
                assert sum(number(p,f'cell{i}') for i in range(4))==number(p,'count')
                assert number(p,'eligible')+number(p,'excluded')==30000
                if arm in ('absent','sparse'):assert number(p,'train_hits')==0
                if arm=='sparse':
                    other=next(q for q in alloc if q['dataset']==n and q['method']==methods['absent']['method'] and q['condition']==p['condition'])
                    assert all(p['cell'+str(i)]==other['cell'+str(i)] for i in range(4))
        if arm in ('absent','sparse'):
            g=next(a for a in gain if a['dataset']==n and a['method']==r['method'])
            assert sum(number(g,k) for k in ['low_only','both','other_only'])==number(g,'total')==number(r,'gained')
for f,ct in [('Main_20000',1),('No_density_selection',1),('Shared_UMAP_20000',3),('Shared_UMAP_two_types',3),('Density_comparison',3)]:
    data=(root/(f+'.pdf')).read_bytes()
    assert data.startswith(b'%PDF') and data.rstrip().endswith(b'%%EOF')
    assert len(re.findall(rb'/Type /Page\b',data))==ct
images=list((root/'figures').glob('*.png'))
assert len(images)==8
for im in images:
    with im.open('rb') as f:
        w,h=struct.unpack('>II',f.read(24)[16:24])
        assert min(w,h)>=1500 and max(w,h)>=3400
print('Three 20,000-row tables, four methods per table, identical relation quotas, no Type 2 training matches, 11 PDF pages.')
