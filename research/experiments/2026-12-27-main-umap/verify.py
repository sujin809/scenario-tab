"""Public, offline checks. Private CSV round-trip assertions are in prepare_rows.py."""
import csv
import re
import struct
from collections import Counter
from pathlib import Path
root=Path(__file__).resolve().parent
old=root.parent/'2026-12-27-verified'
def rows(file,folder=root):
    with (folder/'results'/f'{file}.csv').open() as f:return list(csv.DictReader(f))
def job(r):return r['dataset'],r['fold']
def sample(r):return job(r)+(r['seed'],)
audit=rows('audit')
panels=rows('panels')
previous={sample(r):r for r in rows('duplicates',old)}
cases=rows('cases',old)
assert len(panels)==len(set(map(job,panels)))==15
assert len(audit)==len(set(map(sample,audit)))==45
changes=Counter()
for a in audit:
    orig=previous[sample(a)]
    assert a['train_exact']=='0' and a['type2']=='3000'
    assert a['replaced']==orig['train_match'] and a['training']==orig['training']
    assert int(a['unseen_conditions'])+int(a['observed_conditions'])==3000
    changes[a['dataset']]+=int(a['replaced'])
assert changes=={'Credit':0,'Adult':245,'Shoppers':18}
for p in panels:
    relevant=[a for a in audit if job(a)==job(p)]
    assert {r['seed'] for r in relevant}=={'101','202','303'}
    s=next(r for r in relevant if r['seed']=='101')
    assert p['train']==s['training'] and p['group']==s['group']
    assert p['type1']==p['type2']=='3000' and p['type2_replaced']==s['replaced']
    plans=[a for a in cases if job(a)==job(p) and int(a['allocation'])>0]
    assert sum(int(a['allocation']) for a in plans if float(a['train_hits'])==0)==int(p['unseen'])
    assert all(r['unseen_conditions']==p['unseen'] for r in relevant)
for n in changes:
    group=[p for p in panels if p['dataset']==n]
    assert len(group)==5
    assert [p for p in group if p['main']=='True']==[max(group,key=lambda p:(int(p['unseen']),-int(p['fold'])))]
for file,count in [('Main_figure',1),('Shared_UMAP',3),('Shared_UMAP_conditions',3),('Shared_UMAP_all_splits',15)]:
    content=(root/(file+'.pdf')).read_bytes()
    assert content.startswith(b'%PDF') and content.rstrip().endswith(b'%%EOF')
    assert len(re.findall(rb'/Type /Page\b',content))==count
images=list((root/'figures').glob('*.png'))
assert len(images)==7
for img in images:
    with img.open('rb') as f:
        header=f.read(24)
        assert header[:8]==b'\x89PNG\r\n\x1a\n'
        w,h=struct.unpack('>II',header[16:])
        assert min(w,h)>1500 and max(w,h)>=3400
print('45 samples / 135,000 Type 2 rows / 263 replacements / no training matches / 15 fixed maps / 7 figures')
