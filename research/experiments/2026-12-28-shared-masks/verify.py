"""Offline checks on the published comparison. No raw observations or API required."""
from pathlib import Path
import csv
import re
import struct

ROOT=Path(__file__).resolve().parent
PREVIOUS=ROOT.parent/'2026-12-28-observed'/'results'

def read(path):
    with path.open(encoding='utf8') as stream:return list(csv.DictReader(stream))

def verify():
    coords=read(ROOT/'results/coordinates.csv')
    axes=read(ROOT/'results/axes.csv')
    cases=read(PREVIOUS/'examples.csv')
    folds=read(PREVIOUS/'folds.csv')
    assert len(coords)==len(axes)==len(cases)==3 and len(folds)==15
    assert sum(int(r['verified_coordinates']) for r in coords)==135945
    assert {r['dataset'] for r in coords}=={'Credit','Adult','Shoppers'}
    for row,bounds,case in zip(coords,axes,cases):
        n=row['dataset']
        assert n==case['dataset']==bounds['dataset']
        assert int(row['train'])==int(case['train'])
        assert int(row['train'])+int(row['hidden'])==int(row['all_real'])
        assert int(row['train'])+20000==int(row['verified_coordinates'])
        assert row['type1']==row['type2']==case['per_type']=='10000'
        assert row['anchor_sha256']==row['replay_sha256'] and len(row['anchor_sha256'])==64
        assert float(row['max_displacement'])==0
        for k in ['outside_anchor','outside_real','outside_synth']:assert int(bounds[k])==0
        assert float(bounds['xmin'])<float(bounds['xmax']) and float(bounds['ymin'])<float(bounds['ymax'])
        part=[r for r in folds if r['dataset']==n]
        assert {int(r['fold']) for r in part}==set(range(5))
        assert sum(int(r['hidden']) for r in part)==int(row['all_real'])
        assert all(int(r['per_type'])==9000 for r in part)
        assert next(r['group'] for r in part if r['fold']==case['fold'])==case['group']
        for r in [case,*part]:
            for k in ('type1','type2'):
                assert int(r[k])==int(r[k+'_only'])+int(r['both'])
                assert abs(int(r[k])/int(r['hidden'])-float(r[k+'_rate']))<1e-12
            assert int(r['type1'])+int(r['type2_only'])+int(r['neither'])==int(r['hidden'])
        for tag in ['overlay','clusters','reference','folds']:
            img=(ROOT/'figures'/f'{n}_{tag}.png').read_bytes()
            assert img.startswith(b'\x89PNG') and min(struct.unpack('>II',img[16:24]))>1000
    for tag,count in [('Overlay',3),('Clusters',3),('Reference',3),('Five_masks',3),('Per_fold',15)]:
        content=(ROOT/f'{tag}_Shared_UMAP.pdf').read_bytes()
        assert content.startswith(b'%PDF') and len(re.findall(rb'/Type\s*/Page\b',content))==count
    print('Checked 135,945 anchor records, 3 fixed viewports, 15 masks, 12 PNGs and 27 PDF pages.')

if __name__=='__main__':verify()
