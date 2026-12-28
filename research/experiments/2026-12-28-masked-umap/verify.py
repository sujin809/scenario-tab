"""Cross-check public aggregates and figures with the frozen experiment, without private caches."""
from pathlib import Path
import csv
import math
import re
import struct

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / '2026-12-28-expansion' / 'results'
SIZES = {'Credit': 30000, 'Adult': 48842, 'Shoppers': 12330}


def read(path):
    with path.open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))


def key(row):
    return row['dataset'], int(row['fold'])


def check(row, per_type):
    n, g = key(row)
    assert 0 <= g < 5
    cols = 'train hidden per_type type1 type2 both type2_only type1_only neither'.split()
    d = {c: int(row[c]) for c in cols}
    assert min(d.values()) >= 0 and d['per_type'] == per_type
    assert d['train'] + d['hidden'] == SIZES[n]
    assert d['both'] + d['type1_only'] + d['type2_only'] + d['neither'] == d['hidden']
    for arm in ('type1', 'type2'):
        assert d[arm] == d['both'] + d[arm + '_only']
        assert math.isclose(float(row[arm + '_rate']), d[arm] / d['hidden'])


def main():
    folds = read(HERE / 'results/folds.csv')
    examples = read(HERE / 'results/examples.csv')
    frozen = {key(r): r for r in read(BASE / 'regions.csv') if int(r['mask_rank']) == 0}
    maps = {(key(r), r['view']): r for r in read(BASE / 'map_metrics.csv')}
    assert len(folds) == len(frozen) == 15 and len(examples) == 3
    assert {key(r) for r in folds} == set(frozen)
    assert {r['dataset'] for r in examples} == set(SIZES)
    for row in folds:
        check(row, 9000)
        old = frozen[key(row)]
        assert (row['group'], row['condition']) == (old['group'], old['condition'])
        for field, col in [('matched', 'held'), ('matched_added', 'scenario_added'),
                           ('low_missed', 'low_missed'), ('low_added', 'scenario_rare')]:
            assert int(row[field]) == int(old[col])
        assert 0 <= int(row['low_added']) <= int(row['low_missed']) <= int(row['matched'])
        assert int(row['low_added']) <= int(row['matched_added']) <= int(row['matched_reached'])
        assert int(row['matched_reached']) <= min(int(row['matched']), int(row['type2']))
    for row in examples:
        check(row, 10000)
        ref = next(f for f in folds if key(f) == key(row))
        assert all(row[c] == ref[c] for c in ('train', 'hidden', 'group'))
        assert int(row['type2']) >= int(ref['type2'])
        for view in ('cluster', 'all'):
            old = maps[key(row), view]
            assert int(old['real']) == SIZES[row['dataset']]
            assert old['type1'] == old['type2'] == row['per_type']
    for n, total in SIZES.items():
        part = [r for r in folds if r['dataset'] == n]
        assert {int(r['fold']) for r in part} == set(range(5))
        counts = [sum(int(r[c]) for r in part) for c in ['hidden', 'type1', 'type2', 'type2_only']]
        assert counts[0] == total
        print(n, 'held, Type 1, Type 2, Type 2 only', *counts)
        for tag in ('all', 'folds'):
            head = (HERE / 'figures' / f'{n}_{tag}.png').read_bytes()[:24]
            assert head[:8] == b'\x89PNG\r\n\x1a\n'
            assert min(struct.unpack('>II', head[16:24])) >= 1700
    for name, pages in [('Masked_real', 3), ('Five_masks', 3), ('Per_fold', 15)]:
        pdf = (HERE / f'{name}_UMAP.pdf').read_bytes()
        assert pdf.startswith(b'%PDF-') and pdf.rstrip().endswith(b'%%EOF')
        assert len(re.findall(rb'/Type\s*/Page\b', pdf)) == pages
    print('OK: 15 folds, 3 representative samples, 6 PNGs, 21 PDF pages')


if __name__ == '__main__':
    main()
