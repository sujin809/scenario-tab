"""Read-only provenance checks for the stored Type 1 controls. No model calls."""
import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
RESULTS = ROOT / 'sjds_dag' / 'results'
EXPERIMENT = ROOT / 'research' / 'experiments' / '2026-12-28-expansion'
EXCLUDED = {
    'Credit': {'PAY_0', 'BILL_AMT1', 'PAY_AMT1', 'default'},
    'Adult': {'income'},
    'Shoppers': {'Revenue', 'PageValues'},
}


def read_csv(file):
    with file.open(encoding='utf8', newline='') as stream:
        return list(csv.DictReader(stream))


def read_cards(name):
    cards = json.loads((RESULTS / f'{name}_cards.json').read_text())
    cards = [c for c in cards if c['kind'] == 1]
    assert len(set(c['uid'] for c in cards)) == len(cards)
    assert [c['uid'] for c in cards if not c['conditions']] == ['s0']
    assert cards[-1]['uid'] == 's0'
    counts = {c['uid']: c['n'] for c in cards}
    old = read_csv(RESULTS / 'card_audit.csv')
    assert counts == {r['uid']: int(r['n']) for r in old
                      if r['dataset'] == name and r['kind'] == '1'}
    assert sum(counts.values()) == 10000
    if name in ('Adult', 'Credit'):
        src = ROOT / 'sjds_v3_1217' / 'cards' / f'{name.lower()}_T1_sources.json'
        proposals = json.loads(src.read_text())['scenarios']
        conditions = {p['uid']: p['conditions'] for p in proposals}
        assert all(c['conditions'] == conditions[c['uid']] for c in cards[:-1])
    blocked = [c for c in cards if EXCLUDED[name].intersection(c['conditions'])]
    print(name, 'named scenarios:', len(cards) - 1, 'residual rows:', counts['s0'],
          'scenarios using fields excluded from fold proposals:', len(blocked))
    return cards


def check_local(paths, plans):
    # Only load trusted, locally generated caches. Print counts, never individual rows.
    import sys
    import numpy as np
    import pandas as pd
    sys.path.insert(0, str(ROOT))
    from sjds.scenario import match

    data = paths.run / 'data'
    for name, cards in plans.items():
        standard = pd.read_pickle(data / name / 'standard.pkl')
        remaining = np.ones(len(standard), dtype=bool)
        for card in cards:
            mask = match(standard, card['conditions']) & remaining
            assert int(mask.sum()) == card['n'], (name, card['uid'])
            remaining &= ~mask
        assert not remaining.any()
        for fold in range(5):
            path = Path(name) / f'fold{fold}'
            source = paths.types / 'input' / path
            sample = pd.concat([pd.read_pickle(source / '101_0.pkl'),
                                pd.read_pickle(source / 'fresh.pkl').iloc[:7000]],
                               ignore_index=True)
            reference = pd.read_pickle(paths.prior / 'b' / path / 'base.pkl')
            pd.testing.assert_frame_equal(sample, reference, check_exact=True)
            assert len(reference) == 10000
            selection = pd.read_pickle(data / path / '0' / 'selection.pkl')
            pd.testing.assert_frame_equal(selection, pd.read_pickle(data / path / 'base.pkl'),
                                          check_exact=True)
        print(name, 'benchmark allocations and all five 10k fold references verified')
    # Recover the exact 3,000 indices without using any scenarios or density values.
    jobs = read_csv(EXPERIMENT / 'results' / 'regions.csv')
    assert len({(r['dataset'], r['fold'], r['mask_rank']) for r in jobs}) == len(jobs) == 54
    assert sum(r['mask_rank'] == '0' for r in jobs) == 15
    for row in jobs:
        folder = data / row['dataset'] / ('fold' + row['fold']) / row['mask_rank']
        for seed in (101, 202, 303):
            pool = pd.read_pickle(folder / f'candidates_{seed}.pkl')
            actual = pd.read_pickle(folder / f'ordinary_{seed}.pkl')
            assert len(pool) == 6000
            indices = np.random.default_rng(seed + 1181).permutation(len(pool))[:3000]
            pd.testing.assert_frame_equal(pool.iloc[indices].reset_index(drop=True),
                                          actual, check_exact=True)
    print('Reproduced ordinary controls from saved candidates:', len(jobs) * 3, 'draws')

    # This is a retrospective illustration, never supplied to the original generator.
    demo = {'PAY_4': {'in': ['no consumption']}, 'PAY_3': {'in': ['paid in full']},
            'PAY_2': {'in': ['paid in full']}}
    train = pd.read_pickle(paths.types / 'input' / 'Credit' / 'train0.pkl')
    folder = data / 'Credit' / 'fold0' / '0'
    old = pd.concat([pd.read_pickle(folder / f'ordinary_{seed}.pkl')
                     for seed in (101, 202, 303)], ignore_index=True)
    print('June inactive, July and August paid in full')
    for label, frame in [('training', train), ('ordinary', old)]:
        print(label, int(match(frame, demo).sum()), 'of', len(frame))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ('run', 'types', 'prior'):
        parser.add_argument('--' + flag, type=Path)
    args = parser.parse_args()
    plans = {name: read_cards(name) for name in EXCLUDED}
    if any(vars(args).values()):
        if not all(vars(args).values()):
            parser.error('Provide --run, --types and --prior together')
        check_local(args, plans)
