"""Extend the 15 blind folds, leaving the first three draws and both scenarios untouched."""
from multiprocessing import get_context
from pathlib import Path
import os
import pandas as pd

import expansion as ex
from generate_id import Conditional, bind
from verification import verify

OUT = Path(os.environ['VOLUME'])
SEEDS = [505, 606, 707, 808, 909, 1010, 1111]  # 404 was used in the earlier illustration
JOBS = [(n, g, 0) for g in range(5) for n in ('Shoppers', 'Credit', 'Adult')]


def extend(key):
    name, fold, _ = key
    folder = OUT / f'{name}_{fold}'
    folder.mkdir(exist_ok=True)
    if (folder / 'checked').exists():
        return
    source = ex.dest(key)
    t = ex.fit_table(key)
    code = f'{name}_{fold}_0'
    pd.testing.assert_frame_equal(t, pd.read_pickle(Path(os.environ['NEXT'])/'train'/f'{code}.pkl'))
    events, _ = bind(code, t)
    model = Conditional(name, t, events)
    # The selection metric for Type 2 remains the original training-only reference.
    (folder / 'selection.pkl').write_bytes((source / 'type2_reference.pkl').read_bytes())
    for s in SEEDS:
        model.sample(6000, 89000+s).to_pickle(folder / f'candidates_{s}.pkl')
    # Re-run one original seed and check identical output before accepting the extra draws.
    (folder / 'candidates_101.pkl').write_bytes((source/'candidates_101.pkl').read_bytes())
    (folder / 't1.done').touch()
    saved = ex.dest, ex.SEEDS, ex.REP
    try:
        ex.dest = lambda k: folder
        ex.SEEDS = [101, *SEEDS]
        ex.REP = {name: -1}
        ex.generate(key)
    finally:
        ex.dest, ex.SEEDS, ex.REP = saved
    for arm in ['ordinary', 'scenario']:
        pd.testing.assert_frame_equal(pd.read_pickle(folder/f'{arm}_101.pkl'),
                                      pd.read_pickle(source/f'{arm}_101.pkl'), check_exact=True)
    for card in ex.cards(key).itertuples():
        p,q,r = ex.inspect(key,t,card)
        parts = [pd.read_pickle(folder/f'scenario_{s}_{card.rank}.pkl') for s in SEEDS]
        assert all(len(z)==r['size'] for z in parts)
        # The existing verifier takes three draws. Overlap two to check all seven.
        for i in (0,3,4):
            v,_ = verify(name,t,q,parts[i:i+3],r.get('train_direction',''),p)
            assert v['structural'] and v['train_hits']==0 and v['support']>=10
    (folder / 'checked').touch()
    print('validated', key, flush=True)


if __name__ == '__main__':
    with get_context('fork').Pool(3) as pool:
        list(pool.imap_unordered(extend,JOBS))
