"""Apply the archived neighbour rule to the entire masked cluster and the stated subgroup."""
from multiprocessing import get_context
import numpy as np
import pandas as pd
from fixed import HERE, CACHE, BASE, DATA, NAMES, EXAMPLES, SEEDS, OUT
from reach import blind_test, rows, join
from design import cards, fit_table, specification, evaluation_base, h, REP

FROZEN = pd.read_csv(BASE/'results/regions.csv').query('mask_rank==0').set_index(['dataset','fold'])
assert EXAMPLES == REP

def counts(name, fold, real_count, one, two, size, meta):
    return dict(dataset=name,fold=fold,group=meta.group,train=real_count-len(one),hidden=len(one),
                per_type=size,type1=int(one.sum()),type2=int(two.sum()),both=int((one&two).sum()),
                type2_only=int((two&~one).sum()),type1_only=int((one&~two).sum()),
                neither=int((~one&~two).sum()),type1_rate=one.mean(),type2_rate=two.mean())

def evaluate(key):
    n,g,_ = key
    folder = OUT/n/f'fold{g}'/'0'
    meta = FROZEN.loc[n,g]
    held, hit = blind_test(key)
    labels = np.load(DATA/n/'labels1227.npy')
    pd.testing.assert_frame_equal(held,pd.read_pickle(DATA/n/f'hidden{g}.pkl'))
    all_ids = np.arange(len(held))
    a, b = [join(rows(folder,arm)) for arm in ('ordinary','scenario')]
    assert len(a)==len(b)==9000
    one = hit(a,all_ids)[0]
    two = hit(b,all_ids)[0]
    np.savez_compressed(CACHE/f'{n}_{g}_hits.npz',type1=one,type2=two)
    record = counts(n,g,len(labels),one,two,9000,meta)
    # Recheck the original condition filter with generator-level attribution.
    matches,covered = np.zeros((2,len(held)),bool)
    t = fit_table(key)
    for card in cards(key).itertuples():
        _,q = specification(key,t,card)
        ids = np.flatnonzero(h.states(held,q,card.triple)==7)
        matches[ids]=True
        if len(ids):
            pool=join([pd.read_pickle(folder/f'scenario_{s}_{card.rank}.pkl') for s in SEEDS])
            covered[ids] |= hit(pool,ids)[0]
    assert matches.sum()==meta.held and not (covered & ~two).any()
    base = evaluation_base(key)
    reference = hit(base,all_ids)[0]
    assert (matches&~reference).sum()==meta.missed
    assert (covered&~reference).sum()==meta.scenario_added
    record.update(condition=meta.condition,matched=int(matches.sum()),matched_reached=int(covered.sum()),
                  matched_added=int(meta.scenario_added),low_missed=int(meta.low_missed),low_added=int(meta.scenario_rare))
    display=None
    if EXAMPLES[n]==g:
        full = join([b,pd.read_pickle(folder/'scenario_404.pkl').iloc[:1000]])
        assert len(full)==len(base)==10000
        bhit = hit(full,all_ids)[0]
        assert not (two & ~bhit).any()
        display=counts(n,g,len(labels),reference,bhit,10000,meta)
    print(n,g,len(held),one.sum(),two.sum(),record['type2_only'],flush=True)
    return record,display

if __name__=='__main__':
    jobs=[(n,g,0) for n in NAMES for g in range(5)]
    with get_context('fork').Pool(2) as pool:
        records=pool.map(evaluate, jobs, chunksize=1)
    for i,title in enumerate(('folds','examples')):
        pd.DataFrame([x[i] for x in records if x[i] is not None]).to_csv(HERE/'results'/f'{title}.csv',index=False)
