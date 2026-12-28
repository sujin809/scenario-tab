"""Score on untouched columns of the deliberately withheld query population."""
from itertools import combinations
import time
import sys
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sjds.common import Discretizer, column_types
from tables import Space
from pilot import HERE, SEEDS, cases, directory, split, h


def pair_tvd(binner, held, other):
    """Average TVD of two-column histograms. Bin edges come from reduced training only."""
    assert len(held) and len(other)
    frames = pd.concat([held, other], ignore_index=True)
    codes = [pd.factorize(s)[0] for _,s in binner(frames).items()]
    losses = []
    for x,y in combinations(codes, 2):
        xy = x*(y.max()+1)+y
        left = np.bincount(xy[:len(held)], minlength=xy.max()+1)/len(held)
        right = np.bincount(xy[len(held):], minlength=xy.max()+1)/len(other)
        losses.append(np.abs(left-right).sum()/2)
    return float(np.mean(losses))


def score(case):
    folder = directory(case)
    train, held, query = split(case)
    n = case['dataset']
    cols = [v[1] for v in query.values()]
    def view(x):
        return h.clean(n, x).drop(columns=cols)
    reference = view(train)
    test = view(held)
    assert len(test) >= 6 and len(test.columns) == dict(Credit=17, Adult=9, Shoppers=13)[n]
    assert not (set(test) & set(cols))
    bins = Discretizer(reference, column_types(reference))
    # Test coordinates only serve evaluation. Never refit DAGs or select scenarios here.
    space = Space(pd.concat([reference, test], ignore_index=True))
    x = space.encode(test)
    radius = np.partition(cdist(x,x), 5, axis=1)[:, 5] + 1e-8
    def neighborhood(df):
        if not len(df):
            return np.zeros(len(test),bool), np.nan
        dist = cdist(x, space.encode(df))
        nearest = np.argmin(dist,axis=0)
        precision = np.mean(dist.min(axis=0) <= radius[nearest])
        return dist.min(axis=1) <= radius, precision
    # Simple comparator for unspecified fields, pooling rows satisfying exactly two clauses.
    bits = h.states(train, query, case['triple'])
    pairs = reference.loc[np.isin(bits, [3,5,6])].reset_index(drop=True)
    assert len(pairs) == sum(case[k] for k in ['ab','ac','bc'])
    report = pd.read_csv(folder/'complete.csv')
    pool = view(pd.read_pickle(folder/'matched.pkl'))
    repeated = {k:np.ones(len(test),bool) for k in ('type1','type2')}
    per_seed = []
    for item in report.to_dict('records'):
        seed = item['seed']
        control = pd.read_pickle(folder/f'baseline{seed}.pkl')
        z = pd.read_pickle(folder/f'scenario{seed}.pkl')
        assert len(control)==item['type1_matches'] and len(z)==item['type2_matches']
        assert item['n_condition']==0 and item['n_fit']==len(train)
        assert item['hits_in_30k']==len(pool)
        if len(z):
            assert (h.states(z,query,case['triple'])==7).all()
        control = view(control)
        z = view(z) if len(z) else test.iloc[:0]
        for key,df in [('type1',control),('type2',z)]:
            hits, precision = neighborhood(df)
            repeated[key] &= hits
            item[key+'_covered'] = int(hits.sum())
            item[key+'_precision'] = precision
        item['type2_distinct_free'] = len(z.drop_duplicates())
        for tag,df in [('pairs',pairs),('matched_type1',pool)]:
            size = min(len(df),len(z))
            item[tag+'_size'] = size
            if size:
                item[tag+'_tvd'] = pair_tvd(bins,test,df.sample(size, random_state=seed))
                item['type2_vs_'+tag+'_tvd'] = pair_tvd(bins,test,z.sample(size, random_state=seed+7))
        per_seed.append(dict(dataset=n,fold=case['fold'],rank=case['rank'],**item))
    key = dict(case)
    key['withheld'] = key.pop('train')
    key['excluded_columns'] = ' / '.join(cols)
    key['n_fit'] = len(train)
    key['n_condition'] = int(report.n_condition.max())
    key['edge_action'] = report.action.iloc[0]
    for name, mask in repeated.items():
        key[name+'_all_three'] = int(mask.sum())
        key[name+'_all_three_rate'] = float(mask.mean())
    key['unique_to_type2'] = int((repeated['type2'] & ~repeated['type1']).sum())
    key['min_output'] = int(report.type2_matches.min())
    key['matched_size'] = min(len(pool),key['min_output'])
    frame = pd.DataFrame(per_seed)
    for field in ['type1_matches','type2_matches','type2_distinct_free','type2_precision',
                  'pairs_tvd','type2_vs_pairs_tvd','matched_type1_tvd','type2_vs_matched_type1_tvd']:
        key[field] = frame[field].mean() if field in frame else np.nan
    return key,per_seed


def run():
    pending = cases()
    rows, details = [], []
    while pending:
        ready = [c for c in pending if (directory(c)/'complete.csv').is_file()]
        if not ready:
            if '--follow' not in sys.argv:
                raise RuntimeError('Incomplete generation')
            time.sleep(3)
            continue
        for case in ready:
            row, seeds = score(case)
            rows.append(row)
            details.extend(seeds)
            pending.remove(case)
            print(row['dataset'],row['condition'],row['withheld'],row['type2_all_three'],flush=True)
    for items,name,extra in [(rows,'conditions',[]),(details,'seeds',['seed'])]:
        pd.DataFrame(items).sort_values(['dataset','fold','rank',*extra]).to_csv(
            HERE/'results'/f'{name}.csv',index=False)

if __name__ == '__main__':
    run()
