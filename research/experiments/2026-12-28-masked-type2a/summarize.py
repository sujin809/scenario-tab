"""Verify exported aggregates and compare distributions at equal conditional sample sizes."""
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / 'results'
KEY = ['dataset', 'fold', 'rank']


def summarize():
    df = pd.read_csv(OUT / 'conditions.csv')
    seeds = pd.read_csv(OUT / 'seeds.csv')
    plans = pd.read_csv(HERE.parent / '2026-12-28-edges' / 'results' / 'selected.csv')
    plans = plans[plans.branch == 'A']
    assert len(df) == len(plans) == 39 and len(seeds) == 117
    check = df.merge(plans, on=KEY + ['condition', 'triple', 'ab', 'ac', 'bc'], validate='1:1')
    assert len(check) == len(df) and check.withheld.eq(check.train).all()
    assert not seeds.duplicated(KEY + ['seed']).any()
    assert set(seeds.seed) == {101,202,303} and seeds.groupby(KEY).size().eq(3).all()
    assert df.n_condition.eq(0).all() and seeds.n_condition.eq(0).all()
    assert df[['ab','ac','bc']].min().min() >= 10
    assert (df.type2_all_three <= df.withheld).all()
    assert (df.type1_all_three <= df.withheld).all()
    assert (df.unique_to_type2 <= df.type2_all_three).all()
    assert (seeds.matched_type1_size <= seeds.hits_in_30k).all()
    assert seeds.type2_matches.between(0,3000).all()
    for k,group in seeds.groupby(KEY):
        row = df.set_index(KEY).loc[k]
        assert row.min_output == group.type2_matches.min()
        for key in ['type1_matches','type2_matches','type2_precision','type2_vs_pairs_tvd',
                    'pairs_tvd','type2_vs_matched_type1_tvd','matched_type1_tvd']:
            np.testing.assert_allclose(row[key], group[key].mean(), equal_nan=True)
    reports, tables = [], []
    for name in ['Credit', 'Adult', 'Shoppers', 'All']:
        subset = df if name == 'All' else df[df.dataset == name]
        reports.append(dict(
            dataset=name, cases=len(subset), distinct_conditions=subset.condition.nunique(),
            largest_omission=subset.withheld.max(), smallest_omission=subset.withheld.min(),
            all_3000=subset.min_output.eq(3000).sum(),
            type1_hits_per_3000=subset.type1_matches.mean(),
            type2_hits_per_3000=subset.type2_matches.mean(),
            type1_repeat_coverage=subset.type1_all_three_rate.mean(),
            type2_repeat_coverage=subset.type2_all_three_rate.mean(),
            type2_precision=subset.type2_precision.mean(),
            type2_distinct_free=subset.type2_distinct_free.mean(),
            pairs_tvd=subset.pairs_tvd.mean(), type2_vs_pairs_tvd=subset.type2_vs_pairs_tvd.mean(),
            better_than_pairs=(subset.type2_vs_pairs_tvd < subset.pairs_tvd).sum(),
            empty_30k=subset.matched_size.eq(0).sum()))
        for minimum in [1,10,20,50,100]:
            eligible = subset[subset.matched_size >= minimum]
            delta = eligible.type2_vs_matched_type1_tvd - eligible.matched_type1_tvd
            tables.append(dict(dataset=name,minimum=minimum,cases=len(eligible),
                               type1_tvd=eligible.matched_type1_tvd.mean(),
                               type2_tvd=eligible.type2_vs_matched_type1_tvd.mean(),
                               difference=delta.mean(),type2_lower=(delta<0).sum()))
    summary = pd.DataFrame(reports)
    matched = pd.DataFrame(tables)
    print(summary.set_index('dataset').T.round(4).to_string())
    print(matched[(matched.minimum==20)|(matched.dataset=='All')].round(4).to_string(index=False))
    summary.to_csv(OUT/'summary.csv',index=False)
    matched.to_csv(OUT/'matched.csv',index=False)


if __name__ == '__main__':
    summarize()
