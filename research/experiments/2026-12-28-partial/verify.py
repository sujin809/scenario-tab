"""Check the public aggregates and independently enumerate toy tables without private data."""
from itertools import combinations, product
import numpy as np
import pandas as pd
from masks import census, BASE, SOURCE


def manual(x, group):
    data = x.to_numpy()
    summary = []
    for j in range(group.max()+1):
        train = data[group!=j]
        hidden = data[group==j]
        # Values can come from different training rows.
        allowed = np.array([(train==row).any(0).all() for row in hidden])
        bag,balanced = set(),set()
        sizes,strict = [],[]
        for cols in combinations(range(data.shape[1]),3):
            for v in np.unique(hidden[:,cols],axis=0):
                a,b = train[:,cols]==v,hidden[:,cols]==v
                hit = b.all(1)
                if a.all(1).any() or not allowed[hit].all():continue
                if len(np.unique(hidden[hit],axis=0))<2:continue
                if any(not a[:,p].all(1).any() for p in combinations(range(3),2)):continue
                m = hit.sum()
                bag.update(np.flatnonzero(hit))
                sizes.append(m)
                ok = True
                for flags in product([0,1],repeat=3):
                    source = b if sum(flags)%2 else a
                    if (source==flags).all(1).sum()<m: ok=False
                if ok:
                    strict.append(m)
                    balanced.update(np.flatnonzero(hit))
        summary.append([len(sizes),max(sizes,default=0),len(bag),sum(allowed),
                        len(strict),max(strict,default=0),len(balanced)])
    return summary


def check():
    rng = np.random.default_rng(1227)
    grid = np.array(list(product([0,1],repeat=4)))
    labels = grid[:,:3].sum(1)%2
    tests = [(grid,labels),(np.repeat(grid,2,axis=0),np.repeat(labels,2)),
             (grid[:,:3],labels)]
    tests += [(rng.integers(3,size=(80,5)),rng.integers(3,size=80)) for _ in range(4)]
    for sample,group in tests:
        x = pd.DataFrame(sample)
        q = census(x,group)
        names = ['patterns','largest','participants','exact','balanced_patterns',
                 'largest_balanced','balanced_participants']
        np.testing.assert_array_equal(q[names],manual(x,group))
    assert census(pd.DataFrame(grid),labels).balanced_patterns.sum()==8
    folds = pd.read_csv(BASE/'patterns.csv')
    reach = pd.read_csv(BASE/'reach.csv')
    strict = pd.read_csv(BASE/'intersections.csv')
    cases = pd.read_csv(BASE/'cohorts.csv')
    keys=['dataset','fold','group','held']
    assert len(folds)==15 and not folds.duplicated(keys).any()
    assert len(reach)==45 and len(strict)==30 and len(cases)==369
    for table in [reach,strict]:
        assert not table.duplicated(keys+['scope']).any()
        for col in ('type1_all','matched_all','type2_all'):
            assert table[col].between(0,table.eligible).all()
        assert (table.type2_only_both<=table.type2_only).all()
        assert (table.type2_only<=table.type2_all).all()
    assert (folds.balanced_participants<=folds.participants).all()
    assert (folds.participants<=folds.exact).all()
    for col,frame,scope in [('exact',reach,'exact'),('participants',strict,'exact'),
                            ('balanced_participants',strict,'balanced')]:
        df=folds.merge(frame.loc[frame.scope==scope,keys+['eligible']],on=keys,validate='1:1')
        assert len(df)==15 and df[col].equals(df.eligible)
    counts = pd.read_csv(SOURCE/'scores.csv')
    for arm,col in [('basic','type1_all'),('matched','matched_all'),('ours','type2_all')]:
        small = counts.loc[counts.arm==arm].groupby(keys).hit.min()
        assert (reach.loc[reach.scope=='all'].set_index(keys)[col].sort_index()<=small).all()
    for col in ('type1_all','matched_all','type2_all'):
        rows = strict.pivot(index=keys,columns='scope',values=col)
        assert (rows.balanced<=rows.exact).all()
        assert (rows.exact<=reach.loc[reach.scope=='exact'].set_index(keys)[col].sort_index()).all()
    assert (cases.same_rule_near<=cases.hidden).all()
    assert (cases.same_rule_all_seeds<=cases.same_rule_near).all()
    assert cases.groupby(keys+['rank','arm']).size().eq(3).all()
    new=cases.query('train==0 and arm=="ours"')
    assert len(new)==6 and new.input_match.eq(0).all()
    assert new.query('fold==4').sort_values('seed').own_same.tolist()==[2,1,1]
    assert new.query('fold==2').own_same.sum()==0
    raw = reach[reach.scope=='all']
    assert raw.type2_only.gt(0).sum()==13 and raw.type1_only.gt(0).sum()==10
    visitors = raw[(raw.dataset=='Shoppers') & (raw.fold==4)].iloc[0]
    assert [visitors.type2_all,visitors.type2_only,visitors.type2_only_both]==[184,171,160]
    assert (folds.balanced_participants>0).sum()==14
    valid = strict[strict.scope=='exact']
    assert valid.eligible.gt(0).sum()==14 and valid.type2_all.gt(0).sum()==5
    totals = valid.groupby('dataset')[['eligible','type1_all','matched_all','type2_all','type2_only_both']].sum()
    np.testing.assert_array_equal(totals.loc[['Credit','Adult','Shoppers']].values,
                                  [[1046,0,0,0,0],[33075,0,288,227,106],[1580,0,3,2,2]])
    np.testing.assert_array_equal(folds.groupby('dataset').balanced_participants.sum().loc[['Credit','Adult','Shoppers']],
                                  [561,15794,838])
    print('Passed 7 independent enumeration tests and 15 holdout, 41 scenario and 3-arm checks.')


if __name__=='__main__':
    check()
