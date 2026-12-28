"""Check whether natural cluster holdouts contain repeated, minimally absent triples.
No generator, score, outcome or proposed scenario is used to select a pattern.
"""
from itertools import combinations
from pathlib import Path
import os
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
SOURCE = BASE.parent/'2026-12-28-common'/'results'
EXCLUDE = ['default','income','Revenue','PageValues','PAY_0','BILL_AMT1','PAY_AMT1']


def outside(key, fold):
    """For each row, is there another fold with its exact key?"""
    codes, _ = pd.factorize(key)
    lo = np.full(codes.max()+1, fold.max(),dtype=fold.dtype)
    hi = np.zeros_like(lo)
    np.minimum.at(lo,codes,fold)
    np.maximum.at(hi,codes,fold)
    return lo[codes] != hi[codes]


def frequencies(values,fold):
    """Same-key counts inside and outside each row's fold."""
    code, _ = pd.factorize(values)
    total = np.bincount(code)[code]
    sub = code*(fold.max()+1)+fold
    local = np.bincount(sub)[sub]
    return local, total-local


def census(x, fold, collect=None):
    """Per-fold counts. Return only repeated patterns with two different X profiles."""
    assert not x.isna().any().any()
    k = fold.max()+1
    assert set(fold) == set(range(k))
    distinct = ~x.duplicated().to_numpy()
    columns = [pd.factorize(x[c])[0].astype(np.int64) for c in x]
    width = max(v.max() for v in columns)+1
    assert int(width)**3 < 2**63
    single = [frequencies(v,fold) for v in columns]
    exact = np.logical_and.reduce([t>0 for h,t in single])
    pairs = {(a,b):frequencies(columns[a]*width+columns[b],fold)
             for a,b in combinations(range(len(columns)),2)}
    totals = {field:np.zeros(k,dtype=int) for field in ['patterns','largest','balanced_patterns','largest_balanced']}
    reaches = np.zeros(len(x),dtype=bool)
    balanced = np.zeros_like(reaches)
    train_size = len(x)-np.bincount(fold)
    for a,b,c in combinations(range(len(columns)),3):
        key = (columns[a]*width+columns[b])*width+columns[c]
        code,levels = pd.factorize(key)
        ok = exact & (pairs[a,b][1]>0) & (pairs[a,c][1]>0) & (pairs[b,c][1]>0)
        # Reject the whole cell if even one member lacks support or it spans two clusters.
        eligible = np.ones(len(levels),dtype=bool)
        eligible[code[~ok | outside(key,fold)]] = False
        eligible &= np.bincount(code[distinct],minlength=len(levels))>=2
        keep = eligible[code]
        if not keep.any():
            continue
        reaches |= keep
        sizes = np.bincount(code)
        _,idx = np.unique(code[keep],return_index=True)
        owners = fold[keep][idx]
        totals['patterns'] += np.bincount(owners,minlength=k)
        pos = np.flatnonzero(keep)[idx]
        m = sizes[code[pos]]
        np.maximum.at(totals['largest'],owners,m)
        # Feasibility of exactly matching all 1- and 2-way frequencies of the
        # three indicators in two auxiliary panels. Each cell is sampled without replacement.
        (ha,ta),(hb,tb),(hc,tc) = [(single[j][0][pos],single[j][1][pos]) for j in (a,b,c)]
        (hab,tab),(hac,tac),(hbc,tbc) = [(pairs[j][0][pos],pairs[j][1][pos])
                                       for j in [(a,b),(a,c),(b,c)]]
        # In the holdout, use 111,100,010,001. In training, 000,110,101,011 (111 absent).
        supply = np.minimum.reduce([ha-hab-hac+m, hb-hab-hbc+m, hc-hac-hbc+m,
                                    train_size[owners]-ta-tb-tc+tab+tac+tbc,tab,tac,tbc])
        assert supply.min()>=0
        good = supply>=m
        totals['balanced_patterns'] += np.bincount(owners[good],minlength=k)
        np.maximum.at(totals['largest_balanced'],owners[good],m[good])
        allowed = np.zeros(len(levels),dtype=bool)
        allowed[code[pos[good]]] = True
        balanced |= allowed[code]
        if collect is not None:
            collect((a,b,c),keep,allowed[code])
    return pd.DataFrame(dict(fold=np.arange(k), held=np.bincount(fold),
                             exact=np.bincount(fold[exact],minlength=k),
                             participants=np.bincount(fold[reaches],minlength=k),
                             distinct_profiles=np.bincount(fold[reaches&distinct],minlength=k),
                             balanced_participants=np.bincount(fold[balanced],minlength=k),
                             **totals))


def main():
    root = Path(os.environ['W'])/'input'
    data = []
    for n,size in [('Credit',20),('Adult',12),('Shoppers',16)]:
        parts = [pd.read_pickle(root/n/f'hidden{j}.pkl').drop(columns=EXCLUDE,errors='ignore')
                 for j in range(5)]
        x = pd.concat(parts,ignore_index=True)
        assert x.shape[1] == size
        fold = np.repeat(np.arange(len(parts)),[len(p) for p in parts])
        # Private row offsets are passed to the offline evaluator and never published.
        dest = Path(os.environ['W'])/'partial'
        dest.mkdir(exist_ok=True)
        vectors = [[] for j in range(5)]
        def collect(cols,keep,balanced):
            for j in range(5):
                pos = np.flatnonzero(keep[fold==j])
                if len(pos):
                    vectors[j].append(np.column_stack([pos, np.tile(cols,(len(pos),1)), balanced[fold==j][pos]]))
        result = census(x,fold,collect)
        for j,blocks in enumerate(vectors):
            matrix = np.vstack(blocks) if blocks else np.empty((0,5),dtype=int)
            np.save(dest/f'{n}-{j}.npy',matrix)
        print(n,result.to_string(index=False),flush=True)
        data.append(result.assign(dataset=n))
    table = pd.read_csv(SOURCE/'groups.csv').merge(pd.concat(data),on=['dataset','fold'],validate='1:1')
    assert len(table)==15
    table.to_csv(BASE/'patterns.csv',index=False)


if __name__=='__main__':
    main()
