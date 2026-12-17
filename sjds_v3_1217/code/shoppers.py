"""Shoppers Type 1 extension on the original 1215 split. Run from sjds_v3."""
import itertools
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sjds import sampler, scenario
from sjds.common import load_table, split, column_types, violations
from sjds.profile import build_card, nmi
from sjds.evaluate import evaluate

from paths import SCENARIO_TAB
source = SCENARIO_TAB
old = source / 'outputs/1215/bench/shoppers'
out = Path('v3/shoppers')
out.mkdir(exist_ok=True)
meta = json.loads((source / 'sjds2/meta/shoppers.json').read_text())
train, test = split(load_table(source / meta['file'], meta), 9864)
assert len(test)==2466
types = column_types(train)
_, disc = build_card(train,meta)
bins = disc(train)
cards = json.loads((old / 'scenarios.json').read_text())
seeds = range(1214,1219)

def label(frame, groups=cards):
    ids = np.full(len(frame),'s0',object)
    for card in groups:
        ids[(ids=='s0') & scenario.match(frame,card['conditions'])] = card['uid']
    return ids

def matrix(data):
    result = pd.DataFrame(0.,index=train.columns,columns=train.columns)
    for a,b in itertools.combinations(data.columns,2):
        result.loc[a,b] = result.loc[b,a] = nmi(data[a],data[b])
    return result

def statistical_groups(global_mi):
    cats = [c for c in train if types[c]=='cat' and c!='Revenue']
    pair = max(itertools.combinations(cats,2),key=lambda ab:global_mi.loc[ab])
    groups = []
    for values,n in train.value_counts(list(pair)).head(12).items():
        if n>=100:
            groups.append(dict(uid=f's{len(groups)+1}',conditions={k:{'in':[v]} for k,v in zip(pair,values)}))
    return groups

def draw(model,uid,indices,k,n,rng):
    if not k:
        return model.sample(uid,n,rng)[train.columns]
    values = model.X[rng.choice(indices,n)].copy()
    for j,(tree,order,count,start) in enumerate(model.trees[k:],k+1):
        leaf = tree.apply(values[:,:j])
        donor = order[start[leaf]+rng.integers(count[leaf])]
        values[:,j] = model.X[donor,j]
    data = {c:values[:,j] if c in model.numeric else np.asarray(model.codes[c])[values[:,j].astype(int)]
            for j,c in enumerate(model.cols) if j}
    return pd.DataFrame(data)[train.columns].astype(train.dtypes)

def generate(method,groups,global_mi):
    ids = label(train,groups)
    fixed = {s['uid']:list(s['conditions']) for s in groups}
    fixed['s0'] = []
    sizes = sampler.allocate([(ids==u).mean() for u in fixed],10000)
    rngs = {s:np.random.default_rng(s) for s in seeds}
    tables = {s:[] for s in seeds}
    log = []
    for (uid,keys),size in zip(fixed.items(),sizes):
        if size==0:continue
        indices = np.flatnonzero(ids==uid)
        mi = global_mi
        if method=='v3':
            w = len(indices)/(len(indices)+500)
            mi = (1-w)*global_mi + w*matrix(bins.iloc[indices])
        seq = list(keys)
        while len(seq)<train.shape[1]:
            scores = mi[seq].sum(axis=1) if seq else mi.sum(axis=1)
            seq.append(scores.drop(seq).idxmax())
        model = sampler.CARTSynth().fit(train[seq],ids)
        log.append(dict(uid=uid,order=seq,support=len(indices),rows=int(size)))
        for seed,rng in rngs.items():
            part,_ = sampler.with_rules(lambda n:draw(model,uid,indices,len(keys),n,rng),size,meta['rules'],rng,
                                        keep=lambda x:label(x,groups)==uid)
            tables[seed].append(part)
    (out/f'{method}_cards.json').write_text(json.dumps(dict(groups=groups,log=log),indent=2))
    for seed,parts in tables.items():
        x = pd.concat(parts).sample(frac=1,random_state=seed).reset_index(drop=True)
        assert len(x)==10000 and not violations(x,meta['rules']).any()
        x.to_csv(out/f'{method}_{seed}.csv',index=False)

def read(method,seed):
    return pd.read_csv(out/f'{method}_{seed}.csv',dtype={c:str for c in meta['categorical']},float_precision='round_trip')

if __name__=='__main__':
    assert len(cards)==16 and (label(train)=='s0').sum()==52
    assert all('Revenue' not in c['conditions'] for c in cards)
    mi = matrix(bins)
    archive = pd.read_csv(old/'metrics.csv')
    assert archive.groupby('method').size().eq(5).all()
    for method in ['v3','v1','v2']:
        if not all((out/f'{method}_{s}.csv').exists() for s in seeds):
            generate(method,statistical_groups(mi) if method=='v2' else cards,mi)
        print(method,'generated',flush=True)
    frames=[archive]
    for method in ['v1','v2','v3']:
        path=out/f'{method}_metrics.csv'
        if not path.exists():
            rows=[]
            for seed in seeds:
                x=read(method,seed)
                metrics=evaluate(x,train,test,disc,meta,label)
                rows.append(dict(metrics,method=method,dataset='shoppers',seed=seed,n_rows=len(x)))
            pd.DataFrame(rows).to_csv(path,index=False)
        frames.append(pd.read_csv(path))
    all_scores=pd.concat(frames,ignore_index=True)
    all_scores.to_csv(out/'benchmark.csv',index=False)
    summary=all_scores.groupby('method')[list(archive.columns[:9])].agg(['mean','std'])
    summary.to_csv(out/'summary.csv')
    print(summary.round(4).to_string())
