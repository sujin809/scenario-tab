"""Replay the selected blind proposals and check each resulting synthetic frame against the lock."""
from pathlib import Path
import os
import pandas as pd
import numpy as np
import pilot
from discover import h, rules, catalog
from generate_types import draw, keyed, SEEDS, OUT
from aligned import direct, matched_sample, contrast_sample

ROOT=Path(os.environ['FROZEN_B'])
PLANS=pd.read_csv(pilot.FROZEN/'selected.csv').query('branch=="B"')
REP={'Credit':0,'Adult':0,'Shoppers':2}
def run(n,g):
    rows=PLANS[(PLANS.dataset==n)&(PLANS.fold==g)]
    src=ROOT/n/f'fold{g}'
    dest=OUT/n/f'fold{g}'
    folder=dest/'B'
    folder.mkdir(parents=True,exist_ok=True)
    if (folder/'done').exists():
        return
    pd.read_pickle(src/'base.pkl').to_pickle(dest/'base.pkl')
    train=h.train(n,g)
    clean=h.clean(n,train)
    c,_=catalog(n,clean)
    c.update(h.lexicon(n,train)[0])
    keys=keyed(train.drop(columns='PageValues',errors='ignore'))
    ref=pd.read_pickle(h.SRC/n/f'fold{g}'/'reference.pkl')
    for a in rows.itertuples():
        j=a.rank
        p=rules(n,g)[j-1]
        p.update(triple=a.triple,scenario=a.condition)
        query={k:c[k] for k in a.triple.split('+')}
        model,action,d,status=pilot.refit(n,train,query,p)
        assert status==a.status
        same=ref.loc[h.states(ref,c,a.triple)==7].reset_index(drop=True)
        assert len(same)==a.type1_pool
        same.to_pickle(folder/f'matches{j}.pkl')
        for s in SEEDS:
            rng=np.random.default_rng([s,4303,j])
            z=draw(model,j,s,keys,3400)
            selection=matched_sample(clean,z,p,a.size,rng,status) if direct(p) else contrast_sample(z,d,p,a.size,rng,status)
            part=z.iloc[rng.permutation(selection[0])].reset_index(drop=True)
            fn=f'{s}_part{j}.pkl'
            pd.testing.assert_frame_equal(part,pd.read_pickle(src/'B'/fn),check_exact=True)
            part.to_pickle(folder/fn)
            if len(same):
                same.iloc[rng.integers(len(same),size=a.size)].reset_index(drop=True).to_pickle(folder/f'{s}_control{j}.pkl')
    for s in SEEDS:
        pd.read_pickle(h.SRC/n/f'fold{g}'/f'{s}_0.pkl').to_pickle(folder/f'{s}_0.pkl')
        for typ,suffix in [('part','1'),('control','match1')]:
            if typ=='control' and rows.type1_pool.eq(0).any():continue
            z=pd.concat([pd.read_pickle(folder/f'{s}_{typ}{j}.pkl') for j in rows['rank']],ignore_index=True)
            z=z.sample(frac=1,random_state=s+111).reset_index(drop=True)
            fn=f'{s}_{suffix}.pkl'
            pd.testing.assert_frame_equal(z,pd.read_pickle(src/'B'/fn),check_exact=True)
            z.to_pickle(folder/fn)
    (folder/'done').touch()
    print(n,g,len(rows),'proposals reproduced',flush=True)

if __name__=='__main__':
    for n,g in sorted(h.JOBS,key=lambda job:REP[job[0]]!=job[1]):
        run(n,g)
