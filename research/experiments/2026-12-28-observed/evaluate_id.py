"""Replay the original per-task evaluators using the new Type 1 draws."""
from frozen import design, R, WORK, ARCH, pd, os
import numpy as np
from multiprocessing import get_context
from pathlib import Path
import time
from expansion import Density,prioritize
import reach, low_only, transfer, separation, bench_folds
from tables import SEEDS
from design import JOBS, dest, fit_table, meta

class EvaluationInputs:
    # Only the reference tables for the large Type 1 control change.
    SRC=WORK/'controls'
    def __getattr__(self,name):
        return getattr(design.h,name)

def link(src,dst):
    dst.parent.mkdir(exist_ok=True,parents=True)
    if not dst.exists():dst.symlink_to(src.resolve(strict=True))
    assert src.samefile(dst)

def controls(key):
    n,g,j=key
    d=dest(key)
    root=WORK/'controls'
    if j:
        link(d/'reference.pkl',root/'a'/n/f'fold{g}_rule{j}'/'type1_77123.pkl')
    else:
        link(design.h.SRC/n/'labels1227.npy',root/n/'labels1227.npy')
        link(d/'reference.pkl',root/n/f'fold{g}'/'reference.pkl')
        b=design.evaluation_base(key)
        pd.concat([b.iloc[:7000],pd.read_pickle(d/'extra.pkl')],ignore_index=True).to_pickle(
            root/n/f'fold{g}'/'fresh.pkl')
        link(d/'selection.pkl',d.parent/'base.pkl')
    # The ordinary comparison keeps the historical random-sampling rule.
    metric=Density(n,fit_table(key),pd.read_pickle(d/'selection.pkl'))
    for seed in SEEDS:
        pool=pd.read_pickle(d/f'candidates_{seed}.pkl')
        rng=np.random.default_rng(seed+1181)
        ix=rng.permutation(len(pool))[:3000]
        low=metric.low(pool)
        tail=prioritize(low,ix,np.zeros(len(pool),int),rng)
        pool.iloc[tail].reset_index(drop=True).to_pickle(d/f'tail_{seed}.pkl')

def score(key):
    t0=time.monotonic()
    d=dest(key)
    if (d/'scored').exists():return
    while not (d/'type1.done').exists():
        if time.monotonic()-t0>1800:raise TimeoutError(key)
        time.sleep(2)
    controls(key)
    reach.OLD=WORK/'controls'
    reach.h=EvaluationInputs()
    reach.assess(key)
    low_only.check(key)
    transfer.compare(key,False)
    if key[2]:transfer.compare(key,True)
    else:bench_folds.run(*key[:2])
    separation.measure(key)
    (d/'scored').touch()
    print('scored',key,round(time.monotonic()-t0),flush=True)

def collect():
    for file,out in [('regions','regions'),('conditions','conditions'),('pure','low_only'),
                     ('outer','outer'),('inner','inner'),('mixing','separation')]:
        merged=pd.concat([pd.read_csv(dest(k)/(file+'.csv')) for k in JOBS if k[2] or file!='inner'],ignore_index=True)
        merged.to_csv(R/(out+'.csv'),index=False)
        if file=='mixing':
            merged.groupby(['task','dataset','arm'],as_index=False)[['mixing','type1_neighbors','low20','low10','low05']].mean().to_csv(R/'density.csv',index=False)
    pd.concat([pd.read_csv(dest(k).parent/'benchmark.csv') for k in JOBS if not k[2]],ignore_index=True).to_csv(R/'benchmark_folds.csv',index=False)
    import summarize
    summarize.R=R
    summarize.evidence()
    for label in ('outer','inner'):summarize.utility(label)

if __name__=='__main__':
    with get_context('fork').Pool(int(os.environ.get('EVAL_WORKERS',2))) as pool:
        list(pool.imap_unordered(score,JOBS))
    collect()
