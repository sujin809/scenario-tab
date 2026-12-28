"""Compute Type 1 transfer from 15 new independent 10k reference samples."""
from design import *
from bench_folds import run

if __name__=='__main__':
    frames=[]
    for n,g in h.JOBS:
        key=(n,g,0)
        # This fold diagnostic never feeds back into scenario generation.
        pd.read_pickle(dest(key)/'selection.pkl').to_pickle(dest(key).parent/'base.pkl')
        frames.append(run(n,g))
    pd.concat(frames).to_csv(R/'benchmark_folds.csv',index=False)
