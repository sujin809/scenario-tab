"""Repeat the masked queries, saving the entire unconditional control for density and utility."""
from multiprocessing import get_context
import os
import pandas as pd
import pilot

def run(case):
    dest=pilot.directory(case)
    if (dest/'complete.csv').exists():
        return
    original=pilot.ordinary
    def save(model,count,seed):
        control=original(model,count,seed)
        control.to_pickle(dest/f'type1_{seed}.pkl')
        return control
    pilot.ordinary=save
    try:
        pilot.run(case)
    finally:
        pilot.ordinary=original
    for seed in [*pilot.SEEDS,77123]:
        assert len(pd.read_pickle(dest/f'type1_{seed}.pkl')) == (30000 if seed==77123 else 3000)

if __name__=='__main__':
    jobs=pilot.cases()
    jobs.sort(key=lambda a:(a["fold"]!={'Credit':0,'Adult':0,'Shoppers':2}[a['dataset']],a['rank'],a['fold']))
    with get_context('fork').Pool(int(os.getenv('WORKERS',2))) as workers:
        list(workers.imap_unordered(run,jobs,chunksize=1))
