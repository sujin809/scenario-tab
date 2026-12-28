"""Generate independent Type 1 controls on each of the 15 training partitions."""
from pathlib import Path
import os,time,sys
import pandas as pd
import generate
from multiprocessing import get_context
from tables import SEEDS
BASE=Path(os.environ['SRC'])
def fit(job):
    name,g=job
    folder=BASE/name/f'fold{g}'
    folder.mkdir(exist_ok=True)
    if (folder/'done').exists(): return
    data=pd.read_pickle(BASE/name/f'train{g}.pkl')
    start=time.monotonic()
    model=generate.Model(name,data)
    for tag,count,seed in [(f'{s}_0',3000,s) for s in SEEDS]+[('reference',90000,77123),('fresh',17000,81012)]:
        generate.N=count
        # Allow additional draws for partitions with lower validity.
        try:
            rows,_=model.generate(None,seed)
        except AssertionError as exc:
            if len(exc.args)!=1 or not isinstance(exc.args[0],tuple):raise
            generate.N=(count+1)//2
            rows=pd.concat([model.generate(None,seed+offset)[0] for offset in [0,100000]],ignore_index=True).iloc[:count]
            (folder/'redraw').touch()
        assert len(rows)==count
        rows.to_pickle(folder/(tag+'.pkl'))
    (folder/'done').touch()
    print(name,g,round(time.monotonic()-start,2),flush=True)

if __name__=='__main__':
    jobs=[(name,g) for g in range(5) for name in ['Credit','Adult','Shoppers']]
    with get_context('fork').Pool(3) as pool:
        list(pool.imap_unordered(fit,jobs))
