"""Use the two historical joint displays after all rows of each display are frozen."""
from common_split import DATA,NAMES,view
from tables import OUT
import diagnostic
import pandas as pd
import numpy as np
from multiprocessing import get_context
import time, os, sys

diagnostic.observed=view

def project(job):
    n,g,tag=job
    folder=OUT/n/f'fold{g}'
    dst=folder/(tag+'.npz')
    if dst.exists():return
    start=time.monotonic()
    r=pd.read_pickle(DATA/n/f'train{g}.pkl')
    x=pd.read_pickle(folder/'base.pkl')
    y=pd.read_pickle(folder/'sparse.pkl')
    assert len(x)==len(y)==10000
    method=diagnostic.joint if tag=='joint' else diagnostic.attributes
    xy=method(n,r,x,y)
    assert xy.shape==(len(r)+20000,2) and np.isfinite(xy).all()
    np.savez_compressed(dst,real=xy[:-20000],type1=xy[-20000:-10000],type2=xy[-10000:])
    print(n,g,tag,round(time.monotonic()-start),flush=True)
if __name__=='__main__':
    todo=[(n,g,tag) for g in range(5) for n in NAMES for tag in ['joint','attributes']]
    with get_context('fork').Pool(int(os.getenv('MAP_WORKERS',3))) as group:
        batch=[]
        last=time.monotonic()
        while todo:
            ready=[j for j in todo if (OUT/j[0]/f'fold{j[1]}'/'sparse.pkl').exists()]
            for j in ready:
                todo.remove(j)
                batch.append(group.apply_async(project,(j,)))
                last=time.monotonic()
            if time.monotonic()-last>1400:break
            if todo:time.sleep(3)
        for x in batch:x.get()
    assert not todo,todo
