"""Refit on only four groups minus this fold's real control rows. Linux, CPU."""
import multiprocessing as mp
from pathlib import Path
import sys,time
from split import dataset,split_masks
from credit_context import propose_credit

def generate(ij):
    g,j=ij
    tr,te=split_masks(group,fold,g,j)
    folder=out/'private'/f'C{g}_fold{j}'
    folder.mkdir(parents=True,exist_ok=False)
    tic=time.time()
    propose_credit(real[tr].reset_index(drop=True),meta,folder)
    print('complete',g,j,int(tr.sum()),int(te.sum()),round(time.time()-tic,1),flush=True)

if __name__=='__main__':
    base,out=map(Path,sys.argv[1:3])
    meta,real,group,fold=dataset(base)
    todo=[(g,j) for j in range(1,6) for g in [5,4,3,2,1]]
    with mp.get_context('fork').Pool(3) as pool:
        list(pool.imap_unordered(generate,todo))
