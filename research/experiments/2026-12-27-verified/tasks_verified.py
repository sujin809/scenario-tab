"""Reuse the identical downstream tasks and paired bootstrap in the prior experiment."""
from hypotheses_first import BASE,RES,JOBS,SRC,OUT
from utility_eval import evaluate,assign
from multiprocessing import get_context
import summarize,shutil
if __name__=='__main__':
    for n,g in JOBS:
        assert (OUT/n/f'fold{g}/gen.csv').exists()
        for path in [f'train{g}.pkl',f'hidden{g}.pkl']+(['labels1227.npy'] if g==0 else []):
            shutil.copyfile(SRC/n/path,OUT/n/path)
    jobs=[(n,g,s) for n in ['Credit','Shoppers','Adult'] for g,s in enumerate(assign(n))]
    with get_context('fork').Pool(2) as pool:list(pool.imap_unordered(evaluate,jobs))
    summarize.RES=RES
    summarize.tasks()
