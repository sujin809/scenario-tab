"""Score frozen rows only after graph choices and all draws have finished."""
from multiprocessing import get_context
import pandas as pd
import os
from policy import R,OLD
from tables import OUT
import evaluate_types as metrics
import utility_types as utility


def run():
    for name in ['groups','assignment','selected']:
        assert (OLD/f'{name}.csv').read_bytes()==(R/f'{name}.csv').read_bytes()
    assert all((OUT/n/f'fold{g}'/'complete').exists() for n,g in metrics.h.JOBS)
    todo=[(*k,side) for k in pd.read_csv(R/'assignment.csv')[['dataset','fold','context']].itertuples(index=False,name=None)
          for side in ['A','B']]
    with get_context('fork').Pool(int(os.getenv('WORKERS',2))) as pool:
        scores=pool.map(metrics.run,sorted(metrics.h.JOBS,key=lambda job:job[0]!='Credit'),chunksize=1)
        for j,tag in enumerate(['cases','seeds','behavior','equal']):
            data=pd.DataFrame([row for part in scores for row in part[j]])
            data.sort_values(['branch','dataset','fold','rank']).to_csv(R/f'{tag}.csv',index=False)
        done=pool.map(utility.job,todo,chunksize=1)
    for tag in ['utility','utility_seeds']:
        t=pd.concat([pd.read_csv(OUT/n/f'fold{g}'/side/f'{tag}.csv').assign(branch=side)
                     for n,g,_,side in done],ignore_index=True)
        by=['branch','dataset','fold','scope','arm']+(['seed'] if tag=='utility_seeds' else [])
        t.sort_values(by).to_csv(R/f'{tag}.csv',index=False)

if __name__=='__main__':run()
