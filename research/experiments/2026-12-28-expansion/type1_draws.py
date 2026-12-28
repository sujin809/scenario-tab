"""Use fresh simulation streams for targeting and both budget-matched comparisons."""
from multiprocessing import get_context
from design import *

def simulate(key):
    d=dest(key)
    d.mkdir(parents=True,exist_ok=True)
    if (d/'t1.done').exists():return
    n,g,j=key
    t=fit_table(key)
    model=pilot.base_dag.Model(n,t)
    for label,size,s in [('selection',10000,88770),*[(f'candidates_{seed}',6000,89000+seed) for seed in SEEDS]]:
        draw=pilot.ordinary(model,size,s)
        assert len(draw)==size
        draw.to_pickle(d/(label+'.pkl'))
    (d/'t1.done').touch()
    print(*key,flush=True)

if __name__=='__main__':
    with get_context('fork').Pool(int(os.getenv('T1_WORKERS',2))) as workers:
        list(workers.imap_unordered(simulate,JOBS))
