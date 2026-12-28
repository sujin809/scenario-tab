"""Reuse the same map protocol and samples for real and Type 2, replacing Type 1."""
import os, time
from multiprocessing import get_context
from frozen import R, design, NAMES, pd
from embeddings import compute

def project(job):
    n,tag=job
    d=design.dest((n,design.REP[n],0))
    assert (d/'main.done').exists() and (d/'scenario_404.pkl').exists()
    # The archive's display function waits for this marker.
    (d/'draw.done').touch()
    start=time.monotonic()
    rec=compute(job)
    print('elapsed',job,round(time.monotonic()-start),flush=True)
    return rec

if __name__=='__main__':
    jobs=[(n,t) for t in ('train','all','cluster','fixed') for n in NAMES]
    with get_context('fork').Pool(int(os.environ.get('MAP_WORKERS',2))) as pool:
        pd.DataFrame(pool.map(project,jobs,chunksize=1)).to_csv(R/'map_metrics.csv',index=False)
