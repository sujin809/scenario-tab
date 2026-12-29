"""Run after each split is locked. Fit train, hidden, and Type 2 together."""
import os
import time
from multiprocessing import get_context
import layout
import density
from specify import SOURCE, WORK
from split_data import FOLDS

assert WORK.resolve() not in (SOURCE.resolve(),layout.CACHE.resolve())
layout.NEW=layout.CACHE=WORK
density.ROOT=density.CACHE=WORK


def refit(job):
    n,g=job
    layout.refit(job)
    density.score((n,g,'joint'))


if __name__=='__main__':
    until=time.monotonic()+3600
    pending=set(FOLDS)
    with get_context('fork').Pool(int(os.environ.get('WORKERS','3'))) as pool:
        results=[]
        while pending:
            for n,g in sorted(pending):
                stem=f'{n}_{g}'
                if (WORK/stem/'two.done').exists():
                    for file in ('indices.npz','train.pkl'):
                        link=WORK/stem/file
                        if not link.exists():
                            link.symlink_to(SOURCE/stem/file)
                        assert link.samefile(SOURCE/stem/file)
                    results.append(pool.apply_async(refit,((n,g),)))
                    pending.remove((n,g))
            if pending:
                if time.monotonic()>until:raise RuntimeError(pending)
                time.sleep(2)
        for r in results:r.get()
