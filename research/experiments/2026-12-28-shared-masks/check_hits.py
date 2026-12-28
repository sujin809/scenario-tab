"""Validate the existing coverage counts independently from all map coordinates."""
import os
from pathlib import Path
import numpy as np
import pandas as pd
from frozen import WORK, design, base, NAMES
from reach import blind_test, rows, join

ROOT=Path(__file__).resolve().parent
DEST=Path(os.environ['SHARED_DIR'])
PRIOR=ROOT.parent/'2026-12-28-observed'/'results'

def check(row,one,two):
    assert len(one)==len(two)==row.hidden
    assert one.sum()==row.type1 and two.sum()==row.type2
    assert (one&two).sum()==row.both and (two&~one).sum()==row.type2_only
    assert (one&~two).sum()==row.type1_only and (~one&~two).sum()==row.neither

if __name__=='__main__':
    for row in pd.read_csv(PRIOR/'folds.csv').itertuples():
        with np.load(WORK/'check'/f'{row.dataset}_{row.fold}_hits.npz') as z:
            check(row,z['type1'],z['type2'])
    for row in pd.read_csv(PRIOR/'examples.csv').itertuples():
        key=(row.dataset,row.fold,0)
        assert design.REP[row.dataset]==row.fold
        d=design.dest(key)
        test,hit=blind_test(key)
        pd.testing.assert_frame_equal(test,pd.read_pickle(design.h.SRC/row.dataset/f'hidden{row.fold}.pkl'))
        t1=base(key)
        t2=join(rows(d,'scenario')+[pd.read_pickle(d/'scenario_404.pkl').iloc[:1000]])
        assert len(t1)==len(t2)==row.per_type==10000
        a,b=(hit(frame,np.arange(len(test)))[0] for frame in (t1,t2))
        check(row,a,b)
        np.savez_compressed(DEST/f'{row.dataset}_hits.npz',type1=a,type2=b)
        print(row.dataset,row.hidden,a.sum(),b.sum(),(b&~a).sum(),flush=True)
