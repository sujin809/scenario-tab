"""Experiment 2 control. Conditions were given, so proposal changes do not apply."""
from pathlib import Path
from frozen import design as d
import reach
import pandas as pd
import numpy as np


def repeat(key):
    n,g,j=key
    test,hit=reach.given_test(key)
    ids=np.arange(len(test))
    samples=[reach.join(reach.rows(d.dest(key),name)) for name in ('ordinary','scenario')]
    assert all(len(z)==9000 for z in samples)
    a,b=(hit(z,ids)[0] for z in samples)
    card=d.cards(key).iloc[0]
    return dict(dataset=n,fold=g,mask_rank=j,condition=card.condition,held=len(ids),
                one_hit=a.sum(),two_hit=b.sum(),only=(b&~a).sum())


if __name__=='__main__':
    study=Path(__file__).resolve().parent
    data=pd.DataFrame([repeat(key) for key in d.JOBS if key[2]])
    assert len(data)==39
    old=pd.read_csv(study.parent/'2026-12-28-observed/results/conditions.csv').query('mask_rank>0')
    check=data.merge(old,on=['dataset','fold','mask_rank','condition','held'],validate='1:1')
    assert len(check)==39 and check.two_hit.eq(check.once).all()
    data.to_csv(study/'results/fixed_conditions.csv',index=False)
    print(data.groupby('dataset')[['held','one_hit','two_hit','only']].sum())
