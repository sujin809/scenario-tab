"""Compare the new Type 1 on exactly the old miss set, without changing its membership."""
from pathlib import Path
from design import (JOBS, fit_table, evaluation_base, dest, meta, cards, specification,
                    R as previous_results, h, pd, np)
from reach import blind_test, given_test, Density, rows, join
import time

def compare(key,old):
    n,g,j=key
    t=fit_table(key)
    test,hit=(given_test if j else blind_test)(key)
    targets=np.unique(np.concatenate([
        np.flatnonzero(h.states(test,specification(key,t,c)[1],c.triple)==7)
        for c in cards(key).itertuples()]))
    assert len(targets)==old.held
    res=dict(**meta(key), group=old.group, missed=old.missed, low_missed=old.low_missed,
             previous=old.ordinary_rare, scenario=old.scenario_rare)
    if not old.low_missed:return dict(**res,current=0)
    base=evaluation_base(key)
    miss=targets[~hit(base,targets)[0]]
    rare=Density(n,t,base).low(test.iloc[miss])
    assert len(miss)==old.missed and rare.sum()==old.low_missed
    while not (dest(key)/'main.done').exists():time.sleep(2)
    new=hit(join(rows(dest(key),'ordinary')),miss)[0]
    return dict(**res,current=(new&rare).sum())

if __name__=='__main__':
    df=pd.read_csv(previous_results/'regions.csv').set_index(['dataset','fold','mask_rank'])
    rows_out=pd.DataFrame([compare(k,df.loc[k]) for k in JOBS])
    print(rows_out.groupby('task')[['low_missed','previous','current','scenario']].sum())
    rows_out.to_csv(Path(__file__).resolve().parent/'results/fixed_comparison.csv',index=False)
