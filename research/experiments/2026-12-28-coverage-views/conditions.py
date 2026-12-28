"""Test whether an exact credit limit is responsible for a zero in a Type 2-B context."""
import numpy as np
import pandas as pd
from spaces import HERE, ORIGINAL, OUTPUT, rows
from discover import catalog,h

def audit():
    path=HERE.parent/'2026-12-28-edges'/'results'
    plans=pd.read_csv(path/'selected.csv').query('dataset=="Credit" and branch=="B"')
    labels=np.load(ORIGINAL/'labels1227.npy')
    all_real=rows()[0]
    result=[]
    for g,part in plans.groupby('fold'):
        t=all_real[labels!=g].reset_index(drop=True)
        pd.testing.assert_frame_equal(t,pd.read_pickle(ORIGINAL/f'train{g}.pkl'))
        test=all_real[labels==g]
        c,_=catalog('Credit',h.clean('Credit',t))
        c.update(h.lexicon('Credit',t)[0])
        pool=pd.read_pickle(ORIGINAL/f'fold{g}'/'reference.pkl')
        base=pd.read_pickle(ORIGINAL/f'fold{g}'/'101_0.pkl')
        fresh=pd.read_pickle(ORIGINAL/f'fold{g}'/'fresh.pkl')
        base=pd.concat([base,fresh.iloc[:7000]],ignore_index=True)
        for a in part.itertuples():
            context=[c[j] for j in a.triple.split('+')]
            def count(df):return int((h.states(df,c,a.triple)==7).sum())
            assert count(t)==0 and count(pool)==a.type1_pool
            rec=dict(fold=g,condition=a.condition,train=count(t),type1_10k=count(base),type1_90k=count(pool),
                     held=count(test),limit=None)
            for label,k,v,_ in context:
                if k!='LIMIT_BAL':continue
                assert len(v)==1
                limit=v[0]
                keep=np.logical_and.reduce([h.mask(t[col],cut) for _,col,cut,_ in context if col!=k])
                amounts=t.LIMIT_BAL.to_numpy()[keep]
                distance=np.abs(amounts-limit)
                rec.update(limit=limit,remaining_pair=len(amounts),min_distance=distance.min(),
                           within_10000=(distance<=10000).sum(),within_20000=(distance<=20000).sum(),
                           under=(amounts<limit).sum(),over=(amounts>limit).sum())
            result.append(rec)
    df=pd.DataFrame(result)
    df.to_csv(OUTPUT/'conditions.csv',index=False)
    print(df.to_string(index=False))
    print('age above 49 in current training',sum(all_real.AGE[labels!=0]>49))
if __name__=='__main__':audit()
