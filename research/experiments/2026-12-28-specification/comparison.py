"""Post-hoc sensitivity only. Does the reference population change the answer?"""
import os
from pathlib import Path
import numpy as np
import pandas as pd
from specification import PLANS, make_view, by_stratum, summarize, avg, HERE, PREV


def contrast(groups, tag):
    q=summarize(groups)
    if q.empty:return {'reference':tag,'new_visits':0,'return_visits':0}
    return dict(reference=tag,new_visits=int(q.n.sum()),return_visits=int(q.control_n.sum()),
                page_counts=len(q),longer_with_half_ties=avg(q),info_gap=avg(q,'extra'))


def compare(train,hidden):
    inside=by_stratum(hidden)
    joined=pd.concat([hidden[hidden.target],train[~train.target]],ignore_index=True)
    pooled=by_stratum(joined)
    shared=set(inside)&set(pooled)
    return [contrast(inside,'가린 군집의 재방문 전체 비교 가능 범위'),
            contrast({k:v for k,v in inside.items() if k in shared},'가린 군집의 재방문 공통 조회 수'),
            contrast({k:v for k,v in pooled.items() if k in shared},'학습표의 재방문 공통 조회 수'),
            contrast(pooled,'학습표의 재방문 전체 비교 가능 범위')]


if __name__=='__main__':
    path=Path(os.environ['W'])/'input'/'Shoppers'
    groups=pd.read_csv(PREV/'results'/'groups.csv')
    rows=[]
    for r in groups[groups.dataset=='Shoppers'].itertuples():
        v=[make_view(pd.read_pickle(path/f'{k}{r.fold}.pkl'),PLANS['Shoppers']) for k in ('train','hidden')]
        for s in compare(*v):rows.append(dict(group=r.group,fold=r.fold,**s))
    df=pd.DataFrame(rows)
    df.to_csv(HERE/'comparison.csv',index=False)
    print(df.round(4).to_string(index=False))
