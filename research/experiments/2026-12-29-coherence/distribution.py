"""Additional checks on the hidden distribution and matched conditions."""
import os
from pathlib import Path
from diversify import catalog, h
from score import Discretizer, column_types, pair_tvd
from split_data import raw, FOLDS, pd, np
from common_split import view

HERE=Path(__file__).resolve().parent
SOURCE=Path(os.environ['NEW'])
WORK=Path(os.environ['COH'])


def compare(n,g):
    src=SOURCE/f'{n}_{g}'
    train=pd.read_pickle(src/'train.pkl')
    test=raw(n).iloc[np.load(src/'indices.npz')['test']].reset_index(drop=True)
    one=pd.read_pickle(src/'one.pkl')
    base=view(n,train)
    disc=Discretizer(base,column_types(base))
    held=view(n,test)
    c,_=catalog(n,h.clean(n,train))
    for stage,root in [('previous',SOURCE),('coherence',WORK)]:
        folder=root/src.name
        plans=pd.read_csv(folder/'plans.csv')
        z=pd.read_pickle(folder/'two.pkl')
        tv=pair_tvd(disc,held,view(n,z))
        pos=0
        for p in plans.itertuples():
            stop=pos+p.generated
            part=z.iloc[pos:stop]
            m=h.states(test,c,p.triple)==7
            hits=(h.states(one,c,p.triple)==7).sum()
            free=np.nan
            if m.sum()>=20:
                cols=[c[k][1] for k in p.triple.split('+')]
                a,b,d=[h.clean(n,x).drop(columns=cols) for x in (train,test[m],part)]
                free=pair_tvd(Discretizer(a,column_types(a)),b,d)
            yield dict(dataset=n,fold=g,stage=stage,condition=p.condition,held_tvd=tv,
                       type1_matches=hits,hidden_matches=m.sum(),free_tvd=free)
            pos=stop
        assert pos==len(z)==len(one)==30000


if __name__=='__main__':
    records=[]
    for n,g in FOLDS:
        records.extend(compare(n,g))
        print(n,g,flush=True)
    df=pd.DataFrame(records)
    df.to_csv(HERE/'results/distribution.csv',index=False)
