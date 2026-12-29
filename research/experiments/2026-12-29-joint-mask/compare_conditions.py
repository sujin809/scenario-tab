"""How many exact specifications also appear in an equal-sized Type 1 draw?"""
from split_data import HERE,ROOT,FOLDS,pd,np
from discover import h,catalog


def count_for(n,g):
    path=ROOT/f'{n}_{g}'
    t=pd.read_pickle(path/'train.pkl')
    one=pd.read_pickle(path/'one.pkl')
    two=pd.read_pickle(path/'two.pkl')
    c,_=catalog(n,h.clean(n,t))
    plans=pd.read_csv(path/'plans.csv')
    records=[]
    for plan in plans.itertuples():
        a,b=(int((h.states(frame,c,plan.triple)==7).sum()) for frame in (one,two))
        assert b>=plan.generated
        records.append(dict(dataset=n,fold=g,condition=plan.condition,type1_matches=a,type2_matches=b))
    return records


if __name__=='__main__':
    df=pd.DataFrame([row for n,g in FOLDS for row in count_for(n,g)])
    df.sort_values(['dataset','fold'],kind='stable').to_csv(HERE/'results/condition_counts.csv',index=False)
