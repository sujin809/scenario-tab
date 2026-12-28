"""Recalculate missed real cases under nine fixed density cutoffs. Same generated rows."""
from multiprocessing import get_context
from regions import A, pilot, view, Space, pd, np, SEEDS, NearestNeighbors, close, R

def score_case(c):
    n=c['dataset']
    train,held,_=pilot.split(c)
    src=pilot.directory(c)
    base=pd.read_pickle(src/'type1_77123.pkl')
    def load(tag):
        return pd.concat([pd.read_pickle(src/f'{tag}{s}.pkl') for s in SEEDS],ignore_index=True)
    control=load('type1_')
    scenario=load('scenario')
    enc=Space(view(n,train))
    def vec(f):return enc.encode(view(n,f)).astype(float)
    nn=NearestNeighbors(n_neighbors=50,algorithm='brute',n_jobs=1).fit(vec(base.iloc[:10000]))
    null=nn.kneighbors()[0]
    scores=nn.kneighbors(vec(held))[0]
    original=pd.concat([held,train],ignore_index=True)
    enc=Space(view(n,original))
    x=vec(held)
    rad=NearestNeighbors(n_neighbors=6,algorithm='brute',n_jobs=1).fit(vec(original)).kneighbors(x)[0][:,-1]+1e-8
    def hit(df):return close(x,rad,vec(df))
    z=hit(scenario)
    t=hit(control)
    outputs=[]
    for size in (10000,30000):
        missed=~hit(base.iloc[:size])
        for k in (15,30,50):
            for quantile in (.8,.9,.95):
                rare=scores[:,k-1]>=np.quantile(null[:,k-1],quantile)
                focus=missed&rare
                outputs.append(dict(dataset=n,fold=c['fold'],rank=c['rank'],reference=size,k=k,quantile=quantile,
                                    low_missed=focus.sum(),low_control=(t&focus).sum(),low_generated=(z&focus).sum()))
    return outputs

if __name__=='__main__':
    with get_context('fork').Pool(3) as proc:
        df=pd.DataFrame([r for rows in proc.map(score_case,A) for r in rows])
    cols=['low_missed','low_control','low_generated']
    main=df.query('reference==10000 and k==30 and quantile==0.9')
    keys=['dataset','fold','rank']
    pd.testing.assert_frame_equal(main.set_index(keys)[cols].sort_index(),
            pd.read_csv(R/'a_regions.csv').set_index(keys)[cols].sort_index())
    df.to_csv(R/'sensitivity_cases.csv',index=False)
    df.groupby(['dataset','reference','k','quantile'])[cols].sum().to_csv(R/'sensitivity.csv')
