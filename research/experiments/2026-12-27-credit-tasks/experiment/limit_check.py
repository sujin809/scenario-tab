"""Exploratory decomposition of the September limit task. No model selection."""
from utility import *
if __name__=='__main__':
    tr=pd.read_pickle('train/1.pkl')
    te=pd.read_pickle('hidden/1.pkl')
    y=np.load('hidden/cluster.npy')
    b=behavior(table());sp=Space(b);index=cKDTree(sp.encode(b))
    rows=[]
    def metric(t,kind,s):
        e,v=events(t,2)['limit']
        q=t.BILL_AMT2.to_numpy()/t.LIMIT_BAL.to_numpy()
        for cut in [.0,.8,.90,.95]:
            a=e&(q>=cut)
            rows.append(dict(arm=kind,seed=s,cut=cut,eligible=a.sum(),cases=(a&v).sum(),rate=v[a].mean()))
    metric(te,'held',0)
    metric(tr,'train',0)
    e,v=events(te,2)['limit']
    r=te.BILL_AMT2.values[e]/te.LIMIT_BAL.values[e]
    print('Rank only by previous utilization',hit(v[e],r,100,np.random.default_rng(443).random(len(r))),flush=True)
    for s in cfg['seeds']:
        for kind,a in zip(['type1','type2'],sample(1,s,tr)):
            inside=(y[index.query(sp.encode(behavior(a)),k=15)[1]]==1).sum(1)>=8
            metric(a[inside],kind,s)
    print(pd.DataFrame(rows).round(3).to_string(index=False),flush=True)
    pd.DataFrame(rows).to_csv('audit/limit_breakdown.csv',index=False)
