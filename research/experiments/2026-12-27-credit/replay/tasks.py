"""Event definitions are identical in history and the outcome month."""
from population import *
tasks=['rebill','carry','limit','cure','late']
short={'rebill':'청구 재개','carry':'전액 납부 후 이월·연체','limit':'한도 도달','cure':'연체 표시 해소','late':'이월 후 연체'}
def events(x,m):
    # m denotes the immediately preceding month, e.g. 2 = August
    s=status(x['PAY_'+str(m)]).to_numpy()
    b=x['BILL_AMT'+str(m)].to_numpy()
    cap=x.LIMIT_BAL.to_numpy()
    n=status(x['PAY_'+str(m-1 if m>2 else 0)]).to_numpy()
    bill=x['BILL_AMT'+str(m-1)].to_numpy()
    return {'rebill':(b<=0,bill>0),'carry':(s==-1,n>=0),
            'limit':((b>0)&(b<cap),bill>=cap),'cure':(s>0,n<=0),'late':(s==0,n>0)}
def historical(t,j):
    x=t.drop(columns=['default','PAY_0','PAY_AMT1','BILL_AMT1'])
    a=[events(x,m) for m in range(6,2,-1)]
    obs=[]
    for g in range(5):
        for name in tasks:
            elig=np.stack([e[name][0] for e in a],1)
            hit=np.stack([e[name][0]&e[name][1] for e in a],1)
            r=hit[j==g].mean()
            rest=hit[j!=g].mean()
            obs.append(dict(group=g,task=name,eligible=elig[j==g].sum(),count=hit[j==g].sum(),people=hit[j==g].any(1).sum(),rate=r,rest=rest,lift=r/rest,
                            past_cond=r/elig[j==g].mean() if elig[j==g].sum() else np.nan,
                            rest_cond=rest/elig[j!=g].mean()))
    return pd.DataFrame(obs)
if __name__=='__main__':
    t=table()
    j=np.load('hidden/cluster.npy')
    d=historical(t,j)
    d.to_csv('audit/history.csv',index=False)
    print(d.round(4).to_string(index=False))
    print(d.pivot(index='group',columns='task',values='lift').round(2))
