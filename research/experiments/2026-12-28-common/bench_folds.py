"""Additional Ours transfer diagnostics. No old competitor numbers on the new splits."""
import pandas as pd
from common_split import DATA,view,NAMES
from tables import OUT,POS,TARGET
from sjds.common import Discretizer,column_types
from sjds.evaluate import pair_tvd,tstr,c2st

def run(n,g):
    target=TARGET[n]
    def use(df):
        x=view(n,df).copy()
        x[target]=df[target].to_numpy()
        return x
    folder=OUT/n/f'fold{g}'
    result=folder/'benchmark.csv'
    if result.exists():return pd.read_csv(result)
    tr=use(pd.read_pickle(DATA/n/f'train{g}.pkl'))
    sy=use(pd.read_pickle(folder/'base.pkl'))
    te=use(pd.read_pickle(DATA/n/f'hidden{g}.pkl'))
    disc=Discretizer(tr,column_types(tr))
    a,b=disc(sy),disc(te)
    m=min(len(a),len(b))
    auc,f1=tstr(a,b,target,POS[n])
    rec=dict(dataset=n,fold=g,method='Ours',n=len(a),held=len(b),balanced_n=m,pair=pair_tvd(a,b,list(tr)),
             c2st=c2st(a.sample(m,random_state=1214),b.sample(m,random_state=1214)),auc=auc,f1=f1)
    print(rec,flush=True)
    frame=pd.DataFrame([rec])
    frame.to_csv(result,index=False)
    return frame

if __name__=='__main__':
    pd.concat([run(n,g) for n in NAMES for g in range(5)]).to_csv('results/benchmark_folds.csv',index=False)
