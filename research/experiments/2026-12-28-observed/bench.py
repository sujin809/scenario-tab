"""Use the same benchmark inputs, holdouts, adaptive sampler and evaluator with new Type 1 plans."""
import os
from pathlib import Path
from types import MethodType
from synthesis import Dataset,Sampler,title,SEED
from specification_id import WORK,bind,ids,quota,np,pd
from sjds.evaluate import pair_tvd, c2st, tstr, exact_copy_rate
from sjds.common import column_types
from sklearn.preprocessing import OneHotEncoder

def run(name):
    n=title[name]
    d=Dataset(name)
    key=n+'_bench'
    pd.testing.assert_frame_equal(d.train,pd.read_pickle(WORK/'train'/f'{key}.pkl'))
    events,info=bind(key,d.train)
    labels=lambda z:ids(z,events)
    d.labels=labels
    d.uid=labels(d.train)
    count=np.bincount(d.uid,minlength=4)
    s=Sampler(d)
    frames=[]
    for i,k in enumerate(quota(count,10000)):
        frame,_=s.sample(1,i,int(k),{event[0]:None for event in events})
        frames.append(frame)
    x=pd.concat(frames,ignore_index=True).sample(frac=1,random_state=SEED)
    assert np.array_equal(labels(x),x.uid)
    x=x.drop(columns='uid').reset_index(drop=True)
    folder=WORK/'data'/n
    folder.mkdir(exist_ok=True)
    x.to_pickle(folder/'standard.pkl')
    a,b=d.disc(x),d.disc(d.test)
    auc,f1=tstr(a,b,d.target,d.pos)
    scores=dict(dataset=n,method='Ours',source='LLM + Adaptive DAG',n=len(x),eval_n=len(b),
        pair=pair_tvd(a,b,list(d.train)),c2st=c2st(a.sample(len(b),random_state=1214),b),
        auc=auc,f1=f1,copy=exact_copy_rate(x,d.train))
    print(scores,flush=True)
    pd.DataFrame([scores]).to_csv(folder/'scores.csv',index=False)
    import umap
    categorical=[k for k,v in column_types(d.train).items() if v=='cat' and k!=d.target]
    num=[k for k in d.train if k not in categorical+[d.target]]
    enc=OneHotEncoder(sparse_output=False,handle_unknown='ignore',dtype=np.float32).fit(x[categorical])
    q=x[num].quantile(.05)
    span=(x[num].quantile(.95)-q).where(lambda v:v>0,x[num].max()-x[num].min()).clip(lower=1)
    def vec(a):
        return np.column_stack([enc.transform(a[categorical])*.5,((a[num]-q)/span).to_numpy(dtype=np.float32)])
    z,idx=np.unique(vec(x),axis=0,return_inverse=True)
    model=umap.UMAP(n_neighbors=30,min_dist=.12,random_state=1215,metric='manhattan',
                    n_jobs=1,n_epochs=180,compatibility_layout=True).fit(z)
    np.savez(folder/'standard_map.npz',type1=model.embedding_[idx],real=model.transform(vec(d.test)))

if __name__=='__main__':
    for name in title:
        if not (WORK/'data'/title[name]/'standard_map.npz').exists():run(name)
