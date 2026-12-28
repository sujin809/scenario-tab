"""Shared coordinates for visualization only. Never rank candidates in a projection."""
import sys
import time
from frames import *
from umap import UMAP
sys.path.append(str(HERE.parent/'2026-12-28-coverage-views'))
from spaces import encode,VIEWS
from scipy.spatial import cKDTree
DEST=RUN/'maps'

def shared(n,frames):
    x=encode(VIEWS[n][-1],frames,n)
    order=np.random.default_rng(1215).permutation(len(x))
    model=UMAP(n_neighbors=30,min_dist=.12,random_state=1215,metric='manhattan',
               n_jobs=1,compatibility_layout=True)
    z=model.fit_transform(x[order])[np.argsort(order)]
    return z if np.ptp(z[:,0])>=np.ptp(z[:,1]) else z[:,::-1]

def fixed(n,t,z,r):
    enc=Space(view(n,t.iloc[:3000]))
    encode_frame=lambda f:enc.encode(view(n,f))
    x,inv=np.unique(encode_frame(t),axis=0,return_inverse=True)
    model=UMAP(n_neighbors=30,min_dist=.12,n_epochs=180,random_state=1227,
               transform_seed=1227,metric='euclidean',n_jobs=1,compatibility_layout=True)
    fitted=model.fit_transform(x)
    q,rev=np.unique(np.vstack([encode_frame(z),encode_frame(r)]),axis=0,return_inverse=True)
    lookup={v.tobytes():i for i,v in enumerate(x)}
    idx=np.array([lookup.get(y.tobytes(),-1) for y in q])
    proj=fitted[idx].copy()
    if (idx<0).any():
        model._input_distance_func='euclidean'
        proj[idx<0]=model.transform(q[idx<0])
    return np.vstack([fitted[inv],proj[rev]])

def low(t,z):
    tree=cKDTree(t)
    q=np.quantile(tree.query(t,k=[31])[0],.90)
    return (tree.query(z,k=[30])[0]>=q).mean()

def run(n):
    dest=DEST/(n+'.npz')
    if not dest.exists():
        r,h1,x,a,t,h2,y,b=figures(n)
        top=shared(n,[t,y,a,b])
        one=fixed(n,x,a,h1)
        two=fixed(n,y,b,h2)
        for z in (top,one,two):assert np.isfinite(z).all()
        np.savez_compressed(dest,joint=top,a=one,b=two)
    data=np.load(dest)
    real,t,a,b=np.split(data['joint'],[-20000,-10000,-5000])
    rec=dict(dataset=n,fold=REP[n],condition=a_case(n,REP[n])['condition'],
             n_train_b=len(real),held_a=len(data['a'])-15000,held_b=len(data['b'])-15000,
             joint_a=low(t,a),joint_b=low(t,b))
    for k in 'ab':
        xy=data[k]
        rec['fixed_'+k]=low(xy[:10000],xy[10000:15000])
    print(rec,flush=True)
    return rec

if __name__=='__main__':
    rec=[]
    for n in ['Adult','Shoppers','Credit']:
        g=REP[n]
        for _ in range(600):
            if (folder(n,g)/'B/done').exists() and (pilot.directory(a_case(n,g))/'complete.csv').exists():
                break
            if '--follow' not in sys.argv:raise RuntimeError('Missing draws')
            time.sleep(2)
        rec.append(run(n))
    pd.DataFrame(rec).to_csv(R/'map_metrics.csv',index=False)
