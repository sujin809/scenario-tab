"""Only frozen samples. The analysis never feeds back into generation."""
from pathlib import Path
import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder
from tables import raw, Space, SEEDS, TARGET, observed
from sjds.common import column_types
from population import behavior

HERE=Path(__file__).resolve().parent
CACHE=Path(os.environ['VIEWS'])
ORIGINAL=Path(os.environ['SRC'])/'Credit'
SYNTH=Path(os.environ['OUT'])/'Credit'
OUTPUT=HERE/'results'
TAGS=['behavior15','cluster20','raw20','raw23']
REP={'Credit':0,'Adult':0,'Shoppers':2}
COUNT={'Credit':30000,'Adult':48842,'Shoppers':12330}
VIEWS={'Credit':TAGS,'Adult':['behavior6','cluster12','raw12'],'Shoppers':['behavior7','cluster16','raw16']}

def path(name):
    dest=CACHE if name=='Credit' else CACHE/name
    dest.mkdir(exist_ok=True,parents=True)
    return dest
KEYS=['real','base','A','B']

def rows(fold=0,name='Credit'):
    real=raw(name)
    root=SYNTH.parent/name/f'fold{fold}'
    base=pd.read_pickle(root/'base.pkl')
    samples=[real,base]
    for side in ['A','B']:
        s=pd.concat([pd.read_pickle(root/side/f'{i}_1.pkl') for i in SEEDS],ignore_index=True)
        assert len(s)==9000
        samples.append(s.sample(5000,random_state=1227))
    assert list(map(len,samples))==[COUNT[name],10000,5000,5000]
    return [x.reset_index(drop=True) for x in samples]

def encode(tag,frames,name='Credit'):
    """Use the original left/right encodings. No default indicator in any view."""
    if tag.startswith(('cluster','behavior')):
        def view(df):
            if tag.startswith('behavior'):
                return observed(name,df)
            if name=='Credit':
                return pd.concat([behavior(df),df[['AGE','LIMIT_BAL','SEX','MARRIAGE','EDUCATION']]],axis=1)
            t=df.drop(columns=[TARGET[name],'PageValues'],errors='ignore')
            b=observed(name,df)
            return pd.concat([b,t.drop(columns=b.columns)],axis=1)
        encoder=Space(view(frames[1].iloc[:3000]))
        return np.vstack([encoder.encode(view(x)) for x in frames])
    assert tag.startswith('raw')
    exclude=[TARGET[name],'PageValues']+(['PAY_0','BILL_AMT1','PAY_AMT1'] if tag=='raw20' else [])
    parts=[x.drop(columns=exclude,errors="ignore") for x in frames]
    ref=parts[0]
    assert ref.shape[1]==int(tag[-2:]) and all(set(x)==set(ref) for x in parts)
    frame=pd.concat(parts,ignore_index=True)
    types=column_types(ref)
    types[{'Credit':'AGE','Shoppers':'Administrative','Adult':'age'}[name]]='num'
    cat=[k for k in ref if types[k]=='cat']
    num=[k for k in ref if types[k]=='num']
    q=ref[num].quantile(.05)
    scale=ref[num].quantile(.95)-q
    scale=scale.where(scale>0,ref[num].max()-ref[num].min()).clip(lower=1)
    enc=OneHotEncoder(sparse_output=False,handle_unknown='ignore',dtype=np.float32).fit(ref[cat])
    return np.column_stack([enc.transform(frame[cat])*.5,((frame[num]-q)/scale).to_numpy(dtype=np.float32)])

def embedding(job):
    from umap import UMAP
    name,tag,mode=job
    dest=path(name)/f'{tag}-{mode}.npy'
    if dest.exists():
        return
    frames=rows(REP[name],name)
    x=encode(tag,frames,name)
    count=COUNT[name]
    inds=np.arange(len(x))
    train={'joint':inds,'real':inds[:count],'type1':inds[count:count+10000]}[mode]
    raw_cols=tag.startswith('raw')
    if raw_cols:
        ordering=np.random.default_rng(1215).permutation(len(train))
        fit=x[train[ordering]]
        undo=np.argsort(ordering)
        kw=dict(random_state=1215,metric='manhattan')
    else:
        fit,undo=np.unique(x[train],axis=0,return_inverse=True)
        kw=dict(n_epochs=180,random_state=1227,transform_seed=1227,metric='euclidean')
    model=UMAP(n_neighbors=30,min_dist=.12,n_jobs=1,compatibility_layout=True,**kw)
    xy=np.empty((len(x),2),dtype=np.float32)
    xy[train]=model.fit_transform(fit)[undo]
    if mode!='joint':
        other=np.setdiff1d(inds,train)
        # A pre-existing point stays at its fitted coordinate. Equal query rows share a projection.
        values,rev=np.unique(x[other],axis=0,return_inverse=True)
        first={a.tobytes():i for i,a in enumerate(fit)}
        q=np.array([first.get(row.tobytes(),-1) for row in values])
        projected=model.embedding_[q].copy()
        missing=np.flatnonzero(q<0)
        model._input_distance_func=kw['metric']
        if len(missing):
            projected[missing]=model.transform(values[missing])
        xy[other]=projected[rev]
    if raw_cols and np.ptp(xy[train,0])<np.ptp(xy[train,1]):
        xy=xy[:,::-1]
    assert np.isfinite(xy).all()
    if mode=='joint' and tag in VIEWS[name][1:] and tag!='raw20':
        source='joint' if tag.startswith('cluster') else 'attributes'
        with np.load(SYNTH.parent/name/f'fold{REP[name]}'/f'full_{source}.npz') as saved:
            np.testing.assert_array_equal(xy,np.vstack([saved[k] for k in KEYS]))
    np.save(dest,xy)
    print(name,tag,mode,len(fit),flush=True)

if __name__=='__main__':
    from multiprocessing import get_context
    import umap
    jobs=[(n,tag,mode) for mode in ['type1','joint','real'] for n in REP for tag in VIEWS[n]]
    # Use the exact coordinates already validated in the primary experiment.
    for n,tag,mode in jobs:
        if n!='Credit' and mode=='joint' and not tag.startswith('behavior'):
            key='joint' if tag.startswith('cluster') else 'attributes'
            with np.load(SYNTH.parent/n/f'fold{REP[n]}'/f'full_{key}.npz') as saved:
                np.save(path(n)/f'{tag}-{mode}.npy',np.vstack([saved[k] for k in KEYS]))
    jobs=[job for job in jobs if not (path(job[0])/f'{job[1]}-{job[2]}.npy').exists()]
    with get_context('fork').Pool(int(os.environ.get('WORKERS',3))) as pool:
        for _ in pool.imap_unordered(embedding,jobs):pass
