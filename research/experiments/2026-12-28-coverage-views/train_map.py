"""S8-style composition: joint embedding of observed training and synthetic rows only."""
import numpy as np
import pandas as pd
from umap import UMAP
from spaces import ORIGINAL, rows,encode,REP,VIEWS,path

def main(name):
    frames=rows(REP[name],name)
    if (path(name)/'train_only_joint.npy').exists():return
    src=ORIGINAL.parent/name
    frames[0]=frames[0].loc[np.load(src/'labels1227.npy')!=REP[name]].reset_index(drop=True)
    pd.testing.assert_frame_equal(frames[0],pd.read_pickle(src/f'train{REP[name]}.pkl'))
    assert len(frames[0])=={'Credit':25271,'Adult':40104,'Shoppers':10570}[name]
    x=encode(VIEWS[name][-1],frames,name)
    ix=np.random.default_rng(1215).permutation(len(x))
    p=UMAP(n_neighbors=30,min_dist=.12,metric='manhattan',random_state=1215,
           n_jobs=1,compatibility_layout=True).fit_transform(x[ix])[np.argsort(ix)]
    if np.ptp(p[:,0])<np.ptp(p[:,1]):p=p[:,::-1]
    assert np.isfinite(p).all() and len(p)==len(frames[0])+20000
    np.save(path(name)/'train_only_joint.npy',p)

if __name__=='__main__':
    for name in REP:main(name)
