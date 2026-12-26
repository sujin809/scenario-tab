"""Credit cohort benchmark, fixed without default as in sjds_cluster."""
from pathlib import Path
from sklearn.model_selection import StratifiedKFold
import numpy as np
from groups import load,view,Space,fit,seed

def dataset(root):
    meta,t=load('default')
    x=view('default',t.drop(columns='default'))
    group=fit(Space(x).encode(x),5,seed).labels_+1
    assert np.array_equal(group,np.load(root/'group.npy')+1)
    assert list(np.bincount(group)[1:]) == [6001,5961,5160,5936,6942]
    fold=np.zeros(len(t),int)
    for j,(_,ix) in enumerate(StratifiedKFold(5,shuffle=True,random_state=2718).split(x,group),1):
        fold[ix]=j
    assert (fold>0).all()
    return meta,t,group,fold

def split_masks(group,fold,g,j):
    test=(fold==j)
    train=(group!=g)&~test
    assert not (test&train).any() and not (group[train]==g).any() and test.sum()==6000
    return train,test
