"""Coverage with nested draw budgets. Off-mask reach is reported independently."""
from multiprocessing import get_context
import os
import time
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.neighbors import NearestNeighbors
from common_split import view
from tables import Space
from split_data import NAMES,raw
from score_two import WORK, HERE, SOURCE
from profiles import describe
from density import mixing


def assess(n):
    real=raw(n)
    labels=np.load(SOURCE/f'{n}_split.npz')['labels']
    space=Space(view(n,real))
    vec=lambda t:space.encode(view(n,t)).astype(float)
    x=vec(real)
    nn=NearestNeighbors(n_neighbors=15,algorithm='brute',n_jobs=1).fit(x)
    dist,neighbors=nn.kneighbors()
    # As in the original hit criterion, the tree only serves continuous locations.
    tree=cKDTree(x) if n!='Adult' else None
    def knn(v):
        if tree is not None:return tree.query(v,k=15)[1]
        return nn.kneighbors(v,return_distance=False)
    for g in range(5):
        path=WORK/f'{n}_{g}'
        if (path/'breadth.csv').exists():continue
        deadline=time.monotonic()+1800
        while not (path/'increase.done').exists():
            if time.monotonic()>deadline:raise RuntimeError(path)
            time.sleep(2)
        mask=labels==g
        named,trait,_,_=describe(n,real,g)
        trait=trait.to_numpy()
        train=np.load(path/'indices.npz')['train']
        edge=np.zeros(len(labels),bool)
        edge[train]=True
        boundary=edge & (mask[neighbors].any(axis=1)) & trait
        eligible_trait=trait[mask]
        local=x[mask]
        radius=cKDTree(local).query(local,k=[6])[0][:,0]+1e-8
        frozen=np.load(path/'reached.npz')
        blocks=[pd.read_pickle(path/file) for file in ('two.pkl','more2.pkl','more3.pkl')]
        reports=[]
        z=pd.concat(blocks,ignore_index=True)
        v=vec(z)
        named_z=describe(n,z,g)[1].to_numpy(bool)
        close=cKDTree(v).query_ball_point(local,radius)
        ids=np.unique(np.concatenate(close).astype(int))
        contributes=np.zeros(len(v),bool)
        if len(ids):
            u,rev=np.unique(v[ids],axis=0,return_inverse=True)
            contributes[ids]=(mask[knn(u)].sum(axis=1)>=8)[rev]
        # One entry time per actual row, across three equal independent blocks.
        first=np.full(len(local),len(v),int)
        agree=first.copy()
        for ix,js in enumerate(close):
            if len(js):
                idx=np.asarray(js)
                valid=idx[contributes[idx]]
                if len(valid):
                    first[ix]=valid.min()
                    same=valid[named_z[valid]]
                    if len(same):agree[ix]=same.min()
        np.testing.assert_array_equal(first<30000,frozen['two'])
        outer=named_z.copy()
        outer[ids]=False
        # Real training rows sharing the description and adjoining a masked neighbor.
        # A synthetic witness must lie outside ALL masked balls and within the
        # fifth-neighbor radius of this real example, and have the same description.
        witness=np.flatnonzero(outer)
        outside=np.full(boundary.sum(),len(v),int)
        if len(witness) and boundary.any():
            near=cKDTree(v[witness]).query_ball_point(x[boundary],dist[boundary,4]+1e-8)
            for j,js in enumerate(near):
                if len(js):outside[j]=witness[min(js)]
        tr=real.iloc[train].reset_index(drop=True)
        ts=Space(view(n,tr))
        ct=ts.encode(view(n,tr)).astype(float)
        cz=ts.encode(view(n,z)).astype(float)
        prev=0
        for k in (30000,60000,90000):
            good=first<k
            reports.append(dict(dataset=n,fold=g,profile=named,draws=k,held=mask.sum(),
                    covered=good.sum(),coverage=good.mean(),added=good.sum()-prev,
                    only=(good&~frozen['one']).sum(),named_real=eligible_trait.sum(),
                    named_generated=named_z[:k].sum(),named_covered=((agree<k)&eligible_trait).sum(),
                    boundary=boundary.sum(),extension=(outside<k).sum(),
                    eligible=contributes[:k].sum(),unique=len(z.iloc[:k].drop_duplicates()),
                    mixing=mixing(ct,cz[:k]),neighbor_agreement=mask[neighbors[mask]].mean()))
            prev=good.sum()
        pd.DataFrame(reports).to_csv(path/'breadth.csv',index=False)
        print(n,g,prev,'named',reports[-1]['named_covered'],'edge',reports[-1]['extension'],flush=True)


if __name__=='__main__':
    with get_context('fork').Pool(int(os.environ.get('EVAL_PROCS','2'))) as pool:
        list(pool.imap_unordered(assess,['Adult','Credit','Shoppers']))
    df=pd.concat([pd.read_csv(WORK/f'{n}_{i}/breadth.csv') for n in NAMES for i in range(5)])
    df.to_csv(HERE/'results/breadth.csv',index=False)
