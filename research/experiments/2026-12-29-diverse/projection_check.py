"""Split visual Type 1 overlaps into distance and local-membership checks."""
from scipy.spatial import cKDTree
from sklearn.neighbors import NearestNeighbors
from baseline import cached, frame, hits, JOBS, HERE, OLD, np, pd
from reach import raw, view, Space


def check(job):
    n,g=job
    real,labels,xy=cached(n,g)
    seen=labels==g
    actual=raw(n)
    space=Space(view(n,actual))
    hidden=space.encode(view(n,actual)).astype(float)[seen]
    one=space.encode(view(n,frame(n,g,'ordinary'))).astype(float)
    y=real[seen]
    near=cKDTree(xy[0]).query(y)[0] <= cKDTree(y).query(y,k=[6])[0][:,0]+1e-8
    radii=cKDTree(hidden).query(hidden,k=[6])[0][:,0]+1e-8
    distances=NearestNeighbors(n_neighbors=1,algorithm='brute',n_jobs=1).fit(one).kneighbors(hidden)[0][:,0]
    close=distances<=radii
    reached,_=hits(n,g)
    assert np.all(~reached|close)
    return dict(dataset=n,fold=g,group=OLD.loc[n,g].group,visible=near.sum(),
                outside_radius=(near&~close).sum(),failed_majority=(near&close&~reached).sum(),
                confirmed=(near&reached).sum(),reached_elsewhere=(reached&~near).sum())


if __name__=='__main__':
    from multiprocessing import get_context
    with get_context('fork').Pool(2) as pool:
        audit=pd.DataFrame(pool.map(check,JOBS)).sort_values(['dataset','fold'])
    print(audit.groupby('dataset').sum(numeric_only=True).to_string())
    audit.to_csv(HERE/'results/projection_check.csv',index=False)
