from population import *
from sklearn.cluster import HDBSCAN,KMeans
from sklearn.metrics import adjusted_rand_score
import umap,time,sys
def mapone(args):
    seed,nn=args
    start=time.time()
    bx=behavior(table())
    z=Space(bx).encode(bx)
    u=umap.UMAP(n_neighbors=nn,min_dist=.12,random_state=seed,n_jobs=1,n_epochs=180,unique=True,compatibility_layout=True).fit_transform(z)
    np.save(f'saved/map{seed}.npy',u)
    print('done',seed,nn,time.time()-start,flush=True)
def partition(u):
    return KMeans(n_clusters=5,random_state=1227,n_init=30).fit_predict(u)
if __name__=='__main__':
    from multiprocessing import get_context
    with get_context('fork').Pool(3) as pool:
        list(pool.imap_unordered(mapone,[(1227,30),(202,30),(303,30),(404,15),(505,60)]))
