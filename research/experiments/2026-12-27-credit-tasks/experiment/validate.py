from make_split import *
from pairing import link
from tasks import historical
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from sklearn.metrics import adjusted_rand_score,silhouette_score
if __name__=='__main__':
    y=np.load('hidden/cluster.npy')
    base=np.load('saved/map1227.npy')
    assert np.array_equal(partition(base),y)
    t=table()
    h=behavior(t)
    z=Space(h).encode(h)
    _,ix=cKDTree(z).query(z,k=16)
    # If there are >15 ties in an identical history then all neighbors have its same group.
    same=(y[ix[:,1:]]==y[:,None]).mean(1)
    d=summary(t)
    d['neighbor_share']=same
    d['group']=y
    stats=d.groupby('group').mean()
    stats['random_share']=(np.bincount(y)-1)/(len(y)-1)
    stats['n']=np.bincount(y)
    stats['central_usage']=d.groupby('group').usage.median()
    stats['unique_history']=h.assign(group=y).drop_duplicates().groupby('group').size()
    stats.to_csv('audit/profiles.csv')
    labels=[]
    matched={}
    for s,nn in [(1227,30),(202,30),(303,30),(404,15),(505,60)]:
        u=np.load(f'saved/map{s}.npy')
        k=partition(u)
        co=pd.crosstab(y,k).to_numpy()
        jac=co/(co.sum(axis=0)+co.sum(axis=1)[:,None]-co)
        rem=linear_sum_assignment(-jac)[1]
        new=rem.argsort()[k]
        alt=link(historical(t,new))
        matched[s]=new
        for j in range(5):
            labels.append(dict(group=j,seed=s,neighbors=nn,ari=adjusted_rand_score(y,k),jaccard=jac[j,rem[j]],historical_pair=alt.get(j,'none')))
    pd.DataFrame(labels).to_csv('audit/stability.csv',index=False)
    print(pd.DataFrame(labels).round(3).to_string(index=False),flush=True)
    print(stats.T.round(3).to_string(),flush=True)
    # Check dependence on K in an otherwise identical mapping.
    lst=[]
    sub=np.random.default_rng(1227).choice(len(y),4000,replace=False)
    for K in range(3,9):
        lab=partition(base,K)
        other=[adjusted_rand_score(lab,partition(np.load(f'saved/map{s}.npy'),K)) for s in [202,303,404,505]]
        lst.append(dict(k=K,ari=np.mean(other),min_ari=min(other),orig_sil=silhouette_score(z[sub],lab[sub]),map_sil=silhouette_score(base[sub],lab[sub])))
    print(pd.DataFrame(lst).round(3))
    pd.DataFrame(lst).to_csv('audit/num_groups.csv',index=False)
