from population import *
from sklearn.cluster import KMeans

def partition(u,k=5):
    return KMeans(n_clusters=k,random_state=1227,n_init=30).fit_predict(u)
if __name__=='__main__':
    t=table()
    raw_id=pd.read_excel(os.environ['D'],engine='calamine',header=1,usecols=['ID']).ID
    assert raw_id.nunique()==len(t)
    u=np.load('saved/map1227.npy')
    y=partition(u)
    np.save('hidden/cluster.npy',y)
    counts=np.zeros(len(t),dtype=int);rows=[]
    for j in range(5):
        train=(y!=j)
        counts[~train]+=1
        overlap=len(set(raw_id[train])&set(raw_id[~train]))
        assert not overlap
        t[train].reset_index(drop=True).to_pickle(f'train/{j}.pkl')
        t[~train].reset_index(drop=True).to_pickle(f'hidden/{j}.pkl')
        rows.append(dict(group=j,training=train.sum(),held=(~train).sum(),overlap=overlap))
    assert np.all(counts==1)
    pd.DataFrame(rows).to_csv('audit/split.csv',index=False)
    print(rows)
