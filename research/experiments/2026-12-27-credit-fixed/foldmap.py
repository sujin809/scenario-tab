"""Fixed real-only UMAP for post-hoc overlays. No prediction data enter this map."""
from geometry import *
import umap
import time
start=time.time()
t,space,z,k,y=load_real()
print('real',z.shape,time.time()-start,flush=True)
mapper=umap.UMAP(n_neighbors=30,min_dist=.12,metric="euclidean",n_epochs=150,random_state=1227,transform_seed=1227,n_jobs=1,compatibility_layout=True)
U=mapper.fit_transform(z)
np.save('scores/real_layout.npy',U)
print('fit',time.time()-start,flush=True)
for j in [4,3,0,1,2]:
    synth=load_synthetic(j,cfg['seeds'][0],t)
    raw=np.vstack([embed(space,a) for a in synth])
    projected=mapper.transform(raw)
    assert projected.shape==(20000,2) and np.isfinite(projected).all()
    np.save(f'scores/fold{j}_projection.npy',projected)
    print(j, time.time()-start,flush=True)
