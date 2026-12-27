from geometry import *
import umap
t,space,z,k,y=load_real()
g=int(np.random.default_rng(cfg['primary_split_seed']).integers(5))
extra=load_synthetic(g,cfg['seeds'][0],t)
zz=np.vstack([z]+[embed(space,a) for a in extra])
# Descriptive joint projection after generation. No training procedure sees this representation.
print('start',zz.shape,flush=True)
u=umap.UMAP(n_neighbors=30,min_dist=.12,metric='euclidean',random_state=1227,n_jobs=1,n_epochs=180).fit_transform(zz)
np.save('scores/map.npy',u)
print('finished',u.shape)
