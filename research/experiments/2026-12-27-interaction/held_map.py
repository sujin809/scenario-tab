"""Build private overlay masks for the first scenario of each split. Never used for generation."""
from hypotheses import *
from tables import raw
for name in NAMES:
    root=OUT/name
    real=raw(name)
    labels=np.load(root/'labels1227.npy')
    held=np.zeros(len(real),dtype=bool)
    for g in range(5):
        t=pd.read_pickle(root/f'train{g}.pkl')
        path=HERE/'plans'/f'{name}_{g}.output.json'
        p=json.loads(path.read_text())['plans'][0]['triple']
        held[labels==g]=states(real[labels==g],library(name,t),p)==7
    print(name,np.bincount(labels[held],minlength=5),flush=True)
    np.save(root/'held_masks.npy',held)
