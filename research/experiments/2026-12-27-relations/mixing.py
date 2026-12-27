"""Diagnostic nearest-neighbor label mixing at fixed seed 101."""
from proposal import *
from separation import mixing
from tables import Space,observed,raw
import time
def main():
    rows=[]
    for n in ['Credit','Shoppers','Adult']:
        for i in range(600):
            if (OUT/n/'shared.npy').exists():break
            time.sleep(2)
        coords=np.load(OUT/n/'shared.npy')
        sp=Space(observed(n,raw(n)))
        for g in range(5):
            path=OUT/n/f'fold{g}'
            frames=[path/'101_0.pkl',path/'101_1.pkl',SRC/n/f'fold{g}/101_1.pkl',path/'101_match1.pkl']
            t=[sp.encode(observed(n,pd.read_pickle(f))) for f in frames]
            for k,j,arm in [(0,1,'ours'),(0,2,'previous'),(0,3,'matched'),(3,1,'matched_vs_ours')]:
                rows.append(dict(dataset=n,fold=g,arm=arm,feature=mixing(t[k],t[j]),umap=mixing(coords[g,k],coords[g,j])))
        print(n,flush=True)
    d=pd.DataFrame(rows)
    d.to_csv(RES/'mixing.csv',index=False)
    print(d.groupby('arm')[['feature','umap']].mean())
if __name__=='__main__':main()
