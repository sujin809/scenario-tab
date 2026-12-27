"""Evaluation only. All splits and metrics use target-free features."""
from method import *
from groups import fit,Space,view,seed
from sjds.common import load_meta,load_table
from scipy.spatial import cKDTree
def load_real():
    t=load_table(Path(os.environ['D']),load_meta('default'))
    v=view('default',t.drop(columns='default'))
    space=Space(v);z=space.encode(v)
    k=fit(z,5,seed)
    y=np.load('hidden/group.npy')
    assert np.array_equal(k.labels_,y)
    return t,space,z,k,y
def load_synthetic(g,s,t):
    return [pd.read_csv(f'gen/{g}_{s}_type{i}.csv',dtype={k:str for k in t.select_dtypes('object')}) for i in [1,2]]
def embed(space,t):
    return space.encode(view('default',t.drop(columns='default')))
def near(a,b):
    return cKDTree(b).query(a)[0] if len(b) else np.full(len(a),np.inf)
def measure(h,a,in_group):
    radius=cKDTree(h).query(h,k=11)[0][:,[3,5,10]]
    d=near(h,a[in_group])
    hit=d[:,None]<=radius+1.e-8
    # Fraction of synthetic customers inside the group and inside the nearest real customer's radius.
    ds,ind=cKDTree(h).query(a)
    prec=in_group & (ds<=radius[ind,1]+1.e-8)
    return dict(inside=int(in_group.sum()),share=in_group.mean(),nearby=int(prec.sum()),precision=prec.mean(),
                covered=int(hit[:,1].sum()),coverage=hit[:,1].mean(),coverage3=hit[:,0].mean(),coverage10=hit[:,2].mean(),
                typical_dist=np.median(d),unrestricted=(near(h,a)<=radius[:,1]+1e-8).mean()),hit[:,1]
