"""Where did the additionally covered real cases come from? Post-selection analysis."""
from score_coverage import *

def explore(job):
    n,g=job
    path=LOW/n
    ref=pd.read_csv(RES/'coverage.csv')
    out=[]
    names=['base','absent','sparse']
    frames=[pd.read_pickle(path/f'{x}.pkl') for x in names]
    _,z,admit,h,r=geometry(n,SRC/n,raw(n),g,frames)
    frames=dict(zip(names,np.split(z,3)))
    admitted=dict(zip(names,np.split(admit,3)))
    def covered(k,mask):
        use=frames[k][admitted[k]&mask]
        return cKDTree(use).query(h)[0]<=r+1e-8 if len(use) else np.zeros(len(h),bool)
    base=covered('base',True)
    for arm in names[1:]:
        row=ref[(ref.dataset==n)&(ref.arm==arm)].iloc[0]
        mask=radius(np.load(path/'base.npy'),np.load(path/(arm+'.npy')))>=row.radius
        assert mask.sum()==row.low_count
        a=covered(arm,mask)&~base
        b=covered(arm,~mask)&~base
        assert int((a|b).sum())==row.gained
        out.append(dict(dataset=n,method=row.method,low_only=int((a&~b).sum()),both=int((a&b).sum()),
                        other_only=int((~a&b).sum()),total=int((a|b).sum())))
    return out

if __name__=='__main__':
    with get_context('fork').Pool(3) as pool:rows=pool.map(explore,jobs())
    data=pd.DataFrame([r for q in rows for r in q])
    data.to_csv(RES/'contribution.csv',index=False)
    print(data.to_string(index=False))
