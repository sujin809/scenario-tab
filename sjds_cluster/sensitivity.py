"""Post-hoc diagnostic only. Vary the minimum pair support without fitting new generators."""
from cards import *
def probe(name,root):
    m,t=load(name)
    y=np.load(root/'group.npy')
    levels={}
    for k in cols[name]:
        # joint factorization provides IDs only, never estimates counts or features for the generator
        levels[k],_=pd.factorize(t[k],sort=True)
    rows=[]
    for g in range(K):
        tr=y!=g
        te=~tr
        tmp=t[te].reset_index(drop=True)
        best=np.zeros(te.sum(),dtype=np.int32)
        pairs={}
        for a,b in combinations(levels,2):
            key=levels[a]*(levels[b].max()+1)+levels[b]
            pairs[a,b]=np.bincount(key[tr],minlength=int(key.max()+1))[key[te]]
        for a,b,c in combinations(levels,3):
            if name=='shoppers' and len(set([a,b,c])&set(cols[name][:4]))<2:continue
            if name=='default' and not any(k.startswith('PAY_') for k in [a,b,c]):continue
            key=(levels[a]*(levels[b].max()+1)+levels[b])*(levels[c].max()+1)+levels[c]
            ok=np.bincount(key[tr],minlength=int(key.max()+1))[key[te]]==0
            for k in [a,b,c]:
                if tmp[k].dtype==object:ok&=~tmp[k].isin(['?','unknown','Never-worked']).values
            if 'age' in [a,b,c] and 'education' in [a,b,c]:
                ok&=~((tmp.age<22)&tmp.education.isin(['Doctorate','Prof-school','Masters'])).values
            votes=np.minimum.reduce([pairs[a,b],pairs[a,c],pairs[b,c]])
            best=np.maximum(best,ok*votes)
        rows.append(dict(group=g+1,n=int(te.sum()),**{f'm{x}':int((best>=x).sum()) for x in (5,10,20,50)}))
    pd.DataFrame(rows).to_csv(root/'sensitivity.csv',index=False)
    print(name,rows,flush=True)
if __name__=='__main__':
    for n in names:probe(n,Path(sys.argv[1])/n)
