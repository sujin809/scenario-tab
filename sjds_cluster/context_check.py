"""Post-hoc candidate discovery diagnostic. No synthetic rows, no model selection on outcomes."""
from cards import *
from measure import project_cases
import cards

def discrete(tr,te):
    # Bins share endpoints with training only. Unseen exterior values never enter an edge bin.
    t,u=tr.copy(),te.copy()
    desc={}
    for col in tr:
        a,b=tr[col],te[col]
        if a.dtype==object:continue
        if a.nunique()<=8:
            continue
        edges=np.unique(a.quantile([.25,.50,.75],interpolation='lower').values)
        edges=edges[edges < a.max()]
        # index of the first cut >= value
        t[col]=np.searchsorted(edges,a)
        u[col]=np.where(b.between(a.min(),a.max()),np.searchsorted(edges,b),-1)
        desc[col]=[float(a.min()),*edges.astype(float).tolist(),float(a.max())]
    return t,u,desc

def run(n,root):
    meta,t=load(n)
    y=np.load(root/'group.npy')
    v=view(n,t.drop(columns=meta['target']))
    summary=[]
    cards.cols['context']=list(v.columns)
    for g in range(K):
        tr=v[y!=g].reset_index(drop=True)
        te=v[y==g].reset_index(drop=True)
        uid=fit(Space(tr).encode(tr),4,seed).labels_
        a,b,edges=discrete(tr,te)
        pool=candidates('context',a,uid)
        chosen=shortlist(pool)
        save_json(root/f'context_{g+1}.json',dict(cuts=edges,selected=chosen))
        summary.append(dict(group=g+1,n=len(te),pool=len(pool),selected=len(chosen),
                    any_match=project_cases(b,pool).sum(),chosen_match=project_cases(b,chosen).sum()))
    out=pd.DataFrame(summary)
    out.to_csv(root/'context.csv',index=False)
    print(n,out.to_string(index=False),out.sum(),flush=True)
if __name__=='__main__':
    selected=sys.argv[2:] or names
    for n in selected:
        if n not in names: raise ValueError(n)
        run(n,Path(sys.argv[1])/n)
