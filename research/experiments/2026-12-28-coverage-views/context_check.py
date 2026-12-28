"""All 33 unobserved clauses, including zero counts in the held partition. No fitting."""
import pandas as pd
import numpy as np
from spaces import ORIGINAL,OUTPUT,HERE,rows,REP
from discover import h,catalog

def details():
    results=HERE.parent/'2026-12-28-edges'/'results'
    plans=pd.read_csv(results/'selected.csv').query('branch=="B"')
    report=[]
    for (name,g),part in plans.groupby(['dataset','fold']):
        root=ORIGINAL.parent/name
        real,base,a,b=rows(g,name)
        t=pd.read_pickle(root/f'train{g}.pkl')
        hidden=pd.read_pickle(root/f'hidden{g}.pkl')
        c,_=catalog(name,h.clean(name,t))
        c.update(h.lexicon(name,t)[0])
        pool=pd.read_pickle(root/f'fold{g}'/'reference.pkl')
        for p in part.itertuples():
            def match(df):
                return h.states(df,c,p.triple)==7
            assert not match(t).any() and match(pool).sum()==p.type1_pool
            parts=[c[k] for k in p.triple.split('+')]
            rec=dict(dataset=name,fold=g,condition=p.condition,description=p.source,representative=(g==REP[name]),
                     train=0,held=match(hidden).sum(),type1_10k=match(base).sum(),type2b_5k=match(b).sum(),
                     type1_90k=p.type1_pool,added_exact_fields=sum(k.startswith('e_') for k in p.triple.split('+')))
            for i,(label,col,cut,_) in enumerate(parts,1):
                rest=np.logical_and.reduce([h.mask(t[key],v) for _,key,v,_ in parts if key!=col])
                assert rest.sum()==[p.bc,p.ac,p.ab][i-1]
                rec[f'clause_{i}']=label
                rec[f'without_{i}']=rest.sum()
                # Only ordered, numeric amounts or counts. No numerical proximity for categories.
                units={'LIMIT_BAL':10000,'hours-per-week':1,'Administrative':1,'Informational':1,'ProductRelated':1}
                if col in units and isinstance(cut,list) and len(cut)==1:
                    unit=units[col]
                    rec[f'step_{i}']=unit
                    rec[f'within_step_{i}']=int((np.abs(t.loc[rest,col].astype(float)-float(cut[0]))<=unit).sum())
            report.append(rec)
    s=pd.DataFrame(report)
    s.to_csv(OUTPUT/'contexts.csv',index=False)
    print(s.groupby('dataset').agg(count=('condition','size'),found10k=('type1_10k',lambda a:(a>0).sum()),
          found90k=('type1_90k',lambda a:(a>0).sum()),observed=('held',lambda a:(a>0).sum()),
          precise=('added_exact_fields',lambda a:(a>0).sum())))
    print(s[s.representative][['dataset','condition','held','type1_10k','type2b_5k','type1_90k']].to_string(index=False))
if __name__=='__main__':details()
