"""Read the exported records back, verify all scenarios, then evaluate Type 1."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from synthesis import Dataset, title, read
from sjds.evaluate import exact_copy_rate, pair_tvd, tstr, c2st

root=Path(sys.argv[1])
archive=pd.read_csv('v4/gpt1221/type1.csv')
gpt=pd.read_csv('v4/credit_direct/benchmark.csv')
archive=pd.concat([archive,gpt[(gpt.n==10000)&gpt.method.str.startswith(('GReaT','DAG'))].assign(dataset='default')])
results=[]
diagnostics=[]
cards=[]
for name in ['adult','default','shoppers']:
    d=Dataset(name)
    folder=root/title[name]
    t,e=d.train,d.test
    for k in [1,2,3]:
        x=pd.read_csv(folder/f'Type{k}.csv',dtype={j:str for j in t.select_dtypes('object')},float_precision="round_trip")
        ids=pd.read_csv(folder/f'Type{k}_trace.csv').uid
        assert len(x)==len(ids)==10000 and not x.isna().any().any() and list(t)==list(x)
        assert np.isfinite(x.select_dtypes('number')).all().all()
        assert ids.value_counts().to_dict()=={u:n for j,u,n,c in d.specs if j==k}
        for j,u,n,c in d.specs:
            if j!=k:continue
            y=x[ids==u]
            assert len(y)==n and d.valid(y,k,u,c).all(),(name,k,u)
            refs=d.references(k,u,c)
            for field in y:
                if t[field].dtype==object:
                    assert y[field].isin(t[field]).all()
                elif not (k==3 and isinstance(c.get(field),list)):
                    assert y[field].between(t[field].min(),t[field].max()).all(),(name,u,field)
                    if t[field].dtype.kind in 'iu':assert (y[field]%1==0).all()
            cards.append(dict(dataset=title[name],kind=k,uid=u,n=n,unique=len(y.drop_duplicates()),
                              positive=y[d.target].eq(d.pos).mean(),ref_n=" / ".join(map(str,map(len,refs))),
                              conditions=str(c),violations=0))
        if k==1:
            z,b=d.disc(x),d.disc(e)
            auc,f1=tstr(z,b,d.target,d.pos)
            for _,row in archive[archive.dataset==name].iterrows():
                results.append(dict(dataset=title[name],method=row.method,source='archive',n=10000,eval_n=len(e),
                                    **{key:row[key] for key in ['pair','c2st','auc','f1','copy']}))
            results.append(dict(dataset=title[name],method='Adaptive DAG',source='new',n=len(x),eval_n=len(e),
                                pair=pair_tvd(z,b,list(t)),c2st=c2st(z.sample(len(b),random_state=1214),b),
                                auc=auc,f1=f1,copy=exact_copy_rate(x,t)))
            print(results[-1],flush=True)
            if name=='default':
                from targets import history
                rows=[]
                for label,m in [('Train',t[d.uid=='r1_S11']),('Real test',e[d.labels(e)=='r1_S11']),('Adaptive DAG',x[ids=='r1_S11'])]:
                    h=history(m)
                    for i in range(3):
                        group=m[h==i]
                        rows.append(dict(source=label,delays=['0','1','2+'][i],n=len(group),share=len(group)/len(m),positive=group.default.eq('yes').mean()))
                pd.DataFrame(rows).to_csv(root/'Credit_r1_S11.csv',index=False)
        diagnostics.append(dict(dataset=title[name],kind=k,n=len(x),unique=len(x.drop_duplicates()),
                            duplicate_rows=x.duplicated().sum(),exact_train=exact_copy_rate(x,t),positive=x[d.target].eq(d.pos).mean(),
                            cards=ids.nunique(),violations=0,real_train_n=len(t),real_test_n=len(e),
                            real_train_positive=t[d.target].eq(d.pos).mean(),real_test_positive=e[d.target].eq(d.pos).mean()))
pd.DataFrame(diagnostics).to_csv(root/'audit.csv',index=False)
pd.DataFrame(cards).to_csv(root/'card_audit.csv',index=False)
pd.DataFrame(results).to_csv(root/'benchmark.csv',index=False)
