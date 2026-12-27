"""Exploratory comparison. Strip statistical context from measurable story fragments."""
from audit import *
def run():
    records=[]
    for a in pd.read_csv(RES/'observable.csv').itertuples():
        n,g,j=a.dataset,a.fold,a.rank
        t=train(n,g)
        h=pd.read_pickle(SRC/n/f'hidden{g}.pkl')
        c,d=lexicon(n,t)
        rule=next(r for r in json.loads(packet(n,g,'rules').read_text()) if r['rank']==j)
        label,extra=detail(n,g,j,t)
        keys=concepts(n,c)[rule['anchor']]
        def counts(f):
            base=np.logical_or.reduce([mask(f[c[k][1]],c[k][2]) for k in keys])
            if extra is None:return int(base.sum()),np.nan
            return int(base.sum()),int((base & np.asarray(extra(f))).sum())
        b,v=counts(t)
        r,u=counts(h)
        records.append(dict(dataset=n,fold=g,group=a.group,scenario=a.scenario,situation=a.situation,anchor=a.anchor_label,
                        additional=label,train=len(t),held=len(h),anchor_train=b,anchor_held=r,detail_train=v,detail_held=u,
                        context_train=0,context_held=a.held_hits,strict_held=a.strict_held))
    result=pd.DataFrame(records)
    result.to_csv(RES/'narrative.csv',index=False)
    print(result[['scenario','anchor','anchor_train','detail_train','detail_held','strict_held']].to_string(index=False))
if __name__=='__main__':run()
