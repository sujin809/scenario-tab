"""Open the excluded rows only after the Type 2 samples have been frozen."""
import time
import density
from assess_mask import get_hits, rules, catalog, h, flags, keyed, FOLDS, raw, np, pd
from pathlib import Path
import os
HERE=Path(__file__).resolve().parent
WORK=Path(os.environ["COH"])
SOURCE=Path(os.environ["NEW"])

density.CACHE=density.ROOT=WORK


def evaluate(n,g):
    tag=f'{n}_{g}'
    out=WORK/tag
    src=SOURCE/tag
    if (out/'scores.csv').exists():return
    t=raw(n)
    mask=np.load(SOURCE/f'{n}_split.npz')['labels']==g
    idx=np.load(src/'indices.npz')
    np.testing.assert_array_equal(idx['test'],np.flatnonzero(mask))
    test=t.loc[mask].reset_index(drop=True)
    train=pd.read_pickle(src/'train.pkl')
    pd.testing.assert_frame_equal(train,t.iloc[idx['train']].reset_index(drop=True))
    z=pd.read_pickle(out/'two.pkl')
    assert len(z)==30000 and not flags(z,keyed(train[list(z)])).any()
    baseline=np.load(src/'reached.npz')
    one,previous=baseline['one'],baseline['two']
    feature,trait=rules(n,test)[1][g]
    selected=rules(n,z)[1][g][1].to_numpy(bool)
    covered,common,matched=get_hits(n,t,mask)(z,selected)
    eligible=np.zeros(len(z),bool)
    eligible[np.concatenate(matched)]=True
    np.savez_compressed(out/'reached.npz',one=one,two=covered,previous=previous,eligible=eligible)
    density.score((n,g,'features'))
    sparse=np.load(WORK/f'{tag}_features_metrics.npz')['sparse']
    rec=dict(dataset=n,fold=g,trait=feature,held=len(test),actual_trait=trait.sum(),
             one_hit=one.sum(),two_hit=covered.sum(),two_same_trait=(common&trait).sum(),
             two_unique=len(z.drop_duplicates()),eligible=eligible.sum(),sparse_close=(sparse&eligible).sum(),
             only=(covered&~one).sum(),both=(covered&one).sum(),previous_hit=previous.sum(),
             previous_only=(previous&~one).sum(),gain=(covered&~previous).sum(),loss=(previous&~covered).sum(),
             copies=0)
    c,d=catalog(n,h.clean(n,train))
    plans=pd.read_csv(out/'plans.csv')
    pos=0
    condition=np.zeros(len(test),bool)
    direct=condition.copy()
    examples=[]
    for p in plans.itertuples():
        stop=pos+p.generated
        assert (h.states(z.iloc[pos:stop],c,p.triple)==7).all()
        assert not (h.states(train,c,p.triple)==7).any()
        same=h.states(test,c,p.triple)==7
        ok=same.copy()
        for i in np.flatnonzero(same):
            ok[i]=np.any((matched[i]>=pos)&(matched[i]<stop))
        condition|=same
        direct|=ok
        hid=test.loc[same]
        hist=h.cells(h.code(hid,d,p.relation_key))
        relation=extra=np.nan
        if len(hid):
            _,col,cut=d[p.extra_key]
            extra=(h.mask(hid[col],cut).mean()-h.mask(train[col],cut).mean())*(1 if p.prediction=='higher' else -1)
            if hist.sum(1).min()>=10:
                relation=(h.delta(hist)-p.base)*(1 if p.direction=='higher' else -1)
        examples.append(dict(dataset=n,fold=g,condition=p.condition,generated=p.generated,
                             eligible=eligible[pos:stop].sum(),hidden_matches=same.sum(),direct=ok.sum(),
                             only=(ok&~one).sum(),min_side=hist.sum(1).min(),
                             relation_signed=relation,extra_signed=extra))
        pos=stop
    assert pos==len(z)
    rec.update(scenarios=len(plans),conditions_found=sum(p['hidden_matches']>0 for p in examples),
               matched=condition.sum(),direct=direct.sum(),direct_only=(direct&~one).sum())
    print(n,g,'restored',rec['two_hit'],'only',rec['only'],'of',len(test),flush=True)
    pd.DataFrame(examples).to_csv(out/'match.csv',index=False)
    pd.DataFrame([rec]).to_csv(out/'scores.csv',index=False)


if __name__=='__main__':
    tasks=FOLDS.copy()
    deadline=time.monotonic()+3600
    while tasks:
        for n,g in tasks.copy():
            out=WORK/f'{n}_{g}'
            if (out/'two.done').exists() and (out/'indices.npz').exists() and (out/'train.pkl').exists():
                evaluate(n,g)
                tasks.remove((n,g))
                break
        else:
            if time.monotonic()>deadline:raise RuntimeError(tasks)
            time.sleep(2)
    for stem in ('match','scores'):
        df=pd.concat([pd.read_csv(WORK/f'{n}_{g}'/(stem+'.csv')) for n,g in FOLDS],ignore_index=True)
        df.sort_values(['dataset','fold'],kind='stable').to_csv(HERE/'results'/(stem+'.csv'),index=False)
