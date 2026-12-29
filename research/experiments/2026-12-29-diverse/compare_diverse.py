"""Pair hidden-row successes on frozen controls. No output used in selection."""
from itertools import combinations
from multiprocessing import get_context
import os
from baseline import ROOT,HERE,PREV,VOL,DATES,OLD,frame,hits,blind_test,ex,np,pd
from maps_diverse import ready,final
from generate_diverse import ORDER
from discover import h,catalog
from verification import flags,keyed


def evaluate(job):
    n,g=job
    folder=ready(n,g)
    if (folder/'result.csv').exists():
        return
    old=OLD.loc[n,g]
    one,prior=hits(n,g)
    hidden,hit=blind_test((n,g,0))
    assert len(hidden)==old.hidden and one.sum()==old.type1 and prior.sum()==old.type2
    full_ids=np.arange(len(hidden))
    parts=[pd.read_pickle(folder/f'new_{s}.pkl') for s in DATES[5:]]
    obs=ex.fit_table((n,g,0))
    c,_=catalog(n,h.clean(n,obs))
    z=final(n,g)
    assert len(z)==30000
    cols=list(z)
    assert not flags(z, keyed(obs[cols])).any()
    # Check the control and the two type-2 arms have the same observable schema.
    assert cols==list(frame(n,g,'ordinary'))==list(frame(n,g,'scenario'))
    u=np.stack([hit(part,full_ids)[0] for part in parts])
    before=np.load(VOL/f'{n}_{g}/batches.npz')['type2']
    base=before[:5].any(axis=0)
    new=u.any(axis=0)
    after=base|new
    prior_only=prior&~one
    only=after&~one
    np.savez_compressed(folder/'audit.npz',new=u,retained=base,after=after,only=only)
    rotations=[int(((before[list(index)].any(axis=0)|new)&~one).sum())
               for index in combinations(range(10),5)]
    # Each retained and new scenario is matched to its own draws only.
    old_matched=np.load(VOL/f'{n}_{g}/batches.npz')
    matched=old_matched['matched']
    reached=old_matched['specific'][:5].any(axis=0)
    novel=np.zeros_like(one)
    reached_new=np.zeros_like(one)
    scenarios=[]
    pos=0
    for r in pd.read_csv(folder/'selected.csv').itertuples():
        size=int(r.size)//len(parts)
        rows=[part.iloc[pos:pos+size].reset_index(drop=True) for part in parts]
        pos+=size
        assert all((h.states(t,c,r.triple)==7).all() for t in rows)
        subset=h.states(hidden,c,r.triple)==7
        specific=np.zeros_like(one)
        if subset.any():
            idx=np.flatnonzero(subset)
            specific[idx]=np.logical_or.reduce([hit(t,idx)[0] for t in rows])
        novel|=subset
        reached_new|=specific
        scenarios.append(dict(dataset=n,fold=g,group=old.group,rank=r.rank,condition=r.condition,
                              hidden_matching=subset.sum(),reached=specific.sum(),
                              only_type2=(specific&~one).sum(),new_vs_both=(specific&~one&~prior).sum()))
    assert pos==3000 and np.all(~(reached_new|reached)|after)
    assert old.matched==matched.sum()
    assert old.matched_reached==old_matched['specific'].any(axis=0).sum()
    rec=dict(dataset=n,fold=g,group=old.group,hidden=len(one),type1=one.sum(),
             scenarios_old=len(ex.cards((n,g,0))),scenarios_added=len(scenarios),
             type2_old=prior.sum(),type2=after.sum(),both=(one&after).sum(),
             old_only=prior_only.sum(),type2_only=only.sum(),gained=(only&~prior_only).sum(),
             lost=(prior_only&~only).sum(),net=int(only.sum())-int(prior_only.sum()),
             retained_only=(base&~one).sum(),union=(one|after).sum(),unique_rows=len(z.drop_duplicates()),
             train_copies=0,old_matched=matched.sum(),old_specific=old.matched_reached,
             matched=(matched|novel).sum(),specific=(reached|reached_new).sum(),
             added_matched=novel.sum(),added_specific=reached_new.sum(),
             added_only=(reached_new&~one).sum(),added_strict_gain=(reached_new&~one&~prior).sum(),
             only_min=min(rotations),only_max=max(rotations),only_mean=np.mean(rotations))
    assert rec['net']==rec['gained']-rec['lost']
    pd.DataFrame(scenarios).to_csv(folder/'specific.csv',index=False)
    pd.DataFrame([rec]).to_csv(folder/'result.csv',index=False)
    print(n,g,rec['old_only'],rec['type2_only'],rec['net'],flush=True)


if __name__=='__main__':
    with get_context('fork').Pool(int(os.environ.get('EVAL_PROCS',2))) as pool:
        for _ in pool.imap_unordered(evaluate,ORDER,chunksize=1):
            pass
    for filename in ('specific','result'):
        df=pd.concat([pd.read_csv(ROOT/f'{n}_{g}'/(filename+'.csv')) for n,g in ORDER])
        df=df.sort_values(['dataset','fold'])
        df.to_csv(HERE/'results'/(filename+'.csv'),index=False)
    total=df.drop(columns=['fold','group','unique_rows','only_min','only_max','only_mean'])
    total.groupby('dataset').sum().to_csv(HERE/'results/totals.csv')
