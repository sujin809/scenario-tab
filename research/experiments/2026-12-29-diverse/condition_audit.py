"""After fitting, distinguish condition presence from proximity and exact row equality."""
from baseline import HERE, ROOT, JOBS, hits, frame, ex, np, pd, fixed
from maps_diverse import final,ready
from discover import h,catalog
from verification import flags,keyed


def run():
    events=[]
    results=[]
    for n,g in JOBS:
        out=ready(n,g)
        train=ex.fit_table((n,g,0))
        held=pd.read_pickle(fixed.DATA/n/f'hidden{g}.pkl')
        t1=frame(n,g,'ordinary')
        prior=frame(n,g,'scenario')
        mix=final(n,g)
        assert list(t1)==list(prior)==list(mix)
        c,_=catalog(n,h.clean(n,train))
        c.update(h.lexicon(n,train)[0])
        new=pd.read_csv(out/'selected.csv')
        orig=ex.cards((n,g,0))
        blocked=np.zeros(len(held),bool)
        any_new=np.zeros(len(held),bool)
        for tag,source in [('기존',orig),('추가',new)]:
            for r in source.itertuples():
                def match(data):
                    return h.states(data,c,r.triple)==7
                mask=match(held)
                assert not match(train).any()
                count1=match(t1).sum()
                count2=match(prior).sum()
                count3=match(mix).sum()
                assert count3>0
                if tag=='추가':
                    any_new|=mask
                    if count1==count2==0:
                        blocked|=mask
                events.append(dict(dataset=n,fold=g,source=tag,condition=r.condition,rank=r.rank,
                       train=0,type1=count1,old_type2=count2,diverse=count3,hidden=mask.sum()))
        one,old=hits(n,g)
        results.append(dict(dataset=n,fold=g,hidden_new_condition=any_new.sum(),
            hidden_new_condition_not_in_either=blocked.sum(),type1_reached_matched=one[any_new].sum(),
            old_type2_reached_matched=old[any_new].sum(),type2_matching_any_type1=int(flags(mix,keyed(t1)).sum()),
            type2_matching_any_hidden=int(flags(mix,keyed(held[list(mix)])).sum())))
        print(n,g,flush=True)
    for name,rows in [('conditions',events),('overlap',results)]:
        pd.DataFrame(rows).sort_values(['dataset','fold']).to_csv(HERE/'results'/f'{name}.csv',index=False)

if __name__=='__main__':
    run()
