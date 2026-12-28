"""Post-generation audit on each blind condition, including its observed two-factor margins."""
from pathlib import Path
from frozen import design, R, WORK, OLD_RUN, pd
from reach import join,rows,blind_test
import numpy as np

def compare(key):
    n,g,_=key
    t=design.fit_table(key)
    d=design.dest(key)
    old=OLD_RUN/d.relative_to(WORK)
    test,hit=blind_test(key)
    old9=join(rows(old,'ordinary'))
    new9=join(rows(d,'ordinary'))
    frames={'train':t,'hidden':test,'old_9000':old9,'new_9000':new9,
            'old_90000':pd.read_pickle(design.h.SRC/n/f'fold{g}'/'reference.pkl'),
            'new_90000':pd.read_pickle(d/'reference.pkl')}
    targets=np.zeros(len(test),bool)
    margins=[]
    for c in design.cards(key).itertuples():
        q=design.specification(key,t,c)[1]
        states={label:design.h.states(z,q,c.triple) for label,z in frames.items()}
        targets|=states['hidden']==7
        words=c.condition.split(' · ')
        assert len(words)==3
        for mask in [3,5,6,7]:
            label=' · '.join(w for i,w in enumerate(words) if mask & (4>>i))
            margins.append(dict(dataset=n,fold=g,group=design_group.loc[n,g],condition=c.condition,
                subset=label,terms=mask.bit_count(),**{k:int(((v&mask)==mask).sum()) for k,v in states.items()}))
    ids=np.flatnonzero(targets)
    result=dict(dataset=n,fold=g,group=design_group.loc[n,g],target=len(ids),
                previous=hit(old9,ids)[0].sum(),current=hit(new9,ids)[0].sum())
    return result,margins

if __name__=='__main__':
    design_group=pd.read_csv(design.pilot.FROZEN/'groups.csv').set_index(['dataset','fold']).group
    cases,parts=zip(*(compare(k) for k in design.JOBS if not k[2]))
    prior=pd.read_csv(Path(design.__file__).resolve().parent.parent/'2026-12-28-masked-umap/results/folds.csv')
    counts=pd.DataFrame(cases).merge(prior[['dataset','fold','group','matched','matched_reached']],validate='1:1')
    assert counts.target.equals(counts.matched)
    counts.drop(columns='matched').to_csv(R/'on_same_targets.csv',index=False)
    df=pd.DataFrame([r for a in parts for r in a])
    assert df.query('terms==3').train.eq(0).all()
    df.to_csv(R/'margins.csv',index=False)
    print(df[df.condition=='운영체제 3 · 재방문 · 주말 방문'].to_string(index=False))
