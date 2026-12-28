"""Audit all assigned cells and summarize prevalence drift on untouched event fields."""
from candidates import keys, WORK, TOP, NAMES, vocab, test, np, pd
from specification_id import bind, ids, quota
from pathlib import Path
import os
R=TOP/'results'
ARCH=Path(os.environ['ARCH'])
SEEDS=(101,202,303)

def benchmark():
    old=pd.read_csv(ARCH/'results/benchmark.csv')
    tables=[]
    for n in NAMES:
        tables += [old[(old.dataset==n)&(old.method!='Ours')],pd.read_csv(WORK/'data'/n/'scores.csv')]
    pd.concat(tables,ignore_index=True).to_csv(R/'benchmark.csv',index=False)

def report():
    profiles,parts=[],[]
    previous=pd.read_csv(ARCH/'results/regions.csv').set_index(['dataset','fold','mask_rank'])
    assert len(keys())==57
    for key in keys():
        n,fold,*code=key.split('_')
        t=pd.read_pickle(WORK/'train'/f'{key}.pkl')
        e,a=bind(key,t)
        x=ids(t,e)
        sizes=np.bincount(x,minlength=4)
        assigned=0
        def validate(z):
            nonlocal assigned
            assert np.array_equal(np.bincount(ids(z,e),minlength=4),quota(sizes,len(z)))
            assigned+=len(z)
        d=WORK/'data'/n
        if fold=='bench':
            z=pd.read_pickle(d/'standard.pkl')
            validate(z)
            a.update(task='기존 분포 재현',group='벤치마크 학습표',condition='추가 제거 없음')
        else:
            j=int(code[0])
            old=previous.loc[n,int(fold),j]
            a.update(task=old.task,group=old.group,condition=old.condition if j else '추가 제거 없음')
            d=d/f'fold{fold}'/str(j)
            assert (d/'type1.done').exists()
            for f in ['selection','reference']+([] if j else ['base','extra']):
                validate(pd.read_pickle(d/(f+'.pkl')))
            blocks=[]
            for seed in SEEDS:
                pool=pd.read_pickle(d/f'candidates_{seed}.pkl')
                validate(pool)
                b=pd.read_pickle(d/f'ordinary_{seed}.pkl')
                ix=np.random.default_rng(seed+1181).permutation(len(pool))[:3000]
                pd.testing.assert_frame_equal(pool.iloc[ix].reset_index(drop=True),b)
                blocks.append(b)
            z=pd.concat(blocks,ignore_index=True)
        y=ids(z,e)
        got=np.bincount(y,minlength=4)
        assert min(got)>0
        # Exclude both selected columns, including alternative encodings of those columns.
        rest=[q for q in vocab(n,t) if q[0] not in {e[0][0],e[1][0]}]
        def means(frame,ix):
            m=np.column_stack([test(frame,q) for q in rest])
            return np.stack([m[ix==i].mean(axis=0) for i in range(4)])
        gaps=np.abs(means(t,x)-means(z,y)).mean(axis=1)
        a.update(checked=assigned,generated=len(z),other_events=len(rest),
                 train_both=sizes[3],generated_both=got[3],
                 share_tvd=.5*np.abs(sizes/len(t)-got/len(z)).sum(),
                 other_abs_gap=np.average(gaps,weights=sizes))
        profiles.append(a)
        for i in range(4):
            label=' · '.join(event+(' 해당' if present else ' 비해당')
                for event,present in [(a['event_a'],i//2),(a['event_b'],i%2)])
            parts.append(dict(table=key,dataset=n,task=a['task'],group=a['group'],condition=a['condition'],
                situation=label,observed=sizes[i],generated=got[i],training_share=sizes[i]/len(t),
                generated_share=got[i]/len(z),other_abs_gap=gaps[i]))
    p=pd.DataFrame(profiles)
    p.to_csv(R/'scenario_profiles.csv',index=False)
    pd.DataFrame(parts).to_csv(R/'scenario_groups.csv',index=False)
    print(p.groupby(['task','dataset'])[['share_tvd','other_abs_gap']].mean())
    print(p.checked.sum(),p.cost.sum(),p.corrected.sum())

if __name__=='__main__':
    benchmark()
    report()
