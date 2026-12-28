"""Read only the training-side inputs. A valid table and a supported explanation are distinct."""
import time
from design import *
from reconsider import inspect
from verification import verify

def audit(key):
    d=dest(key)
    t=fit_table(key)
    events=pd.read_csv(d/'selection.csv')
    verdicts=[]
    draws=[]
    checks=[]
    for a in cards(key).itertuples():
        p,q,rec=inspect(key,t,a)
        log=events[events['rank']==a.rank]
        assert len(log)==3 and log.review.eq(rec['review']).all()
        for seed in SEEDS:
            df=pd.read_pickle(d/f'scenario_{seed}_{a.rank}.pkl')
            assert len(df)==rec['size']
        parts=[pd.read_pickle(d/f'scenario_{s}_{a.rank}.pkl') for s in SEEDS]
        direction=log.train_direction.iloc[0]
        v,results=verify(key[0],t,q,parts,direction,p)
        assert v['structural'] and v['train_hits']==0
        assert v['condition']==a.condition and v['support']>=10
        both=v['relation_matches']==3 and v['extra_matches']==3
        supported=both and rec['reviewed_ok'] and direction=='방향 일치' and v['independent']
        assert supported==(v['decision']=='통과')
        verdicts.append(dict(**rec,structural=v['structural'],min_pair=v['support'],train_hits=v['train_hits'],
            train_direction=direction,main_matches=v['relation_matches'],extra_matches=v['extra_matches'],
            both_directions=both,supported=supported,action=log.action.iloc[0]))
        for seed,part,res in zip(SEEDS,parts,results,strict=True):
            draws.append({**meta(key),'rank':a.rank,'condition':a.condition,**res})
            if supported:part.to_pickle(d/f'supported_{seed}_{a.rank}.pkl')
        if key[2]==0 and REP[key[0]]==key[1]:
            extra=pd.read_pickle(d/f'scenario_404_{a.rank}.pkl')
            assert verify(key[0],t,q,[extra,*parts[1:]],direction,p)[0]['structural']
    pd.DataFrame(verdicts).to_csv(d/'valid.csv',index=False)
    pd.DataFrame(draws).to_csv(d/'valid_seeds.csv',index=False)
    print(*key,[a['supported'] for a in verdicts],flush=True)

if __name__=='__main__':
    todo=JOBS.copy()
    while todo:
        for key in todo[:]:
            d=dest(key)
            if not (d/'draw.done').exists():continue
            audit(key)
            todo.remove(key)
        if todo:time.sleep(3)
    for k in ('selection','valid','valid_seeds'):
        pd.concat([pd.read_csv(dest(key)/(k+'.csv')) for key in JOBS]).to_csv(R/(k+'.csv'),index=False)
