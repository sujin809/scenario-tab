"""Evaluate all pre-generation conditions, including review and sampling failures."""
from planning import h
from synth import plans
import pandas as pd
import json
from pathlib import Path

def trace():
    records=[]
    for n,g in h.JOBS:
        folder=h.OUT/n/f'fold{g}'
        assert (folder/'primary_done').exists()
        allocation={k['rank']:k['allocation'] for k in plans(n,g)}
        c,_=h.lexicon(n,h.train(n,g))
        held=pd.read_pickle(h.SRC/n/f'hidden{g}.pkl')
        for p in json.loads(h.packet(n,g,'rules').read_text()):
            failure=folder/f"failed{p['rank']}.json"
            why=p['omit']
            if failure.exists():
                f=json.loads(failure.read_text())
                assert f['triple']==p['triple']
                why=f"생성 한도 도달 ({f['attempted']:,}행 중 {f['accepted']:,}행 통과)"
            key=p['triple']
            count=int((h.states(held,c,key)==7).sum()) if key else None
            records.append(dict(dataset=n,fold=g,rank=p['rank'],situation=p['situation'],stakes=p['stakes'],
                        condition=p['scenario'],train=p.get('train_hits'),reference=p['reference_hits'],
                        hidden=count,status=why or '실행',planned=p['allocation'],actual=allocation.get(p['rank'],0),
                        note=p['caution']))
    tbl=pd.DataFrame(records)
    tbl=tbl.merge(pd.read_csv(h.RES/'groups.csv'),on=['dataset','fold'])
    tbl.to_csv(h.RES/'evidence.csv',index=False)
    print(tbl.loc[tbl.train==0,['dataset','group','condition','train','reference','hidden','status']].to_string(index=False))
    print(tbl.groupby(['dataset','status']).size())
if __name__=='__main__':trace()
