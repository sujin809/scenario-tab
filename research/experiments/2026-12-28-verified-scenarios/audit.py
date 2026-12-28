"""Check complete batches and retain every audit, including cases held for review."""
from frames import *
from verification import verify
import time,sys

def jobs():
    for a in A:
        yield ('A',a['dataset'],a['fold'],a['rank']),pilot.directory(a)/'complete.csv'
    for p in PLANS.itertuples():
        yield ('B',p.dataset,p.fold,p.rank),folder(p.dataset,p.fold)/'B/done'

def run():
    todo=dict(jobs())
    logs=[]
    rows=[]
    while todo:
        for key,file in list(todo.items()):
            if not file.exists():continue
            side,n,g,j=key
            rec,detail=verify(n,*inputs(side,n,g,j))
            meta=dict(branch=side,dataset=n,fold=g,rank=j)
            rows.append({**meta,**rec})
            logs.extend([{**meta,**v} for v in detail])
            print(*key,rec['decision'],rec['reason'],flush=True)
            del todo[key]
        if todo:
            if '--follow' not in sys.argv:raise RuntimeError(todo)
            time.sleep(4)
    for tag,data in [('verification',rows),('verification_seeds',logs)]:
        pd.DataFrame(data).sort_values(list(meta)).to_csv(R/f'{tag}.csv',index=False)
    assert len(rows)==72 and len(logs)==216
    if any(not row['structural'] for row in rows):
        raise ValueError('Invalid scenarios, publication blocked')
if __name__=='__main__':run()
