"""Apply the existing group-specific tasks separately to each synthesis branch."""
import time,os
from multiprocessing import get_context
import pandas as pd
from pathlib import Path
import utility_eval as u
from tables import OUT
R=Path(__file__).parent/'results'
u.OUT=Path(os.environ['SRC'])
labels=pd.read_csv(R/'groups.csv')
for name,a in labels.groupby('dataset'):
    u.LABELS[name]=a.sort_values('fold').group.tolist()

def job(args):
    name,g,context,side=args
    folder=OUT/name/f'fold{g}'/side
    u.waitgen=lambda *_:folder
    if not (folder/'utility_seeds.csv').exists():u.evaluate((name,g,context))
    return args

if __name__=='__main__':
    plans=pd.read_csv(R/'assignment.csv')
    todo=[(*k,side) for k in plans[['dataset','fold','context']].itertuples(index=False,name=None) for side in ['A','B']]
    todo.sort(key=lambda j:(j[1],j[0]!='Credit'))
    tasks=[]
    with get_context('fork').Pool(int(os.getenv('WORKERS',2))) as pl:
        last=time.time()
        while todo:
            for a in todo[:]:
                n,g,_,side=a
                folder=OUT/n/f'fold{g}'/side
                if (folder/'primary_done').exists():
                    tasks.append(pl.apply_async(job,(a,)))
                elif not (folder/'unavailable').exists():continue
                todo.remove(a)
                last=time.time()
            if todo:
                assert time.time()-last<900,todo
                time.sleep(2)
        finished=[t.get() for t in tasks]
    for tag in ['utility','utility_seeds']:
        merged=pd.concat([pd.read_csv(OUT/n/f'fold{g}'/side/f'{tag}.csv').assign(branch=side)
                          for n,g,_,side in finished],ignore_index=True)
        merged.sort_values(['branch','dataset','fold','scope','arm','seed'] if tag=='utility_seeds' else
                            ['branch','dataset','fold','scope','arm']).to_csv(R/f'{tag}.csv',index=False)
