from pathlib import Path
import shutil
import pandas as pd
import tasks_new as tasks
from multiprocessing import get_context
tasks.RES=Path(__file__).parent/'results'
if __name__=='__main__':
    labels=pd.read_csv(tasks.RES/'groups.csv')
    for n in tasks.NAMES:
        tasks.d.LABELS[n]=list(labels.loc[labels.dataset==n].sort_values('fold').group)
        for f in (tasks.SRC/n).glob('*.pkl'):
            shutil.copyfile(f,tasks.OUT/n/f.name)
    jobs=list(pd.read_csv(tasks.RES/'assignment.csv')[['dataset','fold','context']].itertuples(index=False,name=None))
    jobs.sort(key=lambda j:j[0]!='Credit')
    with get_context('fork').Pool(2) as p:list(p.imap_unordered(tasks.run,jobs))
    for tag in ['utility','utility_seeds']:
        pd.concat([pd.read_csv(tasks.OUT/n/f'fold{g}'/f'{tag}.csv') for n,g,k in jobs]).to_csv(tasks.RES/f'{tag}.csv',index=False)
