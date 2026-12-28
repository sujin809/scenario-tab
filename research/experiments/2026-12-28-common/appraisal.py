"""Original evaluator, including the equal-sample matched control, on the new split."""
from planning import h
from common_split import view,DATA,NAMES
import score, evaluate
import numpy as np
import pandas as pd
from pathlib import Path
from multiprocessing import get_context
import time,sys

evaluate.observed=view
score.observed=view
labels=pd.read_csv(h.RES/'groups.csv')
for name,table in labels.groupby('dataset'):
    score.LABELS[name]=table.sort_values('fold').group.tolist()
files=('scores','cases','equal','duplicates','changes','unseen')

def run(job):
    n,g=job
    folder=h.OUT/n/f'fold{g}'
    if (folder/'scores_ok').exists():return
    if not (folder/'primary_done').exists():return
    score.run(job)
    (folder/'scores_ok').touch()

def concat(files):
    for key in files:
        tab=[]
        for n,g in h.JOBS:
            try: tab.append(pd.read_csv(h.OUT/n/f'fold{g}/{key}.csv'))
            except pd.errors.EmptyDataError: pass
        pd.concat(tab,ignore_index=True).to_csv(h.RES/f'{key}.csv',index=False)

if __name__=='__main__':
    with get_context('fork').Pool(2) as p:
        list(p.imap_unordered(run,sorted(h.JOBS,key=lambda j:j[0]!='Shoppers')))
    if all((h.OUT/n/f'fold{g}/scores_ok').exists() for n,g in h.JOBS):
        concat(files)
