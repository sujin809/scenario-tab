"""Choose target populations from X only and run the original utility code."""
from pathlib import Path
from multiprocessing import get_context
import os, sys, shutil, time
import pandas as pd
import numpy as np
import downstream as d
from tasks import historical,status
from scipy.optimize import linear_sum_assignment
import utility_eval as utility
from tables import OUT,raw,TARGET,NAMES
from scenarios import FUTURE
from sklearn.metrics import adjusted_rand_score
SRC=Path(os.environ['SRC'])
RES=Path(__file__).resolve().parent/'results'

def tasks(n,x,y):
    if n=='Credit':
        # Only input months are used in historical(); it drops the future columns immediately.
        hist=historical(x,y)
        hist.to_csv(RES/'past_transitions.csv',index=False)
        s=status(x.PAY_2).to_numpy()
        b=x.BILL_AMT2.to_numpy()
        context={'late':s==0,'carry':s==-1,'rebill':b<=0,'limit':(b>0)&(b<x.LIMIT_BAL.to_numpy())}
    else:
        context=d.contexts(n,x)
    diff=np.full((5,len(context)),-1e6)
    for g in range(5):
        for j,(key,mask) in enumerate(context.items()):
            a,b=mask[y==g],mask[y!=g]
            if min(a.sum(),b.sum())<100:continue
            diff[g,j]=float(hist[(hist.group==g)&(hist.task==key)].lift.iloc[0]) if n=='Credit' else a.mean()-b.mean()
    if n=='Credit':
        picks=diff.argmax(axis=1)
    else:
        _,picks=linear_sum_assignment(np.where(diff>0,diff,-1e6),maximize=True)
        for i,j in enumerate(picks):
            if diff[i,j]<=0:picks[i]=diff[i].argmax()
    output=[]
    for g,j in enumerate(picks):
        key=list(context)[j]
        mask=context[key]
        assert diff[g,j]>-1e6
        output.append(dict(dataset=n,fold=g,context=key,score=diff[g,j],
                        task=d.TASKS[key] if n=='Credit' else key+' 중 '+d.TARGETS[n],
                        eligible_hidden=mask[y==g].sum(),eligible_train=mask[y!=g].sum()))
    return output

def prepare():
    all_tasks=[];splits=[];facts=[]
    for n in NAMES:
        real=raw(n)
        y=np.load(SRC/n/'labels1227.npy')
        alt=np.load(SRC/n/'labels303.npy')
        x=real.drop(columns=[TARGET[n],*FUTURE,'PageValues'],errors='ignore')
        all_tasks.extend(tasks(n,real if n=='Credit' else x,y))
        (OUT/n).mkdir(exist_ok=True)
        for g in range(5):
            held=real[y==g].reset_index(drop=True)
            pd.testing.assert_frame_equal(held,pd.read_pickle(SRC/n/f'hidden{g}.pkl'))
            pd.testing.assert_frame_equal(real[y!=g].reset_index(drop=True),pd.read_pickle(SRC/n/f'train{g}.pkl'))
            for tag in ['hidden','train']:
                shutil.copyfile(SRC/n/f'{tag}{g}.pkl',OUT/n/f'{tag}{g}.pkl')
            splits.append(dict(dataset=n,fold=g,training=sum(y!=g),held=sum(y==g),
                               ari=adjusted_rand_score(y,alt)))
            for col in x:
                if x[col].dtype=='object':
                    for value in x[col].unique():
                        ok=x[col].eq(value).to_numpy()
                        p=ok[y==g].mean()
                        q=ok[y!=g].mean()
                        facts.append(dict(dataset=n,fold=g,column=col,value=value,held=p,other=q,difference=p-q))
    pd.DataFrame(splits).to_csv(RES/'splits.csv',index=False)
    pd.DataFrame(all_tasks).to_csv(RES/'assignment.csv',index=False)
    pd.DataFrame(facts).to_csv(RES/'profiles.csv',index=False)
    print(pd.DataFrame(all_tasks).round(3).to_string(index=False))
    for k,v in pd.DataFrame(facts).groupby(['dataset','fold']):
        print(k,' '.join(f'{a.column}={a.value} {a.held:.2f}/{a.other:.2f}' for a in v.nlargest(4,'difference').itertuples()))
def run(task):
    n,g,k=task
    folder=OUT/n/f'fold{g}'
    for _ in range(1200):
        if (folder/'primary_done').is_file():break
        time.sleep(1)
    else:raise RuntimeError(task)
    if not (folder/'utility_seeds.csv').exists(): utility.evaluate(task)
if __name__=='__main__':
    if 'prepare' in sys.argv:prepare()
    else:
        labels=pd.read_csv(RES/'groups.csv')
        for n in NAMES:d.LABELS[n]=list(labels.loc[labels.dataset==n].sort_values('fold').group)
        jobs=list(pd.read_csv(RES/'assignment.csv')[['dataset','fold','context']].itertuples(index=False,name=None))
        with get_context('fork').Pool(2) as p:list(p.imap_unordered(run,jobs))
        for tag in ['utility','utility_seeds']:
            pd.concat([pd.read_csv(OUT/n/f'fold{g}'/f'{tag}.csv') for n,g,k in jobs]).to_csv(RES/f'{tag}.csv',index=False)
