"""Reuse the exact original split, Type 1 tables and map. Do not mount the hidden data into the prompt."""
from pathlib import Path
import shutil,os
import pandas as pd
from tables import OUT, NAMES
REF=Path(os.environ['REF'])
HERE=Path(__file__).resolve().parent
OLD=HERE.parent/'2026-12-27-three-tables'
RES=HERE/'results'
for folder in [RES,HERE/'plans',HERE/'figures']:folder.mkdir(exist_ok=True)
if __name__=='__main__':
    assert OUT.resolve()!=REF.resolve()
    for n in NAMES:
        root=OUT/n
        root.mkdir(exist_ok=True)
        for f in ['labels1227.npy','labels303.npy','layout.npy','embedding.pkl','standard_map.npy','standard.pkl']:
            shutil.copy2(REF/n/f,root/f)
        for g in range(5):
            folder=root/f'fold{g}'
            folder.mkdir(exist_ok=True)
            for k in ['train','hidden']:
                shutil.copy2(REF/n/f'{k}{g}.pkl',root/f'{k}{g}.pkl')
            for p in (REF/n/f'fold{g}').glob('*_0.pkl'):
                shutil.copy2(p,folder/p.name)
    for file in ['splits.csv','stability.csv']:
        shutil.copy2(OLD/'results'/file,RES/file)
    b=pd.read_csv(OLD/'results'/'benchmark.csv')
    b=b[b.method.isin(['CTGAN','TVAE','TabDDPM','Adaptive DAG'])].copy()
    b.loc[b.method=='Adaptive DAG','method']='Ours'
    b['source']='previous benchmark'
    assert len(b)==12
    b.to_csv(RES/'benchmark.csv',index=False)
