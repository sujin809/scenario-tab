"""Same benchmark split and settings, rerun only Adaptive DAG."""
from pathlib import Path
import os
import pandas as pd
from baseline import run
old=pd.read_csv(Path(os.environ['C'])/'results/benchmark.csv')
others=old[old.method!='Ours']
scores=pd.DataFrame([run(k) for k in ['shoppers','adult','default']])
pd.concat([others,scores],ignore_index=True).sort_values('dataset',kind='stable').to_csv(
    Path(os.environ['D'])/'results/benchmark.csv',index=False)
