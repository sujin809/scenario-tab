"""Run only the offline Type 1 generator on the legacy benchmark split."""
from pathlib import Path
import pandas as pd
from baseline import run
root=Path(__file__).resolve().parent
old=pd.read_csv(root.parent/'2026-12-27-verified/results/benchmark.csv')
scores=pd.DataFrame([run(k) for k in ['shoppers','adult','default']])
others=old[old.method!='Ours'].copy()
others['source']='archived'
pd.concat([others,scores],ignore_index=True).sort_values('dataset',kind='stable').to_csv(root/'results/benchmark.csv',index=False)
