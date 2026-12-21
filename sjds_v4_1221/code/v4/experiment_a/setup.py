from pathlib import Path
import pandas as pd,numpy as np,json,itertools as it,hashlib
from sjds.common import load_meta,load_table,split,column_types,Discretizer,violations
from sklearn.metrics import normalized_mutual_info_score as nmi
D=Path(__file__).parent
names=['adult','default','shoppers']
runs=[(m,s) for m in names for s in range(1214,1219)]
def save(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=1,default=lambda x:x.item()))
def read(p):return json.loads(p.read_text())
def data(m):
 root=Path('.')
 meta=read(root/'sjds/meta/shoppers.json') if m=='shoppers' else load_meta(m)
 d=load_table((root if m=='shoppers' else Path('.'))/meta['file'],meta)
 return meta,d
def parts(d,s):return split(d,round(len(d)*.7),s)
