"""Public artifact checks, without private row files, models or network calls."""
from pathlib import Path
import numpy as np
import pandas as pd
import fitz
from openpyxl import load_workbook
from PIL import Image
import re
from base64 import b64decode
from io import BytesIO
from report import read,RES,K,BASE

expected={'Adult':48842,'Credit':30000,'Shoppers':12330}
splits=read('splits')
assert splits.groupby('dataset').held.sum().to_dict()==expected
assert len(splits)==15 and not splits.duplicated(K).any()
assert (splits.training+splits.held==splits.dataset.map(expected)).all()
assert (splits.groupby('dataset').fold.apply(set)==set(range(5))).all()
bench=read('benchmark')
old=pd.read_csv(BASE.parent/'2026-12-27-verified/results/benchmark.csv')
assert len(bench)==len(old)==12
for source,method in [('rerun','Ours'),('archived','CTGAN'),('archived','TVAE'),('archived','TabDDPM')]:
    def values(t):
        return t[t.method==method].sort_values('dataset')[['pair','c2st','auc','f1']].values
    assert (bench[bench.method==method].source==source).sum()==3
    np.testing.assert_allclose(values(bench),values(old),atol=1.e-10)
extra=read('benchmark_folds')
assert len(extra)==15 and (extra.n==10000).all() and (extra.method=='Ours').all()
assert (extra.merge(splits,on=K).eval('held_x==held_y')).all()
ev=read('evidence')
assert len(ev)==45 and ev.groupby(K).actual.sum().eq(3000).all()
assert len(ev[ev.actual>0])==41 and ev.train.eq(0).sum()==3
assert ev.loc[ev.train==0,'hidden'].sum()==7 and ev.loc[ev.train==0,'actual'].sum()==2000
s=read('scores')
assert len(s)==135 and not s.duplicated(K+['seed','arm']).any()
for col in ['coverage','precision','unique','pair','distinct_rows']:
    assert s[col].between(0,1).all()
np.testing.assert_allclose(s.coverage,s.hit/s.held)
np.testing.assert_allclose(s.precision,s.close/3000)
u=read('utility')
assert len(u)==150 and len(read('utility_seeds'))==450
assert u.hits.between(0,100).all()
assert (u[u.arm!='실측만'].groupby(K+['scope'])[['add_min','add_max']].nunique()==1).all().all()
q=read('task_hits')
assert len(q)==15 and (q.vs_type1==q['Type 2']-q['Type 1']).all()
assert int(q.over_all.sum())==1
r=read('recovery')
assert len(r)==15 and (r.ours>r.basic).sum()==3 and (r.ours>r.matched).sum()==14
assert len(read('cases'))==41 and len(read('equal'))==36*2*3
x=read('duplicates')
assert len(x)==45 and x.n.sum()==135000 and x.train_match.sum()==0
d=read('display_scores')
assert len(d)==60 and d.groupby(K).arm.nunique().eq(4).all()
assert d[d.arm.isin(['sparse','plain'])].train_match.sum()==0
np.testing.assert_allclose(d.coverage,d.covered/d.held)
assert (d.merge(d[d.arm=='base'][K+['alone']],on=K).eval('alone_y + additional == covered')).all()
assert read('display').groupby(K)['size'].sum().eq(10000).all()
assert read('panels').groupby('dataset').main.sum().eq(1).all()
book=load_workbook(BASE/'Results.xlsx',read_only=True,data_only=True)
assert len(book.sheetnames)==13 and book['가설 45개'].max_row==46
for ws in book:
    assert ws.max_row>1 and all(c.data_type!='e' for row in ws for c in row)
book.close()
for name,count in [('Joint_UMAP',1),('Joint_UMAP_by_dataset',3),('Joint_UMAP_all',15),('Type1_UMAP',1),('clusters',1)]:
    with fitz.open(BASE/(name+'.pdf')) as pdf:
        assert len(pdf)==count
        for i,page in enumerate(pdf):
            pix=page.get_pixmap(matrix=fitz.Matrix(.35,.35))
            assert np.frombuffer(pix.samples,np.uint8).std()>9
            if name=='Joint_UMAP_all':
                n=['Credit','Adult','Shoppers'][i//5]
                row=splits[(splits.dataset==n)&(splits.fold==i%5)].iloc[0]
                text=' '.join(page.get_text().split())
                for word in [n,f'{row.training:,}',f'{row.held:,}','Type 1 (10,000)','Type 2 (10,000)']:assert word in text,(i,word)
for file in (BASE/'figures').glob('*.png'):
    with Image.open(file) as pic:pic.verify()
html=(BASE/'Joint_UMAP.html').read_text()
assert '<script' not in html and 'https://' not in html and 'data:text' not in html
layers=re.findall('src="data:image/png;base64,([^"]+)"',html)
assert len(layers)==18 and html.count('type="checkbox"')==3
for layer in layers:
    with Image.open(BytesIO(b64decode(layer))) as pic:
        assert pic.size==(1270,852) and pic.mode=='RGBA'
        assert 0<np.count_nonzero(np.asarray(pic)[:,:,3])<1270*852
print('Validated 15 splits, 45 proposals, primary and display scores, 30 tasks, the workbook, 21 PDF pages and 18 image layers.')
