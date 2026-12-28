from pathlib import Path
import os
from multiprocessing import get_context
from projections import project
from tables import OUT
import numpy as np
import pandas as pd
import figures_new as f

dest=Path(__file__).parent
if __name__=='__main__':
    selected={}
    for n in f.DIMS:
        counts=[]
        for g in range(5):
            a=pd.read_csv(OUT/n/f'fold{g}'/'gen.csv')
            counts.append(a.loc[a.train_hits==0,'allocation'].sum())
        selected[n]=int(np.argmax(counts))
    assert selected==dict(Adult=0,Credit=0,Shoppers=2)
    jobs=[(n,g,k) for n,g in selected.items() for k in ['attributes','joint']]
    with get_context('fork').Pool(int(os.environ.get('MAP_WORKERS',2))) as pl:
        list(pl.imap_unordered(project,jobs))
    f.main.export({n:f.get(n,g) for n,g in selected.items()},dest)
    f.legacy.FIG=dest/"figures"
    # Render the Korean text with the same font as the source PNG on all PDF readers.
    import fitz
    note=f.legacy.note
    def caption(fig,x,y,text,*args,**kw):
        if y==.022:text='표준 벤치마크의 평가 실측이다. 군집을 하나씩 가린 15개 평가 분할은 별도 실험이다.'
        note(fig,x,y,text,*args,**kw)
    f.legacy.note=caption
    def save(fig,pdf,key):
        png=dest/'figures'/f'{key}.png'
        fig.savefig(png,dpi=160)
        f.plt.close(fig)
        doc=fitz.open()
        page=doc.new_page(width=1080,height=720)
        page.insert_image(page.rect,filename=str(png))
        doc.save(dest/'Type1_UMAP.pdf',deflate=True)
    f.legacy.save=save
    f.legacy.baseline(None)
