"""Reuse the previous four-panel plot with the new masked A samples."""
from multiprocessing import get_context
import importlib.util
from frames import HERE,REP,figures,R,pd,np
from tables import raw

spec=importlib.util.spec_from_file_location('full_plot',HERE.parent/'2026-12-28-edges/maps.py')
full=importlib.util.module_from_spec(spec)
spec.loader.exec_module(full)

def fit(item):
    n,tag=item
    path=full.folder(n)/f'full_{tag}.npz'
    if path.exists():return
    _,_,_,a,tr,held,base,b=figures(n)
    real=raw(n)
    assert len(real)==len(tr)+len(held)
    project=full.diagnostic.joint if tag=='joint' else full.diagnostic.attributes
    coords=project(n,real,base,pd.concat([a,b],ignore_index=True))
    assert coords.shape==(len(real)+20000,2) and np.isfinite(coords).all()
    np.savez_compressed(path,real=coords[:-20000],base=coords[-20000:-10000],
                        A=coords[-10000:-5000],B=coords[-5000:])
    print(n,tag,flush=True)

if __name__=='__main__':
    jobs=[(n,tag) for n in ['Adult','Credit','Shoppers'] for tag in full.COLS]
    with get_context('fork').Pool(3) as pool:
        list(pool.imap_unordered(fit,jobs))
    info=[]
    with full.PdfPages(HERE/'All_real_UMAP.pdf') as pdf:
        for n in REP:
            f,rows=full.plot(n)
            f.text(.5,.009,'Type 1 uses the training data for 2-B. The specified group was also removed for 2-A. All draws are eligible for display, including those pending review.',
                   ha='center',size=9,color='#425771')
            info.extend(rows)
            pdf.savefig(f,dpi=175)
            f.savefig(HERE/'figures'/f'{n}_all.png',dpi=175)
            full.plt.close(f)
    pd.DataFrame(info).to_csv(R/'panels.csv',index=False)
