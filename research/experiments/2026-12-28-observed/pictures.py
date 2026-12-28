"""Render previously used layouts using only this experiment's inputs."""
from frozen import TOP, R, NAMES, pd, MASKS, ARCH
from pathlib import Path
import plot
import render

def shared():
    assert Path(plot.__file__).parent.resolve()==ARCH
    plot.HERE=TOP
    plot.SAVE=TOP/'figures'
    plot.metrics=pd.read_csv(R/'map_metrics.csv').set_index(['dataset','view'])
    with plot.PdfPages(TOP/'Shared_UMAP.pdf') as pdf:
        for name in NAMES:plot.joint(name,pdf)
        for name in NAMES:plot.anchored(name,pdf)
        plot.standard(pdf)
    with plot.PdfPages(TOP/'All_real_UMAP.pdf') as pdf:
        original=plot.finish
        try:
            plot.finish=lambda fig,pdf,dest:original(fig,pdf,dest.replace('_all','_gray'))
            for name in NAMES:plot.four(name,pdf)
        finally:
            plot.finish=original

def masked():
    assert Path(render.__file__).parent.resolve()==MASKS
    render.ROOT=TOP
    render.FIG=TOP/'figures'
    render.overview_pdf()
    with render.PdfPages(TOP/'Five_masks_UMAP.pdf') as pdf:
        for name in NAMES:render.grid(name,pdf)
    with render.PdfPages(TOP/'Per_fold_UMAP.pdf') as pdf:
        for name in NAMES:render.detail(name,pdf)

if __name__=='__main__':
    import sys
    if len(sys.argv)==1 or '--shared' in sys.argv:shared()
    if len(sys.argv)==1 or '--masked' in sys.argv:masked()
