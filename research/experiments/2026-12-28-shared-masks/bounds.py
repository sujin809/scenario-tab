"""Check display limits against the published figure. Do not rescale individual panels."""
from pathlib import Path
import os
import pandas as pd
import numpy as np
import plot

ROOT=Path(__file__).resolve().parent
DEST=Path(os.environ['SHARED_DIR'])
NAMES=('Credit','Adult','Shoppers')

def limits(z):
    # Explicitly call the same routine with the original layout, including its margins.
    fig=plot.plt.figure(figsize=(15.6,7.24))
    ax=plot.axes(fig,[.021,.176,.47,.568],z['anchor'])
    x,y=ax.get_xlim(),ax.get_ylim()
    plot.plt.close(fig)
    return np.array([x,y])

def outside(z,box):
    return ((z<box[:,0])|(z>box[:,1])).any(axis=-1).sum()

def validate(n):
    with np.load(DEST/f'{n}.npz') as z, np.load(Path(os.environ['VIEWS'])/f'{n}_train.npz') as prev:
        box=limits(z)
        a,b,r=z['base1'],z['base2'],z['real']
        anchor=np.vstack([r[z['labels']!=z['rep']],a,b])
        np.testing.assert_array_equal(z['anchor'],anchor)
        np.testing.assert_array_equal(anchor,np.vstack([prev[k] for k in ('real','type1','type2')]))
        return dict(dataset=n,xmin=box[0,0],xmax=box[0,1],ymin=box[1,0],ymax=box[1,1],
            outside_anchor=outside(anchor,box),outside_real=outside(r,box),
            outside_synth=outside(z['synth'],box))

if __name__=='__main__':
    records=pd.DataFrame([validate(n) for n in NAMES if (DEST/f'{n}.npz').exists()])
    print(records.to_string(index=False))
    if len(records)==3:records.to_csv(ROOT/'results/axes.csv',index=False)
