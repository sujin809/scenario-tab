import pandas as pd,numpy as np,sys
from pathlib import Path
from scipy.spatial import ConvexHull
from matplotlib.lines import Line2D
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
mpl.rcParams.update({'font.family':'DejaVu Serif'})
name=sys.argv[1];out=Path('v3')/name
title={'adult':'Adult','default':'Credit'}[name]
d=pd.read_csv(out/'points.csv')
fig,axes=plt.subplots(2,2,figsize=(13,9),sharex=True,sharey=True)
colors=['#2074ad','#9150ba','#00997c']
for ax,m,l in zip(axes.flat,['Real','v1','v2','v3'],['Real · test','SJDS v1 · archived','SJDS v2','SJDS v3 · LLM']):
 a=d[d.method==m]
 for k,col,style in zip([1,2,3],colors,'oD^'):
  xy=a[a.kind==k][['x','y']].values
  if len(xy)>5:
   hull=xy[ConvexHull(xy).vertices]
   ax.fill(*hull.T,color=col,alpha=.045)
   ax.plot(*np.vstack([hull,hull[0]]).T,c=col,ls='-.',lw=.85,alpha=.72)
  rare=m=='Real' and k==2
  ax.scatter(*xy.T,marker=style,color=col,s=45 if rare else (4 if k==1 else 6),alpha=1 if rare else (.55 if m=='Real' else .27),linewidths=.5 if rare else 0,edgecolors='black',zorder=6 if rare else 3)
 ax.set_title(l+'   (n = '+format(len(a),',')+')',size=15,weight='bold')
 ax.set(xticks=[],yticks=[])
fig.subplots_adjust(top=.867,bottom=.025,left=.02,right=.98,hspace=.16,wspace=.035)
fig.suptitle(title+'   ·   Shared UMAP',size=21,weight='bold',y=.99)
fig.legend([Line2D([],[],marker=s,color=c,ls='',markersize=8) for s,c in zip('oD^',colors)],['Observed / Type 1','New combination / Type 2','Held-out range / Type 3'],loc='upper center',bbox_to_anchor=(.5,.957),ncol=3,frameon=False,fontsize=13)
fig.savefig(out/f'{title}_v3.png',dpi=155,bbox_inches='tight')
from PIL import Image
im=Image.open(out/f'{title}_v3.png');im.thumbnail((650,480));im.save(name+'check.png')
