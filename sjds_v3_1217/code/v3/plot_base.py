"""v3/plot.py style, on the joint embedding from v3/maps_base.py.
<T>_baselines_2d.png: Real · test / CTGAN / TVAE / TabDDPM ; <T>_v3_2d_joint.png: Real · test / SJDS v3 · LLM (same coordinates)."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.spatial import ConvexHull
from matplotlib.lines import Line2D
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
mpl.rcParams.update({'font.family': 'DejaVu Serif'})
out = Path('v3/umap_baselines')
colors = ['#2074ad', '#9150ba', '#00997c']
names = ['Observed / Type 1', 'New combination / Type 2', 'Held-out range / Type 3']
def panel(ax, a, m, l):
    for k, col, style in zip([1, 2, 3], colors, 'oD^'):
        xy = a[a.kind == k][['x', 'y']].values
        if len(xy) > 5:
            hull = xy[ConvexHull(xy).vertices]
            ax.fill(*hull.T, color=col, alpha=.045)
            ax.plot(*np.vstack([hull, hull[0]]).T, c=col, ls='-.', lw=.85, alpha=.72)
        rare = m == 'Real' and k == 2
        ax.scatter(*xy.T, marker=style, color=col, s=45 if rare else (4 if k == 1 else 6), alpha=1 if rare else (.55 if m == 'Real' else .27),
                   linewidths=.5 if rare else 0, edgecolors='black', zorder=6 if rare else 3)
    ax.set_title(l + '   (n = ' + format(len(a), ',') + ')', size=15, weight='bold'); ax.set(xticks=[], yticks=[])
def legend(fig, y):
    fig.legend([Line2D([], [], marker=s, color=c, ls='', markersize=8) for s, c in zip('oD^', colors)], names,
               loc='upper center', bbox_to_anchor=(.5, y), ncol=3, frameon=False, fontsize=13)
for name in sys.argv[1:]:
    T = {'adult': 'Adult', 'default': 'Credit', 'shoppers': 'Shoppers'}[name]
    d = pd.read_csv(out / f'{name}_points.csv')
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), sharex=True, sharey=True)
    for ax, m, l in zip(axes.flat, ['Real', 'CTGAN', 'TVAE', 'TabDDPM'], ['Real · test', 'CTGAN', 'TVAE', 'TabDDPM']):
        panel(ax, d[d.method == m], m, l)
    fig.subplots_adjust(top=.867, bottom=.025, left=.02, right=.98, hspace=.16, wspace=.035)
    fig.suptitle(T + '   ·   Shared UMAP  (baselines)', size=21, weight='bold', y=.99)
    legend(fig, .957)
    p = out / f'{T}_baselines_2d.png'; fig.savefig(p, dpi=155, bbox_inches='tight'); plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.6), sharex=True, sharey=True)
    for ax, m, l in zip(axes, ['Real', 'v3'], ['Real · test', 'SJDS v3 · LLM']):
        panel(ax, d[d.method == m], m, l)
    fig.subplots_adjust(top=.78, bottom=.02, left=.02, right=.98, wspace=.035)
    fig.suptitle(T + '   ·   Shared UMAP', size=21, weight='bold', y=.99)
    legend(fig, .925)
    q = out / f'{T}_v3_2d_joint.png'; fig.savefig(q, dpi=155, bbox_inches='tight'); plt.close(fig)
    for f in (p, q): print(f, round(f.stat().st_size / 1e6, 2), 'MB')
