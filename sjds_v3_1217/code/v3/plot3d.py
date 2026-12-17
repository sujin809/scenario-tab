"""3D shared UMAP: interactive plotly HTML + static PNGs in the v3/plot.py style.
Input: v3/umap3d/<name>_points3d.csv from v3/maps3d.py (adult, default) or v3/shop_maps3d.py (shoppers)."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import plotly.graph_objects as go
from plotly.subplots import make_subplots
mpl.rcParams.update({'font.family': 'DejaVu Serif'})
out = Path('v3/umap3d')
colors = ['#2074ad', '#9150ba', '#00997c']
names = ['Observed / Type 1', 'New combination / Type 2', 'Held-out range / Type 3']
VIEWS = [(22, -60), (22, 30), (65, -120)]
CAP = 6000

def setup(name):
    title = {'adult': 'Adult', 'default': 'Credit', 'shoppers': 'Shoppers'}[name]
    labels = ['Real · test', 'SJDS v1' if name == 'shoppers' else 'SJDS v1 · archived', 'SJDS v2', 'SJDS v3 · LLM']
    return title, labels, pd.read_csv(out / f'{name}_points3d.csv')

def limits(d):
    """view box: 0.5-99.5 percentile of all points + 6% margin (a few far outliers otherwise shrink the cloud)"""
    r = {}
    for c in 'xyz':
        lo, hi = d[c].quantile([.005, .995]); m = .06 * (hi - lo); r[c] = (lo - m, hi + m)
    return r
def inside(a, r):
    return a[np.all([a[c].between(*r[c]) for c in 'xyz'], axis=0)]

def thin(a, seed=1215):
    """<= CAP points per panel; rare Real Type 2 rows always kept; equal share per kind otherwise."""
    if len(a) <= CAP: return a
    keep = [a[(a.method == 'Real') & (a.kind == 2)]]
    rest = a.drop(keep[0].index)
    kinds = sorted(rest.kind.unique()); budget = CAP - len(keep[0])
    sizes = rest.kind.value_counts()
    share = {k: budget // len(kinds) for k in kinds}
    small = {k: sizes[k] for k in kinds if sizes[k] < share[k]}
    if small:
        left = budget - sum(small.values()); big = [k for k in kinds if k not in small]
        share = {**small, **{k: left // len(big) for k in big}}
    for k in kinds:
        g = rest[rest.kind == k]
        keep.append(g.sample(min(len(g), share[k]), random_state=seed))
    return pd.concat(keep)

def html(name):
    title, labels, d = setup(name)
    fig = make_subplots(rows=2, cols=2, specs=[[{'type': 'scene'}] * 2] * 2, horizontal_spacing=.01, vertical_spacing=.05,
                        subplot_titles=[f'<b>{l}   (n = {(d.method == m).sum():,})</b>' for m, l in zip(['Real', 'v1', 'v2', 'v3'], labels)])
    rng = {c: list(v) for c, v in limits(d).items()}
    shown = set(); counts = {}
    for i, m in enumerate(['Real', 'v1', 'v2', 'v3']):
        a = thin(d[d.method == m]); counts[m] = len(a)
        for k, col, sym in zip([1, 2, 3], colors, ['circle', 'diamond', 'square']):
            xy = a[a.kind == k]
            if not len(xy): continue
            rare = m == 'Real' and k == 2
            fig.add_trace(go.Scatter3d(x=xy.x.round(3), y=xy.y.round(3), z=xy.z.round(3), mode='markers', name=names[k - 1], legendgroup=str(k), legendrank=k,
                                       showlegend=k not in shown,
                                       marker=dict(size=6 if rare else (1.6 if k == 1 else 2.2), color=col, symbol=sym,
                                                   opacity=1 if rare else (.6 if m == 'Real' else .35),
                                                   line=dict(width=.5, color='black') if rare else dict(width=0)),
                                       hoverinfo='skip'), row=i // 2 + 1, col=i % 2 + 1)
            shown.add(k)
    for i in range(1, 5):
        fig.layout[f'scene{"" if i == 1 else i}'].update(
            xaxis=dict(range=rng['x'], showticklabels=False, title=''), yaxis=dict(range=rng['y'], showticklabels=False, title=''),
            zaxis=dict(range=rng['z'], showticklabels=False, title=''), aspectmode='cube')
    fig.update_layout(title=dict(text=f'<b>{title}   ·   Shared UMAP (3D)</b>', x=.5, y=.985, font=dict(size=24)),
                      font=dict(family='DejaVu Serif, Georgia, serif', size=13), height=1100, autosize=True,
                      legend=dict(orientation='h', x=.5, xanchor='center', y=1.075, yanchor='bottom', traceorder='normal', itemsizing='constant', font=dict(size=15)),
                      margin=dict(l=5, r=5, t=150, b=30),
                      annotations=list(fig.layout.annotations) + [dict(text=f'Points shown per panel ≤ {CAP:,} (subsampled for size; Real Type 2 rows always kept). Drag to rotate — the four views stay in sync.',
                                                                    x=.5, y=-.02, xref='paper', yref='paper', showarrow=False, font=dict(size=12, color='#555'))])
    sync = """var gd=document.getElementsByClassName('plotly-graph-div')[0];var busy=false;
gd.on('plotly_relayout',function(ev){if(busy)return;var cam=null;for(var k in ev){var m=k.match(/^(scene\\d*)\\.camera$/);if(m){cam=ev[k];}}
if(!cam)return;busy=true;var u={};['scene','scene2','scene3','scene4'].forEach(function(s){u[s+'.camera']=cam;});
Plotly.relayout(gd,u).then(function(){busy=false;});});"""
    p = out / f'{title}_3d.html'
    fig.write_html(p, include_plotlyjs='cdn', post_script=sync, config=dict(displaylogo=False))
    return p, counts

def png(name):
    title, labels, d = setup(name)
    files = []
    lims = limits(d)
    for v, (elev, azim) in enumerate(VIEWS, 1):
        fig = plt.figure(figsize=(13, 10.4))
        for i, (m, l) in enumerate(zip(['Real', 'v1', 'v2', 'v3'], labels)):
            ax = fig.add_subplot(2, 2, i + 1, projection='3d')
            a = d[d.method == m]; a_in = inside(a, lims)
            for k, col, style in zip([1, 2, 3], colors, 'oD^'):
                xy = a_in[a_in.kind == k]
                rare = m == 'Real' and k == 2
                ax.scatter(xy.x, xy.y, xy.z, marker=style, color=col, s=45 if rare else (3 if k == 1 else 5),
                           alpha=1 if rare else (.55 if m == 'Real' else .22), linewidths=.5 if rare else 0, edgecolors='black',
                           depthshade=False, zorder=6 if rare else 3)
            ax.set(xlim=lims['x'], ylim=lims['y'], zlim=lims['z'], xticks=[], yticks=[], zticks=[])
            ax.set_box_aspect((1, 1, 1), zoom=1.25); ax.view_init(elev=elev, azim=azim)
            for pane in (ax.xaxis, ax.yaxis, ax.zaxis): pane.set_pane_color((1, 1, 1, 0)); pane.line.set_color((1, 1, 1, 0))
            ax.set_title(l + '   (n = ' + format(len(a), ',') + ')', size=15, weight='bold', y=1.0)
        fig.subplots_adjust(top=.88, bottom=.01, left=0, right=1, hspace=.06, wspace=0)
        fig.suptitle(title + '   ·   Shared UMAP (3D)', size=21, weight='bold', y=.985)
        fig.legend([Line2D([], [], marker=s, color=c, ls='', markersize=8) for s, c in zip('oD^', colors)], names,
                   loc='upper center', bbox_to_anchor=(.5, .955), ncol=3, frameon=False, fontsize=13)
        out_n = len(d) - len(inside(d, lims))
        fig.text(.99, .005, f'view {v}: elev {elev}°, azim {azim}°  ·  {out_n:,} far outliers outside the 0.5–99.5% box not drawn', ha='right', va='bottom', size=10, color='#555')
        p = out / f'{title}_3d_view{v}.png'
        fig.savefig(p, dpi=155, bbox_inches='tight'); plt.close(fig); files.append(p)
    return files

if __name__ == '__main__':
    for name in sys.argv[1:]:
        p, counts = html(name)
        print(p, round(p.stat().st_size / 1e6, 2), 'MB', counts)
        for f in png(name): print(f, round(f.stat().st_size / 1e6, 2), 'MB')
