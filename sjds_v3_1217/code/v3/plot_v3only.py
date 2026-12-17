"""Real vs SJDS v3 only (v1/v2 dropped). Same styling as v3/plot.py / v3/plot3d.py.
Outputs in v3/v3only/: <T>_v3_2d.png, <T>_3d_view{1,2}.png, <T>_3d_rotate.gif, <T>_3d.html (self-contained)."""
import io
from pathlib import Path
import numpy as np, pandas as pd
from scipy.spatial import ConvexHull
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from PIL import Image
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import sys
sys.path.insert(0, 'v3')
from v3.plot3d import limits, inside, thin, names, colors
mpl.rcParams.update({'font.family': 'DejaVu Serif'})
out = Path('v3/umap3d'); out.mkdir(exist_ok=True)
SETS = {'Adult': ('v3/adult/points.csv', 'v3/umap3d/adult_points3d.csv'),
        'Credit': ('v3/default/points.csv', 'v3/umap3d/default_points3d.csv'),
        'Shoppers': ('v3/shoppers_auto/points_all.csv', 'v3/umap3d/shoppers_points3d.csv')}
PANELS = [('Real', 'Real · test'), ('v3', 'SJDS v3 · LLM')]
def legend(fig, y):
    fig.legend([Line2D([], [], marker=s, color=c, ls='', markersize=8) for s, c in zip('oD^', colors)], names,
               loc='upper center', bbox_to_anchor=(.5, y), ncol=3, frameon=False, fontsize=13)
def style(m, k):
    rare = m == 'Real' and k == 2
    return dict(s=45 if rare else (4 if k == 1 else 6), alpha=1 if rare else (.55 if m == 'Real' else .27),
                linewidths=.5 if rare else 0, edgecolors='black', zorder=6 if rare else 3)

def two_d(T, path):
    d = pd.read_csv(path)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.6), sharex=True, sharey=True)
    for ax, (m, l) in zip(axes, PANELS):
        a = d[d.method == m]
        for k, col, mk in zip([1, 2, 3], colors, 'oD^'):
            xy = a[a.kind == k][['x', 'y']].values
            if len(xy) > 5:
                hull = xy[ConvexHull(xy).vertices]
                ax.fill(*hull.T, color=col, alpha=.045)
                ax.plot(*np.vstack([hull, hull[0]]).T, c=col, ls='-.', lw=.85, alpha=.72)
            ax.scatter(*xy.T, marker=mk, color=col, **style(m, k))
        ax.set_title(l + '   (n = ' + format(len(a), ',') + ')', size=15, weight='bold'); ax.set(xticks=[], yticks=[])
    fig.subplots_adjust(top=.78, bottom=.02, left=.02, right=.98, wspace=.035)
    fig.suptitle(T + '   ·   Shared UMAP', size=21, weight='bold', y=.99)
    legend(fig, .925)
    p = out / f'{T}_v3_2d.png'; fig.savefig(p, dpi=155, bbox_inches='tight'); plt.close(fig); return p

def three_fig(d, lims, elev, azim, dpi, note=True):
    fig = plt.figure(figsize=(13, 6.6))
    for i, (m, l) in enumerate(PANELS):
        ax = fig.add_subplot(1, 2, i + 1, projection='3d')
        a = d[d.method == m]; ai = inside(a, lims)
        for k, col, mk in zip([1, 2, 3], colors, 'oD^'):
            xy = ai[ai.kind == k]
            st = style(m, k); st['s'] = st['s'] * .8 if st['s'] < 40 else st['s']
            ax.scatter(xy.x, xy.y, xy.z, marker=mk, color=col, depthshade=False, **st)
        ax.set(xlim=lims['x'], ylim=lims['y'], zlim=lims['z'], xticks=[], yticks=[], zticks=[])
        ax.set_box_aspect((1, 1, 1), zoom=1.2); ax.view_init(elev=elev, azim=azim)
        for pane in (ax.xaxis, ax.yaxis, ax.zaxis): pane.set_pane_color((1, 1, 1, 0)); pane.line.set_color((1, 1, 1, 0))
        ax.set_title(l + '   (n = ' + format(len(a), ',') + ')', size=15, weight='bold', y=1.0)
    fig.subplots_adjust(top=.80, bottom=0, left=0, right=1, wspace=0)
    fig.suptitle(T + '   ·   Shared UMAP (3D)', size=21, weight='bold', y=.985)
    legend(fig, .925)
    if note:
        n_out = len(d[d.method.isin(['Real', 'v3'])]) - len(inside(d[d.method.isin(['Real', 'v3'])], lims))
        fig.text(.99, .01, f'elev {elev}°, azim {azim}°  ·  {n_out:,} far outliers outside the 0.5–99.5% box not drawn', ha='right', size=10, color='#555')
    return fig

def html(T, d):
    d = d[d.method.isin(['Real', 'v3'])]; rng = limits(d)
    fig = make_subplots(rows=1, cols=2, specs=[[{'type': 'scene'}] * 2], horizontal_spacing=.01,
                        subplot_titles=[f'<b>{l}   (n = {(d.method == m).sum():,})</b>' for m, l in PANELS])
    shown = set()
    for i, (m, _) in enumerate(PANELS):
        a = thin(d[d.method == m])
        for k, col, sym in zip([1, 2, 3], colors, ['circle', 'diamond', 'square']):
            xy = a[a.kind == k]
            if not len(xy): continue
            rare = m == 'Real' and k == 2
            fig.add_trace(go.Scatter3d(x=xy.x.round(3), y=xy.y.round(3), z=xy.z.round(3), mode='markers', name=names[k - 1], legendgroup=str(k), legendrank=k,
                                       showlegend=k not in shown, hoverinfo='skip',
                                       marker=dict(size=6 if rare else (1.8 if k == 1 else 2.4), color=col, symbol=sym, opacity=1 if rare else (.6 if m == 'Real' else .35),
                                                   line=dict(width=.5, color='black') if rare else dict(width=0))), row=1, col=i + 1)
            shown.add(k)
    for s in ['scene', 'scene2']:
        fig.layout[s].update(**{f'{c}axis': dict(range=list(rng[c]), showticklabels=False, title='') for c in 'xyz'}, aspectmode='cube')
    fig.update_layout(title=dict(text=f'<b>{T}   ·   Shared UMAP (3D)</b>', x=.5, y=.97, font=dict(size=24)), font=dict(family='DejaVu Serif, Georgia, serif', size=13),
                      height=700, autosize=True, margin=dict(l=5, r=5, t=130, b=10),
                      legend=dict(orientation='h', x=.5, xanchor='center', y=1.1, yanchor='bottom', itemsizing='constant', font=dict(size=15)))
    sync = """var gd=document.getElementsByClassName('plotly-graph-div')[0];var busy=false;
gd.on('plotly_relayout',function(ev){if(busy)return;var cam=null;for(var k in ev){if(/^scene\\d*\\.camera$/.test(k))cam=ev[k];}
if(!cam)return;busy=true;Plotly.relayout(gd,{'scene.camera':cam,'scene2.camera':cam}).then(function(){busy=false;});});"""
    p = out / f'{T}_3d_v3.html'; fig.write_html(p, include_plotlyjs=True, post_script=sync, config=dict(displaylogo=False)); return p

for T, (p2, p3) in SETS.items():
    files = [two_d(T, p2)]
    d = pd.read_csv(p3); lims = limits(d[d.method.isin(['Real', 'v3'])])
    for v, (el, az) in enumerate([(22, -60), (22, 30), (65, -120)], 1):
        fig = three_fig(d, lims, el, az, 155); p = out / f'{T}_3d_v3_view{v}.png'
        fig.savefig(p, dpi=155, bbox_inches='tight'); plt.close(fig); files.append(p)
    frames = []
    for az in range(-60, 300, 8):                       # 45 frames, full turn
        fig = three_fig(d, lims, 22, az, 80, note=False)
        buf = io.BytesIO(); fig.savefig(buf, dpi=80, format='png'); plt.close(fig)
        frames.append(Image.open(buf).convert('RGB').quantize(colors=96, method=Image.Quantize.MEDIANCUT))
    p = out / f'{T}_3d_v3_rotate.gif'
    frames[0].save(p, save_all=True, append_images=frames[1:], duration=110, loop=0, optimize=True); files.append(p)
    files.append(html(T, d))
    for f in files: print(f, round(f.stat().st_size / 1e6, 2), 'MB', flush=True)
