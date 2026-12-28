"""Overlay the three saved layers from columns 2 and 3. No embedding is fitted here."""
import os
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
PREV = HERE.parent / "2026-12-27-umap-layout"
DIMS = {"Credit": (15, 23), "Adult": (6, 12), "Shoppers": (7, 16)}
BLUE, PURPLE, GREY = "#1377b9", "#9340b5", "#92979e"
INK, SUB = "#111823", "#43566a"
mpl.rcParams.update({"font.family": "DejaVu Serif", "pdf.fonttype": 42, "axes.linewidth": .80,
                     "axes.edgecolor": "#384351", "text.color": INK, "axes.titlecolor": INK,
                     "savefig.facecolor": "white"})


def read_maps(name):
    sizes = pd.read_csv(PREV / "coordinates.csv").set_index("dataset").loc[name]
    old = pd.read_csv(PREV / f"{name.lower()}_density.csv")
    keys = ("history", "attributes") if name == "Credit" else (name, name + "_attributes")
    data = []
    for i, key in enumerate(keys, start=1):
        with np.load(Path(os.environ["CACHE"]) / f"{key}.npz") as file:
            d = dict(file)
        assert set(d) == {"real", "type1", "type2"}
        for layer, rows in (("real", sizes.real_unchanged), ("type1", 10000), ("type2", 10000)):
            assert d[layer].shape == (rows, 2) and np.isfinite(d[layer]).all()
        # The original diagnostic is an independent check on which coordinates were loaded.
        tree = cKDTree(d["type1"])
        radius = np.quantile(tree.query(d["type1"], k=[31])[0], .9)
        low = tree.query(d["type2"], k=[30])[0] >= radius
        assert abs(old.radius.iloc[i] - radius) < 1e-12 and old.type2_low.iloc[i] == low.sum()
        data.append(d)
    return data


def scatter(ax, points, color, size, alpha, marker, level):
    dots = ax.scatter(*points.T, s=size, color=color, alpha=alpha, marker=marker,
                      linewidths=0, edgecolors="none", zorder=level, rasterized=True)
    np.testing.assert_array_equal(dots.get_offsets(), points)


def draw(ax, data):
    all_xy = np.vstack([data[k] for k in ("real", "type1", "type2")])
    cx, cy = (all_xy.min(0) + all_xy.max(0)) / 2
    w, h = ax.get_position().size * ax.figure.get_size_inches()
    scale = max(np.ptp(all_xy, axis=0) / [w, h]) * 1.09
    lims = [(cx - w*scale/2, cx + w*scale/2), (cy - h*scale/2, cy + h*scale/2)]
    ax.set(xticks=[], yticks=[], xlim=lims[0], ylim=lims[1], aspect="equal")
    # Draw all training coordinates first. No smoothed regions or hulls.
    scatter(ax, data["real"], GREY, 6.0, .42, "o", 1)
    scatter(ax, data["type1"], BLUE, 2.6, .48, "o", 2)
    scatter(ax, data["type2"], PURPLE, 2.7, .39, "D", 3)
    for dim, (lo, hi) in enumerate(lims):
        assert lo < all_xy[:, dim].min() <= all_xy[:, dim].max() < hi


def panel_set(maps):
    count = len(maps)
    width, height = 13.2, 1.23 + 5.14*count + .39
    fig = plt.figure(figsize=(width, height))
    def text(x, y, caption, fontsize, bold=False, color=INK):
        fig.text(x/width, 1-y/height, caption, ha="center", va="center",
                 fontsize=fontsize, weight="bold" if bold else "normal", color=color)
    title = "Joint UMAP" if count > 1 else next(iter(maps)) + "   ·   Joint UMAP"
    text(width/2, .29, title, 24, True)
    handles = [Line2D([], [], marker=m, markerfacecolor=color, markeredgewidth=0,
                      markersize=9, linestyle="none", label=label)
               for color, m, label in [(GREY, "o", "Real train"), (BLUE, "o", "Type 1  (10,000)"),
                                       (PURPLE, "D", "Type 2  (10,000)")]]
    fig.legend(handles=handles, ncol=3, frameon=False, loc="center",
               bbox_to_anchor=(.5, 1-.79/height), fontsize=14,
               handlelength=1., handletextpad=.45, columnspacing=2.)
    for i, (name, pair) in enumerate(maps.items()):
        top = 1.23 + i*5.14
        rows = len(pair[0]["real"])
        caption = f"{name}    ·    {rows:,} real training rows" if count > 1 else f"{rows:,} real training rows"
        text(width/2, top+.05, caption, 15.5 if count > 1 else 13.2, count > 1)
        for j, (title, dim, points) in enumerate(zip(
                ["Clustering features", "All shared attributes"], DIMS[name], pair, strict=True)):
            x, w, h = .14 + 6.57*j, 6.35, 4.26
            note = "  ·  incl. September" if name == "Credit" and j == 1 else ""
            text(x+w/2, top+.40, f"{title}  ({dim}){note}", 14.7, True)
            ax = fig.add_axes([x/width, 1-(top+.63+h)/height, w/width, h/height])
            draw(ax, points)
    text(width/2, height-.25, "Within each dataset, both panels show the same rows. Each panel has its own coordinate system.",
         11.5, color=SUB)
    return fig


def export(maps, folder):
    figdir = folder / "figures"
    figdir.mkdir(parents=True, exist_ok=True)
    with PdfPages(folder / "Joint_UMAP_by_dataset.pdf") as pdf:
        for name, pair in maps.items():
            fig = panel_set({name: pair})
            fig.savefig(figdir / f"{name}.png", dpi=250)
            pdf.savefig(fig, dpi=300)
            plt.close(fig)
    fig = panel_set(maps)
    fig.savefig(figdir / "Joint_UMAP.png", dpi=220)
    fig.savefig(folder / "Joint_UMAP.pdf", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    export({name: read_maps(name) for name in DIMS}, HERE)
