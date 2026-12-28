"""Shared UMAPs from saved row coordinates. No fitting or point selection here."""
from pathlib import Path
import argparse
import os
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from scipy.ndimage import gaussian_filter
from scipy.spatial import ConvexHull, cKDTree

HERE = Path(__file__).resolve().parent
FIG = HERE / "figures"
LOW = Path(os.environ["LOW"])
PREVIOUS = Path(os.environ["MAIN_OUT"])
STUDY = HERE.parent / "2026-12-27-low-density"
NAMES = ["Credit", "Adult", "Shoppers"]
BLUE, PURPLE, GREEN = "#2076b1", "#9047b8", "#009579"
INK = "#121621"
STYLE = {
    "Credit": [("5월 미사용 · 8월 연체 · 6월 청구액 양수", "Type 2 / Inactive May, overdue August"),
               ("7월 이월 · 한도 230,000 초과 · 5월 청구액 0", "Type 2 / Revolving, limit > 230k")],
    "Adult": [("기혼·배우자 동거 · 자영업 · 판매직", "Type 2 / Married, self-employed in sales")],
    "Shoppers": [("재방문 · 정보 페이지 방문 · 계정 페이지 방문",
                  "Type 2 / Returning visitors to information and account pages")],
}
mpl.rcParams.update({"font.family": "DejaVu Serif", "pdf.fonttype": 42,
                     "axes.linewidth": .82, "axes.edgecolor": INK, "text.color": INK,
                     "axes.titlecolor": INK, "savefig.facecolor": "white"})


def inputs(name):
    """Match the private point sets to the published fold, counts and ordering."""
    panels = pd.read_csv(HERE.parent / "2026-12-27-main-umap/results/panels.csv")
    case = panels.loc[panels.main & panels.dataset.eq(name)].iloc[0]
    d = LOW / name
    with np.load(d / "figure.npz") as f:
        a = dict(f)
    with np.load(PREVIOUS / name / f"fold{case.fold}/shared.npz") as f:
        b = dict(f)
    for key, src in [("real", "real"), ("type1", "base"), ("type2", "sparse")]:
        np.testing.assert_array_equal(a[key], np.load(d / f"{src}.npy"))
        assert np.isfinite(a[key]).all()
    assert len(a["real"]) == case.train and len(a["type1"]) == len(a["type2"]) == 10000
    assert len(b["type1"]) == len(b["type2"]) == 3000
    np.testing.assert_array_equal(a["real"], b["real"])
    np.testing.assert_array_equal(a["type1"][:3000], b["type1"])
    meta = pd.read_csv(d / "legend.csv", keep_default_na=False)
    np.testing.assert_array_equal(meta.row, np.arange(1, 20001))
    assert meta.method.tolist() == ["Type 1"] * 10000 + ["Type 2"] * 10000
    np.testing.assert_array_equal(meta.low_density.to_numpy()[10000:], a["low"])
    scenarios = meta.scenario.to_numpy()[10000:]
    alloc = pd.read_csv(STUDY / "results/allocation.csv")
    alloc = alloc[(alloc.dataset == name) & (alloc.method == "학습 미관측 제안에서 저밀도 우선")]
    assert set(alloc.condition) == {k for k, _ in STYLE[name]} == set(scenarios)
    for row in alloc.itertuples():
        mask = scenarios == row.condition
        assert mask.sum() == row.count and a["low"][mask].sum() == row.selected_sparse
    record = dict(dataset=name, real_unchanged=len(b["real"]), type1_unchanged=len(b["type1"]),
                  max_coordinate_change=max(np.abs(a["real"] - b["real"]).max(),
                                            np.abs(a["type1"][:3000] - b["type1"]).max()),
                  type1_added=len(a["type1"]) - len(b["type1"]), type2_shown=len(scenarios),
                  scenarios=len(alloc), type2_low=int(a["low"].sum()))
    return a, scenarios, record


def bounds(data):
    xy = np.vstack([data[k] for k in ("real", "type1", "type2")])
    lo, hi = xy.min(0), xy.max(0)
    return (lo + hi) / 2, hi - lo


def frame(ax, data):
    # Equal physical scale within the panel pair. Include every point.
    center, span = bounds(data)
    w, h = ax.get_position().size * ax.figure.get_size_inches()
    size = np.array([w, h]) * max(span / [w, h]) * 1.085
    x, y = np.stack([center - size / 2, center + size / 2], axis=1)
    ax.set(xlim=x, ylim=y, aspect="equal", xticks=[], yticks=[])


def envelope(ax, xy, color, local=False):
    if not local:
        corners = xy[ConvexHull(xy).vertices]
        ax.fill(*corners.T, fc=color, alpha=.042, lw=0, zorder=0)
        ax.plot(*np.vstack([corners, corners[0]]).T, color=color, ls="-.", lw=.79,
                alpha=.70, zorder=1)
        return
    # An outline around concentrations instead of connecting distant modes across empty space.
    xlim, ylim = ax.get_xlim(), ax.get_ylim()
    bins = np.rint(360 * np.array([np.ptp(xlim), np.ptp(ylim)]) /
                   max(np.ptp(xlim), np.ptp(ylim))).astype(int)
    counts, x, y = np.histogram2d(*xy.T, bins=bins, range=[xlim, ylim])
    assert counts.sum() == len(xy)
    density = gaussian_filter(counts.T, sigma=3.6, mode="constant")
    ordered = np.sort(density.ravel())[::-1]
    cut = ordered[np.searchsorted(ordered.cumsum(), ordered.sum() * .95)]
    grid = ((x[1:] + x[:-1]) / 2, (y[1:] + y[:-1]) / 2, density)
    ax.contourf(*grid, levels=[cut, density.max() + 1], colors=[color], alpha=.075, zorder=1)
    ax.contour(*grid, levels=[cut], colors=[color], linestyles="-.", linewidths=.75,
               alpha=.8, zorder=2)


def dots(ax, xy, c, shape, area, alpha):
    obj = ax.scatter(*xy.T, marker=shape, color=c, s=area, alpha=alpha, linewidths=0,
                     edgecolors="none", zorder=3, rasterized=True)
    assert len(obj.get_offsets()) == len(xy)


def legend(fig, items, y, size):
    artists = [Line2D([], [], color=c, marker=m, markersize=size * (.56 if m == "D" else .64),
                      ls="", markeredgewidth=0) for c, m, text in items]
    leg = fig.legend(artists, [i[2] for i in items], loc="center", bbox_to_anchor=(.5, y),
                     ncol=len(items), frameon=False, fontsize=size, columnspacing=1.45,
                     handletextpad=.46, handlelength=1.15, borderpad=0)
    box = leg.get_window_extent(fig.canvas.get_renderer())
    assert box.x0 > 0 and box.x1 < fig.bbox.x1


def pair(name, a, scenarios, mode="fixed"):
    # A less wide frame for a portrait-oriented map keeps both axes at the same scale.
    width = 14
    w = (width - .46) / 2
    span = bounds(a)[1]
    h = min(7.95, max(4.04, w * span[1] / span[0]))
    height = h + 1.53
    fig = plt.figure(figsize=(width, height))
    title = {"fixed": "Shared UMAP", "joint": "Joint UMAP",
             "attributes": "Joint UMAP   ·   23 attributes"}[mode]
    fig.text(.5, 1-.24/height, name + "   ·   " + title, size=23, weight="bold",
             va="center", ha="center")
    items = [(BLUE, "o", "Real Train / Type 1")]
    items += [(c, m, lab) for (key, lab), c, m in zip(STYLE[name], [PURPLE, GREEN], "D^")]
    legend(fig, items, 1-.72/height, 12.2 if name == "Credit" else 13.4)
    left, right = [fig.add_axes([(.12+i*(w+.22))/width, .12/height, w/width, h/height])
                   for i in range(2)]
    for ax, label, num in [(left, "Real Train", len(a["real"])), (right, "Ours", 20000)]:
        frame(ax, a)
        ax.set_title(f"{label}    (n = {num:,})", weight="bold", size=16.5, pad=6)
    envelope(left, a["real"], BLUE)
    envelope(right, a["type1"], BLUE)
    dots(left, a["real"], BLUE, "o", 4.5 if name == "Shoppers" else 3.6,
         {"Credit": .255, "Adult": .23, "Shoppers": .34}[name])
    dots(right, a["type1"], BLUE, "o", 4.6, .33)
    for (key, _), (c, marker, _) in zip(STYLE[name], items[1:], strict=True):
        pts = a["type2"][scenarios == key]
        envelope(right, pts, c, local=(mode == "fixed"))
        dots(right, pts, c, marker, 4.6 if marker == "D" else 6.6, .34)
    return fig


def check_density(name, data):
    """Retain the rows chosen on the original map. Recalculate density on each map."""
    rows = []
    initial = data[0]["low"]
    same_inputs = "joint_history" if name == "Credit" else "joint_core"
    for key, d in zip(["fixed", same_inputs, "joint_attributes"], data, strict=True):
        tree = cKDTree(d["type1"])
        cutoff = np.quantile(tree.query(d["type1"], k=[31])[0].ravel(), .9)
        sparse = tree.query(d["type2"], k=[30])[0].ravel() >= cutoff
        if key == "fixed":
            np.testing.assert_array_equal(initial, sparse)
        rows.append(dict(map=key, type2=len(sparse), radius=cutoff, type2_low=sparse.sum(),
                         low_on_both=(sparse & initial).sum(), changed=(initial != sparse).sum()))
    pd.DataFrame(rows).to_csv(HERE / f"{name.lower()}_density.csv", index=False)


def compare(name, data):
    """Each column has its own embedding, both rows of a column use identical limits."""
    fig = plt.figure(figsize=(15.6, 9.2))
    fig.text(.5, .95, f"{name}   ·   Same rows, different UMAPs", weight="bold", size=23, ha="center")
    legend(fig, [(BLUE, "o", "Real Train / Type 1"), (PURPLE, "D", "Type 2")], .90, 14)
    titles = ["Fixed Type 1 map", "Joint map", "Joint map"]
    core, full = {
        "Credit": ("15 payment history features", "23 account attributes"),
        "Adult": ("6 demographic and work features", "12 census attributes"),
        "Shoppers": ("7 browsing features", "16 session attributes"),
    }[name]
    subtitles = [core, core, full]
    for i, d in enumerate(data):
        x = .065 + i * .312
        fig.text(x+.151, .837, titles[i], size=16, weight="bold", ha="center")
        fig.text(x+.151, .802, subtitles[i], size=12.2, color="#42556d", ha="center")
        for j, (key, title) in enumerate([("real", "Real Train"), ("type1", "Ours")]):
            y = .426 - .369*j
            if i == 0:
                fig.text(.034, y+.176, title, ha="center", va="center", rotation=90,
                         size=16, weight="bold")
            ax = fig.add_axes([x, y, .302, .350])
            frame(ax, d)
            dots(ax, d[key], BLUE, "o", 2.2 if j == 0 else 2.9, .28 if j == 0 else .37)
            if j == 1:
                dots(ax, d["type2"], PURPLE, "D", 2.7, .31)
    fig.text(.52, .012, f"{len(data[0]['real']):,} real rows   ·   10,000 Type 1 rows   ·   10,000 Type 2 rows"
             "       /       Coordinates are shared vertically within each column.",
             ha="center", size=11.5, color="#42556d")
    return fig


def maps_for(name, fixed):
    cache = Path(os.environ["CACHE"])
    labels = ("history", "attributes") if name == "Credit" else (name, f"{name}_attributes")
    data = [fixed]
    for label in labels:
        with np.load(cache / f"{label}.npz") as saved:
            assert all(saved[k].shape == fixed[k].shape and np.isfinite(saved[k]).all()
                       for k in ("real", "type1", "type2"))
            data.append(dict(saved))
    return data


def export_comparison(name, data):
    check_density(name, data)
    fig = compare(name, data)
    fig.savefig(FIG / f"{name}_comparison.png", dpi=220)
    fig.savefig(HERE / f"{name}_comparison.pdf", dpi=300)
    plt.close(fig)


def collect_comparisons():
    import fitz
    with fitz.open() as combined:
        for name in NAMES:
            with fitz.open(HERE / f"{name}_comparison.pdf") as part:
                assert len(part) == 1 and name in part[0].get_text()
                combined.insert_pdf(part)
        combined.save(HERE / "Same_rows_different_UMAPs.pdf", garbage=4, deflate=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--main-only", action="store_true", help="Draw the frozen maps only")
    mode.add_argument("--compare-only", nargs="+", choices=NAMES,
                      help="Update the selected comparisons and combine the three saved pages")
    args = parser.parse_args()
    FIG.mkdir(exist_ok=True)
    if args.compare_only:
        for name in args.compare_only:
            export_comparison(name, maps_for(name, inputs(name)[0]))
        collect_comparisons()
        raise SystemExit(0)
    records, frozen = [], {}
    with PdfPages(HERE / "Shared_UMAP.pdf") as pdf:
        for name in NAMES:
            a, scenarios, record = inputs(name)
            records.append(record)
            fig = pair(name, a, scenarios)
            pdf.savefig(fig, dpi=300)
            fig.savefig(FIG / f"{name}.png", dpi=240)
            plt.close(fig)
            frozen[name] = a, scenarios
    pd.DataFrame(records).to_csv(HERE / "coordinates.csv", index=False)
    if args.main_only:
        raise SystemExit(0)
    with PdfPages(HERE / "Joint_UMAP.pdf") as pdf:
        for name in NAMES:
            ref, scenarios = frozen[name]
            data = maps_for(name, ref)
            fig = pair(name, data[1], scenarios, mode="joint")
            pdf.savefig(fig, dpi=300)
            fig.savefig(FIG / f"{name}_joint.png", dpi=240)
            plt.close(fig)
            if name == "Credit":
                fig = pair(name, data[2], scenarios, mode="attributes")
                fig.savefig(FIG / "Credit_attributes.png", dpi=240)
                plt.close(fig)
            export_comparison(name, data)
    collect_comparisons()
