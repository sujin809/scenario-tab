from v2.setup_data import *
from sjds.sampler import CARTSynth
from sjds.evaluate import exact_copy_rate
from scipy.special import entr
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import itertools

methods = ["Real", "T1", "CART", "CTGAN", "TVAE", "TabDDPM"]
names = ["Real sample", "SJDS v2", "CART", "CTGAN", "TVAE", "TabDDPM"]


def nmi(x):
    v = [pd.factorize(x[c])[0] for c in x]

    def entropy(z):
        return entr(np.bincount(z) / len(z)).sum()

    h = [entropy(z) for z in v]
    a = np.eye(len(v))
    for i, j in itertools.combinations(range(len(v)), 2):
        joint = v[i] * (v[j].max() + 1) + v[j]
        a[i, j] = a[j, i] = (
            max(0, (h[i] + h[j] - entropy(joint)) / np.sqrt(h[i] * h[j]))
            if h[i] * h[j] > 0
            else 0
        )
    return a


data = {}
rows = []
summary = []
for d in ["adult", "default"]:
    m, t, e, h, axis, high, o = setup(d)
    disc = Discretizer(t, column_types(t))
    cart = CARTSynth().fit(t, np.repeat("all", len(t)))

    def metrics(x):
        return {
            "Pearson": x.select_dtypes("number").corr().to_numpy(),
            "NMI": nmi(disc(x)),
        }

    ref = metrics(e)
    for method in methods:
        scores = {k: [] for k in ref}
        hist = pd.read_csv(o / f"{method}_metrics.csv").set_index("seed")
        for s in seeds:
            if method == "Real":
                x = t.sample(10000, random_state=s)
            elif method == "CART":
                x = cart.sample("all", 10000, np.random.default_rng(s))
            else:
                x = pd.read_csv(o / f"tables/{method}_{s}.csv").astype(t.dtypes)
            assert (
                len(x) == 10000
                and not x.isna().any().any()
                and abs(exact_copy_rate(x, t) - hist.loc[s, "copy"]) < 1e-9
            )
            for k, a in metrics(x).items():
                assert np.isfinite(a).all() and np.allclose(a, a.T)
                scores[k].append(abs(ref[k] - a))
        for k, v in scores.items():
            cols = list(t if k == "NMI" else t.select_dtypes("number"))
            i, j = np.triu_indices(len(cols), 1)
            arr = np.array(v)[:, i, j]
            data[d, method, k] = np.mean(v, axis=0)
            summary.append([d, method, k, len(i), arr.mean(), arr.mean(1).std(ddof=1)])
            for a, b, values in zip(i, j, arr.T):
                rows.append(
                    [
                        d,
                        method,
                        k,
                        cols[a],
                        cols[b],
                        ref[k][a, b],
                        values.mean(),
                        *values,
                    ]
                )
root = Path("v2")
df = pd.DataFrame(
    rows,
    columns=[
        "dataset",
        "method",
        "metric",
        "column_a",
        "column_b",
        "reference",
        "mean_abs_error",
        *seeds,
    ],
)
df.to_csv(root / "SJDS_v2_pairs.csv", index=False)
g = pd.DataFrame(
    summary, columns=["dataset", "method", "metric", "pairs", "mean", "sd"]
)
g.to_csv(root / "SJDS_v2_relation_summary.csv", index=False)
print(g.pivot(index="method", columns=["dataset", "metric"], values="mean").round(5))
print(
    df[df.method == "T1"]
    .sort_values("mean_abs_error", ascending=False)
    .groupby(["dataset", "metric"])
    .head(2)
    .iloc[:, :7]
    .to_string(index=False)
)
from matplotlib.colors import PowerNorm, LinearSegmentedColormap
from matplotlib.cm import ScalarMappable

mpl.rcParams.update({"font.family": "DejaVu Sans"})
fig, axes = plt.subplots(5, 4, figsize=(10, 11.7))
fig.subplots_adjust(
    left=0.147, right=0.99, top=0.888, bottom=0.107, wspace=0.035, hspace=0.045
)
cmap = LinearSegmentedColormap.from_list(
    "red", ["#fff", "#f9d8d6", "#ed8b82", "#cd342e", "#870f1a"]
)
for j, (metric, bound, ticks) in enumerate(
    [
        ("Pearson", 0.7, [0, 0.01, 0.05, 0.15, 0.35, 0.7]),
        ("NMI", 0.36, [0, 0.005, 0.025, 0.08, 0.18, 0.36]),
    ]
):
    norm = PowerNorm(0.5, 0, bound)
    x0 = 0.153 + 0.423 * j
    fig.text(
        x0 + 0.19,
        0.966,
        ["Numeric columns  ·  |Δ Pearson r|", "All columns  ·  |Δ NMI|"][j],
        ha="center",
        fontsize=14,
        weight="bold",
        color="#243549",
    )
    fig.add_artist(plt.Line2D([x0, x0 + 0.396], [0.95, 0.95], color="#9dacbc", lw=0.9))
    for a, d in enumerate(["adult", "default"]):
        for i, m in enumerate(methods[1:]):
            ax = axes[i, 2 * j + a]
            z = data[d, m, metric]
            ax.imshow(z, cmap=cmap, norm=norm, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_color("#a8a8a8")
                sp.set_linewidth(0.55)
            if i == 0:
                ax.set_title(
                    ["Adult", "Credit"][a] + f"  ({len(z)} × {len(z)})",
                    fontsize=11,
                    pad=9,
                    weight="bold",
                )
            if a + j == 0:
                ax.set_ylabel(
                    names[i + 1],
                    rotation=0,
                    labelpad=10,
                    ha="right",
                    va="center",
                    fontsize=12,
                    weight="bold",
                )
    cb = fig.colorbar(
        ScalarMappable(norm, cmap),
        cax=fig.add_axes([x0+0.018, 0.067, 0.355, 0.011]),
        orientation="horizontal",
        ticks=ticks,
    )
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=9, length=2)
fig.text(
    0.566,
    0.012,
    "Type 1   /   Mean absolute difference over 5 sampling seeds   ·   Square-root color scales",
    ha="center",
    fontsize=10,
    color="#465869",
)
fig.savefig(root / "SJDS_v2_correlations.png", dpi=230)
fig.savefig(root / "relations_preview.png", dpi=72)
