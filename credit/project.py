from pathlib import Path
import numpy as np, pandas as pd
from sklearn.preprocessing import OneHotEncoder
from umap import UMAP
from sjds.common import load

t = load("default")[1]
t = t[t.AGE <= 50]
cat = ["SEX", "EDUCATION", "MARRIAGE", "default"] + [
    i for i in t if i.startswith("PAY_") and "AMT" not in i
]
num = [i for i in t if i not in cat]
d = pd.concat(
    [pd.read_csv(f"credit/tables/T{i}_1214.csv") for i in [1, 2, 3]], ignore_index=True
)
q = t[num].quantile(0.05)
s = t[num].quantile(0.95) - q
s = s.where(s > 0, t[num].max() - t[num].min()).clip(lower=1)
enc = OneHotEncoder(sparse_output=False, handle_unknown="ignore", dtype=np.float32).fit(
    t[cat]
)
x = np.column_stack(
    [enc.transform(d[cat]) * 0.5, ((d[num] - q) / s).to_numpy(dtype=np.float32)]
)
o = np.random.default_rng(1215).permutation(len(x))
p = UMAP(
    n_neighbors=30,
    min_dist=0.12,
    metric="manhattan",
    random_state=1215,
    n_jobs=1,
    verbose=True,
).fit_transform(x[o])[np.argsort(o)]
pd.DataFrame(
    dict(
        type=np.repeat([1, 2, 3], 10000),
        row=np.tile(np.arange(1, 10001), 3),
        x=p[:, 0],
        y=p[:, 1],
    )
).to_csv(Path("credit/points.csv"), index=False)
import numpy as np, pandas as pd
from scipy.spatial import ConvexHull
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

mpl.rcParams.update({"font.family": "DejaVu Serif", "pdf.fonttype": 42})
p = pd.read_csv("credit/points.csv")[["x", "y"]].values
if np.ptp(p[:, 1]) > np.ptp(p[:, 0]):
    p = np.column_stack([-p[:, 1], p[:, 0]])
h = 9.3 * np.ptp(p[:, 1]) / np.ptp(p[:, 0]) + 1.6
fig, ax = plt.subplots(figsize=(10, h))
fig.subplots_adjust(left=0.035, right=0.965, bottom=0.8 / h, top=1 - 0.8 / h)
colors = ["#1f77b4", "#9467bd", "#00a58d"]
marks = ["o", "D", "^"]
handles = []
for i, z in enumerate(np.split(p, 3)):
    c = colors[i]
    v = z[ConvexHull(z).vertices]
    ax.fill(*v.T, color=c, alpha=0.08, lw=0)
    ax.plot(*np.vstack([v, v[0]]).T, color=c, ls="-.", lw=1.1, alpha=0.8)
    handles.append(
        Line2D(
            [],
            [],
            marker=marks[i],
            ls="",
            markerfacecolor=mpl.colors.to_rgba(c, 0.6),
            markeredgecolor=c,
            markersize=8,
            label=f"Type {i + 1}",
        )
    )
for chunk in np.array_split(np.random.default_rng(1215).permutation(len(p)), 25):
    for i in range(3):
        ax.scatter(
            *p[chunk[chunk // 10000 == i]].T,
            marker=marks[i],
            s=9,
            color=colors[i],
            lw=0,
            alpha=0.45,
        )
ax.margins(0.03)
ax.set_xticks([])
ax.set_yticks([])
fig.legend(
    handles=handles,
    loc="center",
    bbox_to_anchor=(0.5, 1 - 0.4 / h),
    ncol=3,
    fontsize=17,
    frameon=False,
)
fig.text(
    0.5,
    0.29 / h,
    "Credit  ·  Type 1 + 2 + 3   (n = 30,000)",
    ha="center",
    fontsize=18,
    fontweight="bold",
)
fig.savefig("credit/Credit_Type123_F4.png", dpi=230)
fig.savefig("credit/small.png", dpi=55)
