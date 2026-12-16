from pathlib import Path
import pandas as pd, numpy as np
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt

root = Path("v2")
df = pd.concat([pd.read_csv(f) for f in root.glob("out/*/*_metrics.csv")])
assert len(df) == 60 and df.groupby(["dataset", "method"]).size().eq(5).all()
df.to_csv(root / "SJDS_v2_seeds.csv", index=False)
methods = ["Real", "T1", "CART", "CTGAN", "TVAE", "TabDDPM"]
cols = ["pair", "c2st", "auc", "f1", "rules", "copy"]
res = []
fig, ax = plt.subplots(figsize=(14, 8.5))
ax.set(xlim=(0, 14), ylim=(0, 18))
ax.axis("off")


def txt(x, y, s, b=False, size=11, color="#1b3047", left=False):
    ax.text(
        x,
        y,
        s,
        ha="left" if left else "center",
        va="center",
        fontweight="bold" if b else "normal",
        fontsize=size,
        color=color,
    )


txt(0.08, 17.4, "SJDS v2   /   Type 1 benchmark", True, 20, left=True)
txt(
    0.08,
    16.7,
    "10,000 rows per sample   ·   5 sampling seeds   ·   shared train / test split",
    size=12,
    left=True,
)
xs = [0.13, 3.36, 5.64, 7.93, 10.18, 12, 13.32]
for k, d in enumerate(["adult", "default"]):
    y = 15.7 - k * 7.45
    txt(
        0.1,
        y,
        [
            "Adult    /    35,390 train   ·   8,874 test",
            "Credit    /    21,847 train   ·   5,473 test",
        ][k],
        True,
        13,
        "#116a61",
        True,
    )
    ax.axhspan(y - 1.1, y - 0.31, color="#233d58")
    for j, n in enumerate(
        [
            "Method",
            "Pair TVD ↓",
            "C2ST → 0.5",
            "TSTR AUC ↑",
            "TSTR F1 ↑",
            "Rule viol.",
            "Copy rate",
        ]
    ):
        txt(xs[j], y - 0.7, n, True, 11, "white", j == 0)
    for i, m in enumerate(methods):
        r = df[(df.dataset == d) & (df.method == m)][cols]
        a = r.mean()
        sd = r.std()
        vals = [f"{a[c]:.4f} ± {sd[c]:.4f}" for c in cols[:4]] + [
            f"{a[c] * 100:.2f}%" if pd.notna(a[c]) else "—" for c in cols[4:]
        ]
        label = {
            "Real": "Real (reference)",
            "T1": "SJDS v2 · D",
            "TabDDPM": "TabDDPM*",
        }.get(m, m)
        res.append([d, label] + vals)
        yy = y - 1.55 - i * 0.84
        ax.axhspan(
            yy - 0.41,
            yy + 0.41,
            color="#dff3ef" if i == 1 else ("#f0f4f8" if i % 2 else "#ffffff"),
        )
        for j, v in enumerate([label] + vals):
            txt(xs[j], yy, v, i == 1, 10.5, "#126358" if i == 1 else "#1b3047", j == 0)
txt(
    0.1,
    0.75,
    "* TabDDPM: 5,000 updates. CTGAN and TVAE: 100 epochs. Mean ± sample SD for the first four metrics.",
    size=10,
    left=True,
)
txt(
    0.1,
    0.25,
    "Rates are means. Credit has no registered domain rules. Copy rate is an exact training-row match, not a privacy guarantee.",
    size=10,
    left=True,
)
fig.tight_layout(pad=0.25)
fig.savefig(root / "SJDS_v2_Type1.png", dpi=190)
fig.savefig(root / "preview.png", dpi=70)
pd.DataFrame(res, columns=["Dataset", "Method"] + cols).to_csv(
    root / "SJDS_v2_Type1.csv", index=False, encoding="utf-8-sig"
)
print(df.groupby(["dataset", "method"])[cols].mean().round(5).to_string())
