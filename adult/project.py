from adult.sampling import *
from sklearn.preprocessing import OneHotEncoder
from umap import UMAP
from scipy.spatial import cKDTree

out = Path("adult")
t = train[train.age <= 67]
d = pd.concat(
    [
        pd.read_csv(
            (Path("adult/tables/F4_1214.csv") if i == 3 else out / f"tables/T{i}_1214.csv")
        )
        for i in [1, 2, 3]
    ],
    ignore_index=True,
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
).to_csv(Path("adult/points.csv"), index=False)
