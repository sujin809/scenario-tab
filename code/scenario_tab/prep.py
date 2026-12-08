"""Adult 전처리: 숫자 컬럼 분위수 구간화, 범주 코드화, train 80% / test 20% 분할."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .schema import Schema

RAW_COLS = ["age", "workclass", "fnlwgt", "education", "education-num", "marital-status",
            "occupation", "relationship", "race", "sex", "capital-gain", "capital-loss",
            "hours-per-week", "native-country", "income"]
COLS = [c for c in RAW_COLS if c not in ("fnlwgt", "education-num")]
NUM = ["age", "capital-gain", "capital-loss", "hours-per-week"]
ZERO_HEAVY = ("capital-gain", "capital-loss")  # 대부분 0 → 0을 따로 두고 양수만 4구간


def quantile_edges(x, col):
    x = np.asarray(x, float)
    if col in ZERO_HEAVY:
        return [0.5] + list(np.unique(np.quantile(x[x > 0], [0.25, 0.5, 0.75])) + 0.5)
    return list(np.unique(np.quantile(x, np.linspace(0.1, 0.9, 9))))


def prepare(raw_path, work, seed=0):
    df = pd.read_csv(raw_path, header=None, names=RAW_COLS, skipinitialspace=True)[COLS]
    idx = np.random.default_rng(seed).permutation(len(df))
    n_train = int(0.8 * len(df))
    train = df.iloc[idx[:n_train]].reset_index(drop=True)
    test = df.iloc[idx[n_train:]].reset_index(drop=True)

    # 구간 경계와 값 목록은 train에서만 정한다
    cats, edges = {}, {}
    for c in COLS:
        if c in NUM:
            edges[c] = [float(v) for v in quantile_edges(train[c], c)]
            cats[c] = [f"b{i}" for i in range(len(edges[c]) + 1)]
        else:
            cats[c] = sorted(train[c].unique())
    schema = Schema(COLS, NUM, cats, edges)

    def encode(part):
        out = []
        for c in COLS:
            if c in NUM:
                out.append(schema.bin_codes(c, part[c].values))
            else:
                code = {v: i for i, v in enumerate(cats[c])}
                out.append(part[c].map(code).fillna(-1).astype(int).values)
        return np.stack(out, 1).astype(int)

    X, X_test = encode(train), encode(test)
    X_test = X_test[(X_test >= 0).all(1)]  # train에 없던 값을 가진 행은 뺀다

    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    np.savez(work / "data.npz", train=X, test=X_test)
    train.to_csv(work / "train_raw.csv", index=False)
    schema.save(work / "schema.json")
    return schema, X, X_test


@dataclass
class Table:
    schema: Schema
    X: np.ndarray        # train (구간 코드)
    X_test: np.ndarray
    raw: pd.DataFrame    # train 원래 값 (구간을 실제 값으로 되돌릴 때 사용)

    @property
    def X_all(self):
        return np.vstack([self.X, self.X_test])


def load(work):
    work = Path(work)
    if not (work / "data.npz").exists():
        raise SystemExit("먼저 `scenario-tab prepare`를 실행하세요.")
    d = np.load(work / "data.npz")
    return Table(Schema.load(work / "schema.json"), d["train"], d["test"], pd.read_csv(work / "train_raw.csv"))


def to_raw_values(schema, X, raw, rng):
    """구간 코드를 실제 값으로 되돌린다. 숫자는 같은 구간의 train 값 중 하나를 고른다."""
    out = {}
    for i, c in enumerate(schema.cols):
        if c in schema.num:
            values, codes = raw[c].values, schema.bin_codes(c, raw[c].values)
            col = np.empty(len(X), dtype=values.dtype)
            for k in np.unique(X[:, i]):
                hit = X[:, i] == k
                col[hit] = rng.choice(values[codes == k], hit.sum())
            out[c] = col
        else:
            out[c] = np.array(schema.cats[c], dtype=object)[X[:, i]]
    return pd.DataFrame(out)
