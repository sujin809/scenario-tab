import numpy as np, pandas as pd, json
from sjds import sampler as P, scenario as S
from sjds.common import load, column_types
from sjds.profile import build_card

SEEDS = range(1214, 1219)
from pathlib import Path
from sjds.common import violations
from sjds.profile import nmi

out = Path("adult")


def type2_masks(x):
    return np.column_stack([S.match(x, cond) for cond in reserved])


reserved = [
    {
        k: ({"in": [v]} if not isinstance(v, dict) else v)
        for k, v in card["conditions"].items()
    }
    for card in json.loads(Path("adult/cards.json").read_text())
]


def allowed(x, u):
    return (assign(x) == u) & ~type2_masks(x).any(axis=1)


strict = Path("adult")
(strict / "tables").mkdir(exist_ok=True)
(out / "tables").mkdir(exist_ok=True)
meta, tr, te = load("adult")
ss = json.loads((out / "scenarios.json").read_text())
assert len(ss) == 22 and len(tr) == 39073 and len(te) == 9769
tr = tr[tr.age <= 67].reset_index(drop=True)
for s in ss:
    if "age" in s["conditions"]:
        s["conditions"]["age"]["range"][1] = min(67, s["conditions"]["age"]["range"][1])
    s["n"] = int(S.match(tr, s["conditions"]).sum())
_, ss = S.partition(tr, ss)
print("cards", len(ss), len(tr))


def assign(x):
    l = np.full(len(x), "s0", object)
    for s in ss:
        l[(l == "s0") & S.match(x, s["conditions"])] = s["uid"]
    return l


assert not type2_masks(tr).any()
lab = assign(tr)
conds = {s["uid"]: list(s["conditions"]) for s in ss}
conds["s0"] = []
counts = P.allocate([(lab == u).mean() for u in conds], 10000)
_, disc = build_card(tr, meta)
z = disc(tr)
cols = list(tr)
mi = {c: {d: nmi(z[c], z[d]) for d in cols if d != c} for c in cols}


def ordering(fixed, dep):
    g = fixed.copy()
    rem = [c for c in cols if c not in g]
    if not dep:
        return g + rem
    while rem:
        c = max(
            rem, key=lambda c: sum(mi[c][d] for d in g) if g else sum(mi[c].values())
        )
        g.append(c)
        rem.remove(c)
    return g


def fixed_sample(m, u, n, rng, k):
    ix = rng.choice(np.flatnonzero(lab == u), n)
    x = m.X[ix].copy()
    for j, (tree, order, freq, starts) in enumerate(m.trees[k:], k + 1):
        leaf = tree.apply(x[:, :j])
        pick = order[starts[leaf] + rng.integers(freq[leaf])]
        x[:, j] = m.X[pick, j]
    return pd.DataFrame(
        {
            c: x[:, j]
            if c in m.numeric
            else np.asarray(m.codes[c])[x[:, j].astype(int)]
            for j, c in enumerate(m.cols)
            if j
        }
    )[cols].astype(tr.dtypes)


from adult.sampling import fit, mask, cards, collect
import itertools

if __name__ == "__main__":
    models = {}
    for c in cards:
        assert (
            not mask(tr, c).any()
            and min(
                mask(tr, dict(p)).sum() for p in itertools.combinations(c.items(), 2)
            )
            >= 50
        )
    bmodels = [fit(tr, c, 100) for c in cards]
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        parts = []
        for (u, cond), n in zip(conds.items(), counts):
            order = ordering(cond, True)
            if tuple(order) not in models:
                models[tuple(order)] = P.CARTSynth().fit(tr[order], lab)
            m = models[tuple(order)]

            def draw(k):
                return (
                    fixed_sample(m, u, k, rng, len(cond))
                    if cond
                    else m.sample(u, k, rng)[cols]
                )

            x, _ = P.with_rules(
                draw, n, meta["rules"], rng, keep=lambda x: allowed(x, u)
            )
            parts.append(x)
        a = pd.concat(parts).sample(frac=1, random_state=seed)
        a.to_csv(out / f"tables/T1_{seed}.csv", index=False)
        parts = []
        for c, m, n in zip(cards, bmodels, [3334, 3333, 3333]):
            x, _, _ = collect(
                n,
                lambda k: m(pd.DataFrame(c, index=range(k)), rng),
                lambda x: mask(x, c) & (type2_masks(x).sum(1) == 1),
            )
            parts.append(x)
        pd.concat(parts).sample(frac=1, random_state=seed).to_csv(
            out / f"tables/T2_{seed}.csv", index=False
        )
        print(seed, flush=True)
