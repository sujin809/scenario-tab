from adult.sampling import *
from adult.groups import groups, profile, out
from sklearn.linear_model import LogisticRegression
from scipy.special import softmax


def forbidden(x):
    return np.logical_or.reduce([mask(x, c) for c in cards])


def build(t, k, g):
    z = t[
        t.age.between(k - 14, k)
        & t.relationship.eq(g)
        & ~forbidden(t)
        & ~violations(t, meta["rules"])
    ].reset_index(drop=True)
    counts = z.age.value_counts().reindex(range(k - 14, k + 1), fill_value=0).values
    slope = np.clip(np.polyfit(np.arange(15), np.log(counts + 0.5), 1)[0], -0.25, 0.25)
    ages = np.arange(k + 1, k + 9)
    p = softmax(slope * (ages - k))
    y = np.digitize(z["hours-per-week"], [20, 35, 50]) * 2 + z.income.eq(">50K").astype(
        int
    )
    m = LogisticRegression(C=0.25, max_iter=500).fit((z.age.values[:, None] - k) / 5, y)
    b = z.age.values >= k - 4

    def generate(kind, seed, n=10000):
        rng = np.random.default_rng(seed)
        age = rng.choice(ages, n, p=p)
        if kind == "boundary":
            ix = rng.choice(np.flatnonzero(b), n)
        else:
            ix = np.zeros(n, int)
            for a in ages:
                sel = np.flatnonzero(age == a)
                pr = m.predict_proba([[(a - k) / 5]])[0]
                bands = rng.choice(m.classes_, len(sel), p=pr)
                for c in m.classes_:
                    pool = np.flatnonzero((y == c) & b)
                    if len(pool) < 8:
                        pool = np.flatnonzero(y == c)
                    loc = sel[bands == c]
                    ix[loc] = rng.choice(pool, len(loc))
        d = z.iloc[ix].reset_index(drop=True).copy()
        d["age"] = age
        return d

    return generate


def metrics(d, ref, t):
    a, b = profile(d), profile(ref)
    return dict(
        tvd=pair(d, ref, t),
        hours_error=abs(a["mean_weekly_hours"] - b["mean_weekly_hours"]),
        short_error=abs(a["short_pct"] - b["short_pct"]),
        income_error=abs(a["high_income_pct"] - b["high_income_pct"]),
        unique=len(d.drop_duplicates()),
        **a,
    )
