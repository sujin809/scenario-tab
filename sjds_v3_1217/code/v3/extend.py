from v3.core import *
from sklearn.tree import DecisionTreeClassifier,DecisionTreeRegressor
from sklearn.linear_model import LogisticRegression
from scipy.special import softmax
num=[c for c,k in column_types(t).items() if k=='num']
cat=[c for c in cols if c not in num]
step=1;cut=t[axis].max();fixed=[axis,group,target,core]
def contextual(x,local,l,semantic):
 z=build_card(x,meta)[1](x);M=matrix(z);v=z.loc[local]
 if not semantic:return blend(M,v)
 # pool shrunken conditional NMI within intersecting LLM strata
 local_lab=l[np.asarray(local)]
 return sum((local_lab==u).mean()*blend(M,v[local_lab==u]) for u in np.unique(local_lab))
def fit(tr, fixed, size, seq):
    order = list(fixed)
    order=seq
    levels = {i: sorted(tr[i].unique()) for i in cols if i not in num}

    def enc(df, i):
        if i in num:
            return df[[i]].to_numpy()
        ix = pd.Categorical(df[i], categories=levels[i]).codes
        assert min(ix) >= 0
        return np.eye(len(levels[i]))[ix]

    x = np.column_stack([enc(tr, i) for i in fixed])
    models = {}
    for i in order[len(fixed) :]:
        m = (
            DecisionTreeRegressor
            if i in num and tr[i].nunique() > 15
            else DecisionTreeClassifier
        )(min_samples_leaf=size, random_state=1215).fit(x, tr[i])
        leaf = m.apply(x)
        idx = leaf.argsort(kind="stable")
        ns = np.bincount(leaf)
        models[i] = m, idx, ns, ns.cumsum() - ns
        x = np.column_stack([x, enc(tr, i)])

    def draw(d, rng):
        x = np.column_stack([enc(d, i) for i in fixed])
        for i, (m, idx, ns, offset) in models.items():
            a = m.apply(x)
            d[i] = tr[i].to_numpy()[idx[offset[a] + rng.integers(ns[a])]]
            x = np.column_stack([x, enc(d, i)])
        return d[cols]

    return draw


def collect(n, make, ok):
    parts = []
    raw = bad = total = 0
    for j in range(40):
        d = make(int((n - total) * 1.15) + 10)
        keep = ok(d) & ~violations(d, meta["rules"])
        parts.append(d[keep])
        raw += len(d)
        bad += int((~keep).sum())
        total += int(keep.sum())
        if total >= n:
            break
    assert total >= n
    return pd.concat(parts, ignore_index=True).iloc[:n].copy(), raw, bad

def build(t, k, g, w, old, shift):
    z = t[
        t[axis].between(k - (w - 1) * step, k)
        & t[group].eq(g)
        & ~violations(t, meta["rules"])
    ].reset_index(drop=True)
    counts = (
        z[axis]
        .value_counts()
        .reindex(k + step * np.arange(1 - w, 1), fill_value=0)
        .values
    )
    slope = np.clip(np.polyfit(np.arange(w), np.log(counts + 0.5), 1)[0], -0.25, 0.25)
    ages = (k + step * np.arange(1, 9)).astype(int)
    p = softmax(slope * (ages - k) / step)
    edges = np.unique(t[core].quantile([0.25, 0.5, 0.75]).values)
    if old and name=="adult": edges=np.array([20,35,50])
    y = np.digitize(z[core], edges) * 2 + z[target].eq(
        sorted(t[target].unique())[-1]
    ).astype(int)
    m = LogisticRegression(C=0.25, max_iter=500).fit(
        (z[axis].values[:, None] - k) / (5 * step), y
    )
    b = z[axis].values >= k - 4 * step

    def generate(kind, seed, n=10000):
        rng = np.random.default_rng(seed)
        age = rng.choice(ages, n, p=p)
        uniforms = np.random.default_rng(seed+10000).random(n)
        if kind == "boundary":
            ix = rng.choice(np.flatnonzero(b), n)
        else:
            ix = np.zeros(n, int)
            for a in ages:
                sel = np.flatnonzero(age == a)
                pr = m.predict_proba([[(a - k) / (5 * step)]])[0]
                score = m.classes_ % 2 if shift['variable']==target else (m.classes_//2)/len(edges)
                tilted = softmax(np.log(pr)+kind*shift['direction']*(a-k)/8*score) if kind else pr
                if seed in (1214,1314):
                    with (out/f'prob_{g}_{kind}.jsonl').open('w' if a==ages[0] else 'a') as f:
                        print(json.dumps(dict(age=int(a),classes=m.classes_.tolist(),base=pr.tolist(),after=tilted.tolist(),before_mean=float(pr@score),after_mean=float(tilted@score))),file=f)
                bands = m.classes_[np.searchsorted(tilted.cumsum(),uniforms[sel])]
                for c in m.classes_:
                    pool = np.flatnonzero((y == c) & b)
                    if len(pool) < 8:
                        pool = np.flatnonzero(y == c)
                    loc = sel[bands == c]
                    ix[loc] = rng.choice(pool, len(loc))
        d = z.iloc[ix].reset_index(drop=True).copy()
        d[axis] = age
        return d

    return generate

def decoder(tr,size,order):
    levels = {c: sorted(tr[c].unique()) for c in cat}

    def encode(d, c):
        if c in num:
            return d[[c]].to_numpy()
        idx = pd.Categorical(d[c], categories=levels[c]).codes
        assert min(idx) >= 0
        return np.eye(len(levels[c]))[idx]

    X = np.column_stack([encode(tr, i) for i in fixed])
    models = []
    for c in order[4:]:
        tree = (DecisionTreeRegressor if c in num else DecisionTreeClassifier)(
            min_samples_leaf=size, random_state=1215
        ).fit(X, tr[c])
        leaf = tree.apply(X)
        ix = leaf.argsort(kind="stable")
        ns = np.bincount(leaf)
        models.append((c, tree, ix, ns, ns.cumsum() - ns))
        X = np.column_stack([X, encode(tr, c)])

    def draw(d, rng):
        d = d[fixed].copy()
        X = np.column_stack([encode(d, i) for i in fixed])
        for c, m, ix, ns, offset in models:
            a = m.apply(X)
            d[c] = tr[c].to_numpy()[ix[offset[a] + rng.integers(ns[a])]]
            X = np.column_stack([X, encode(d, c)])
        return d[cols]

    return draw, order

def two(train,cs,lab,mode):
 ms=[];seqs=[]
 for c in cs:
  near=(train[list(c)]==pd.Series(c)).sum(axis=1)>=2
  mat=None if mode=='v1' else contextual(train,near,lab,mode=='v3')
  seq=order(c,mat);seqs.append(seq);ms.append(fit(train,c,100,seq))
 return ms,seqs
def two_draw(ms,cs,s,ns):
 rng=np.random.default_rng(s);parts=[]
 for c,m,n in zip(cs,ms,ns):
  def ok(x):return np.column_stack([(x[list(q)]==pd.Series(q)).all(axis=1) for q in cs]).sum(1)==1
  d,_,_=collect(n,lambda k:m(pd.DataFrame(c,index=range(k)),rng),ok)
  parts.append(d)
 return pd.concat(parts).sample(frac=1,random_state=s)
