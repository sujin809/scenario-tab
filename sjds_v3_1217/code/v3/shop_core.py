"""Shoppers analog of v2/setup_data.setup + v3/core.py (axis = ProductRelated_Duration, top 10% held out).
Run scripts from sjds_v3."""
import sys, json, itertools as it, os
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, '.')
import shoppers as sh
from sjds import sampler as P, scenario as S
from sjds.common import column_types, Discretizer, violations
from sjds.profile import build_card

name = 'shoppers'
seeds = range(1214, 1219)
meta = sh.meta
rules = meta['rules']
AUTO = os.environ.get('SHOP_AXIS', 'auto') == 'auto'
target = 'Revenue'
raw_train, raw_test = sh.train, sh.test
if AUTO:
    # v2/setup_data.setup verbatim: score numeric columns, pick axis, p90 cut, high = cut + 8 grid steps
    scores = {}
    for c, k in column_types(raw_train).items():
        if k != 'num': continue
        x = raw_train[c]; v = np.sort(x.unique()); stp = np.median(np.diff(v))
        q90 = x.quantile(0.9, interpolation='lower')
        if (x > q90).mean() < 0.04 or len(v) < 24: continue
        scores[c] = min(1, stp * (len(v) - 1) / np.ptp(v)) * (1 - x.value_counts(normalize=True).max())
    axis = max(scores, key=scores.get)
    cut = int(raw_train[axis].quantile(0.9, interpolation='lower'))
    t = raw_train[raw_train[axis] <= cut].reset_index(drop=True)
    grid = np.sort(t[axis].unique())
    step = float(np.median(np.diff(grid)))
    high = int(cut + 8 * step)
    wbin = step
    lo80 = high - 18                       # original window: axis > high-18 (last 10 grid steps)
    core = None                            # chosen by the LLM from `cores`, as for Adult/Credit
    e = raw_test[raw_test[axis] <= cut].reset_index(drop=True)
    h = raw_test[raw_test[axis].between(cut, high, inclusive='right')].reset_index(drop=True)
else:
    axis, core = 'ProductRelated_Duration', 'PageValues'
    # boundary: p90 of training PRD (same quantile rule as setup_data: interpolation='lower')
    cut = float(raw_train[axis].quantile(0.9, interpolation='lower'))
    high = float(raw_train[axis].quantile(0.97))          # extrapolation range (cut, p97] = 8 steps
    step = (high - cut) / 8
    lo80 = float(raw_train[axis].quantile(0.8))           # "10-year" window analog: (p80, p90]
    wbin = (cut - lo80) / 10                              # window bin width (10 bins in the window)
    t = raw_train[raw_train[axis] <= cut].reset_index(drop=True)
    e = raw_test[raw_test[axis] <= cut].reset_index(drop=True)
    h = raw_test[(raw_test[axis] > cut) & (raw_test[axis] <= high)].reset_index(drop=True)
cols = list(t)
types = column_types(t)
if AUTO: types[axis] = 'num'   # SHOPPERS: Administrative has only 8 levels (0-7) after the cut and would turn 'cat'; keep it numeric like the raw table
disc = Discretizer(t, types)
pos = sorted(t[target].unique())[-1]
VARIANT = os.environ.get('SHOP_VARIANT', '')
PMIN = int(os.environ.get('SHOP_PMIN', '20'))
root = Path('v3/shoppers_auto' if AUTO else 'v3/shoppers15' + VARIANT)
root.mkdir(exist_ok=True)
T2 = root / 'type2'; T3 = root / 'type3'
for p in (T2, T3): p.mkdir(parents=True, exist_ok=True)

# ---- the 15 approved Type 1 LLM cards (same as shoppers15_run.py) ----
I = lambda *v: {'in': list(v)}; R = lambda a, b: {'range': [a, b]}
RAW15 = [
 {'Browser': I('2'), 'OperatingSystems': I('1')},
 {'Informational': I(4, 5, 6, 7), 'Informational_Duration': R(41.65, 2549)},
 {'VisitorType': I('New_Visitor'), 'Month': I('Nov')},
 {'ProductRelated': R(0, 3), 'BounceRates': R(0.04378, 0.2)},
 {'ProductRelated': R(0, 3), 'ExitRates': R(0.09072, 0.2)},
 {'ProductRelated': R(64, 534), 'ProductRelated_Duration': R(2524, 63970)},
 {'Administrative': R(1, 2), 'Administrative_Duration': R(8, 46)},
 {'SpecialDay': I('0.2', '0.4', '0.6', '0.8', '1.0'), 'Month': I('May')},
 {'ProductRelated': R(0, 3), 'ProductRelated_Duration': R(0, 57.4)},
 {'BounceRates': R(0.04378, 0.2), 'ExitRates': R(0.09072, 0.2)},
 {'VisitorType': I('New_Visitor'), 'PageValues': R(0, 13.9)},
 {'TrafficType': I('2'), 'OperatingSystems': I('2')},
 {'VisitorType': I('Returning_Visitor'), 'Weekend': I('True')},
 {'OperatingSystems': I('2'), 'Browser': I('2')},
 {'VisitorType': I('Returning_Visitor'), 'Weekend': I('False')},
]
def llm_cards(frame):
    return [dict(uid=f'c{i+1}', conditions=c, n=int(S.match(frame, c).sum())) for i, c in enumerate(RAW15)]
def scenarios(frame=None):
    frame = t if frame is None else frame
    return S.partition(frame, llm_cards(frame))
lab, ss = scenarios()

# ---- copies of v3/core.py helpers ----
def labels(x, ss):
    l = np.full(len(x), 's0', object)
    for s in ss: l[(l == 's0') & S.match(x, s['conditions'])] = s['uid']
    return l
def matrix(x):
    a = np.column_stack([pd.factorize(x[c])[0] for c in cols])
    def H(u):
        p = np.bincount(u); p = p[p > 0] / len(u); return -(p * np.log(p)).sum()
    hh = [H(u) for u in a.T]
    m = pd.DataFrame(0., index=cols, columns=cols)
    for i, j in it.combinations(range(len(cols)), 2):
        if hh[i] * hh[j] > 0:
            v = (hh[i] + hh[j] - H(a[:, i] * (a[:, j].max() + 1) + a[:, j])) / np.sqrt(hh[i] * hh[j])
            m.iat[i, j] = m.iat[j, i] = v
    return m
def order(f, m):
    g = list(f); r = [c for c in cols if c not in g]
    if m is None: return g + r
    a = m.to_numpy(); idx = list(map(cols.index, g))
    while r:
        c = max(r, key=lambda c: sum(a[cols.index(c), j] for j in idx) if g else sum(a[cols.index(c)]))
        g.append(c); idx.append(cols.index(c)); r.remove(c)
    return g
def blend(M, z):
    w = len(z) / (len(z) + 500)
    return (1 - w) * M + w * matrix(z) if len(z) else M
def tbin(x):
    """axis analog of the integer age in tail mode: the 8 extrapolation steps (or 'in' for observed)."""
    if AUTO: return x[axis].astype(str)          # original tail mode: exact axis value
    k = np.ceil((x[axis].to_numpy(float) - cut) / step).astype(int)
    return pd.Series(np.where(k <= 0, 'in', k.astype(str)), index=x.index)
def pair(a, b, tail=False):
    x, y = disc(a), disc(b)
    if tail:
        x[axis] = tbin(a); y[axis] = tbin(b)
    v = np.column_stack([pd.factorize(pd.concat([x[c], y[c]]))[0] for c in x])
    tv = []
    for i, j in it.combinations(range(v.shape[1]), 2):
        z = v[:, i] * (v[:, j].max() + 1) + v[:, j]
        tv.append(0.5 * np.abs(np.bincount(z, weights=np.r_[np.full(len(a), 1 / len(a)), np.full(len(b), -1 / len(b))])).sum())
    return np.mean(tv)
def load_cards():
    p = T2 / 'T2_accepted.json'
    return [c['conditions'] for c in json.loads(p.read_text())] if p.exists() else []
def mask(x, cards=None):
    cards = load_cards() if cards is None else cards
    if not cards: return np.zeros((len(x), 0), bool)
    return np.column_stack([(x[list(c)] == pd.Series(c)).all(axis=1) for c in cards])
def read(m, k, s):
    return pd.read_csv(root / 'gen' / f'{m}_T{k}_{s}.csv', dtype={c: str for c in meta['categorical']},
                       float_precision='round_trip').astype(t.dtypes)
def save(x, m, k, s, cards):
    (root / 'gen').mkdir(exist_ok=True)
    x = x.reset_index(drop=True)
    assert len(x) == 10000 and not violations(x, rules).any()
    assert (mask(x, cards).sum(1) == (k == 2)).all()
    assert (x[axis].gt(cut) == (k == 3)).all()
    x[cols].to_csv(root / 'gen' / f'{m}_T{k}_{s}.csv', index=False)
def dump(p, obj):
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=lambda x: x.item()))
def token():
    from paths import openrouter_key
    return openrouter_key()
def spent():
    return sum((json.loads(x.read_bytes()).get('usage', {}).get('cost') or 0) for x in root.rglob('*.response.json'))
def calls(prefix):
    return len(list((T2 if prefix == 2 else T3).glob('*.response.json')))
if __name__ == '__main__':
    print(dict(axis=axis, cut=cut, high=high, step=step, lo80=lo80, wbin=wbin, train=len(t), eval=len(e), hidden=len(h)))
    print('kept T1 cards', len(ss), 's0', int((lab == 's0').sum()))
