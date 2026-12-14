"""Type 1 Adult sampling. Python 3.9+ standard library only. No HTTP here."""
import csv, hashlib, io, itertools, math, os, random, statistics
from collections import Counter, defaultdict
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
OUT = Path(os.environ.get('SCENARIO_RUN_DIR', ROOT / 'work' / '1214')) / 'tablelab'
OUT.mkdir(parents=True, exist_ok=True)
COLS = ['age', 'education', 'occupation', 'workclass', 'marital_status', 'relationship', 'hours_per_week', 'income']
H = [('25-34', 'Bachelors', 'Exec-managerial'), ('35-44', 'HS-grad', 'Craft-repair'), ('45-54', 'Masters', 'Prof-specialty')]
SEEDS = [1213, 1214, 1215, 1216, 1217]
N = 10000


def band(a):
    return ('17-24', '25-34', '35-44', '45-54', '55-64', '65-90')[sum((int(a) >= z for z in (25, 35, 45, 55, 65)))]


def key(x):
    return (band(x[0]), x[1], x[2])


def grouping(x):
    h = int(x[6])
    return key(x) + x[3:6] + (sum((h > k for k in (19, 34, 39, 40, 49, 59))), x[7])


def okay(x):
    return x[5] not in ('Husband', 'Wife') or x[4] in ('Married-civ-spouse', 'Married-AF-spouse')


def read():
    raw = (ROOT / 'data/adult/adult-all.csv').read_bytes()
    if hashlib.sha256(raw).hexdigest() != '21e0ea2f925a00338929a8c86c27354c72ac1c79819bcca81c7d91c3d64218c2':
        raise ValueError('Adult file checksum mismatch')
    rows = list(csv.reader(io.StringIO(raw.decode('ascii'))))
    assert len(rows) == 48842

    def clean(rows):
        return [tuple((row[j] for j in (0, 3, 6, 1, 5, 7, 12, 14))) for row in rows if row[6] != '?' and row[1] != '?']
    return (clean(rows[:32561]), clean(rows[32561:]))


def export(filename, records):
    with (OUT / filename).open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(records)


def profile(obs):
    """비어 있는 교집합을 세 쌍의 관측 수로 정렬한다. 점수는 확률이 아니다."""
    hist = Counter(map(key, obs))
    m = [Counter() for i in range(3)]
    p = [Counter() for i in range(3)]
    for k, n in hist.items():
        for j in range(3):
            m[j][k[j]] += n
            p[j][k[:j] + k[j + 1:]] += n
    empty = []
    for k in itertools.product(*[sorted(c) for c in m]):
        if hist[k]:
            continue
        pairs = [p[j][k[:j] + k[j + 1:]] for j in range(3)]
        if min(pairs) < 1:
            continue
        score = len(obs) * math.prod(pairs) / math.prod((m[j][k[j]] for j in range(3)))
        empty.append((score, k, pairs))
    return sorted(empty, reverse=True)


def allocate(weights, n):
    counts = [n * w / sum(weights) for w in weights]
    out = [int(x) for x in counts]
    for i in sorted(range(len(out)), key=lambda j: counts[j] - out[j], reverse=True)[:n - sum(out)]:
        out[i] += 1
    return out


def pools(obs, k):
    near = [[], [], []]
    for x in obs:
        z = key(x)
        for j in range(3):
            if z[:j] + z[j + 1:] == k[:j] + k[j + 1:]:
                near[j].append(x)
    assert all(near)
    return near


def chain_model(obs):
    """관측된 조건 조합에서 시작해 열 단위로 생성한다. 참조 행이 12개 미만이면 조건을 줄인다."""
    counts = Counter(map(key, obs))
    stages = [((0, 1), (0,)), ((0, 1, 2), (0, 1), (0,)), ((2, 1), (2,)), ((0, 1, 2, 3, 5), (0, 1, 2, 3), (0, 1, 3), (0, 1)), ((0, 2, 5, 6), (2, 5, 6), (2, 6), (2,))]
    tables = [defaultdict(list) for _ in stages]

    def context(z, inds):
        return tuple((z[j] for j in inds))
    for x in obs:
        z = key(x) + x[4:6] + (x[3], x[7])
        for table, cols, label in zip(tables, stages, [x[0], x[4:6], x[3], x[7], x[6]]):
            for inds in cols:
                table[inds, context(z, inds)].append(label)

    def generate(n, r):
        rows = []
        for k in r.choices(list(counts), weights=list(counts.values()), k=n):

            def draw(stage, z):
                for inds in stages[stage]:
                    opts = tables[stage].get((inds, context(z, inds)), ())
                    if len(opts) >= 12:
                        return r.choice(opts)
                return r.choice(opts)
            age = draw(0, k)
            mr = draw(1, k)
            wc = draw(2, k)
            y = draw(3, k + mr + (wc,))
            hours = draw(4, k + mr + (wc, y))
            rows.append((age, k[1], k[2], wc) + mr + (hours, y))
        return rows
    return generate


def sample(obs, proposals, counts, mode, seed, pool, chain=None):
    r = random.Random(seed)
    rows = r.choices(obs, k=N - sum(counts))
    origin = ['observed_bootstrap'] * len(rows)
    if chain:
        rows = chain(N - sum(counts), random.Random(seed + 9000))
        origin = ['observed_chain'] * len(rows)
    rejected = 0
    for k, n in sorted(zip(proposals, counts)):
        groups = pool[k]
        for _ in range(n):
            age = r.choice(r.choice(groups[1:]))[0]

            def donor():
                return r.choice(r.choice(groups))
            for _ in range(200):
                if mode == 'joint':
                    rest = donor()[3:]
                else:
                    rest = tuple((donor()[j] for j in range(3, 8)))
                x = (age, k[1], k[2]) + rest
                if mode == 'independent' or okay(x):
                    break
                rejected += 1
            else:
                raise RuntimeError('Too many invalid samples')
            assert key(x) == k
            rows.append(x)
            origin.append('/'.join(k))
    order = list(range(N))
    r.shuffle(order)
    return ([rows[i] for i in order], [origin[i] for i in order], rejected)


def tv(a, b):
    na, nb = (sum(a.values()), sum(b.values()))
    if not na or not nb:
        return None
    return 0.5 * sum((abs(a[k] / na - b[k] / nb) for k in a.keys() | b.keys()))


def pairs(xs, idx):
    data = [grouping(x) for x in xs]
    return [Counter(zip(*(map(lambda z: z[i], data), map(lambda z: z[j], data)))) for i, j in itertools.combinations(idx, 2)]


def pairdist(a, b):
    return statistics.mean((tv(x, y) for x, y in zip(a, b)))


def auc(train, test):
    """라플라스 보정 범주형 나이브 베이즈. 동점은 0.5로 계산한다."""
    classes = [[], []]
    for x in train:
        classes[int(x[-1] == '>50K')].append(grouping(x)[:-1])
    cnt = [[Counter(z) for z in zip(*g)] for g in classes]
    dims = [len(a.keys() | b.keys()) + 1 for a, b in zip(*cnt)]

    def score(x):
        z = grouping(x)[:-1]

        def l(t):
            return math.log(len(classes[t])) + sum((math.log((cnt[t][j][a] + 1) / (len(classes[t]) + dims[j])) for j, a in enumerate(z)))
        return round(l(1) - l(0), 10)
    scores = [(score(x), int(x[-1] == '>50K'), key(x) in H) for x in test]

    def calc(rows):
        u = wins = pos = neg = 0
        for _, g in itertools.groupby(sorted(rows), key=lambda t: t[0]):
            labels = [z[1] for z in g]
            p = sum(labels)
            n = len(labels) - p
            wins += p * (neg + n / 2)
            pos += p
            neg += n
        return wins / (pos * neg)
    return (calc(scores), calc([z for z in scores if z[2]]))


def evaluate():
    tr, te = read()
    obs = [x for x in tr if key(x) not in H]
    hcounts = Counter(map(key, tr))
    target = Counter(map(key, te))
    rank = profile(obs)
    assert not any((key(x) in H for x in obs))
    hold = [x for x in te if key(x) in H]
    ref = pairs(te, range(8))
    inner = {k: pairs([x for x in hold if key(x) == k], range(3, 8)) for k in H}
    observed_set = set(obs)
    total = round(N * sum((hcounts[k] for k in H)) / len(tr))
    oracle = allocate([hcounts[k] for k in H], total)
    methods = [('observed_only', [], [], 'joint'), ('known_independent', H, oracle, 'independent'), ('known_hard_gate', H, oracle, 'hard'), ('known_joint', H, oracle, 'joint')]
    cards = rank[:3]
    chosen = [z[1] for z in cards]
    sizes = allocate([z[0] for z in cards], total)
    methods.extend([('stats_top3', chosen, sizes, 'joint'), ('chain_only', [], [], 'joint'), ('chain_stats', chosen, sizes, 'joint')])
    gen = chain_model(obs)
    cache = {k: pools(obs, k) for k in set((k for _, ks, _, _ in methods for k in ks))}
    metrics = []
    details = []
    for name, ks, counts, mode in methods:
        print(name, ks, counts, flush=True)
        for seed in SEEDS:
            rows, source, rejected = sample(obs, ks, counts, mode, seed, cache, gen if name.startswith('chain_') else None)
            assert len(rows) == len(source) == N
            if seed == SEEDS[0] and name == 'chain_stats':
                export(name + '.csv', [dict(zip(COLS, x)) for x in rows])
                export(name + '_origin.csv', [dict(row_number=i + 1, component=z) for i, z in enumerate(source)])
            synth = Counter(map(key, rows))
            hidden = [x for x in rows if key(x) in H]
            added = [x for x, z in zip(rows, source) if not z.startswith('observed_')]
            full_auc, hidden_auc = auc(rows, te)
            ds = []
            for k in H:
                ss = [x for x in hidden if key(x) == k]
                tt = [x for x in hold if key(x) == k]
                d = pairdist(pairs(ss, range(3, 8)), inner[k]) if ss else None
                if ss:
                    ds.append(d)
                details.append(dict(
                    method=name,
                    seed=seed,
                    group='/'.join(k),
                    train_n=hcounts[k],
                    test_n=len(tt),
                    synthetic_n=len(ss),
                    pair_tvd=d,
                    test_high_income=sum((x[-1] == '>50K' for x in tt)) / len(tt),
                    synth_high_income=sum((x[-1] == '>50K' for x in ss)) / len(ss) if ss else None
                ))
            metrics.append(dict(
                method=name,
                seed=seed,
                hits=sum((synth[k] > 0 for k in H)),
                hidden_n=len(hidden),
                group_mass_l1_pp=100 * sum((abs(synth[k] / N - target[k] / len(te)) for k in H)),
                full_pair_tvd=pairdist(pairs(rows, range(8)), ref),
                hidden_pair_tvd=statistics.mean(ds) if len(ds) == len(H) else None,
                invalid_added_pct=100 * sum((not okay(x) for x in added)) / len(added) if added else None,
                rejected=rejected,
                observed_match_pct=100 * sum((x in observed_set for x in rows)) / N,
                auc_full=full_auc,
                auc_hidden=hidden_auc
            ))
    export('runs.csv', metrics)
    export('groups.csv', details)
    summary = []
    for name, _, _, _ in methods:
        row = dict(method=name)
        for j in list(metrics[0])[2:]:
            v = [m[j] for m in metrics if m['method'] == name and m[j] is not None]
            for label, f in [('mean', statistics.mean), ('sd', statistics.stdev)]:
                row[j + '_' + label] = round(f(v), 6) if v else None
        summary.append(row)
    export('metrics.csv', summary)
    print('test:', len(te), len(hold), 'train:', len(tr), 'visible:', len(obs))
    for row in summary:
        print({k: v for k, v in row.items() if not k.endswith('_sd')})
if __name__ == '__main__':
    evaluate()
