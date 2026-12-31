"""Training-only candidate selection. Order is a property of a question."""
from collections import Counter
from itertools import combinations, permutations
import random

ARMS = ("coverage", "statistics", "combined", "semantic")
SPECIAL = {
    "fd": "functional",
    "le": "arithmetic",
    "sum": "arithmetic",
    "missing_implies": "logical",
    "raw": "dependency",
    "missing": "dependency",
    "shape": "shape",
    "interaction": "contextual",
}


def candidates(schema, m, inventory):
    # Conservative shared eligibility screen; no forced rule on an arbitrary pair.
    out = []

    def add(k, cols):
        if (k, cols) not in out:
            out.append((k, cols))

    for r in inventory["rules"]:
        cols = r["cols"]
        k = r["kind"]
        if not (
            2 <= len(cols) <= 3
            and len(set(cols)) == len(cols)
            and set(cols) <= schema.keys()
        ):
            continue
        a, b = cols[:2]
        if k == "fd" and all(m[a][x]["repeat"] for x in cols[1:]):
            add(k, cols)
        if (
            k in ("le", "sum")
            and len(cols) == (2 if k == "le" else 3)
            and all(schema[x]["type"] == "numeric" for x in cols)
        ):
            add(k, cols)
        if k == "missing_implies" and len(cols) == 2 and schema[b]["missing"] >= 50:
            add(k, cols)
    for a, b in permutations(schema, 2):
        z = m[a][b]
        if not z["violations"] and z["repeat"] and schema[a]["distinct"] > 1:
            add("fd", [a, b])
        if (
            schema[b]["missing"] >= 50
            and schema[a]["missing"] >= schema[b]["missing"]
            and z["missing_dep"] > 0
        ):
            add("missing_implies", [a, b])
    return out


class Planner:
    def __init__(self, schema, m, inventory, seed, arm):
        self.schema, self.m, self.inventory = schema, m, inventory
        self.rng = random.Random(seed)
        self.arm = arm
        self.constraints = candidates(schema, m, inventory)
        self.log = []
        self.pending = []
        self.seen = set()
        self.exposure: Counter[str] = Counter()
        self.pairs: Counter[tuple[str, ...]] = Counter()
        self.expansion: Counter[str] = Counter()
        self.count: Counter[str] = Counter()
        self.network: Counter[tuple[str, ...]] = Counter()
        self.alias = {}
        self.used = set()
        self.use_cov = arm != "statistics"
        self.use_stats = arm != "coverage"

    def pick(self, items, cov, stat):
        if self.use_cov:
            minimum = min(map(cov, items))
            items = [x for x in items if cov(x) == minimum]
        if self.use_stats:
            best = max(map(stat, items))
            items = [x for x in items if stat(x) == best]
        return self.rng.choice(items)

    def task(self, k, cols, mode, parents, options=None):
        return dict(
            role="C" if k in ("fd", "le", "sum", "missing_implies") else "D",
            kind=k,
            specialist=SPECIAL[k],
            cols=cols,
            mode=mode,
            parents=parents,
            options=options or [],
        )

    def constraint(self):
        def stat(item):
            k, (a, b, *etc) = item
            z = self.m[a][b]
            return {
                "fd": z["fd"] * z["repeat"],
                "le": z["le_rate"],
                "sum": 0,
                "missing_implies": z["missing_dep"],
            }[k]

        # Compare evidence only within a type.
        kinds = sorted(set(k for k, c in self.constraints))
        kind = min(kinds, key=lambda k: self.count[k])
        eligible = [p for p in self.constraints if p[0] == kind]
        item = self.pick(eligible, lambda p: sum(self.exposure[c] for c in p[1]), stat)
        self.constraints.remove(item)
        return self.task(item[0], item[1], "constraint", [])

    def score(self, cols, z):
        return sum(self.m[c][z]["dep"] for c in cols) / len(cols)

    def extensions(self, cols):
        return [
            z
            for z in self.schema
            if z not in cols
            and z not in self.alias
            and tuple(sorted([*cols, z])) not in self.seen
        ]

    def extend(self, cols, parents):
        pool = self.extensions(cols)
        if self.use_cov:
            low = min(self.expansion[z] for z in pool)
            pool = [z for z in pool if self.expansion[z] == low]
        semantic = (
            self.arm == "semantic" and self.count["semantic"] <= self.count["guided"]
        )
        if semantic:
            # Include novel alternatives even if every pair has weak empirical MI.
            related = [
                z
                for z in pool
                if any(z in g and set(cols) & set(g) for g in self.inventory["groups"])
            ]
            return self.task("interaction", cols, "semantic", parents, related or pool)
        z = self.pick(pool, lambda k: 0, lambda k: self.score(cols, k))
        return self.task("interaction", cols + [z], "guided", parents)

    def choose(self):
        if self.constraints and self.count["C"] <= self.count["D"]:
            return self.constraint()
        # Alternate new investigations with evidence-led expansion. Unconditional
        # triples remain eligible even when all low-order tests fail.
        self.pending = [
            q
            for q in self.pending
            if self.extensions(q["cols"]) and not set(q["cols"]) & self.alias.keys()
        ]
        if self.pending and self.count["expanded"] < self.count["new"]:
            r = self.pick(
                self.pending,
                lambda q: self.network[tuple(sorted(q["cols"]))],
                lambda q: abs(q["evidence"].get("train_contrast", 0)),
            )
            self.pending.remove(r)
            return self.extend(r["cols"], [r["step"]])
        nodes = [x for x in self.schema if x not in self.alias]
        if len(nodes) < 2:
            # No second independent column remains. Other views may still
            # need to be checked on the original columns.
            nodes = list(self.schema)
        base = [
            (a, b)
            for a, b in permutations(nodes, 2)
            if tuple(sorted((a, b))) not in self.used
        ]
        if not base:
            base = list(permutations(nodes, 2))
        if len(nodes) >= 3 and self.count["direct"] < self.count["pair"]:
            possible = [p for p in base if self.extensions(list(p))]
            if possible:
                a, b = self.pick(
                    possible, self.cover, lambda p: self.m[p[0]][p[1]]["dep"]
                )
                return self.extend([a, b], [])
        a, b = self.pick(base, self.cover, lambda p: self.m[p[0]][p[1]]["dep"])
        kinds = ["raw"]
        if self.schema[a]["type"] == "numeric":
            kinds.append("shape")
        if self.schema[b]["missing"] >= 50:
            kinds.append("missing")
        kind = min(kinds, key=lambda k: (self.count[k], kinds.index(k)))
        return self.task(kind, [a, b], "pair", [])

    def cover(self, p):
        a, b = p
        return self.exposure[a], self.pairs[tuple(sorted(p))], self.exposure[b]

    def record(self, r):
        cols = r["cols"]
        self.log.append(r)
        for k in [r["role"], r["kind"], r["mode"]]:
            self.count[k] += 1
        if r["role"] == "D":
            self.count["expanded" if r["parents"] else "new"] += 1
            if not r["parents"] and len(cols) == 3:
                self.count["direct"] += 1
            self.used.add(tuple(sorted(cols[:2])))
            if len(cols) > 2:
                self.seen.add(tuple(sorted(cols)))
                self.expansion[cols[-1]] += 1
                self.network[tuple(sorted(cols[:-1]))] += 1
        if not r["evidence"]["executed"]:
            return
        self.exposure.update(cols)
        self.pairs.update(combinations(sorted(cols), 2))
        if r["role"] == "C":
            a, b = cols[:2]
            if r["evidence"]["violations"] and len(cols) == 2:
                if r["kind"] == "fd":
                    viable = [
                        z
                        for z in self.extensions(cols)
                        if self.m[a][z]["repeat"] and self.m[a][z]["violations"]
                    ]
                    if viable:
                        z = self.pick(
                            viable,
                            lambda z: self.expansion[z],
                            lambda z: self.m[a][z]["fd"] * self.m[a][z]["repeat"],
                        )
                        self.constraints.append(("fd", [a, b, z]))
                # Investigate a new context, not a second test on the same two columns.
                self.pending.append(r)
            if (
                r["kind"] == "fd"
                and len(cols) == 2
                and r["evidence"]["signal"]
                and not self.m[b][a]["violations"]
                and b not in self.alias
            ):
                self.alias[a] = b
                self.constraints = [
                    (k, c)
                    for k, c in self.constraints
                    if not (k == "fd" and c == [b, a])
                ]
        elif r["evidence"]["signal"] and len(cols) < 4:
            self.pending.append(r)

    def memory(self, task):
        return [
            dict(step=r["step"], kind=r["kind"], cols=r["cols"], evidence=r["evidence"])
            for r in self.log
            if r["step"] in task["parents"]
            or (r["role"] != task["role"] and set(r["cols"]) & set(task["cols"]))
        ]
