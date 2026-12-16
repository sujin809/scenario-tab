from adult.type3 import *


def generate():
    tr = train[train.age <= 67]
    models = [build(tr, 67, g) for g in groups]
    rows = []
    for seed in seeds:
        a, b = [pd.read_csv(out / f"tables/T{i}_{seed}.csv") for i in (1, 2)]
        assert (
            not forbidden(a).any()
            and forbidden(b).all()
            and a.age.max() <= 67
            and b.age.max() <= 67
        )
        d = pd.concat(
            [m("trend", seed + i * 100, 5000) for i, m in enumerate(models)]
        ).sample(frac=1, random_state=seed)
        d.to_csv(out / f"tables/Trend_{seed}.csv", index=False)
        mixed = pd.concat(
            [a.sample(9800, random_state=seed)]
            + [
                b[mask(b, c)].sample(n, random_state=seed)
                for c, n in zip(cards, [34, 33, 33])
            ]
            + [d[d.relationship == g].sample(50, random_state=seed) for g in groups]
        ).sample(frac=1, random_state=seed)
        assert (
            not forbidden(d).any()
            and d.age.between(68, 75).all()
            and not violations(pd.concat([a, b, d]), meta["rules"]).any()
        )
        assert (
            len(mixed) == 10000
            and forbidden(mixed).sum() == 100
            and (mixed.age > 67).sum() == 100
        )
        mixed.to_csv(out / f"tables/Combined_{seed}.csv", index=False)
        for g, m in zip(groups, models):
            ref = train[
                train.age.between(68, 75) & train.relationship.eq(g) & ~forbidden(train)
            ]
            for kind in ["boundary", "trend"]:
                x = m(kind, seed + groups.index(g) * 100, 5000)
                rows.append(
                    dict(
                        group=g,
                        method=kind,
                        seed=seed,
                        real_n=len(ref),
                        real_hours=profile(ref)["mean_weekly_hours"],
                        real_short=profile(ref)["short_pct"],
                        real_income=profile(ref)["high_income_pct"],
                        **metrics(x, ref, tr),
                    )
                )
    df = pd.DataFrame(rows)
    df.to_csv(out / "confirmation.csv", index=False)
    print(
        df.groupby(["group", "method"]).mean(numeric_only=True).T.round(4).to_string()
    )


if __name__ == "__main__":
    generate()
