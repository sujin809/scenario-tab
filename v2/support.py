from v2.setup_data import *
import itertools as it

rows = []
for d in ["adult", "default"]:
    m, t, e, h, c, b, o = setup(d)
    cfg = json.load(open(o / "design.json"))
    for i, card in enumerate(cfg["type2"]):

        def count(df, keys):
            return int(
                (df[list(keys)] == pd.Series({k: card[k] for k in keys}))
                .all(axis=1)
                .sum()
            )

        n = count(t, card)
        assert n == 0
        rows.append(
            dict(
                dataset=d,
                scenario=i + 1,
                condition=json.dumps(card),
                single_min=min(count(t, [k]) for k in card),
                pair_min=min(count(t, k) for k in it.combinations(card, 2)),
                train=n,
                test=count(e, card),
            )
        )
pd.DataFrame(rows).to_csv("v2/Type2_support.csv", index=False)
print(pd.DataFrame(rows).drop(columns="condition"))
