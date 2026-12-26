"""Same-card descriptive diagnostics and evaluation on untouched Credit test rows."""
import argparse
from pathlib import Path
import pandas as pd
import numpy as np
from pilot import UID
import run
from targets import Feedback
from sjds.common import Discretizer, column_types
from sjds.evaluate import pair_tvd, c2st, tstr, exact_copy_rate


def compare(root):
    cr = run.cr
    train = run.references("default")[UID]
    labels = np.column_stack([cr.match(cr.e, cr.plans[u]["conditions"]) for u in cr.t1])
    assert labels.any(axis=1).all()
    test = cr.e[np.array(cr.t1)[labels.argmax(axis=1)] == UID]
    previous = pd.read_csv(cr.O / "T1.csv")
    previous = previous[pd.read_csv(cr.O / "T1_trace.csv").uid == UID]
    assert len(previous) == 929
    fb = Feedback("default", train, run.read(run.O / "default" / f"{UID}.json"))
    disc = Discretizer(cr.t, column_types(cr.t))
    z = disc(test)
    candidates = {"previous_first100": previous.head(100)}
    for key, folder in [("assistant_direct", root / "assistant_100"),
                        ("gpt_4.1_mini", root / "api_100" / "credit" / UID)]:
        if (folder / "accepted.csv").exists():
            frame = pd.read_csv(folder / "accepted.csv")
            trace = pd.read_csv(folder / "trace.csv")
            assert len(frame) == len(trace) and trace.uid.eq(UID).all()
            assert not frame.isna().any().any() and set(frame) == set(train)
            candidates[key] = frame
    data = {"train":train, "heldout":test, **candidates}
    rows = []
    for key, x in data.items():
        x = x[list(cr.t)]
        hist = fb.tables[0].counts(x)
        bills = x.filter(regex="^BILL_AMT").to_numpy()
        targets = fb.plan(x, 0)
        stats = dict(source=key, n=len(x), **dict(zip(["none_0","none_1","one_0","one_1","multi_0","multi_1"], hist)),
                     late=hist[2:].sum()/len(x), positive=x.default.eq("yes").mean(),
                     history_label_tvd_train=targets[0]["tvd"],
                     bill2_positive_equal=targets[2]["accepted"][2]/len(x),
                     ending00=np.mean(bills[bills>0]%100==0), duplicates=x.duplicated().sum())
        if key in candidates:
            xs = disc(x)
            stats["exact_train"] = exact_copy_rate(x, cr.t)
            stats["pair_tvd_test"] = pair_tvd(xs,z,list(cr.t))
            stats["c2st_test"] = c2st(xs, z.sample(len(x),random_state=1214)) if len(x)>=10 else np.nan
            if x.default.nunique() == 2:
                stats["tstr_auc_test"], stats["tstr_f1_test"] = tstr(xs,z,"default","yes")
        rows.append(stats)
    result = pd.DataFrame(rows)
    print(result.to_string(index=False))
    run.save(root / "pilot_comparison.csv", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    compare(parser.parse_args().root)
