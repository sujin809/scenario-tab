"""Replay direct chat-model output for Credit r1_S11. No API or row sampling."""
import argparse
from pathlib import Path
import pandas as pd
import run
from targets import Feedback

UID = "r1_S11"
SIZES = (34, 34, 32)


def paired(raw):
    """Lossless formatting only, for the existing two-array validator."""
    if len(raw) != 24:
        raise ValueError(f"Expected 24 fields, got {len(raw)}")
    data, suffix = raw.copy(), []
    for j in range(6, 22, 3):
        hi, lo = divmod(abs(raw[j]), 100)
        data[j] = -hi if raw[j] < 0 else hi
        suffix.append(lo)
    if run.precision.unpack(data + suffix) != raw:
        raise ValueError("Bill not representable by the two-array codec")
    return [data, suffix]


def replay(folder):
    ref = run.references("default")[UID]
    card = run.read(run.O / "default" / f"{UID}.json")
    feedback = Feedback("default", ref, card)
    rows, trace, audit = [], [], []
    for i, n in enumerate(SIZES, 1):
        plan = feedback.plan(pd.DataFrame(rows, columns=ref.columns), n)
        file = folder / f"batch{i}.txt"
        print("Batch", i, "targets", [p["next_batch"] for p in plan])
        if not file.exists():
            return
        lines = file.read_text().strip().splitlines()
        assert len(lines) == n, (file, len(lines))
        for j, line in enumerate(lines, 1):
            raw = list(map(int, line.split()))
            reason, decoded = run.validate("default", UID, paired(raw))
            if reason != "accepted":
                raise ValueError((file, j, reason))
            rows.append(decoded)
            trace.append(dict(uid=UID, source="chat_assistant_direct", batch=i, line=j))
        x = pd.DataFrame(rows, columns=ref.columns)
        actual = [part.counts(x.tail(n)).tolist() for part in feedback.tables]
        print("Actual", actual)
        audit.append(dict(batch=i, n=n, plan=plan, actual=actual))
        print("Cumulative counts", {k:x[k].value_counts().to_dict() for k in
              ["SEX","EDUCATION","MARRIAGE","PAY_6","PAY_5","PAY_4","PAY_3"]})
        print("Zero counts", x.eq(0).sum().loc[lambda s:s>0].to_dict())
        print("Median",x.median(numeric_only=True).to_dict())
    assert len(x) == 100 and not x.duplicated().any() and not x.isna().any().any()
    run.save(folder / "accepted.csv", x)
    run.save(folder / "trace.csv", pd.DataFrame(trace))
    run.save(folder / "feedback.json", audit)
    return ref, x, feedback


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    result = replay(args.folder)
