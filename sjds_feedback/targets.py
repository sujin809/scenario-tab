"""Joint batch targets fit only on the training rows assigned to one Type 1 card."""

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.metrics import normalized_mutual_info_score


@dataclass
class Partition:
    """Mutually exclusive bins, defined on decoded rows and frozen across batches."""

    labels: list[str]
    classify: Callable[[pd.DataFrame], pd.Series]

    def counts(self, frame):
        codes = self.classify(frame).to_numpy(dtype=int)
        counts = np.bincount(codes, minlength=len(self.labels))
        if len(counts) != len(self.labels) or counts.sum() != len(frame):
            raise ValueError("Invalid partition")
        return counts

    def cross(self, event, positive):
        labels = [f"{key} | {event}={value}" for key in self.labels for value in (0, 1)]
        return Partition(labels, lambda z: 2 * self.classify(z) + positive(z).astype(int))


def binary(description, test):
    return Partition([f"NOT ({description})", description], lambda z: test(z).astype(int))


def parent_split(train, payload, target):
    """Pick one informative DAG parent, with at least 20 training rows on each side."""
    best = Partition(["all"], lambda z: pd.Series(0, index=z.index))
    best_score = 0.0
    for col in payload["parents"][target]:
        values = train[col]
        if values.dtype == object:
            level = values.mode().iat[0]
            split = binary(f"{col} is {level}", lambda z, c=col, v=level: z[c].eq(v))
        else:
            cut = float(values.median())
            split = binary(f"{col} > {cut}", lambda z, c=col, v=cut: z[c].gt(v))
        if split.counts(train).min() < 20:
            continue
        score = normalized_mutual_info_score(split.classify(train), train[target])
        if score > best_score:
            best, best_score = split, score
    return best


def history(frame):
    columns = ["PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
    return frame[columns].apply(lambda col: col.str.contains("delay")).sum(axis=1).clip(upper=2)


def bill_payment(month):
    """The payment posted in the following month can settle this month's bill."""
    bill, payment = f"BILL_AMT{month}", f"PAY_AMT{month - 1}"
    return Partition(
        [f"{bill} <= 0", f"{bill} > 0 and {payment} != {bill}",
         f"{bill} > 0 and {payment} == {bill}"],
        lambda z: z[bill].gt(0).astype(int) * (1 + z[payment].eq(z[bill]).astype(int)),
    )


def partitions(name, train, payload):
    target = payload["order"][-1]
    if name == "default":
        group = Partition(["past delays 0", "past delays 1", "past delays 2+"], history)
        if group.counts(train).min() < 20:
            group = binary("past delays >= 1", lambda z: history(z).ge(1))
            if group.counts(train).min() < 20:
                group = parent_split(train, payload, target)
        secondary = [
            binary("PAY_2 >= 1", lambda z: z.PAY_2.str.contains("delay")).cross(
                "I(PAY_0 >= 1)", lambda z: z.PAY_0.str.contains("delay")),
            bill_payment(2),
            binary("PAY_0 == 0", lambda z: z.PAY_0.eq("revolving credit (minimum paid)")).cross(
                "I(BILL_AMT1 / LIMIT_BAL >= 0.5)", lambda z: z.BILL_AMT1.ge(0.5 * z.LIMIT_BAL)),
            *(bill_payment(m) for m in range(3, 7)),
            binary("AGE > 30", lambda z: z.AGE.gt(30)).cross(
                "I(LIMIT_BAL > 200000)", lambda z: z.LIMIT_BAL.gt(200000)),
        ]
    else:
        group = parent_split(train, payload, target)
        if name == "adult":
            secondary = [
                binary("age >= 40", lambda z: z.age.ge(40)).cross(
                    "I(hours-per-week > 40)", lambda z: z["hours-per-week"].gt(40)),
                binary("workclass is Private", lambda z: z.workclass.eq("Private")).cross(
                    "I(hours-per-week == 40)", lambda z: z["hours-per-week"].eq(40)),
            ]
        else:
            pages = int(train.ProductRelated.median())
            seconds = float(train.ProductRelated_Duration.median())
            secondary = [
                binary(f"ProductRelated > {pages}", lambda z: z.ProductRelated.gt(pages)).cross(
                    f"I(ProductRelated_Duration > {seconds})", lambda z: z.ProductRelated_Duration.gt(seconds)),
                binary("PageValues > 0", lambda z: z.PageValues.gt(0)).cross(
                    "I(ExitRates > 0.05)", lambda z: z.ExitRates.gt(0.05)),
            ]
    positive = payload["category_codes"][target]["1"]
    primary = group.cross(target, lambda z: z[target].eq(positive))
    return [primary, *secondary]


def apportion(deficits, batch):
    """Project nonnegative deficits onto an integer batch with largest remainders."""
    shares = batch * deficits / deficits.sum()
    counts = np.floor(shares).astype(int)
    missing = batch - counts.sum()
    order = np.argsort(counts - shares, kind="stable")
    counts[order[:missing]] += 1
    return counts


class Feedback:
    def __init__(self, name, train, payload):
        order = payload["order"]
        if set(order) != set(train.columns) or len(order) != len(train.columns):
            raise ValueError("Unexpected training schema")
        for i, child in enumerate(order):
            if not set(payload["parents"][child]).issubset(order[:i]):
                raise ValueError(f"Invalid DAG order at {child}")
        self.tables = partitions(name, train, payload)
        self.probs = [part.counts(train) / len(train) for part in self.tables]

    def plan(self, accepted, batch):
        results = []
        n = len(accepted)
        for part, probs in zip(self.tables, self.probs):
            actual = part.counts(accepted) if n else np.zeros(len(probs), dtype=int)
            # Limit the correction to 1/4 of a batch before clipping and rounding.
            error = n * probs - actual
            missing_mass = np.maximum(error, 0).sum()
            gain = min(1.0, batch / (4 * missing_mass)) if missing_mass else 1.0
            deficits = np.maximum(batch * probs + gain * error, 0)
            next_counts = apportion(deficits, batch) if batch else np.zeros_like(actual)
            results.append({
                "bins": part.labels,
                "training_share": probs.round(6).tolist(),
                "accepted": actual.tolist(),
                "next_batch": next_counts.tolist(),
                "tvd": round(float(np.abs(probs - actual / n).sum() / 2), 6) if n else None,
            })
        return results
