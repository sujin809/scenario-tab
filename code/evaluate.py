"""Audit the published Adult samples and calculate SJDE Step 11 trend errors."""
import csv
from math import isclose, isfinite
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "result" / "1214"
BANDS = ("61-65", "66-70", "71-75")
COLUMNS = ("age workclass education marital-status occupation relationship race sex "
           "capital-gain capital-loss hours-per-week native-country income").split()


def read(name):
    with (RESULTS / name).open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def husband(row):
    return 42 <= int(row["age"]) <= 45 and row["relationship"] == "Husband"


def wife(row):
    return (34 <= int(row["age"]) <= 45 and row["relationship"] == "Wife"
            and row["marital-status"] == "Married-civ-spouse")


def audit():
    conditions = {
        "Reference_1000.csv": husband, "Reference_482.csv": husband,
        "Scenario_10pct.csv": husband, "Sonnet_hide_9.csv": husband,
        "Sonnet_hide_5.csv": wife,
        "Age_61_75.csv": lambda row: 61 <= int(row["age"]) <= 75,
    }
    for record in read("check.csv"):
        name = record["table"]
        matches = conditions.pop(name)
        rows = list(read(name))
        if len(rows) != 10000 or len(rows) != int(record["n"]):
            raise ValueError(f"{name}: unexpected size")
        if any(list(row) != COLUMNS or not all(row.values()) for row in rows):
            raise ValueError(f"{name}: invalid schema or missing cell")
        group = [row for row in rows if matches(row)]
        if not group or len(group) != int(record["target_n"]):
            raise ValueError(f"{name}: unexpected target count")
        income = mean(row["income"] == ">50K" for row in group)
        if not isclose(income, float(record["high_income_target"])):
            raise ValueError(f"{name}: income share mismatch")
        print(f"{name}: {len(group)}/{len(rows)}, >50K in group {income:.2%}")
    if conditions:
        raise ValueError(f"Missing sample records: {list(conditions)}")


def trend_errors():
    """Each age band has equal weight within one seed. Empty bands are undefined."""
    by_run = {}
    for row in read("age_runs.csv"):
        method, band = row["method"], row["group"]
        if method == "no_tail" or band not in BANDS:
            continue
        key = method, int(row["seed"])
        errors = by_run.setdefault(key, {})
        if band in errors or min(int(row["actual_n"]), int(row["test_n"])) <= 0:
            raise ValueError(f"Invalid band: {key}, {band}")
        error = abs(float(row["synthetic_hours"]) - float(row["actual_hours"]))
        if not isfinite(error):
            raise ValueError(f"Missing hours: {key}, {band}")
        errors[band] = error
    results = []
    for method in ("uniform", "decay"):
        scores = []
        for seed in range(1214, 1219):
            errors = by_run[method, seed]
            score = mean(errors[b] for b in BANDS)
            scores.append(score)
            results.append([method, seed, *(f"{errors[b]:.6f}" for b in BANDS),
                            f"{score:.6f}"])
        print(f"{method}: E_trend = {mean(scores):.2f} h/week (SD {stdev(scores):.2f})")
    return results


if __name__ == "__main__":
    audit()
    data = trend_errors()
    path = ROOT / "work" / "1214" / "trend_errors.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow(["method", "seed", *("abs_error_" + b for b in BANDS), "E_trend"])
        writer.writerows(data)
