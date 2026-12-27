"""Recompute group coverage from the saved Credit aggregates without rows or model calls."""

import argparse
import csv
from math import isclose
from pathlib import Path
from statistics import mean


SAVED = Path(__file__).resolve().parent / "replay" / "results"
PROPOSALS = ("p1", "p2", "p3", "p4", "p5")
METHODS = ("type1", "fixed", "blend", *PROPOSALS)


def keyed(path, *columns):
    records = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            key = tuple(row[name] for name in columns)
            if key in records:
                raise ValueError(f"{path.name} 중복 항목 {key}")
            records[key] = row
    return records


def verify(folder):
    splits = keyed(folder / "split.csv", "group")
    draws = keyed(folder / "coverage.csv", "group", "arm", "seed")
    summary = keyed(folder / "comparison.csv", "group", "arm")
    groups = [g for g, in splits]
    seeds = ("101", "202", "303")
    if len(groups) != 5 or sum(int(s["held"]) for s in splits.values()) != 30_000:
        raise ValueError("다섯 평가 집단의 인원을 확인하세요.")
    expected = {(g, arm, seed) for g in groups for arm in METHODS for seed in seeds}
    if draws.keys() != expected or len(summary) != 50:
        raise ValueError("반복별 커버리지 또는 비교표의 항목 수가 다릅니다.")

    rates = {}
    for (group,), split in splits.items():
        held = int(split["held"])
        if held <= 0 or int(split["training"]) + held != 30_000 or int(split["overlap"]):
            raise ValueError(f"분할 오류 {group}")
        for method in METHODS:
            runs = [draws[group, method, seed] for seed in seeds]
            for row in runs:
                if int(row["held"]) != held or not 0 <= int(row["covered"]) <= held:
                    raise ValueError(f"커버 인원 오류 {group}, {method}")
            rate = mean(int(r["covered"]) for r in runs) / held
            if not isclose(rate, float(summary[group, method]["fraction"]), abs_tol=1e-12):
                raise ValueError(f"비교표와 반복별 결과가 다릅니다. {group}, {method}")
            rates[group, method] = rate

    best = {g: max(rates[g, p] for p in PROPOSALS) for g in groups}
    print(f"평가 집단 {len(groups)}개, 반복별 합성표 {len(draws)}개, 학습·평가 중복 0명")
    for method, label in [("type1", "기존 집단 재현"), ("fixed", "고정 가설"),
                          ("p1", "GPT 사전 1순위"), ("blend", "다섯 제안 혼합")]:
        print(f"{label}  {mean(rates[g, method] for g in groups):.1%}")
    print(f"평가 후 선택한 제안  {mean(best.values()):.1%}")
    matches = sum(rates[g, "p1"] == best[g] for g in groups)
    print(f"사전 1순위가 가장 넓게 커버한 집단  {matches}/{len(groups)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=SAVED, help="검증할 집계 CSV 디렉터리")
    verify(parser.parse_args().results)
