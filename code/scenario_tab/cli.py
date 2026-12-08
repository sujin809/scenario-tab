"""명령행 진입점."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import eval_f1, eval_synth, prep
from .cards import empty_regions, judge, load_cards, split_cards
from .decoder import Decoder, sample_target, target_shares
from .encoder import Encoder, describe_scenarios, select_encoder


def write_json(obj, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)
    print("저장:", path)


def write_csv(df, path):
    df.to_csv(path, index=False)
    print("저장:", path)


def cmd_prepare(args):
    schema, X, X_test = prep.prepare(args.raw, args.work)
    print(f"train {len(X):,}행 / test {len(X_test):,}행 / 컬럼 {schema.d}개")


def cmd_scenarios(args):
    t = prep.load(args.work)
    write_json(describe_scenarios(t.schema, Encoder(t.schema).fit(t.X), t.X), args.out / "scenarios.json")
    write_json(empty_regions(t.schema, t.X), args.out / "empty_regions.json")


def cmd_select_encoder(args):
    t = prep.load(args.work)
    df = pd.DataFrame(select_encoder(t.schema, t.X)).round(4)
    print(df.to_string(index=False))
    write_csv(df, args.out / "encoder_selection.csv")


def cmd_judge(args):
    t = prep.load(args.work)
    result = judge(t.schema, load_cards(args.cards), t.X)
    print(pd.DataFrame(result).to_string(index=False))
    write_json(result, args.out / "judge.json")


def cmd_generate(args):
    t = prep.load(args.work)
    rng = np.random.default_rng(args.seed)
    new, cut = split_cards(t.schema, load_cards(args.cards), t.X)
    if args.pi_new > 0 and not new:
        raise SystemExit("새 영역으로 판정된 카드가 없습니다. --pi-new 0으로 실행하거나 카드를 추가하세요.")
    dec = Decoder(t.schema, t.X, Encoder(t.schema).fit(t.X), cut, args.obs_model)
    shares = target_shares(dec.share, new, args.pi_new, args.alpha)
    X, label, _ = sample_target(dec, new, shares, args.n or len(t.X), rng)
    df = prep.to_raw_values(t.schema, X, t.raw, rng)
    df["scenario"] = label
    print(df.scenario.value_counts(normalize=True).round(4).to_string())
    write_csv(df, args.out / "synthetic_adult.csv")


def cmd_eval_synth(args):
    t = prep.load(args.work)
    summary, by_card = eval_synth.run(t, Encoder(t.schema).fit(t.X), load_cards(args.cards), args.obs_model)
    print(summary.to_string(index=False))
    write_csv(summary, args.out / f"synth_{args.obs_model}_tree.csv")
    if args.obs_model == "global":
        write_csv(by_card, args.out / "synth_new_scenarios.csv")


def cmd_eval_f1(args):
    info, raw = eval_f1.run(prep.load(args.work), load_cards(args.cards))
    summary = eval_f1.summarize(raw)
    print(summary.to_string(index=False))
    write_json(info, args.out / "f1_hidden_scenarios.json")
    write_csv(raw, args.out / "f1_raw.csv")
    write_csv(summary, args.out / "f1_summary.csv")


def main():
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--work", type=Path, default=Path("work"), help="전처리 결과 폴더")
    common.add_argument("--out", type=Path, default=Path("result"), help="결과 폴더")
    common.add_argument("--cards", type=Path, default=Path("data/adult/scenario_cards.json"))
    obs = argparse.ArgumentParser(add_help=False)
    obs.add_argument("--obs-model", choices=["global", "scenario"], default="global",
                     help="원본 시나리오의 나머지 컬럼을 채우는 모형: 전체 tree 1개 / 시나리오별 tree")

    parser = argparse.ArgumentParser(prog="scenario-tab", description="Scenario Guided Distribution Correction")
    sub = parser.add_subparsers(required=True, metavar="command")

    def add(name, func, text, parents=()):
        p = sub.add_parser(name, help=text, parents=[common, *parents])
        p.set_defaults(func=func)
        return p

    add("prepare", cmd_prepare, "구간화, train/test 분할").add_argument(
        "--raw", type=Path, default=Path("data/adult/adult-all.csv"))
    add("scenarios", cmd_scenarios, "인코더로 원본 시나리오와 빈 영역 목록 만들기")
    add("select-encoder", cmd_select_encoder, "군집 수와 축소 강도 비교")
    add("judge", cmd_judge, "시나리오 카드를 원본 행 수로 판정")
    g = add("generate", cmd_generate, "P_target에서 합성 테이블 뽑기", [obs])
    g.add_argument("--pi-new", type=float, default=0.1, help="새 시나리오 전체의 몫")
    g.add_argument("--alpha", choices=["llm", "uniform"], default="llm", help="새 시나리오끼리 나누는 방법")
    g.add_argument("--n", type=int, help="행 수 (기본: train과 같음)")
    g.add_argument("--seed", type=int, default=0)
    add("eval-synth", cmd_eval_synth, "원본 보존(F3)과 비중 준수(F4) 평가", [obs])
    add("eval-f1", cmd_eval_f1, "숨긴 시나리오 복원, 디코더 비교 (F1 비교 2)")

    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    args.func(args)
