"""Run from the private LLMTab/sjds_v3 folder with the handoff environment."""

import argparse
from collections import Counter
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import requests

from targets import Feedback

if not Path("v4/precision/run.py").is_file():
    raise SystemExit("Run this script from LLMTab/sjds_v3 in the SJDS handoff.")
sys.path.insert(0, str(Path.cwd()))
from v4.precision import run as precision
from v4.precision.ask import O, instructions, read, system
from v4.precision.data import cr, decode, ds, info, quota, valid


def references(name):
    train = ds[name].t
    if name == "default":
        masks = [cr.match(train, cr.plans[u]["conditions"]) for u in cr.t1]
        matches = np.column_stack(masks)
        if not matches.any(axis=1).all():
            raise ValueError("Unmatched Credit training rows")
        labels = np.array(cr.t1)[matches.argmax(axis=1)]
    else:
        labels = ds[name].labels(train, info[name][-1])
    if set(labels) != set(quota[name]):
        raise ValueError("Training cards and archived quotas disagree")
    return {u: train[labels == u] for u in quota[name]}


def request(name, card, plan, batch):
    guidance = (
        "The first table gives your primary joint targets. Each table describes the SAME "
        "batch. Each next_batch vector lists desired row counts aligned with bins. "
        "I(expression) is 1 when true. Match next_batch, which corrects earlier drift, "
        "even when it differs from training_share. Other tables are soft guides. "
        "Required scenario constraints, exclusions and schema take precedence. "
        "Choose every actual value, including each label, yourself."
    )
    rules = system.replace("Match label prevalence across batch", "Follow the primary joint batch counts")
    if name == "default":
        rules = rules.replace("[[numbers],...]", "[[[24 integers],[6 integers]],...]")
        rules = rules.replace("flat arrays", "paired arrays")
        guidance += (
            " Past delays count strictly positive status codes among PAY_2 through PAY_6. "
            "Before writing rows, reserve places for the nonzero primary cells including "
            "rare delays and defaults. Count months, not the sum of delay codes. "
            "Work through BILL_AMT6 to BILL_AMT2 and the next month's payment. "
            "For an equality use the entire decoded bill including both final digits. "
            "These are overlapping targets for the same people, not extra rows. "
            "Each row must be [[24 integer fields],[6 suffixes]]. Apply all amount "
            "comparisons to the decoded NT dollar amounts."
        )
    prompt = {"scenario": card, "rows_to_generate": batch, "joint_targets": plan,
              "instructions": instructions[name] + " " + guidance}
    return {"model": "openai/gpt-4.1-mini", "temperature": 0.9, "max_tokens": 125 * batch + 550,
            "response_format": {"type": "json_object"},
            "messages": [{"role": "system", "content": rules},
                         {"role": "user", "content": json.dumps(prompt, separators=(",", ":"), allow_nan=False)}]}


def validate(name, uid, raw):
    if name == "default":
        if not (isinstance(raw, list) and len(raw) == 2 and
                all(isinstance(v, list) for v in raw) and
                len(raw[0]) == 24 and len(raw[1]) == 6 and
                all(type(v) is int for v in raw[0] + raw[1]) and
                all(0 <= v <= 99 for v in raw[1])):
            return "format", None
        raw = precision.unpack(raw[0] + raw[1])
    try:
        reason = valid(name, uid, raw)
    except (TypeError, ValueError, OverflowError):
        return "schema", None
    return reason, decode(name, raw) if reason == "accepted" else None


def save(path, data):
    tmp = path.with_suffix(".tmp")
    if isinstance(data, pd.DataFrame):
        data.to_csv(tmp, index=False)
    else:
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False))
    tmp.replace(path)


def archived(name, uid):
    """Historical data are for offline diagnostics only. Never count them as new rows."""
    rows = []
    for path in sorted(precision.D.glob(f"{name}--{uid}--*.json")):
        if name == "default" and int(path.stem.split("--")[-1]) < 3:
            continue
        _, _, accepted = precision.parse(path)
        rows.extend(decode(name, r) for r, _, _ in accepted)
    return rows[:quota[name][uid]]


def generate(body):
    token = os.environ["OPENROUTER_API_KEY"]
    response = requests.post("https://openrouter.ai/api/v1/chat/completions",
                             json=body, headers={"Authorization": "Bearer " + token},
                             timeout=180, allow_redirects=False)
    response.raise_for_status()
    result = response.json()
    if "gpt-4.1-mini" not in result["model"]:
        raise ValueError("Unexpected response model")
    cost = result["usage"]["cost"]
    if type(cost) not in (float, int) or not np.isfinite(cost) or cost < 0:
        raise ValueError("Missing or invalid API billing information")
    return {"content": result["choices"][0]["message"]["content"],
            "cost": cost, "id": result["id"]}


def consume(name, uid, record, limit, rows, trace, audit):
    try:
        candidates = json.loads(record["content"])["rows"]
        if not isinstance(candidates, list):
            raise ValueError
    except (TypeError, ValueError, KeyError):
        audit["bad_batch"] += 1
        return
    added = 0
    for i, raw in enumerate(candidates):
        reason, decoded = validate(name, uid, raw)
        if reason == "accepted":
            if added == limit:
                audit["surplus"] += 1
                continue
            rows.append(decoded)
            trace.append({"uid": uid, "response": record["id"], "index": i})
            added += 1
        audit[reason] += 1


def digest(body):
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()


def run_card(name, uid, train, folder, replay, calls, budget, pilot=False):
    card = read(O / name / f"{uid}.json")
    feedback = Feedback(name, train, card)
    target = 100 if pilot else quota[name][uid]
    rows = archived(name, uid) if replay else []
    trace, audit = [], Counter()
    path = folder / uid
    path.mkdir(exist_ok=True)
    files = sorted(path.glob("batch-*.json"))
    index = 0
    while True:
        batch = min(target - len(rows), 45 if name == "adult" else 34)
        accepted = pd.DataFrame(rows, columns=train.columns)
        plan = feedback.plan(accepted, batch)
        if not batch:
            break
        body = request(name, card, plan, batch)
        key = digest(body)
        if index < len(files):
            file = files[index]
            record = read(file)
            if file.name != f"batch-{index:05d}.json" or record["request_sha256"] != key:
                raise ValueError(f"Checkpoint mismatch at {file}. Use a separate output folder.")
        elif calls > 0 and budget > 0:
            record = generate(body)
            record["request_sha256"] = key
            save(path / f"batch-{index:05d}.json", record)
            calls -= 1
            budget -= record["cost"]
        else:
            save(path / "next_request.json", body)
            break
        consume(name, uid, record, batch, rows, trace, audit)
        index += 1
    if index < len(files):
        raise ValueError(f"Unconsumed batches in {path}")
    if not batch:
        (path / "next_request.json").unlink(missing_ok=True)
    state = {"dataset": name, "uid": uid, "train_n": len(train), "target": target,
             "accepted": len(rows), "missing": target - len(rows), "next_n": batch,
             "audit": dict(audit), "tables": plan}
    save(path / "status.json", state)
    if rows and not replay:
        save(path / "accepted.csv", accepted)
        save(path / "trace.csv", pd.DataFrame(trace))
    summary = {k: v for k, v in state.items() if k not in ("tables", "audit")}
    summary["primary_tvd"] = plan[0]["tvd"]
    return summary, calls, budget


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["adult", "credit", "shoppers"], required=True)
    parser.add_argument("--card", help="Restrict to a single approved Type 1 card")
    parser.add_argument("--pilot-100", action="store_true",
                        help="Separate 100-row Credit r1_S11 pilot, at most 5 total requests")
    parser.add_argument("--replay", action="store_true", help="Inspect the archived precision pilot offline")
    parser.add_argument("--calls", type=int, default=0, help="Maximum NEW paid batches this invocation")
    parser.add_argument("--output", type=Path, default=Path("v4/feedback_runs"))
    args = parser.parse_args()
    if args.pilot_100:
        if args.dataset != "credit" or args.card not in (None, "r1_S11") or args.replay:
            parser.error("The 100-row pilot is only for Credit r1_S11 and uses fresh rows")
        args.card = "r1_S11"
    name = "default" if args.dataset == "credit" else args.dataset
    if args.card and args.card not in quota[name]:
        parser.error("Unknown card for this dataset")
    if args.calls < 0 or (args.calls and args.replay):
        parser.error("Replay is offline. Calls must be nonnegative.")
    if args.calls and not os.environ.get("OPENROUTER_API_KEY"):
        parser.error("Paid generation requires OPENROUTER_API_KEY in environment settings")
    root = args.output / ("api_100" if args.pilot_100 else "replay" if args.replay else "new")
    folder = root / args.dataset
    folder.mkdir(parents=True, exist_ok=True)
    with (root / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        # The $10 stop threshold is shared by all datasets in this new experiment.
        budget = 10.0 - sum(read(f)["cost"] for f in root.glob("*/*/batch-*.json"))
        calls = args.calls
        if args.pilot_100:
            previous = len(list((folder / args.card).glob("batch-*.json")))
            calls = min(calls, max(0, 5 - previous))
        initial_calls = calls
        results = []
        for uid, train in references(name).items():
            if args.card and uid != args.card:
                continue
            result, calls, budget = run_card(name, uid, train, folder, args.replay, calls, budget, args.pilot_100)
            results.append(result)
        summary = pd.DataFrame(results)
        if not args.card:
            save(folder / "summary.csv", summary)
            if not args.replay and not summary.missing.sum():
                for filename in ["accepted.csv", "trace.csv"]:
                    frames = [pd.read_csv(folder / uid / filename, dtype=str, keep_default_na=False)
                              for uid in summary.uid]
                    combined = pd.concat(frames, ignore_index=True)
                    if len(combined) != 10000:
                        raise ValueError("Unexpected final row count")
                    save(folder / filename, combined)
        elif calls != initial_calls:
            # A previous full-dataset snapshot may have stale counts for this card.
            (folder / "summary.csv").unlink(missing_ok=True)
        print(root.name, args.dataset, len(summary), "cards", int(summary.accepted.sum()),
              "accepted", int(summary.missing.sum()), "missing", initial_calls - calls, "new calls")
        if budget <= 0:
            print("Cost threshold reached. Stopped before the next batch.")


if __name__ == "__main__":
    main()
