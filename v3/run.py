"""Run discovery then an independent semantic audit, with reproducible resume."""
import argparse, hashlib, json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import pandas as pd
from prepare import split
from planner import Planner, ARMS
from agents import propose, review, inventory, MODEL, RULES
from measure import evidence
from profile_map import build

HERE = Path(__file__).resolve().parent


def save(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf8"
    )
    tmp.replace(path)


def load(name, seed):
    f = HERE / "data" / (name + ".csv")
    t, v, _ = split(pd.read_csv(f), seed)
    schema = {
        f"x{i}": dict(
            name=c,
            type="numeric" if pd.api.types.is_numeric_dtype(t[c]) else "category",
            distinct=int(t[c].nunique()),
            missing=int(t[c].isna().sum()),
        )
        for i, c in enumerate(t)
    }
    t.columns = v.columns = list(schema)
    return t, v, schema, hashlib.sha256(f.read_bytes()).hexdigest()


def prepare_inventory(name, out):
    folder = out / name
    folder.mkdir(parents=True, exist_ok=True)
    columns = pd.read_csv(HERE / "data" / (name + ".csv"), nrows=0).columns
    inventory(folder / "inventory.json", {f"x{i}": c for i, c in enumerate(columns)})


def discover(t, schema, m, inv, seed, arm, budget, path, agent=propose):
    planner = Planner(schema, m, inv, seed, arm)
    for step in range(budget):
        task = planner.choose()
        answer, usage = agent(
            path / f"{step:02}.json", schema, task, planner.memory(task)
        )
        cols = task["cols"]
        if task["options"]:
            if answer["extra"] not in task["options"]:
                raise ValueError("invalid semantic id")
            cols = [*cols, answer["extra"]]
        if len(set(cols)) != len(cols):
            raise ValueError("duplicate column")
        row = dict(
            task,
            step=step,
            cols=cols,
            reason=answer["reason"],
            usage=usage,
            claim=RULES[task["kind"]],
            names=[schema[x]["name"] for x in cols],
        )
        row["evidence"] = evidence(t, row)
        planner.record(row)
    return planner


def run(name, seed, arm, budget, out):
    path = out / name / str(seed) / arm
    path.mkdir(parents=True, exist_ok=True)
    t, _, schema, digest = load(name, seed)
    if len(schema) < 2:
        raise ValueError("Discovery requires at least two columns")
    inv = json.loads((out / name / "inventory.json").read_text(encoding="utf8"))[
        "answer"
    ]
    m = build(t)
    meta = dict(
        dataset=name,
        seed=seed,
        arm=arm,
        budget=budget,
        model=MODEL,
        schema=schema,
        digest=digest,
    )
    config = path / "config.json"
    if config.exists() and json.loads(config.read_text(encoding="utf8")) != meta:
        raise ValueError("Config changed")
    save(config, meta)
    save(path / "profile.json", m)
    planner = discover(t, schema, m, inv, seed, arm, budget, path)
    save(
        path / "frozen.json",
        dict(
            rows=planner.log,
            pending=[r["step"] for r in planner.pending],
            aliases=planner.alias,
            counts=planner.count,
        ),
    )
    review(path / "review.json", schema, planner.log)
    print(name, seed, arm, dict(planner.count), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=HERE / "runs/main")
    p.add_argument("--data", nargs="+", default=["adult", "bank", "credit"])
    p.add_argument("--seeds", nargs="+", type=int, default=list(range(5)))
    p.add_argument(
        "--arms",
        nargs="+",
        choices=list(ARMS),
        default=list(ARMS),
    )
    p.add_argument("--budget", type=int, default=30)
    p.add_argument("--workers", type=int, default=10)
    args = p.parse_args()
    if args.budget <= 0:
        p.error("budget must be positive")
    jobs = [(n, s, a) for s in args.seeds for n in args.data for a in args.arms]
    if len(set(jobs)) != len(jobs):
        p.error("duplicate jobs")
    for n in args.data:
        prepare_inventory(n, args.out)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(run, *j, args.budget, args.out) for j in jobs]
        for f in as_completed(futures):
            f.result()
