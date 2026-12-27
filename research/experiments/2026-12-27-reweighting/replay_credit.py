"""Can archived Credit proposals be reproduced by sampling alone?"""

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ARCHIVE = Path(__file__).resolve().parent.parent / "2026-12-27-credit" / "replay"
REPO = ARCHIVE.parents[3]
sys.path[:0] = [str(ARCHIVE), str(REPO), str(REPO / "sjds_cluster")]

from design import measurements


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="Trusted local Credit replay folder")
    run = parser.parse_args().run
    cfg = json.loads((ARCHIVE / "scenario.json").read_text())
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["가린 집단 인원", "반복 시드", "후보 행 수", "각 표의 행 수", "검사한 제안 수",
                     "추출 순서와 표 내용이 모두 일치한 제안 수"])
    for group in range(cfg["groups"]):
        reply = json.loads((ARCHIVE / "plans" / f"{group}_output.json").read_text())
        proposals = json.loads(reply["choices"][0]["message"]["content"])["proposals"]
        if len(proposals) != 5:
            raise ValueError("Unexpected proposal count.")
        hidden_n = int((np.load(run / "hidden/cluster.npy") == group).sum())
        for seed in cfg["seeds"]:
            prefix = f"{group}_{seed}"
            pool = pd.read_pickle(run / "pools" / f"{prefix}.pkl")
            if len(pool) != cfg["pool"]:
                raise ValueError("Wrong proposal pool.")
            states, bands, changes = measurements(pool)
            with np.load(run / "pools" / f"{prefix}.npz") as sampling:
                key, base = sampling["key"], sampling["w"]
            matches = 0
            with np.load(run / "saved" / f"draw{prefix}.npz") as saved:
                for rank, prop in enumerate(proposals, start=1):
                    terms = (states[prop["state"]], bands[prop["band"]], changes[prop["transition"]])
                    score = sum(term.mean(axis=1) for term in terms) / 3
                    chosen = np.argsort(key / (base * 16.0 ** score))[:cfg["budget"]]
                    np.testing.assert_array_equal(chosen, saved[f"p{rank}"])
                    output = run / "gen" / f"{prefix}_p{rank}.csv"
                    if pool.iloc[chosen].to_csv(index=False).encode() != output.read_bytes():
                        raise ValueError(f"Generated CSV mismatch in {prefix}, rank {rank}.")
                    matches += 1
            writer.writerow([hidden_n, seed, len(pool), cfg["budget"], len(proposals), matches])


if __name__ == "__main__":
    main()
