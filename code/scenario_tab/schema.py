"""컬럼 정보(값 목록, 숫자 컬럼의 구간 경계)를 담는 Schema."""
import json
from dataclasses import asdict, dataclass

import numpy as np


@dataclass
class Schema:
    cols: list    # 컬럼 이름
    num: list     # 숫자 컬럼 이름
    cats: dict    # 컬럼 → 값 이름 목록 (숫자 컬럼은 b0, b1, ...)
    edges: dict   # 숫자 컬럼 → 구간 경계. 구간은 (-inf, e0], (e0, e1], ..., (e_last, inf)

    def __post_init__(self):
        self.K = [len(self.cats[c]) for c in self.cols]
        self.d = len(self.cols)
        self.index = {c: i for i, c in enumerate(self.cols)}
        self.num_idx = [self.index[c] for c in self.num]
        self.cat_idx = [i for i in range(self.d) if i not in self.num_idx]

    def bin_codes(self, col, values):
        return np.searchsorted(self.edges[col], values, side="left")

    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(asdict(self), f, ensure_ascii=False, indent=1)

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as f:
            return cls(**json.load(f))
