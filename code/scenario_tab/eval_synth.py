"""원본 합성 평가: 새 시나리오를 섞어도 원본이 보존되는가 (F3), 정한 비중대로 나오는가 (F4)."""
import numpy as np
import pandas as pd

from .cards import condition_masks, in_region, split_cards
from .decoder import Decoder, sample_target, target_shares
from .metrics import ExactMatch, PhantomMass, mean_tvd, tstr_auc, tvd

SETTINGS = [(0.0, "llm")] + [(pi, a) for pi in (0.05, 0.1, 0.2) for a in ("llm", "uniform")]


def run(table, encoder, cards, obs_model="global", settings=SETTINGS, seeds=(0, 1, 2)):
    s, X, X_test = table.schema, table.X, table.X_test
    new, cut = split_cards(s, cards, X)
    dec = Decoder(s, X, encoder, cut, obs_model)
    names = [f"obs_{j}" for j in range(len(dec.share))] + [c["id"] for c in new]
    exact, phantom = ExactMatch(X), PhantomMass(s, table.X_all)
    impossible = [condition_masks(s, c["conditions"]) for c in cards if c["plausibility"] == "불가능"]

    def measure(P):
        return {"col_TVD": mean_tvd(s, P, X_test, 1), "pair_TVD": mean_tvd(s, P, X_test, 2),
                "triple_TVD": mean_tvd(s, P, X_test, 3),
                "impossible_%": 100 * np.any([in_region(P, m) for m in impossible], 0).mean(),
                "phantom_%": 100 * phantom(P), "TSTR_AUC": tstr_auc(s, P, X_test), "exact_match_%": 100 * exact(P)}

    rows, new_rows = [], []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        for pi_new, alpha in settings:
            shares = target_shares(dec.share, new, pi_new, alpha)
            Z, label, rejected = sample_target(dec, new, shares, len(X), rng)
            share_err = max(abs((label == n).mean() - t) for n, t in zip(names, shares))
            for part, P in [("전체", Z), ("원본 시나리오 행", Z[np.char.startswith(label, "obs")])]:
                rows.append({"pi_new": pi_new, "alpha": alpha, "part": part, **measure(P),
                             "max_share_err": share_err,
                             "reject_new": np.mean(list(rejected.values())) if rejected else np.nan})
            if (pi_new, alpha) == (0.1, "llm"):
                new_rows += [_compare_with_real(table, c, Z[label == c["id"]], rejected[c["id"]]) for c in new]
        print(f"seed {seed} 완료", flush=True)
    summary = pd.DataFrame(rows).groupby(["pi_new", "alpha", "part"], sort=False).mean().round(4).reset_index()
    reference = pd.DataFrame([{"part": "실제 train 표 (기준)", **measure(X)}]).round(4)
    summary = pd.concat([summary, reference], ignore_index=True)
    by_card = pd.DataFrame(new_rows).groupby("scenario").mean().round(3).reset_index() if new_rows else None
    return summary, by_card


def _compare_with_real(table, card, X_syn, reject):
    """새 시나리오 영역에 실제로 있는 소수 행(train + test)과 조건 밖 컬럼의 TVD. 행이 적어 참고용."""
    masks = condition_masks(table.schema, card["conditions"])
    real = table.X_all[in_region(table.X_all, masks)]
    free = [i for i, m in enumerate(masks) if m is None]
    return {"scenario": card["id"], "n_real(all)": len(real), "n_syn": len(X_syn), "reject": reject,
            "free_col_TVD": np.mean([tvd(table.schema, X_syn, real, [i]) for i in free])}
