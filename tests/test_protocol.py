"""Offline invariants. Input-dependent tests run after python -m sjds data."""

import hashlib
import json
import unittest

import numpy as np
import pandas as pd

from sjds.core import ages, base, cuts, getf, grp, proj, rows, split
from sjds.generate import prompts
from sjds.paths import CACHE, DATA, ROOT
from sjds.sampling import T1, H, band_counts


class Protocol(unittest.TestCase):
    def test_work_bins(self):
        d = pd.DataFrame({H: [34, 35, 40, 41]})
        np.testing.assert_array_equal(grp(d), [0, 1, 1, 2])
        w = base(d, np.array([[0.2, 0.6, 0.2]]))
        np.testing.assert_allclose(w, [[0.2, 0.3, 0.3, 0.2]])

    def test_invalid_and_duplicate_terms(self):
        d = pd.DataFrame(
            {
                H: [20, 30, 40, 50],
                "occupation": ["other"] * 4,
                "income": ["<=50K"] * 4,
                "sex": ["Male"] * 4,
            }
        )
        term = dict(measure="short", group="all", direction="up")
        for other in [
            term,
            dict(term, measure="high"),
            dict(term, direction="invalid"),
        ]:
            kept, rejected = getf(d, [term, other])
            self.assertEqual(kept, [term])
            self.assertEqual(rejected, [other])

    @unittest.skipUnless(DATA.is_file(), "prepare UCI Adult first")
    def test_holdouts_and_inputs(self):
        obs = split()
        self.assertFalse(T1(obs).any())
        self.assertEqual(len(obs), 34303)
        for c in cuts:
            self.assertEqual(
                prompts(obs[obs.age <= c], c),
                json.loads((CACHE / "adult" / f"{c}.json").read_text())["prompt"],
            )
        p, profile = proj(rows(obs, 60), 60)
        np.testing.assert_allclose(profile.sum(1), 1)
        tail = band_counts(ages(60), p, 666)
        self.assertEqual(
            [sum((tail >= a) & (tail < a + 5)) for a in (61, 66, 71)], [289, 216, 161]
        )

    @unittest.skipUnless(
        (ROOT / "outputs/tables/S2_1218.csv").exists(), "generate tables first"
    )
    def test_replay_hashes(self):
        files = pd.read_csv(ROOT / "results/adult/hashes.csv")
        self.assertEqual(len(files), 30)
        for name, digest in files.values:
            raw = (ROOT / "outputs/tables" / name).read_bytes().replace(b"\r\n", b"\n")
            self.assertEqual(hashlib.sha256(raw).hexdigest(), digest, name)
