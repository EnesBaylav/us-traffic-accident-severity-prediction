"""Small SMOTENC fixtures; these are not synthetic training artifacts."""

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from smotenc_adapter import (
    assert_prefix,
    guard,
    sample,
    targets_and_k,
)


class SamplingContracts(unittest.TestCase):
    def data(self):
        x = pd.DataFrame(
            {
                "numeric": np.arange(20, dtype=float),
                "category": ["a", "b"] * 10,
                "flag": [0, 1] * 10,
                "Hour": list(range(20)),
            },
            index=pd.Index(range(20), name="raw_row_index"),
        )
        y = pd.Series(
            [1] * 6 + [2] * 8 + [4] * 6, index=x.index, dtype="int64"
        )
        return x, y

    def test_final_targets_not_added_counts(self):
        x, y = self.data()
        s, sy, runs = sample(x, y, {1: 3, 4: 4}, [1, 2, 3])
        self.assertEqual(len(s), 7)
        self.assertEqual(pd.Series(sy).value_counts().to_dict(), {4: 4, 1: 3})
        self.assertEqual(
            runs[0]["sampling_strategy_final_counts"], {1: 9, 4: 10}
        )
        self.assertEqual(runs[0]["sampler_added_counts"], {1: 3, 4: 4})
        self.assertTrue(s.category.isin(["a", "b"]).all())
        self.assertTrue(s.flag.isin([0, 1]).all())
        self.assertTrue(s.Hour.isin(x.Hour).all())

    def test_k_eligibility_fallback_and_unsupported(self):
        targets, ks, _ = targets_and_k(
            [1, 1, 4, 4, 4, 4, 4, 4, 4], {1: 4, 4: 3}
        )
        self.assertEqual(targets, {1: 6, 4: 10})
        self.assertEqual(ks, {1: 1, 4: 5})
        with self.assertRaises(ValueError):
            targets_and_k([1, 4, 4], {1: 4})

    def test_real_prefix_must_be_verified(self):
        x, y = self.data()
        bad = x.iloc[::-1].copy()
        with self.assertRaises(ValueError):
            assert_prefix(x, y, bad, y)

    def test_seed_reproducibility(self):
        x, y = self.data()
        a, ay, _ = sample(x, y, {1: 3, 4: 4}, [1, 2, 3])
        b, by, _ = sample(x, y, {1: 3, 4: 4}, [1, 2, 3])
        pd.testing.assert_frame_equal(a, b)
        np.testing.assert_array_equal(ay, by)

    def test_fold_membership_and_target_alignment(self):
        x, y = self.data()
        with self.assertRaises(ValueError):
            sample(x, y.iloc[::-1], {1: 3}, [1, 2, 3])
        # Different authorized fold slices produce independent eligible class counts.
        self.assertNotEqual(
            targets_and_k(y, {1: 2})[2], targets_and_k(y.iloc[:14], {1: 2})[2]
        )

    def test_forbidden_data_guard(self):
        for path in [
            "data/validation_guarded.parquet",
            "data/test_raw.parquet",
            "data/academic_injection_truth.parquet",
            "data/audit.duckdb",
            "US_Accidents_March23.csv",
            "data/interim/pipeline/validation_outputs/sample.npz",
        ]:
            with self.assertRaises(PermissionError):
                guard(path)


if __name__ == "__main__":
    unittest.main()
