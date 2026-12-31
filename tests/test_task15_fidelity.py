"""Unit fixtures for TASK-15 fidelity metrics (KS, Wasserstein, TVD, Corr, constants)."""

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from deterministic_preparation import NUMERICAL
from feature_transformers import BOOLEAN, CATEGORICAL
from fidelity_metrics import (
    compute_categorical_fidelity,
    compute_correlation_comparison,
    compute_numerical_fidelity,
    matched_size_subsample,
)
from smotenc_adapter import HELPERS, guard


def _make_df(n=40, shift=0.0, constant_precip=False):
    rng = np.random.default_rng(123)
    data = {}
    for i, c in enumerate(NUMERICAL):
        if constant_precip and c == "Precipitation(in)":
            data[c] = np.zeros(n, dtype=float)
        else:
            data[c] = rng.normal(loc=10.0 + i + shift, scale=2.0, size=n)
    for c in CATEGORICAL:
        data[c] = ["A" if j % 2 == 0 else "B" for j in range(n)]
    for i, c in enumerate(BOOLEAN):
        data[c] = np.zeros(n, dtype=int) if i == 0 else (np.arange(n) % 2)
    data["Hour"] = np.arange(n) % 24
    data["DayOfWeek"] = np.arange(n) % 7
    data["Month"] = (np.arange(n) % 12) + 1
    return pd.DataFrame(data, index=pd.Index([f"R{j}" for j in range(n)], name="id"))


class FidelityMetricsFixtures(unittest.TestCase):
    def test_identical_distributions_zero_distances(self):
        df = _make_df(50, shift=0.0)
        num_rows = compute_numerical_fidelity(df, df.copy(), "TEST", 1, "M")
        self.assertTrue(all(r["ks_statistic"] == 0.0 for r in num_rows))
        self.assertTrue(all(r["wasserstein_raw"] == 0.0 for r in num_rows))
        self.assertTrue(all(r["wasserstein_normalized"] == 0.0 for r in num_rows))

        cat_rows = compute_categorical_fidelity(df, df.copy(), "TEST", 1, "M")
        self.assertTrue(all(r["tvd"] == 0.0 for r in cat_rows))
        self.assertTrue(all(r["category_coverage"] == 1.0 for r in cat_rows))

        sums, _, _ = compute_correlation_comparison(df, df.copy(), df.copy(), "TEST", 1)
        self.assertTrue(all(s["mean_abs_corr_diff"] == 0.0 for s in sums))
        self.assertTrue(all(s["max_abs_corr_diff"] == 0.0 for s in sums))

    def test_shifted_numeric_and_tvd_exact(self):
        real = _make_df(40, shift=0.0)
        synth = real.copy()
        for c in NUMERICAL:
            synth[c] = real[c] + 2.0
        synth["State"] = ["A"] * 30 + ["B"] * 10  # P_real=(0.5,0.5), P_synth=(0.75,0.25) -> TVD=0.25
        num_rows = compute_numerical_fidelity(real, synth, "TEST", 4, "M")
        for r in num_rows:
            self.assertAlmostEqual(r["wasserstein_raw"], 2.0, places=6)
            self.assertAlmostEqual(r["wasserstein_normalized"], 2.0 / r["real_std_denominator"], places=6)
        cat_rows = compute_categorical_fidelity(real, synth, "TEST", 4, "M")
        state_row = next(r for r in cat_rows if r["feature"] == "State")
        self.assertAlmostEqual(state_row["tvd"], 0.25, places=6)

    def test_constant_feature_not_silently_zero(self):
        real = _make_df(40, constant_precip=True)
        synth = _make_df(40, constant_precip=False)
        num_rows = compute_numerical_fidelity(real, synth, "TEST", 1, "M")
        p_row = next(r for r in num_rows if r["feature"] == "Precipitation(in)")
        self.assertEqual(p_row["normalization_status"], "NOT_ESTIMABLE")
        self.assertTrue(np.isnan(p_row["wasserstein_normalized"]))

        sums, _, mats = compute_correlation_comparison(real, synth, synth, "TEST", 1)
        # Constant Precipitation & Amenity (BOOLEAN[0]) must stay NaN in real corr and excluded from estimable pairs
        self.assertTrue(np.isnan(mats["real"].loc["Precipitation(in)", "Start_Lat"]))
        self.assertLess(sums[0]["estimable_common_pairs"], 21 * 20 // 2)

    def test_matched_size_subsampling_reproducible(self):
        df = _make_df(100)
        s1, d1 = matched_size_subsample(df, 30, seed=42)
        s2, d2 = matched_size_subsample(df, 30, seed=42)
        s3, d3 = matched_size_subsample(df, 30, seed=43)
        self.assertEqual(len(s1), 30)
        self.assertEqual(d1, d2)
        self.assertNotEqual(d1, d3)
        pd.testing.assert_frame_equal(s1, s2)

    def test_forbidden_data_guard(self):
        for p in [
            "data/validation_guarded.parquet",
            "data/test_raw.parquet",
            "data/academic_injection_truth.parquet",
            "data/audit.duckdb",
            "US_Accidents_March23.csv",
        ]:
            with self.assertRaises(PermissionError):
                guard(p)


if __name__ == "__main__":
    unittest.main()
