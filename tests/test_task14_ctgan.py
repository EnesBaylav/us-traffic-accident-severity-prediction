"""Small CTGAN fixtures; these are not synthetic training artifacts."""

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ctgan_adapter import (
    SUSPICIOUS,
    conditional_rejection_sample,
    guard,
    select_ctgan_fit_subset,
    validate_candidates,
)
from deterministic_preparation import NUMERICAL
from feature_transformers import BOOLEAN, CATEGORICAL

HELPERS = ["Hour", "DayOfWeek", "Month"]
FEATURE_ORDER = NUMERICAL + CATEGORICAL + BOOLEAN + HELPERS


def _make_valid_row(severity=1):
    row = {
        "Start_Lat": 34.05,
        "Start_Lng": -118.25,
        "Temperature(F)": 70.0,
        "Wind_Chill(F)": 70.0,
        "Humidity(%)": 50.0,
        "Pressure(in)": 29.95,
        "Visibility(mi)": 10.0,
        "Wind_Speed(mph)": 5.0,
        "Precipitation(in)": 0.0,
        "State": "CA",
        "Timezone": "US/Pacific",
        "Wind_Direction": "W",
        "Weather_Condition": "Clear",
        "Sunrise_Sunset": "Day",
        "Civil_Twilight": "Day",
        "Nautical_Twilight": "Day",
        "Astronomical_Twilight": "Day",
        "Hour": 12,
        "DayOfWeek": 2,
        "Month": 6,
        "Severity": severity,
    }
    for b in BOOLEAN:
        row[b] = 0
    return row


DOMAINS = {
    "State": {"CA", "TX"},
    "Timezone": {"US/Pacific", "US/Central"},
    "Wind_Direction": {"W", "N"},
    "Weather_Condition": {"Clear", "Rain"},
    "Sunrise_Sunset": {"Day", "Night"},
    "Civil_Twilight": {"Day", "Night"},
    "Nautical_Twilight": {"Day", "Night"},
    "Astronomical_Twilight": {"Day", "Night"},
}


class CTGANContracts(unittest.TestCase):
    def test_conditional_wrong_class_rejection_no_overwrite(self):
        rows = [_make_valid_row(1), _make_valid_row(2), _make_valid_row(4), _make_valid_row(1)]
        cand = pd.DataFrame(rows)
        valid, n_wrong, n_invalid, _ = validate_candidates(
            cand, target_class=1, feature_order=FEATURE_ORDER, nominal_domains=DOMAINS
        )
        self.assertEqual(len(valid), 2)
        self.assertEqual(n_wrong, 2)
        self.assertEqual(n_invalid, 0)

    def test_invalid_domain_rejection_and_roundoff_tolerance(self):
        r_ok = _make_valid_row(4)
        r_tol = _make_valid_row(4)
        r_tol["Humidity(%)"] = -5e-11  # within 1e-10 tolerance -> snapped to 0.0
        r_bad_hum = _make_valid_row(4)
        r_bad_hum["Humidity(%)"] = -0.5  # large violation -> rejected, NOT clipped
        r_bad_cat = _make_valid_row(4)
        r_bad_cat["State"] = "ZZ"
        r_bad_hour = _make_valid_row(4)
        r_bad_hour["Hour"] = 25
        r_nan = _make_valid_row(4)
        r_nan["Pressure(in)"] = np.nan

        cand = pd.DataFrame([r_ok, r_tol, r_bad_hum, r_bad_cat, r_bad_hour, r_nan])
        valid, n_wrong, n_invalid, corr = validate_candidates(
            cand, target_class=4, feature_order=FEATURE_ORDER, nominal_domains=DOMAINS
        )
        self.assertEqual(n_wrong, 0)
        self.assertEqual(n_invalid, 4)
        self.assertEqual(len(valid), 2)
        self.assertEqual(len(corr), 1)
        self.assertEqual(float(valid.iloc[1]["Humidity(%)"]), 0.0)

    def test_bounded_rejection_budget_and_shortfall_no_copy(self):
        # Case A: reaches target budget cleanly
        def sample_good(n, cls):
            rows = [_make_valid_row(cls if i % 2 == 0 else 2) for i in range(n)]
            return pd.DataFrame(rows)

        df_acc, batches, stats = conditional_rejection_sample(
            sample_good, target_class=1, target_count=10,
            feature_order=FEATURE_ORDER, nominal_domains=DOMAINS,
            max_multiplier=50, batch_size=10,
        )
        self.assertEqual(len(df_acc), 10)
        self.assertEqual(len(batches), 10)
        self.assertEqual(stats["budget_shortfall"], 0)
        self.assertGreater(stats["rejected_wrong_class_rows"], 0)

        # Case B: always wrong class -> hits 50x cap and reports honest shortfall
        def sample_all_wrong(n, cls):
            return pd.DataFrame([_make_valid_row(2) for _ in range(n)])

        df_short, _, stats_short = conditional_rejection_sample(
            sample_all_wrong, target_class=1, target_count=5,
            feature_order=FEATURE_ORDER, nominal_domains=DOMAINS,
            max_multiplier=50, batch_size=50,
        )
        self.assertEqual(len(df_short), 0)
        self.assertEqual(stats_short["generated_candidate_rows"], 250)
        self.assertEqual(stats_short["budget_shortfall"], 5)

    def test_deterministic_fit_subsampling_policy(self):
        n = 100
        idx = pd.Index(range(1000, 1000 + n), name="raw_row_index")
        donors = pd.DataFrame({"x": np.arange(n, dtype=float)}, index=idx)
        y = pd.Series([1] * 5 + [4] * 10 + [2] * 55 + [3] * 30, index=idx, dtype="int64")
        fx1, fy1, elig1, fit1 = select_ctgan_fit_subset(donors, y, max_rows=50, seed=42)
        fx2, fy2, _, fit2 = select_ctgan_fit_subset(donors, y, max_rows=50, seed=42)
        self.assertEqual(len(fx1), 50)
        self.assertEqual(fit1[1], 5)   # all Severity 1 kept
        self.assertEqual(fit1[4], 10)  # all Severity 4 kept
        self.assertEqual(fit1[2] + fit1[3], 35)
        self.assertTrue(fx1.index.equals(fx2.index))
        self.assertEqual(fit1, fit2)
        # Suspicious donor must be rejected if still present
        bad_idx = pd.Index([SUSPICIOUS, 1001], name="raw_row_index")
        with self.assertRaises(ValueError):
            select_ctgan_fit_subset(
                pd.DataFrame({"x": [1.0, 2.0]}, index=bad_idx),
                pd.Series([2, 2], index=bad_idx),
                max_rows=10,
            )

    def test_provenance_and_id_uniqueness_policy(self):
        ids = pd.Index([f"CTGAN_V1_FULL_{i + 1:06d}" for i in range(10)], name="synthetic_id")
        self.assertTrue(ids.is_unique)
        self.assertTrue(ids.str.startswith("CTGAN_V1_").all())
        self.assertFalse(bool(set(FEATURE_ORDER) & {"raw_row_index", "Start_Time", "Weather_Timestamp", "ID", "Source"}))

    def test_scope_isolation_and_forbidden_data_guard(self):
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
