"""Tiny deterministic contracts, never synthetic training records."""

import json
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from deterministic_preparation import NUMERICAL, prepare, provenance
from outlier_methods import evaluate_iqr, fit_iqr


class PreparationContract(unittest.TestCase):
    def test_timestamp_priority_types_and_original_values(self):
        policy = json.loads(
            (ROOT / "configs/feature_policy.json").read_text(encoding="utf-8")
        )
        tokens = json.loads(
            (ROOT / "configs/working_dataset_manifest.json").read_text(
                encoding="utf-8"
            )
        )["natural_missing_tokens"]
        rows = []
        for i, t in enumerate(
            [
                "2019-01-01 11:59:00",
                "2019-01-01 12:00:00",
                "2019-01-01 12:01:00",
                "",
            ]
        ):
            row = {c: "" for c in policy["base_features"]}
            row.update(
                raw_row_index=i,
                Severity="2",
                Source="fixture",
                Start_Time="2019-01-01 12:00:00",
                Weather_Timestamp=t,
            )
            row.update(
                {
                    "Temperature(F)": "20",
                    "Pressure(in)": "30",
                    "Wind_Speed(mph)": "10",
                    "Roundabout": "False",
                }
            )
            rows.append(row)
        rows[0]["Humidity(%)"] = "oops"
        rows[1]["Temperature(F)"] = ""
        rows[1]["Roundabout"] = "invalid_bool"
        rows[2]["Pressure(in)"] = "0"
        rows[2]["Temperature(F)"] = "207"
        raw = pd.DataFrame(rows)
        original = raw.copy(deep=True)
        result = prepare(raw, policy, tokens, "FIXTURE")
        self.assertEqual(
            result.metadata.Weather_Availability_Group.tolist(),
            ["BEFORE_START", "AT_START", "AFTER_START", "UNKNOWN"],
        )
        self.assertEqual(result.features.loc[0, "Temperature(F)"], 20)
        self.assertEqual(result.causes.loc[1, "Temperature(F)"], 1)
        self.assertEqual(result.causes.loc[2, "Pressure(in)"], 2)
        self.assertEqual(result.causes.loc[2, "Temperature(F)"], 3)
        self.assertEqual(result.causes.loc[0, "Humidity(%)"], 2)
        self.assertEqual(result.causes.loc[1, "Roundabout"], 2)
        self.assertEqual(str(result.features.Roundabout.dtype), "boolean")
        self.assertTrue(
            result.features.loc[[2, 3], policy["conditional_weather_features"]]
            .isna()
            .all()
            .all()
        )
        self.assertTrue(result.causes.ne(0).equals(result.features.isna()))
        manifest = provenance(result, "FIXTURE")
        self.assertFalse(
            manifest.duplicated(["raw_row_index", "feature"]).any()
        )
        self.assertEqual(
            len(manifest), int(result.features.isna().to_numpy().sum())
        )
        self.assertTrue(raw.equals(original))
        self.assertTrue(result.flags.category.eq("PARSING_ERROR").any())
        self.assertTrue(result.flags.category.eq("SUSPICIOUS").any())

    def test_iqr_linear_and_strict_boundary(self):
        train = pd.DataFrame({c: [0.0, 1.0, 2.0, 3.0, 4.0] for c in NUMERICAL})
        t = fit_iqr(train)
        self.assertEqual(
            (
                t["Start_Lat"]["Q1"],
                t["Start_Lat"]["Q3"],
                t["Start_Lat"]["IQR"],
            ),
            (1.0, 3.0, 2.0),
        )
        validation = pd.DataFrame(
            {c: [-2.0, 6.0, 7.0, np.nan, np.inf] for c in NUMERICAL}
        )
        summary, flags, counts = evaluate_iqr(
            validation, t, "VALIDATION_FIXTURE"
        )
        self.assertEqual(
            flags.Start_Lat.tolist(), [False, False, True, False, False]
        )
        self.assertEqual(counts["unique_rows_with_outliers"], 1)
        self.assertEqual(counts["total_statistical_outlier_cells"], 9)
        self.assertTrue(summary.Q1.eq(1).all())
        two = fit_iqr(pd.DataFrame({c: [0.0, 10.0] for c in NUMERICAL}))
        self.assertEqual(two["Start_Lat"]["Q1"], 2.5)

    def test_nullable_parquet_roundtrip(self):
        import importlib.util

        spec = importlib.util.spec_from_file_location(
            "task07", ROOT / "src/07_distribution_outlier_analysis.py"
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        frame = pd.DataFrame(
            {
                "raw_row_index": [100, 101],
                "numeric": pd.Series([1.5, np.nan], dtype="float64"),
                "category": pd.Series(["kept", pd.NA], dtype="string"),
                "boolean": pd.Series([True, pd.NA], dtype="boolean"),
            }
        )
        path = ROOT / ".cache/task07_nullable_roundtrip_fixture.parquet"
        try:
            info = module.write_parquet(frame, path)
            self.assertEqual(info["rows"], 2)
            self.assertEqual(
                {v["name"]: v["type"] for v in info["schema"]},
                {
                    "raw_row_index": "BIGINT",
                    "numeric": "DOUBLE",
                    "category": "VARCHAR",
                    "boolean": "BOOLEAN",
                },
            )
        finally:
            if path.exists():
                path.unlink()

    def test_zero_iqr_and_missing(self):
        frame = pd.DataFrame(
            {c: [0.0, 0.0, 0.0, 0.0, 1.0, np.nan] for c in NUMERICAL}
        )
        t = fit_iqr(frame)
        summary, flags, _ = evaluate_iqr(frame, t, "TRAIN_FIXTURE")
        self.assertTrue(summary.iqr_zero.all())
        self.assertTrue(summary.total_outlier_count.eq(1).all())
        self.assertFalse(flags.iloc[-1].any())


if __name__ == "__main__":
    unittest.main()
