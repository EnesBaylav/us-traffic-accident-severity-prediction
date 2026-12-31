"""Small implementation contracts. Fixture predictions are not model results."""

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from deterministic_preparation import NUMERICAL
from imputation_components import (
    PRESSURE_EPSILON,
    MixedImputer,
    batched_transform,
    check_completion,
    numeric_validity,
)
from imputation_metrics import numeric_metrics, relative_improvement


class ImputationContracts(unittest.TestCase):
    def source(self):
        rng = np.random.default_rng(42)
        x = pd.DataFrame({c: rng.normal(10, 2, 80) for c in NUMERICAL})
        x["Humidity(%)"] = rng.uniform(20, 90, 80)
        x["Start_Lat"] = rng.uniform(30, 40, 80)
        x["Start_Lng"] = rng.uniform(-120, -80, 80)
        x["category"] = ["b", "a"] * 40
        x["boolean"] = [True, False] * 40
        x.loc[0, "Wind_Speed(mph)"] = 703.1
        return x

    def test_median_mode_observed_and_bounds(self):
        x = self.source()
        model = MixedImputer("MVI-B0")
        model.fixture_mode = True
        model.fit(x)
        v = x.iloc[:4].copy()
        v.loc[1, "Temperature(F)"] = np.nan
        v.loc[2, "category"] = None
        v.loc[3, "boolean"] = None
        out = model.transform(v)
        self.assertEqual(
            out.loc[1, "Temperature(F)"], x["Temperature(F)"].median()
        )
        self.assertEqual(out.loc[2, "category"], "a")
        self.assertEqual(out.loc[0, "Wind_Speed(mph)"], 703.1)
        self.assertEqual(
            check_completion(v, out, model)["observed_values_modified"], 0
        )
        self.assertEqual(
            check_completion(v, out, model)["remaining_missing_cells"], 0
        )

    def test_advanced_batch_equivalence_and_physical_bounds(self):
        x = self.source()
        x.loc[::5, "Temperature(F)"] = np.nan
        model = MixedImputer("MVI-A1")
        model.fixture_mode = True
        model.fit(x)
        v = x.iloc[:20].copy()
        v.loc[
            1:7,
            [
                "Pressure(in)",
                "Humidity(%)",
                "Visibility(mi)",
                "Wind_Speed(mph)",
                "Precipitation(in)",
            ],
        ] = np.nan
        full = model.transform(v)
        batch = batched_transform(model, v, 7)
        np.testing.assert_allclose(
            full[NUMERICAL], batch[NUMERICAL], rtol=1e-10, atol=1e-10
        )
        invalid, nonfinite = numeric_validity(full[NUMERICAL])
        self.assertEqual(int(invalid.sum() + nonfinite.sum()), 0)
        self.assertGreaterEqual(full.loc[1, "Pressure(in)"], PRESSURE_EPSILON)
        self.assertEqual(
            check_completion(v, full, model)["observed_values_modified"], 0
        )

    def test_all_missing_feature_explicit_failure(self):
        x = self.source()
        x["Pressure(in)"] = np.nan
        model = MixedImputer("MVI-B0")
        model.fixture_mode = True
        with self.assertRaises(ValueError):
            model.fit(x)

    def test_metric_computation_and_zero_scale(self):
        m = numeric_metrics([1, 2, 3], [2, 2, 1], 2)
        self.assertAlmostEqual(m["MAE"], 1)
        self.assertAlmostEqual(m["RMSE"], np.sqrt(5 / 3))
        self.assertAlmostEqual(m["NMAE"], 0.5)
        self.assertTrue(np.isnan(numeric_metrics([1], [1], 0)["NRMSE"]))
        self.assertTrue(np.isnan(relative_improvement(0, 0)))
        self.assertEqual(relative_improvement(2, 1), 50)
        self.assertEqual(relative_improvement(1, 2), -100)

    def test_method_receipt_mismatch_gate(self):
        import json
        import tempfile

        from imputation_experiment_io import load_evaluation_truth

        with tempfile.TemporaryDirectory(
            dir=ROOT / ".cache", prefix="task10_gate_"
        ) as d:
            folder = Path(d).resolve()
            self.assertTrue(folder.is_relative_to((ROOT / ".cache").resolve()))
            receipt = folder / "receipt.json"
            receipt.write_text(
                json.dumps(
                    {
                        "status": "PREDICTIONS_LOCKED",
                        "experiment_id": "R1_MCAR_CELL",
                        "method_id": "MVI-B0",
                    }
                )
            )
            with self.assertRaisesRegex(PermissionError, "method"):
                load_evaluation_truth(
                    ROOT,
                    {},
                    "R1_MCAR_CELL",
                    receipt,
                    experiment_manifest=folder / "experiment.json",
                    expected_method_id="MVI-A1",
                )


if __name__ == "__main__":
    unittest.main()
