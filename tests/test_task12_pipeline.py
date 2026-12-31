"""Pipeline behavior contracts; fixture rows are not synthetic training data."""

import sys
import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import feature_engineering_io as io
from feature_transformers import BOOLEAN, CATEGORICAL, WEATHER
from unified_preprocessing import (
    BASE,
    FitContext,
    PipelineConfig,
    PreparedBatch,
    UnifiedPreprocessor,
    components_to_cyclical,
    prepare_raw_records,
)


class PipelineContracts(unittest.TestCase):
    def setUp(self):
        idx = pd.Index(range(12), name="raw_row_index")
        x = pd.DataFrame(index=idx)
        for c in BASE:
            x[c] = (
                False
                if c in BOOLEAN
                else (
                    "Day"
                    if c.endswith("Twilight") or c == "Sunrise_Sunset"
                    else "CA"
                    if c == "State"
                    else "US/Eastern"
                    if c == "Timezone"
                    else "N"
                    if c == "Wind_Direction"
                    else "Clear"
                )
                if c in CATEGORICAL
                else 1.0
            )
        x["Start_Lat"] = 35.0
        x["Start_Lng"] = -90.0
        x["Pressure(in)"] = 30.0
        x["Temperature(F)"] = [50.0] * 11 + [70.0]
        x.loc[1, "Temperature(F)"] = np.nan
        m = pd.DataFrame(
            {
                "Start_Time": pd.date_range("2019-01-01", periods=12).astype(
                    str
                )
            },
            index=idx,
        )
        self.batch = PreparedBatch(
            x[BASE], m, "ACADEMIC_INJECTED", "TRAIN", "ACADEMIC_INJECTED"
        )
        self.context = FitContext(
            tuple(idx),
            tuple(range(20, 24)),
            "fixture",
            "FULL_TRAIN",
            "ACADEMIC_INJECTED",
        )
        self.pipeline = UnifiedPreprocessor(PipelineConfig(), self.context)

    def fitted(self):
        return self.pipeline.fit(self.batch)

    def validation(self):
        x = self.batch.features.iloc[:4].copy()
        x.index = pd.Index(range(20, 24), name="raw_row_index")
        m = pd.DataFrame(
            {"Start_Time": pd.date_range("2019-02-01", periods=4).astype(str)},
            index=x.index,
        )
        return PreparedBatch(x, m, "GUARDED", "VALIDATION", "GUARDED_ORIGINAL")

    def test_unfitted_rejection(self):
        with self.assertRaises(RuntimeError):
            self.pipeline.transform(self.batch)

    def test_validation_fit_and_membership_rejection(self):
        with self.assertRaises(PermissionError):
            self.pipeline.fit(self.validation())
        b = self.validation()
        b.role = "TRAIN"
        b.stage = "ACADEMIC_INJECTED"
        b.source_view = "ACADEMIC_INJECTED"
        with self.assertRaises(PermissionError):
            self.pipeline.fit(b)

    def test_full_artifact_rejection_in_fold_scope(self):
        cfg = PipelineConfig(fit_scope="FOLD_TRAIN", fold_id="FOLD_1")
        ctx = FitContext(
            tuple(range(6)),
            tuple(range(6, 12)),
            "fixture",
            "FOLD_TRAIN",
            "ACADEMIC_INJECTED",
            "FOLD_1",
        )
        with self.assertRaises(PermissionError):
            UnifiedPreprocessor.from_task11(cfg, ctx, self.batch)

    def test_target_audit_schema_stage_rejection(self):
        for col in ["Severity", "Source", "raw_row_index", "Year", "Hour_Sin"]:
            b = PreparedBatch(
                self.batch.features.assign(**{col: 1}),
                self.batch.metadata,
                "ACADEMIC_INJECTED",
                "TRAIN",
                "ACADEMIC_INJECTED",
            )
            with self.assertRaises(ValueError):
                self.pipeline.fit(b)
        self.batch.stage = "COMPLETED_MIXED"
        with self.assertRaises(ValueError):
            self.pipeline.fit(self.batch)

    def test_evaluation_injection_rejected(self):
        p = self.fitted()
        v = self.validation()
        v.stage = "ACADEMIC_INJECTED"
        v.source_view = "ACADEMIC_INJECTED"
        with self.assertRaises(ValueError):
            p.transform(v)

    def test_unknown_category_and_no_refit(self):
        p = self.fitted()
        v = self.validation()
        v.features["State"] = "UNKNOWN"
        h = joblib.hash(p)
        z = p.transform(v, "P3_TABNET")
        j = p.representation_.cat_idxs_[
            p.representation_.categorical_.index("State")
        ]
        np.testing.assert_array_equal(z[:, j], 0)
        self.assertEqual(h, joblib.hash(p))
        with self.assertRaises(RuntimeError):
            p.fit(self.batch)

    def test_observed_preservation_and_zero_iqr(self):
        p = self.fitted()
        mixed = p.transform_mixed_type(self.batch)
        for c in BASE:
            mask = self.batch.features[c].notna()
            np.testing.assert_array_equal(
                mixed.features.loc[mask, c], self.batch.features.loc[mask, c]
            )
        j = p.representation_.numeric_.index("Temperature(F)")
        self.assertTrue(p.representation_.robust_.fallback_[j])
        self.assertFalse(p.representation_.robust_.constant_[j])

    def test_no_weather_invariance(self):
        p = UnifiedPreprocessor(
            PipelineConfig(feature_set="NO_WEATHER"), self.context
        ).fit(self.batch)
        v = self.validation()
        a = p.transform(v)
        v.features[WEATHER] = np.nan
        b = p.transform(v)
        self.assertEqual((a != b).nnz, 0)

    def test_save_load_and_scope_rejection(self):
        p = self.fitted()
        folder = io.ROOT / "data/interim/pipeline/fixture_tmp"
        folder.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=folder) as d:
            path = Path(d) / "pipeline.joblib"
            p.save(path)
            q = UnifiedPreprocessor.load(path, self.context)
            self.assertEqual(
                (p.transform(self.batch) != q.transform(self.batch)).nnz, 0
            )
            bad = FitContext(
                tuple(range(6)),
                tuple(range(6, 12)),
                "fixture",
                "FOLD_TRAIN",
                "ACADEMIC_INJECTED",
                "FOLD_1",
            )
            with self.assertRaises(PermissionError):
                UnifiedPreprocessor.load(path, bad)

    def test_synthetic_fixture_roundtrip_and_invalid_domains(self):
        p = self.fitted()
        h = joblib.hash(p)
        for method in ["SMOTENC", "CTGAN"]:
            g = p.generator_input(p.transform_mixed_type(self.batch), method)
            f = g.features.iloc[:3].copy()
            f.index = pd.Index(
                ["fixture-a", "fixture-b", "fixture-c"], name="synthetic_id"
            )
            mixed = p.completed_from_generator(f, method, "SYNTHETIC_FIXTURE")
            z = p.transform_completed_mixed_type(mixed, "P3_TABNET")
            self.assertTrue(np.isfinite(z).all())
            bad = f.copy()
            bad["Hour"] = 25
            with self.assertRaises(ValueError):
                p.completed_from_generator(bad, method, "SYNTHETIC_FIXTURE")
            bad = f.copy()
            bad["Bump"] = 0.5
            with self.assertRaises(ValueError):
                p.completed_from_generator(bad, method, "SYNTHETIC_FIXTURE")
            bad = f.copy()
            bad["State"] = "UNKNOWN"
            with self.assertRaises(ValueError):
                p.completed_from_generator(bad, method, "SYNTHETIC_FIXTURE")
        self.assertEqual(h, joblib.hash(p))

    def test_generator_cannot_learn_from_validation(self):
        p = self.fitted()
        v = p.transform_mixed_type(self.validation())
        with self.assertRaises(PermissionError):
            p.generator_input(v, "CTGAN")

    def test_raw_adapter_and_double_guard_rejection(self):
        policy = io.load_json(io.ROOT / "configs/feature_policy.json")
        raw = self.batch.features.copy().fillna(50).astype(str).reset_index()
        raw["Start_Time"] = "2019-01-01"
        raw["Weather_Timestamp"] = "2019-01-02"
        raw["Severity"] = "2"
        raw["Source"] = "fixture"
        b = prepare_raw_records(raw, "TRAIN", policy, [])
        self.assertTrue(b.features[WEATHER].isna().all().all())
        with self.assertRaises(ValueError):
            prepare_raw_records(b, "TRAIN", policy, [], "GUARDED")

    def test_invalid_config_and_discrete_time(self):
        with self.assertRaises(ValueError):
            PipelineConfig(representation="P2_LIGHTGBM")
        with self.assertRaises(ValueError):
            PipelineConfig(fit_scope="FOLD_TRAIN")
        with self.assertRaises(ValueError):
            components_to_cyclical(
                pd.DataFrame({"Hour": [0.5], "DayOfWeek": [0], "Month": [1]})
            )


if __name__ == "__main__":
    unittest.main()
