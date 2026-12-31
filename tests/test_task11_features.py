"""Behavior fixtures without project data access or classifier training."""

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from feature_transformers import (
    FeatureRepresentation,
    IndependentNoWeatherImputer,
    SafeRobustScaler,
    binary,
    temporal_features,
)


class Features(unittest.TestCase):
    def test_recorded_cyclical_components(self):
        x = pd.Series(
            [
                "2024-01-01 00:00:00",
                "2024-01-01 00:00:00",
                "2024-12-29 23:00:00",
            ]
        )
        t, c = temporal_features(x)
        self.assertEqual(c.DayOfWeek.tolist(), [0, 0, 6])
        np.testing.assert_array_equal(t.iloc[0], t.iloc[1])
        self.assertEqual(t.iloc[0].Hour_Cos, 1)
        self.assertEqual(t.iloc[0].Month_Sin, 0)
        for a, b in [(0, 1), (2, 3), (4, 5)]:
            np.testing.assert_allclose(
                t.iloc[:, a] ** 2 + t.iloc[:, b] ** 2, 1
            )

    def test_zero_iqr_nonconstant_and_constant(self):
        x = np.array(
            [[0, 5, 1], [0, 5, 2], [0, 5, 3], [0, 5, 4], [20, 5, 5]],
            dtype=float,
        )
        s = SafeRobustScaler().fit(x)
        self.assertEqual(
            s.strategy_.tolist(),
            ["STANDARD_FALLBACK", "CONSTANT_SCALE_ONE", "ROBUST_IQR"],
        )
        self.assertEqual(s.scale_[1], 1)
        self.assertEqual(s.center_[0], 4)
        np.testing.assert_allclose(
            s.inverse_transform(s.transform(x)), x, atol=1e-12
        )
        np.testing.assert_array_equal(s.transform(x)[:, 1], 0)

    def test_scaler_fit_transform_isolation(self):
        x = np.arange(15, dtype=float).reshape(5, 3)
        s = SafeRobustScaler().fit(x)
        before = (s.center_.copy(), s.scale_.copy())
        s.transform(np.full((2, 3), 1e8))
        np.testing.assert_array_equal(s.center_, before[0])
        np.testing.assert_array_equal(s.scale_, before[1])

    def test_unknown_category_and_embedding_dimensions(self):
        x = pd.DataFrame(
            {
                "Start_Lat": [30.0, 31.0, 32.0],
                "State": ["CA", "TX", "CA"],
                "Bump": [False, True, False],
            }
        )
        t, _ = temporal_features(pd.Series(["2020-01-01"] * 3))
        p = FeatureRepresentation(list(x)).fit(x, t)
        v = x.iloc[:1].copy()
        v["State"] = "UNSEEN"
        before = p.encoder_.categories_[0].copy()
        z = p.transform(v, t.iloc[:1], "P1_PERCEPTRON")
        self.assertEqual(z[0, :2].nnz, 0)
        q = p.transform(v, t.iloc[:1], "P3_TABNET")
        self.assertEqual(q[0, 0], 0)
        self.assertEqual(p.cat_dims_, [3])
        np.testing.assert_array_equal(p.encoder_.categories_[0], before)

    def test_boolean_domain(self):
        np.testing.assert_array_equal(
            binary(pd.DataFrame({"x": [False, True]})).x, [0, 1]
        )
        for values in [[0, 0.5], [0, None], [0, 2]]:
            with self.assertRaises(ValueError):
                binary(pd.DataFrame({"x": values}))

    def test_no_weather_independence(self):
        x = pd.DataFrame({"Start_Lat": [30.0, 32.0], "State": ["CA", "TX"]})
        p = IndependentNoWeatherImputer().fit(x)
        a = x.assign(**{"Temperature(F)": [0.0, 9999.0]})
        b = x.assign(**{"Temperature(F)": [float("nan"), -9999.0]})
        pd.testing.assert_frame_equal(p.transform(a), p.transform(b))
        with self.assertRaises(ValueError):
            IndependentNoWeatherImputer().fit(a)


if __name__ == "__main__":
    unittest.main()
