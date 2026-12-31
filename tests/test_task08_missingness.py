"""Small analysis fixtures; no experimental masking of real training data."""

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from missingness_methods import (
    category,
    indicator_statistics,
    reconstruct,
    required_cells,
)


class MissingnessContracts(unittest.TestCase):
    def test_reconstruction_and_counts(self):
        frame = pd.DataFrame(
            {"a": [np.nan, 1.0, np.nan], "b": [True, None, False]},
            index=pd.Index([10, 20, 30], name="raw_row_index"),
        )
        prov = pd.DataFrame(
            [
                (10, "a", "NATURAL_MISSING"),
                (20, "b", "TIMESTAMP_MASKED"),
                (30, "a", "INVALID_TO_MISSING"),
            ],
            columns=["raw_row_index", "feature", "cause"],
        )
        masks = reconstruct(frame, prov)
        self.assertTrue(masks["GUARDED"].equals(frame.isna()))
        self.assertEqual(
            sum(
                int(masks[c].values.sum())
                for c in [
                    "NATURAL_MISSING",
                    "INVALID_TO_MISSING",
                    "TIMESTAMP_MASKED",
                ]
            ),
            3,
        )
        self.assertFalse(masks["INJECTED_MISSING"].any().any())
        with self.assertRaises(ValueError):
            reconstruct(frame, pd.concat([prov, prov.iloc[[0]]]))

    def test_constant_correlations_and_count_overflow(self):
        mask = pd.DataFrame(
            {
                "a": [True] * 300,
                "b": [False] * 300,
                "c": [True] * 150 + [False] * 150,
            }
        )
        counts, corr = indicator_statistics(mask)
        self.assertEqual(counts.loc["a", "a"], 300)
        self.assertEqual(counts.loc["a", "c"], 150)
        self.assertTrue(corr.a.isna().all())
        self.assertTrue(corr.b.isna().all())
        self.assertAlmostEqual(corr.loc["c", "c"], 1)

    def test_exact_injection_denominators(self):
        self.assertEqual(required_cells(211695, 150000 * 29, "0.05"), 5805)
        self.assertEqual(required_cells(237954, 250000 * 29, "0.05"), 124546)
        self.assertEqual(required_cells(237954, 250000 * 29, "0.055"), 160796)
        self.assertEqual(required_cells(0, 29, "0.05"), 2)
        self.assertEqual(required_cells(100, 100, "0.05"), 0)

    def test_reporting_category_boundaries(self):
        self.assertEqual(
            [category(x) for x in [0, 1, 5, 20, 50, 80]],
            ["NONE", "LOW", "MODERATE", "HIGH", "VERY_HIGH", "EXTREME"],
        )


if __name__ == "__main__":
    unittest.main()
