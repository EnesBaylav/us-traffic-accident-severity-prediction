"""Tiny eligibility/split/provenance/IO fixtures, not model-training data."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from controlled_missingness import (
    NUM_WEATHER,
    block_keys,
    chronological_membership,
    eligibility,
    inject,
    sample_cells,
    validate_injection,
)
from imputation_experiment_io import (
    FitTransformReader,
    load_evaluation_truth,
    sha,
)
from missingness_methods import reconstruct


class InjectionContracts(unittest.TestCase):
    def test_registered_truth_requires_fixed_prediction_coverage(self):
        cache = (ROOT / ".cache").resolve()
        with tempfile.TemporaryDirectory(
            dir=cache, prefix="task09_gate_"
        ) as directory:
            folder = Path(directory).resolve()
            self.assertTrue(folder.is_relative_to(cache))
            truth = pd.DataFrame(
                {
                    "raw_row_index": [1],
                    "feature_name": ["Temperature(F)"],
                    "original_observed_value": ["20.0"],
                    "data_type": ["float64"],
                }
            )
            keys = truth[["raw_row_index", "feature_name"]]
            predictions = keys.assign(predicted_value=19.0)
            files = {}
            for name, frame in [
                ("TRUTH", truth),
                ("MASK", keys),
                ("PREDICTIONS", predictions),
            ]:
                path = folder / (name.lower() + ".parquet")
                with duckdb.connect() as db:
                    db.register("fixture", frame)
                    escaped = path.as_posix().replace("'", "''")
                    db.execute(
                        "COPY fixture TO '" + escaped + "' (FORMAT PARQUET)"
                    )
                files[name] = {
                    "path": path.relative_to(ROOT).as_posix(),
                    "sha256": sha(path),
                }
            experiment = folder / "experiment.json"
            experiment.write_text(
                json.dumps({"scenarios": {"FIXTURE": {"files": files}}}),
                encoding="utf-8",
            )
            receipt = folder / "receipt.json"
            receipt.write_text(
                json.dumps(
                    {
                        "status": "PREDICTIONS_LOCKED",
                        "experiment_id": "FIXTURE",
                        "experiment_manifest_sha256": sha(experiment),
                        "prediction_path": files["PREDICTIONS"]["path"],
                        "prediction_sha256": files["PREDICTIONS"]["sha256"],
                    }
                ),
                encoding="utf-8",
            )
            restored = load_evaluation_truth(
                ROOT, files["TRUTH"], "FIXTURE", receipt, experiment
            )
            self.assertEqual(
                restored.original_observed_value.tolist(), ["20.0"]
            )
            with self.assertRaises(PermissionError):
                load_evaluation_truth(
                    ROOT,
                    {"path": "wrong_truth.parquet", "sha256": "wrong"},
                    "FIXTURE",
                    receipt,
                    experiment,
                )
            (folder / "predictions.parquet").write_bytes(
                b"changed fixed output"
            )
            with self.assertRaises(PermissionError):
                load_evaluation_truth(
                    ROOT, files["TRUTH"], "FIXTURE", receipt, experiment
                )

    def test_eligibility_uniform_and_reconciliation(self):
        x = pd.DataFrame(
            {f: [10.0, 20.0, 30.0, np.nan] for f in NUM_WEATHER},
            index=pd.Index([1, 2, 3, 4], name="raw_row_index"),
        )
        x["Humidity(%)"] = [50.0, 60.0, 70.0, 80.0]
        m = pd.DataFrame(
            {
                "Weather_Availability_Group": [
                    "BEFORE_START",
                    "AT_START",
                    "AFTER_START",
                    "UNKNOWN",
                ]
            },
            index=x.index,
        )
        flags = pd.DataFrame(
            [
                {
                    "raw_row_index": 1,
                    "feature": "Wind_Speed(mph)",
                    "category": "SUSPICIOUS",
                }
            ]
        )
        e = eligibility(x, m, flags, NUM_WEATHER)
        self.assertFalse(e.loc[1, "Wind_Speed(mph)"])
        self.assertFalse(e.loc[[3, 4]].any().any())
        keys = sample_cells(e, 5, 42)
        self.assertTrue(keys.equals(sample_cells(e, 5, 42)))
        masked, mask, truth = inject(x, keys, "FIXTURE")
        self.assertTrue(validate_injection(x, masked, keys, truth, e))
        self.assertFalse(
            mask.duplicated(["raw_row_index", "feature_name"]).any()
        )
        existing = []
        for i, f in zip(*np.where(x.isna())):
            existing.append(
                dict(
                    raw_row_index=x.index[i],
                    feature=x.columns[f],
                    cause="NATURAL_MISSING",
                )
            )
        prov = pd.concat(
            [
                pd.DataFrame(existing),
                keys.rename(columns={"feature_name": "feature"}).assign(
                    cause="INJECTED_MISSING"
                ),
            ],
            ignore_index=True,
        )
        masks = reconstruct(masked, prov)
        self.assertEqual(int(masks["INJECTED_MISSING"].values.sum()), 5)
        self.assertEqual(
            int(masks["NATURAL_MISSING"].values.sum()),
            int(x.isna().values.sum()),
        )
        with self.assertRaises(ValueError):
            inject(x, pd.concat([keys, keys.iloc[[0]]]), "DUPLICATE")

    def test_chronological_timestamp_ties(self):
        m = pd.DataFrame(
            {"Start_Time": ["2020-01-01"] * 7 + ["2020-01-02"] * 3},
            index=pd.Index(range(10), name="raw_row_index"),
        )
        fit, ev, boundary = chronological_membership(m)
        self.assertEqual((len(fit), len(ev)), (7, 3))
        self.assertFalse(set(fit) & set(ev))
        self.assertTrue(
            pd.to_datetime(m.loc[fit, "Start_Time"]).max() < boundary
        )

    def test_block_masking(self):
        weather = NUM_WEATHER + ["Wind_Direction", "Weather_Condition"]
        e = pd.DataFrame(True, index=np.arange(20), columns=weather)
        e.loc[0, "Wind_Speed(mph)"] = False
        keys, pool, rows = block_keys(
            e, weather, np.random.SeedSequence([42, 3])
        )
        self.assertEqual(len(pool), 19)
        self.assertEqual(len(rows), 1)
        self.assertEqual(len(keys), 9)
        self.assertFalse((keys.raw_row_index == 0).any())
        self.assertTrue(
            keys.groupby("raw_row_index").feature_name.nunique().eq(9).all()
        )

    def test_truth_isolation_gate(self):
        reader = FitTransformReader(
            ROOT, ["data/interim/prepared/train_guarded.parquet"]
        )
        with self.assertRaises(PermissionError):
            reader.read(
                "data/interim/injection/academic_injection_truth.parquet"
            )
        with self.assertRaises(PermissionError):
            load_evaluation_truth(ROOT, {}, "FIXTURE")


if __name__ == "__main__":
    unittest.main()
