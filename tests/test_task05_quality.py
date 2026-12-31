"""Small artificial contract fixtures, never synthetic model-training data."""

import importlib.util
import tempfile
import unittest
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "quality_audit", ROOT / "src/05_data_quality_audit.py"
)
AUDIT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(AUDIT)


class QualityContractTest(unittest.TestCase):
    def test_actual_sql_pipeline(self):
        schema = pd.read_csv(ROOT / "reports/tables/dataset_schema.csv")
        base = {column: "" for column in schema.column}
        base.update(
            ID="fixture-one",
            Source="fixture-source",
            Severity="2",
            Start_Time="2020-01-01 12:00:00",
            End_Time="2019-12-31 12:00:00",
            Weather_Timestamp="2020-01-01 12:01:00",
            State="OH",
            Street="Fixture Street",
            Country="US",
            Timezone="US/Eastern",
            Start_Lat="40",
            Start_Lng="-74",
        )
        base.update(
            {
                "Humidity(%)": "101",
                "Pressure(in)": "0",
                "Temperature(F)": "207",
            }
        )
        frame = pd.DataFrame(
            [
                dict(base),
                dict(base),
                dict(base, Severity="3"),
                dict(base, ID="fixture-two"),
            ]
        )
        columns = list(frame)
        frame["raw_row_index"] = np.arange(4, dtype=np.int64)
        frame["_hfull"] = pd.util.hash_pandas_object(
            frame[columns], index=False
        ).to_numpy()
        frame["_hnontarget"] = pd.util.hash_pandas_object(
            frame[[c for c in columns if c != "Severity"]], index=False
        ).to_numpy()
        # Deliberately collide every candidate hash. Real-column verification
        # must still find only the genuinely equal records.
        frame["_hfull"] = np.uint64(42)
        frame["_hnontarget"] = np.uint64(42)
        for source, dest in [
            ("Start_Time", "_start"),
            ("End_Time", "_end"),
            ("Weather_Timestamp", "_weather"),
        ]:
            frame[dest] = pd.to_datetime(
                frame[source], format="mixed", errors="coerce"
            )
        frame["_partition"] = "TRAIN"
        original_tables, original_quality = AUDIT.TABLE, AUDIT.QUALITY
        with tempfile.TemporaryDirectory() as directory:
            AUDIT.TABLE = AUDIT.QUALITY = Path(directory)
            schema.to_csv(AUDIT.TABLE / "dataset_schema.csv", index=False)
            db = duckdb.connect()
            try:
                db.register("batch", frame)
                db.execute("CREATE TABLE records AS SELECT * FROM batch")
                full, non_target, ids = AUDIT.duplicates(
                    db, {"column_names": columns, "shape": [4, 46]}
                )
                self.assertEqual(
                    (full["duplicate_groups"], full["excess_rows"]), (1, 1)
                )
                self.assertEqual(non_target["excess_rows"], 2)
                self.assertEqual(ids["duplicate_ids_differing_content"], 1)
                self.assertEqual(AUDIT.strict_repeats(db)["groups"], 1)
                conflicts = AUDIT.conflicts(db)
                self.assertEqual(
                    (
                        conflicts.iloc[0].group_count,
                        conflicts.iloc[0].affected_rows,
                    ),
                    (1, 3),
                )
                numerical, _, dates = AUDIT.validity(db, {"shape": [4, 46]})
                self.assertEqual(
                    numerical.loc[
                        numerical.rule_type.eq("HARD_INVALID")
                        & numerical.feature.eq("Humidity(%)"),
                        "affected_count",
                    ].sum(),
                    4,
                )
                self.assertEqual(
                    numerical.loc[
                        numerical.rule_type.eq("HARD_INVALID")
                        & numerical.feature.eq("Temperature(F)"),
                        "affected_count",
                    ].sum(),
                    0,
                )
                self.assertEqual(
                    numerical.loc[
                        numerical.rule_type.eq("SUSPICIOUS")
                        & numerical.feature.eq("Temperature(F)"),
                        "affected_count",
                    ].sum(),
                    4,
                )
                self.assertEqual(
                    dates.loc[
                        dates.rule_id.eq("D_WEATHER_FUTURE"), "affected_count"
                    ].item(),
                    4,
                )
                train_quality = AUDIT.train_quality(
                    db, ["Humidity(%)", "Temperature(F)"], schema
                )
                self.assertTrue(
                    train_quality.loc[
                        train_quality.feature.eq("Humidity(%)"),
                        "zero_variance",
                    ].item()
                )
                self.assertEqual(
                    train_quality.loc[
                        train_quality.feature.eq("Humidity(%)"),
                        "most_frequent_value",
                    ].item(),
                    "101",
                )
                AUDIT.exclusions(db)
                self.assertEqual(
                    db.execute(
                        "SELECT raw_row_index FROM proposed_exclusions ORDER BY raw_row_index"
                    ).fetchall(),
                    [(0,), (1,), (2,)],
                )
                self.assertEqual(
                    db.execute(
                        "SELECT Severity FROM records WHERE raw_row_index=2"
                    ).fetchone()[0],
                    "3",
                )
                future = frame.iloc[[0]].copy()
                future["raw_row_index"] = 4
                future["Start_Time"] = "2022-01-01 12:00:00"
                future["_start"] = pd.Timestamp("2022-01-01 12:00:00")
                future["_partition"] = "TEST"
                future["Severity"] = "4"
                db.register("future_batch", future)
                db.execute("INSERT INTO records SELECT * FROM future_batch")
                AUDIT.duplicates(
                    db, {"column_names": columns, "shape": [5, 46]}
                )
                AUDIT.strict_repeats(db)
                AUDIT.conflicts(db)
                AUDIT.exclusions(db)
                self.assertEqual(
                    db.execute(
                        "SELECT raw_row_index FROM proposed_exclusions ORDER BY raw_row_index"
                    ).fetchall(),
                    [(0,), (1,), (2,)],
                )
            finally:
                db.close()
                AUDIT.TABLE, AUDIT.QUALITY = original_tables, original_quality

    def test_haversine_distance(self):
        self.assertLess(AUDIT.haversine((40, -74), (40.0001, -74)), 100)
        self.assertGreater(AUDIT.haversine((40, -74), (40.01, -74)), 100)


if __name__ == "__main__":
    unittest.main()
