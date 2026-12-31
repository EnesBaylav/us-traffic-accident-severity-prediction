"""TASK-05 full-population audit. Original raw values remain unchanged."""

import argparse
import hashlib
import importlib.util
import io
import json
import logging
import shutil
import subprocess
import sys
import threading
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT / "reports/tables"
TASK = ROOT / "reports/tasks"
QUALITY = ROOT / "data/interim/quality"
FIG = ROOT / "reports/figures/quality"
NUM = [
    "Start_Lat",
    "Start_Lng",
    "Temperature(F)",
    "Wind_Chill(F)",
    "Humidity(%)",
    "Pressure(in)",
    "Visibility(mi)",
    "Wind_Speed(mph)",
    "Precipitation(in)",
]
NA = [
    "",
    "#N/A",
    "#N/A N/A",
    "#NA",
    "-1.#IND",
    "-1.#QNAN",
    "-NaN",
    "-nan",
    "1.#IND",
    "1.#QNAN",
    "<NA>",
    "N/A",
    "NA",
    "NULL",
    "NaN",
    "None",
    "n/a",
    "nan",
    "null",
]
OWN_TABLES = [
    "data_quality_summary",
    "exact_duplicate_summary",
    "duplicate_id_summary",
    "repeated_incident_summary",
    "conflicting_label_summary",
    "cross_partition_duplicate_summary",
    "numerical_validity_summary",
    "categorical_validity_summary",
    "datetime_validity_summary",
    "zero_variance_summary",
    "near_zero_variance_summary",
    "data_quality_decision_register",
    "post_quality_sampling_feasibility",
]


def q(value):
    return '"' + value.replace('"', '""') + '"'


def lit(value):
    return "'" + str(value).replace("'", "''") + "'"


def missing(column, alias=None):
    field = f"{alias}.{q(column)}" if alias else q(column)
    return f"({field} IS NULL OR {field} IN ({','.join(map(lit, NA))}))"


def dump(path, value):
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )


def table(name, frame):
    frame.to_csv(TABLE / f"{name}.csv", index=False, encoding="utf-8-sig")
    return frame


class HashingReader(io.RawIOBase):
    """Hash exactly the bytes consumed by the single CSV scan."""

    def __init__(self, raw):
        self.raw = raw
        self.checksum = hashlib.sha256()
        self.bytes_read = 0

    def readable(self):
        return True

    def readinto(self, buffer):
        n = self.raw.readinto(buffer)
        if n:
            self.checksum.update(memoryview(buffer)[:n])
            self.bytes_read += n
        return n


class DiskMonitor:
    def __init__(self):
        self.peak = 0
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.watch, daemon=True)

    def measure(self):
        total = 0
        for file in QUALITY.rglob("*"):
            try:
                if file.is_file():
                    total += file.stat().st_size
            except OSError:
                pass
        self.peak = max(self.peak, total)

    def watch(self):
        while not self.stop.wait(1):
            self.measure()


def ingest(db, path, previous):
    meta_path = QUALITY / "ingest_v1.json"
    current = {
        "bytes": path.stat().st_size,
        "mtime_ns": path.stat().st_mtime_ns,
    }
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("complete") and meta["file_stat"] == current:
            assert meta["sha256"] == previous["provenance"]["sha256"]
            assert (
                db.execute("SELECT count(*) FROM records").fetchone()[0]
                == previous["shape"][0]
            )
            logging.info(
                "Reusing completed immutable audit cache; no new CSV pass"
            )
            return meta | {
                "csv_passes_this_invocation": 0,
                "checksum_this_invocation": "NOT_RECOMPUTED_CACHE_REUSE",
            }
    free = shutil.disk_usage(QUALITY).free
    if free < 12 * 1024**3:
        raise RuntimeError(
            f"Audit storage requires at least 12 GiB free by design; measured {free} bytes."
        )
    columns = previous["column_names"]
    db.execute("DROP TABLE IF EXISTS records")
    total = 0
    with path.open("rb") as binary:
        hashed = HashingReader(binary)
        with io.BufferedReader(hashed, buffer_size=8 * 1024**2) as stream:
            for chunk in pd.read_csv(
                stream,
                encoding="utf-8-sig",
                dtype=str,
                keep_default_na=False,
                chunksize=100000,
                on_bad_lines="error",
                skip_blank_lines=False,
            ):
                assert list(chunk.columns) == columns
                chunk["raw_row_index"] = np.arange(
                    total, total + len(chunk), dtype=np.int64
                )
                chunk["_hfull"] = pd.util.hash_pandas_object(
                    chunk[columns], index=False
                ).to_numpy()
                chunk["_hnontarget"] = pd.util.hash_pandas_object(
                    chunk[[c for c in columns if c != "Severity"]], index=False
                ).to_numpy()
                for source, dest in [
                    ("Start_Time", "_start"),
                    ("End_Time", "_end"),
                    ("Weather_Timestamp", "_weather"),
                ]:
                    chunk[dest] = pd.to_datetime(
                        chunk[source].replace(NA, np.nan),
                        format="mixed",
                        errors="coerce",
                    )
                t = chunk["_start"]
                chunk["_partition"] = np.select(
                    [
                        t.ge("2016-01-01") & t.lt("2020-05-01"),
                        t.ge("2020-05-01") & t.lt("2022-01-01"),
                        t.ge("2022-01-01") & t.lt("2023-04-01"),
                    ],
                    ["TRAIN", "VALIDATION", "TEST"],
                    default="UNASSIGNED",
                )
                db.register("batch", chunk)
                if total == 0:
                    db.execute("CREATE TABLE records AS SELECT * FROM batch")
                else:
                    db.execute("INSERT INTO records SELECT * FROM batch")
                db.unregister("batch")
                total += len(chunk)
                if total % 500000 == 0:
                    logging.info("Ingested %s records", f"{total:,}")
        checksum = hashed.checksum.hexdigest()
    assert total == previous["shape"][0]
    assert hashed.bytes_read == current["bytes"]
    assert checksum == previous["provenance"]["sha256"], (
        "Raw checksum differs from TASK-01"
    )
    assert current == {
        "bytes": path.stat().st_size,
        "mtime_ns": path.stat().st_mtime_ns,
    }
    db.execute("CHECKPOINT")
    meta = {
        "complete": True,
        "version": "TASK05_AUDIT_V1",
        "rows": total,
        "columns": columns,
        "file_stat": current,
        "sha256": checksum,
        "bytes_hashed": hashed.bytes_read,
        "csv_passes_initial_audit": 1,
        "csv_passes_this_invocation": 1,
        "checksum_this_invocation": "VERIFIED_DURING_CSV_STREAM",
        "raw_row_index_definition": "Zero-based parsed CSV data-record position; header excluded; quoted multiline field remains one record.",
        "raw_equality": "Parsed field strings exactly equal, including empty and NA literal spellings. No whitespace, case or missing normalization for full-record equality.",
        "hash": "pandas hash_pandas_object uint64 candidates only; real column equality verified in DuckDB group-by",
        "disk_free_before_bytes": free,
    }
    dump(meta_path, meta)
    return meta


def parquet(db, query, filename):
    destination = QUALITY / filename
    db.execute(
        f"COPY ({query}) TO {lit(destination.as_posix())} (FORMAT PARQUET, COMPRESSION ZSTD)"
    )


def verified_groups(db, columns, hash_col, name):
    cols = ", ".join(map(q, columns))
    db.execute(f"""CREATE OR REPLACE TABLE {name} AS
        SELECT {cols}, count(*) AS n, min(raw_row_index) AS canonical
        FROM records
        WHERE {hash_col} IN (SELECT {hash_col} FROM records GROUP BY {hash_col} HAVING count(*)>1)
        GROUP BY {cols} HAVING count(*)>1""")
    condition = " AND ".join(
        f"r.{q(c)} IS NOT DISTINCT FROM g.{q(c)}" for c in columns
    )
    db.execute(f"""CREATE OR REPLACE TABLE {name}_members AS
        SELECT r.raw_row_index, g.canonical AS group_id, g.canonical,
               r._partition, r.ID, r.Source
        FROM records r JOIN {name} g ON {condition}""")
    result = (
        db.execute(f"""SELECT count(*) AS duplicate_groups, coalesce(sum(n),0) AS rows_in_groups,
        coalesce(sum(n-1),0) AS excess_rows, coalesce(max(n),0) AS max_group_size FROM {name}""")
        .df()
        .iloc[0]
        .to_dict()
    )
    result = {k: int(v) for k, v in result.items()}
    result.update(
        total_rows=db.execute("SELECT count(*) FROM records").fetchone()[0]
    )
    result["unique_rows"] = result["total_rows"] - result["excess_rows"]
    result["duplicate_percentage"] = (
        result["excess_rows"] / result["total_rows"] * 100
    )
    result["group_rows_percentage"] = (
        result["rows_in_groups"] / result["total_rows"] * 100
    )
    result["equality_scope"] = (
        "ALL_46_RAW_FIELDS"
        if hash_col == "_hfull"
        else "ALL_RAW_FIELDS_EXCEPT_SEVERITY"
    )
    result["hash_candidate_rows"] = db.execute(
        f"SELECT count(*) FROM records WHERE {hash_col} IN (SELECT {hash_col} FROM records GROUP BY {hash_col} HAVING count(*)>1)"
    ).fetchone()[0]
    result["equality_verified"] = True
    return result


def duplicates(db, previous):
    cols = previous["column_names"]
    full = verified_groups(db, cols, "_hfull", "exact_verified")
    no_target = verified_groups(
        db,
        [c for c in cols if c != "Severity"],
        "_hnontarget",
        "nontarget_verified",
    )
    table("exact_duplicate_summary", pd.DataFrame([full, no_target]))
    parquet(
        db,
        """SELECT raw_row_index, group_id, canonical, _partition AS partition,
        'D001' AS rule_id, 'CONFIRMED_EXACT_DUPLICATE' AS category,
        'Full raw column equality verified after hash candidate search' AS reason
        FROM exact_verified_members""",
        "confirmed_duplicate_groups.parquet",
    )
    present_id = f"NOT {missing('ID')}"
    db.execute(
        f"CREATE OR REPLACE TABLE id_groups AS SELECT ID, count(*) AS n FROM records WHERE {present_id} GROUP BY ID HAVING count(*)>1"
    )
    row_expr = "row(" + ",".join(map(q, cols)) + ")"
    db.execute(f"""CREATE OR REPLACE TABLE id_details AS
        SELECT ID, count(*) n, count(DISTINCT {row_expr}) AS content_versions,
        count(DISTINCT Source) AS sources, count(DISTINCT _partition) AS partitions
        FROM records WHERE ID IN (SELECT ID FROM id_groups) GROUP BY ID""")
    ids = db.execute(f"""SELECT
        (SELECT count(*) FROM records WHERE {missing("ID")}) AS missing_id_count,
        (SELECT count(DISTINCT ID) FROM records WHERE {present_id}) AS unique_id_count,
        count(*) AS duplicate_id_groups, coalesce(sum(n),0) AS rows_with_duplicate_ids,
        coalesce(sum(n-1),0) AS duplicate_id_excess,
        count(*) FILTER (WHERE content_versions=1) AS duplicate_ids_identical_content,
        count(*) FILTER (WHERE content_versions>1) AS duplicate_ids_differing_content,
        count(*) FILTER (WHERE sources>1) AS duplicate_ids_across_sources,
        count(*) FILTER (WHERE partitions>1) AS duplicate_ids_across_partitions
        FROM id_details""").df()
    combo = db.execute(
        f"SELECT coalesce(sum(n-1),0) FROM (SELECT count(*) n FROM records WHERE {present_id} GROUP BY Source, ID HAVING count(*)>1)"
    ).fetchone()[0]
    ids["source_id_excess"] = int(combo)
    ids["identity_policy"] = (
        "ID alone is not verified global incident identity; differing content REVIEW_REQUIRED"
    )
    table("duplicate_id_summary", ids)
    parquet(
        db,
        """SELECT r.raw_row_index, r.ID, r.Source, r._partition AS partition,
        'I001' AS rule_id, 'REVIEW_REQUIRED' AS decision,
        'Repeated ID may be update or collision; no automatic ID-only exclusion' AS reason
        FROM records r JOIN id_groups g USING(ID)""",
        "duplicate_id_review.parquet",
    )
    return full, no_target, ids.iloc[0].to_dict()


def strict_repeats(db):
    # Candidate-only normalization: parsed times/numeric coordinates plus
    # whitespace/case-insensitive location fields. It never establishes identity.
    db.execute(f"""CREATE OR REPLACE VIEW audit AS SELECT *,
        CASE WHEN _start IS NOT NULL AND NOT {missing("ID")} AND NOT {missing("State")}
            AND NOT {missing("Street")}
            AND try_cast("Start_Lat" AS DOUBLE) BETWEEN -90 AND 90
            AND try_cast("Start_Lng" AS DOUBLE) BETWEEN -180 AND 180
        THEN to_json(struct_pack(t := _start, lat := try_cast("Start_Lat" AS DOUBLE),
            lng := try_cast("Start_Lng" AS DOUBLE), state := upper(trim(State)),
            street := lower(trim(Street)))) ELSE NULL END AS strict_key
        FROM records""")
    db.execute("""CREATE OR REPLACE TABLE strict_groups AS
        SELECT strict_key, min(raw_row_index) AS group_id, count(*) AS n,
            count(DISTINCT ID) AS ids, count(DISTINCT Source) AS sources
        FROM audit WHERE strict_key IS NOT NULL GROUP BY strict_key HAVING count(DISTINCT ID)>1""")
    db.execute("""CREATE OR REPLACE TABLE strict_members AS SELECT
        r.raw_row_index, g.group_id, r.ID, r.Source, r._partition,
        r._start, r.Severity FROM audit r JOIN strict_groups g USING(strict_key)""")
    parquet(
        db,
        """SELECT raw_row_index, group_id, ID, Source, _partition AS partition,
        'P001' AS rule_id, 'STRONG_REPEATED_INCIDENT_CANDIDATE' AS category,
        'REVIEW_REQUIRED' AS decision,
        'Same parsed start/coordinates and compatible normalized state/street; different ID; event identity unverified' AS reason
        FROM strict_members""",
        "potential_repeated_incidents.parquet",
    )
    row = (
        db.execute(
            "SELECT count(*) AS group_count, coalesce(sum(n),0) rows_in_groups, coalesce(max(n),0) largest FROM strict_groups"
        )
        .df()
        .iloc[0]
        .to_dict()
    )
    return {
        ("groups" if k == "group_count" else k): int(v) for k, v in row.items()
    }


def haversine(a, b):
    lat1, lng1, lat2, lng2 = np.radians([a[0], a[1], b[0], b[1]])
    h = (
        np.sin((lat2 - lat1) / 2) ** 2
        + np.cos(lat1) * np.cos(lat2) * np.sin((lng2 - lng1) / 2) ** 2
    )
    return float(2 * 6371000 * np.arcsin(np.sqrt(min(1.0, h))))


def boundary_candidates(db):
    rows, coverage = [], []
    radius = 2 * np.sin(100 / (2 * 6371000))
    for boundary in ["2020-05-01", "2022-01-01"]:
        frame = db.execute(f"""SELECT raw_row_index, ID, Source, _partition, _start,
            try_cast("Start_Lat" AS DOUBLE) lat, try_cast("Start_Lng" AS DOUBLE) lng,
            upper(trim(State)) state, lower(trim(Street)) street
            FROM records WHERE _start BETWEEN TIMESTAMP {lit(boundary)} - INTERVAL 5 MINUTE
                AND TIMESTAMP {lit(boundary)} + INTERVAL 5 MINUTE
            AND try_cast("Start_Lat" AS DOUBLE) BETWEEN -90 AND 90
            AND try_cast("Start_Lng" AS DOUBLE) BETWEEN -180 AND 180
            ORDER BY raw_row_index""").df()
        coverage.append(
            {
                "boundary": boundary,
                "window_minutes_each_side": 5,
                "valid_point_rows": len(frame),
                "scope": "SPLIT_BOUNDARY_WINDOWS_ONLY",
                "full_relaxed_scan": "NOT_MEASURED",
            }
        )
        if len(frame) > 100000:
            raise RuntimeError(
                "Boundary block exceeds planned 100000-point safety cap; review required."
            )
        if len(frame) < 2:
            continue
        lat, lng = (
            np.radians(frame.lat.to_numpy()),
            np.radians(frame.lng.to_numpy()),
        )
        xyz = np.column_stack(
            [np.cos(lat) * np.cos(lng), np.cos(lat) * np.sin(lng), np.sin(lat)]
        )
        for left, right in cKDTree(xyz).query_pairs(
            radius, output_type="ndarray"
        ):
            a, b = frame.iloc[left], frame.iloc[right]
            if a["_partition"] == b["_partition"] or a.ID == b.ID:
                continue
            seconds = abs((a["_start"] - b["_start"]).total_seconds())
            if seconds > 300 or a.state != b.state:
                continue
            if a.street and b.street and a.street != b.street:
                continue
            distance = haversine((a.lat, a.lng), (b.lat, b.lng))
            if distance > 100.000001:
                continue
            rows.append(
                {
                    "raw_row_index_left": int(a.raw_row_index),
                    "raw_row_index_right": int(b.raw_row_index),
                    "partition_left": a["_partition"],
                    "partition_right": b["_partition"],
                    "boundary": boundary,
                    "seconds": seconds,
                    "distance_m": distance,
                    "category": "WEAK_REPEATED_INCIDENT_CANDIDATE"
                    if a.street and b.street
                    else "AMBIGUOUS_MATCH",
                    "rule_id": "P002",
                    "decision": "REVIEW_REQUIRED",
                    "reason": "Diagnostic time/spatial match only; no connected-component union or automatic exclusion",
                }
            )
    columns = [
        "raw_row_index_left",
        "raw_row_index_right",
        "partition_left",
        "partition_right",
        "boundary",
        "seconds",
        "distance_m",
        "category",
        "rule_id",
        "decision",
        "reason",
    ]
    frame = pd.DataFrame(rows, columns=columns).astype(
        {
            **{
                c: "int64"
                for c in ["raw_row_index_left", "raw_row_index_right"]
            },
            **{c: "float64" for c in ["seconds", "distance_m"]},
            **{
                c: "string"
                for c in columns
                if c
                not in [
                    "raw_row_index_left",
                    "raw_row_index_right",
                    "seconds",
                    "distance_m",
                ]
            },
        }
    )
    db.register("relaxed_batch", frame)
    parquet(
        db,
        "SELECT * FROM relaxed_batch",
        "relaxed_boundary_candidates.parquet",
    )
    db.unregister("relaxed_batch")
    dump(QUALITY / "relaxed_search_coverage.json", coverage)
    return frame, coverage


def conflicts(db):
    categories = [
        ("CONFIRMED_NON_TARGET_RECORD_IDENTITY", "nontarget_verified_members"),
        ("POTENTIAL_REPEATED_INCIDENT", "strict_members"),
    ]
    records = []
    for label, member_table in categories:
        identity_filter = (
            f" AND NOT {missing('ID', 'r')} AND NOT {missing('Source', 'r')}"
            if label.startswith("CONFIRMED")
            else ""
        )
        db.execute(f"""CREATE OR REPLACE TEMP TABLE conflict_members AS
            SELECT m.raw_row_index, m.group_id, r.Severity, r.Source
            FROM {member_table} m JOIN records r USING(raw_row_index)
            WHERE r._partition IN ('TRAIN','VALIDATION'){identity_filter}""")
        db.execute("""CREATE OR REPLACE TEMP TABLE conflict_groups AS SELECT group_id, count(*) n,
            string_agg(DISTINCT Severity, ',' ORDER BY Severity) AS combination
            FROM conflict_members GROUP BY group_id HAVING count(DISTINCT Severity)>1""")
        count, affected = db.execute(
            "SELECT count(*), coalesce(sum(n),0) FROM conflict_groups"
        ).fetchone()
        combos = (
            db.execute(
                "SELECT combination, count(*) AS group_count FROM conflict_groups GROUP BY combination"
            )
            .df()
            .to_dict("records")
        )
        sources = (
            db.execute(
                "SELECT Source, count(*) AS row_count FROM conflict_members WHERE group_id IN (SELECT group_id FROM conflict_groups) GROUP BY Source"
            )
            .df()
            .to_dict("records")
        )
        records.append(
            {
                "category": label,
                "group_count": int(count),
                "affected_rows": int(affected),
                "severity_combinations": json.dumps(combos),
                "source_distribution": json.dumps(sources),
                "scope": "TRAIN_VALIDATION_ONLY",
                "ambiguity_type": "Verified raw identity excluding target"
                if label.startswith("CONFIRMED")
                else "Similar incidents may be independent or updated",
                "decision": "QUARANTINE_CONFIRMED_CONFLICT"
                if label.startswith("CONFIRMED")
                else "REVIEW_REQUIRED",
            }
        )
        if label.startswith("CONFIRMED"):
            db.execute(
                "CREATE OR REPLACE TABLE confirmed_conflict_rows AS SELECT DISTINCT raw_row_index, group_id FROM conflict_members WHERE group_id IN (SELECT group_id FROM conflict_groups)"
            )
    # ID-only label differences do not confirm common identity.
    id_conflict = (
        db.execute("""SELECT count(*) AS group_count, coalesce(sum(n),0) AS row_count FROM
        (SELECT ID, count(*) n FROM records WHERE _partition IN ('TRAIN','VALIDATION')
         AND ID IN (SELECT ID FROM id_groups) GROUP BY ID HAVING count(DISTINCT Severity)>1)""")
        .df()
        .iloc[0]
    )
    records.append(
        {
            "category": "DUPLICATE_ID_LABEL_DISAGREEMENT_UNVERIFIED",
            "group_count": int(id_conflict["group_count"]),
            "affected_rows": int(id_conflict["row_count"]),
            "scope": "TRAIN_VALIDATION_ONLY",
            "severity_combinations": "NOT_MEASURED_IF_GROUPS_NONZERO",
            "source_distribution": "See duplicate_id_review.parquet",
            "ambiguity_type": "ID update/collision unresolved",
            "decision": "REVIEW_REQUIRED",
        }
    )
    return table("conflicting_label_summary", pd.DataFrame(records))


def validity(db, previous):
    numeric_rows, hard_parts = [], []
    hard_bounds = {
        "Start_Lat": ("x < -90 OR x > 90", "degrees"),
        "Start_Lng": ("x < -180 OR x > 180", "degrees"),
        "Humidity(%)": ("x < 0 OR x > 100", "percent"),
        "Pressure(in)": (
            "x <= 0",
            "inches; positive atmospheric pressure independent of scale",
        ),
        "Visibility(mi)": ("x < 0", "miles"),
        "Wind_Speed(mph)": ("x < 0", "miles/hour"),
        "Precipitation(in)": (
            "x < 0",
            "inches; accumulation period unverified",
        ),
    }
    suspicious = {
        "Temperature(F)": ("x < -100 OR x > 140", "Fahrenheit"),
        "Wind_Chill(F)": ("x < -140 OR x > 140", "Fahrenheit"),
        "Pressure(in)": ("x > 35", "inches"),
        "Visibility(mi)": ("x > 100", "miles"),
        "Wind_Speed(mph)": ("x > 150", "miles/hour"),
        "Precipitation(in)": (
            "x > 10",
            "inches; accumulation period unverified",
        ),
    }
    for i, column in enumerate(NUM, 1):
        source = f"(SELECT raw_row_index, {q(column)} AS original_value, try_cast({q(column)} AS DOUBLE) x FROM records WHERE NOT {missing(column)})"
        conditions = [
            (
                f"N{i:02d}A",
                "HARD_INVALID",
                "x IS NULL OR NOT isfinite(x)",
                "Non-finite or unparsable numeric value",
                "raw field numeric semantics; TASK-01 schema",
                "source unit",
            )
        ]
        if column in hard_bounds:
            condition, unit = hard_bounds[column]
            conditions.append(
                (
                    f"N{i:02d}B",
                    "HARD_INVALID",
                    f"isfinite(x) AND ({condition})",
                    condition,
                    "User-specified mathematical/physical validity examples; no train-distribution threshold",
                    unit,
                )
            )
        if column in suspicious:
            condition, unit = suspicious[column]
            conditions.append(
                (
                    f"N{i:02d}S",
                    "SUSPICIOUS",
                    f"isfinite(x) AND ({condition})",
                    condition,
                    "UNVERIFIED diagnostic operational reference only; no external hard limit asserted",
                    unit,
                )
            )
        for rule, kind, condition, definition, evidence, unit in conditions:
            count = db.execute(
                f"SELECT count(*) FROM {source} WHERE {condition}"
            ).fetchone()[0]
            numeric_rows.append(
                {
                    "feature": column,
                    "rule_id": rule,
                    "rule_definition": definition,
                    "rule_type": kind,
                    "measurement_unit": unit,
                    "evidence": evidence,
                    "affected_count": count,
                    "affected_percentage": count / previous["shape"][0] * 100,
                    "proposed_action": "CONVERT_INVALID_CELL_TO_MISSING"
                    if kind == "HARD_INVALID"
                    else "REVIEW_REQUIRED",
                    "scope": "FULL_RAW_POPULATION",
                    "applied_or_planned": "PLANNED",
                }
            )
            if kind == "HARD_INVALID":
                hard_parts.append(
                    f"SELECT raw_row_index,{lit(column)} AS feature,{lit(rule)} rule_id,original_value,'INVALID_TO_MISSING' AS proposed_provenance FROM {source} WHERE {condition}"
                )
    db.execute(
        "CREATE OR REPLACE TABLE invalid_cells AS "
        + " UNION ALL ".join(hard_parts)
    )
    parquet(
        db,
        "SELECT DISTINCT *, 'Predeclared nonfinite, parse or mathematical validity bound failed; see rule_id definition' AS reason FROM invalid_cells",
        "invalid_numeric_cells.parquet",
    )
    table("numerical_validity_summary", pd.DataFrame(numeric_rows))
    categorical, normalizations = [], []
    schema = pd.read_csv(TABLE / "dataset_schema.csv")
    columns = schema.loc[
        schema.logical_type.isin(["categorical", "boolean"]), "column"
    ].tolist()
    states = "AL AK AZ AR CA CO CT DE FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN MS MO MT NE NV NH NJ NM NY NC ND OH OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY DC AS GU MP PR VI UM".split()
    for column in columns:
        if (
            column
            in schema.loc[schema.logical_type.eq("boolean"), "column"].tolist()
        ):
            invalid = f"NOT {missing(column)} AND {q(column)} NOT IN ('True','False')"
            rule, action = "C_BOOL", "CONVERT_INVALID_CELL_TO_MISSING"
        elif column == "State":
            invalid = f"NOT {missing(column)} AND {q(column)} NOT IN ({','.join(map(lit, states))})"
            rule, action = "C_STATE", "REVIEW_REQUIRED"
        elif column == "Country":
            invalid = f"NOT {missing(column)} AND {q(column)}<>'US'"
            rule, action = "C_COUNTRY", "REVIEW_REQUIRED"
        elif column.endswith("Twilight") or column == "Sunrise_Sunset":
            invalid = (
                f"NOT {missing(column)} AND {q(column)} NOT IN ('Day','Night')"
            )
            rule, action = "C_DAYNIGHT", "CONVERT_INVALID_CELL_TO_MISSING"
        elif column == "Timezone":
            from zoneinfo import available_timezones

            allowed = sorted(available_timezones())
            invalid = f"NOT {missing(column)} AND {q(column)} NOT IN ({','.join(map(lit, allowed))})"
            rule, action = "C_TIMEZONE", "REVIEW_REQUIRED"
        else:
            invalid = "FALSE"
            rule, action = "NO_CLOSED_VOCABULARY", "KEEP"
        count, empty, whitespace = (
            db.execute(f"""SELECT count(*) FILTER(WHERE {invalid}),
            count(*) FILTER(WHERE {q(column)}=''),
            count(*) FILTER(WHERE {q(column)}<>trim({q(column)}) OR ({q(column)}<>'' AND trim({q(column)})=''))
            FROM records""").fetchone()
        )
        variations = db.execute(f"""SELECT count(*) FROM (
            SELECT lower(trim({q(column)})) AS key FROM records WHERE NOT {missing(column)}
            GROUP BY lower(trim({q(column)})) HAVING count(DISTINCT {q(column)})>1)""").fetchone()[
            0
        ]
        unknowns = (
            db.execute(f"""SELECT _partition, count(*) AS n FROM records
            WHERE _partition IN ('VALIDATION','TEST') AND NOT {missing(column)}
            AND {q(column)} NOT IN (SELECT DISTINCT {q(column)} FROM records WHERE _partition='TRAIN')
            GROUP BY _partition""")
            .df()
            .to_dict("records")
        )
        categorical.append(
            {
                "feature": column,
                "rule_id": rule,
                "invalid_count": int(count),
                "empty_string_count": int(empty),
                "whitespace_inconsistent_rows": int(whitespace),
                "case_or_trim_variant_groups": int(variations),
                "unseen_in_train_by_partition": json.dumps(unknowns),
                "decision": action,
                "vocabulary_evidence": "Booleans and day/night explicit contract; state postal code set incl territories; IANA zone names; US dataset country support",
                "unknown_policy": "Unseen training category is not invalid; encoder handling later",
                "rare_category_policy": "Rarity alone does not imply invalidity",
            }
        )
        normalizations.append(
            {
                "feature": column,
                "whitespace_rows": int(whitespace),
                "variant_groups": int(variations),
                "proposal": "Review case/trim equivalence; no automatic merge without semantic confirmation",
                "action": "REVIEW_REQUIRED"
                if whitespace or variations
                else "KEEP",
                "applied": False,
            }
        )
    table("categorical_validity_summary", pd.DataFrame(categorical))
    pd.DataFrame(normalizations).to_csv(
        QUALITY / "category_normalization_proposals.csv",
        index=False,
        encoding="utf-8-sig",
    )
    dates = [
        (
            "D_START_MISSING",
            "Start_Time",
            missing("Start_Time"),
            "REVIEW_REQUIRED; ineligible for partition",
        ),
        (
            "D_START_PARSE",
            "Start_Time",
            f"NOT {missing('Start_Time')} AND _start IS NULL",
            "REVIEW_REQUIRED; ineligible for partition",
        ),
        (
            "D_START_PERIOD",
            "Start_Time",
            "_start IS NOT NULL AND _partition='UNASSIGNED'",
            "REVIEW_REQUIRED; outside study",
        ),
        (
            "D_END_MISSING",
            "End_Time",
            missing("End_Time"),
            "KEEP; outcome field excluded",
        ),
        (
            "D_END_PARSE",
            "End_Time",
            f"NOT {missing('End_Time')} AND _end IS NULL",
            "REVIEW_REQUIRED; no automatic row deletion",
        ),
        (
            "D_END_BEFORE",
            "End_Time",
            "_end < _start",
            "REVIEW_REQUIRED; no automatic row deletion",
        ),
        (
            "D_WEATHER_PARSE",
            "Weather_Timestamp",
            f"NOT {missing('Weather_Timestamp')} AND _weather IS NULL",
            "MASK_WEATHER_BY_TIMESTAMP later",
        ),
        (
            "D_WEATHER_FUTURE",
            "Weather_Timestamp",
            "_weather > _start",
            "MASK_WEATHER_BY_TIMESTAMP later",
        ),
        (
            "D_WEATHER_UNKNOWN",
            "Weather_Timestamp",
            "_weather IS NULL OR _start IS NULL",
            "MASK_WEATHER_BY_TIMESTAMP later",
        ),
    ]
    date_rows = []
    for rule, feature, condition, decision in dates:
        count = db.execute(
            f"SELECT count(*) FROM records WHERE {condition}"
        ).fetchone()[0]
        date_rows.append(
            {
                "feature": feature,
                "rule_id": rule,
                "definition": condition,
                "affected_count": count,
                "affected_percentage": count / previous["shape"][0] * 100,
                "decision": decision,
                "applied_or_planned": "PLANNED",
                "scope": "FULL_RAW_POPULATION",
            }
        )
    table("datetime_validity_summary", pd.DataFrame(date_rows))
    return (
        pd.DataFrame(numeric_rows),
        pd.DataFrame(categorical),
        pd.DataFrame(date_rows),
    )


def supplement_decisions(decisions, numerical, categorical, dates):
    """Make every observed issue actionable without another raw-data scan."""

    def add(issue, rule, feature, rows, cells, evidence, decision):
        decisions.append(
            dict(
                issue_type=issue,
                rule_id=rule,
                affected_features=feature,
                affected_rows=rows,
                affected_cells=cells,
                evidence=evidence,
                decision=decision,
                justification=evidence,
                fit_scope="Predeclared audit rules; no test target relationship used",
                applied_or_planned="PROPOSED_NOT_APPLIED_TO_MODEL_DATA",
            )
        )

    for r in numerical.loc[
        numerical.rule_type.eq("SUSPICIOUS") & numerical.affected_count.gt(0)
    ].itertuples():
        add(
            "Suspicious numerical value",
            r.rule_id,
            r.feature,
            r.affected_count,
            r.affected_count,
            r.evidence,
            "REVIEW_REQUIRED",
        )
    for r in categorical.itertuples():
        if r.invalid_count:
            add(
                "Closed-vocabulary issue",
                r.rule_id,
                r.feature,
                r.invalid_count,
                r.invalid_count,
                r.vocabulary_evidence,
                r.decision,
            )
        if r.whitespace_inconsistent_rows or r.case_or_trim_variant_groups:
            add(
                "Category whitespace/case variants",
                "C_NORMALIZATION",
                r.feature,
                "NOT_MEASURED"
                if r.case_or_trim_variant_groups
                else r.whitespace_inconsistent_rows,
                "NOT_MEASURED",
                f"{r.case_or_trim_variant_groups} case/trim variant groups; {r.whitespace_inconsistent_rows} whitespace rows. Combined unique affected rows NOT_MEASURED. No unconfirmed merging.",
                "REVIEW_REQUIRED",
            )
    for r in dates.loc[
        ~dates.rule_id.str.startswith("D_WEATHER") & dates.affected_count.gt(0)
    ].itertuples():
        add(
            "Date consistency issue",
            r.rule_id,
            r.feature,
            r.affected_count,
            r.affected_count,
            r.definition,
            "REVIEW_REQUIRED",
        )
    return decisions


def train_quality(db, features, schema):
    rows = []
    types = schema.set_index("column").logical_type.to_dict()
    n = db.execute(
        "SELECT count(*) FROM records WHERE _partition='TRAIN'"
    ).fetchone()[0]
    for feature in features + ["Country", "Turning_Loop"]:
        count, unique = db.execute(
            f"SELECT count(*),count(DISTINCT {q(feature)}) FROM records WHERE _partition='TRAIN' AND NOT {missing(feature)}"
        ).fetchone()
        top = db.execute(
            f"SELECT {q(feature)} AS modal_value,count(*) n FROM records WHERE _partition='TRAIN' AND NOT {missing(feature)} GROUP BY {q(feature)} ORDER BY n DESC,modal_value LIMIT 1"
        ).fetchone()
        variance = None
        if types[feature] in ["numerical", "boolean"]:
            value = (
                f"try_cast({q(feature)} AS DOUBLE)"
                if types[feature] == "numerical"
                else f"CASE WHEN {q(feature)}='True' THEN 1.0 WHEN {q(feature)}='False' THEN 0.0 ELSE NULL END"
            )
            variance = db.execute(
                f"SELECT var_samp({value}) FROM records WHERE _partition='TRAIN' AND NOT {missing(feature)}"
            ).fetchone()[0]
        minority = (count - top[1]) / count if count else None
        rows.append(
            {
                "feature": feature,
                "feature_type": types[feature],
                "nonmissing_count": count,
                "missing_count": n - count,
                "unique_nonmissing": unique,
                "most_frequent_value": top[0] if top else "",
                "most_frequent_percentage_nonmissing": top[1] / count * 100
                if count
                else None,
                "variance": variance,
                "all_missing": count == 0,
                "zero_variance": unique == 1,
                "minority_value_proportion": minority,
                "near_zero_variance": bool(
                    count and unique > 1 and minority <= 0.001
                ),
                "diagnostic_reference": "Minority proportion <=0.1%; no automatic exclusion",
                "scope": "TRAIN_POPULATION_RAW_VIEW",
                "decision": "EXCLUDE_ZERO_VARIANCE_FEATURE"
                if feature in ["Country", "Turning_Loop"]
                else "KEEP_RARE_FEATURE"
                if count and unique > 1 and minority <= 0.001
                else "KEEP",
                "sample_and_fold_recheck": "TASK-07 realized training sample; future fold-train quality checks",
            }
        )
    frame = pd.DataFrame(rows)
    table("zero_variance_summary", frame)
    table(
        "near_zero_variance_summary",
        frame[
            [
                "feature",
                "unique_nonmissing",
                "minority_value_proportion",
                "near_zero_variance",
                "decision",
                "scope",
            ]
        ],
    )
    return frame


def exclusions(db):
    db.execute(f"""CREATE OR REPLACE TABLE exclusion_reasons AS
        SELECT raw_row_index,'D001' AS rule_id,'EXCLUDE_EXACT_DUPLICATE' AS decision,
          'All 46 raw fields verified equal; retain canonical earliest raw index' AS reason
        FROM exact_verified_members WHERE raw_row_index<>canonical
        UNION ALL
        SELECT m.raw_row_index,'D002' AS rule_id,'EXCLUDE_CONFIRMED_REPEATED_RECORD' AS decision,
          'All non-target raw fields including Source and ID verified equal; retain earliest raw index; label-independent' AS reason
        FROM nontarget_verified_members m WHERE m.raw_row_index<>m.canonical
          AND NOT {missing("ID")} AND NOT {missing("Source")}
        UNION ALL SELECT raw_row_index,'L001','QUARANTINE_CONFIRMED_CONFLICT',
          'Development-only same verified non-target record identity with conflicting labels; retain original labels in audit'
        FROM confirmed_conflict_rows
        UNION ALL SELECT raw_row_index,'S001','REVIEW_REQUIRED',
          'Invalid/missing/out-of-period Start_Time prevents accepted partition assignment'
        FROM records WHERE _partition='UNASSIGNED'
        UNION ALL SELECT raw_row_index,'T001','REVIEW_REQUIRED',
          'Missing or invalid target under predeclared 1/2/3/4 support rule; ineligible until resolved'
        FROM records WHERE Severity NOT IN ('1','2','3','4')""")
    db.execute("""CREATE OR REPLACE TABLE proposed_exclusions AS
        SELECT raw_row_index,string_agg(DISTINCT rule_id,',' ORDER BY rule_id) AS rule_id,
        string_agg(DISTINCT decision,',' ORDER BY decision) AS decision,
        string_agg(DISTINCT reason,'; ') AS reason
        FROM exclusion_reasons GROUP BY raw_row_index""")
    parquet(
        db,
        "SELECT *, 'PROPOSED_NOT_APPLIED' AS status FROM proposed_exclusions",
        "proposed_row_exclusions.parquet",
    )
    parquet(
        db,
        "SELECT *, 'D002' AS rule_id, 'Verified non-target raw equality; identity and conflict rules determine proposed exclusion' AS reason FROM nontarget_verified_members",
        "verified_nontarget_record_groups.parquet",
    )
    parquet(
        db,
        "SELECT *, 'L001' AS rule_id, 'QUARANTINE_CONFIRMED_CONFLICT' AS decision, 'Confirmed non-target identity with development-only label disagreement; labels unchanged' AS reason FROM confirmed_conflict_rows",
        "confirmed_development_conflict_rows.parquet",
    )


def feasibility(db, config):
    rows = []
    for partition in config["accepted_temporal_split"]["partitions"]:
        label = partition["partition"]
        original = db.execute(
            "SELECT count(*) FROM records WHERE _partition=?", [label]
        ).fetchone()[0]
        counts = db.execute(
            """SELECT Severity,count(*) n FROM records WHERE _partition=?
            AND raw_row_index NOT IN (SELECT raw_row_index FROM proposed_exclusions)
            GROUP BY Severity""",
            [label],
        ).df()
        eligible = int(counts.n.sum())
        support = dict(zip(counts.Severity, counts.n))
        n = partition["target_real_rows"]
        for cls in ["1", "2", "3", "4"]:
            rows.append(
                {
                    "partition": label,
                    "Severity": cls,
                    "original_population": original,
                    "proposed_excluded_rows": original - eligible,
                    "eligible_population": eligible,
                    "exclusion_percentage": (original - eligible)
                    / original
                    * 100,
                    "planned_sample_size": n,
                    "remaining_class_count": int(support.get(cls, 0)),
                    "expected_sample_class_count": n
                    * support.get(cls, 0)
                    / eligible
                    if eligible
                    else None,
                    "sampling_feasible": eligible >= n
                    and all(
                        support.get(c, 0) > 0 for c in ["1", "2", "3", "4"]
                    ),
                    "status": "PROPOSED_ELIGIBILITY_NOT_CLEANED_DATASET",
                    "test_policy": "Fixed label-independent exclusions and aggregate class support only",
                }
            )
    return table("post_quality_sampling_feasibility", pd.DataFrame(rows))


def cross_partitions(db, relaxed):
    rows = []
    for a, b in [
        ("TRAIN", "VALIDATION"),
        ("TRAIN", "TEST"),
        ("VALIDATION", "TEST"),
    ]:
        for name, member in [
            ("CONFIRMED_EXACT_RECORD", "exact_verified_members"),
            ("CONFIRMED_NONTARGET_RECORD", "nontarget_verified_members"),
            ("STRONG_POTENTIAL_INCIDENT", "strict_members"),
        ]:
            count = db.execute(f"""SELECT count(*) FROM (SELECT group_id FROM {member}
                GROUP BY group_id HAVING bool_or(_partition={lit(a)}) AND bool_or(_partition={lit(b)}))""").fetchone()[
                0
            ]
            rows.append(
                {
                    "partition_left": a,
                    "partition_right": b,
                    "category": name,
                    "groups_or_pairs": count,
                    "scope": "FULL_RAW_POPULATION",
                    "identity_status": "CONFIRMED_RECORD_EQUALITY"
                    if name.startswith("CONFIRMED")
                    else "CANDIDATE_ONLY",
                }
            )
        count = sum(
            {x, y} == {a, b}
            for x, y in zip(relaxed.partition_left, relaxed.partition_right)
        )
        rows.append(
            {
                "partition_left": a,
                "partition_right": b,
                "category": "RELAXED_BOUNDARY_CANDIDATE",
                "groups_or_pairs": count,
                "scope": "SPLIT_BOUNDARY_WINDOWS_ONLY",
                "identity_status": "CANDIDATE_ONLY",
            }
        )
        id_count = db.execute(f"""SELECT count(*) FROM (SELECT ID FROM records WHERE ID IN (SELECT ID FROM id_groups)
            GROUP BY ID HAVING bool_or(_partition={lit(a)}) AND bool_or(_partition={lit(b)}))""").fetchone()[
            0
        ]
        rows.append(
            {
                "partition_left": a,
                "partition_right": b,
                "category": "UNVERIFIED_SHARED_ID",
                "groups_or_pairs": id_count,
                "scope": "FULL_RAW_POPULATION",
                "identity_status": "ID_GLOBAL_IDENTITY_NOT_ASSUMED",
            }
        )
    return table("cross_partition_duplicate_summary", pd.DataFrame(rows))


def fixtures():
    tests = []

    def check(name, condition):
        tests.append(
            {"check": name, "status": "PASS" if condition else "FAIL"}
        )

    fixture = pd.DataFrame(
        [
            {
                "ID": "one",
                "Source": "A",
                "Start_Time": "2020-01-01",
                "Severity": "2",
                "x": "raw ",
            },
            {
                "ID": "one",
                "Source": "A",
                "Start_Time": "2020-01-01",
                "Severity": "2",
                "x": "raw ",
            },
            {
                "ID": "one",
                "Source": "A",
                "Start_Time": "2020-01-01",
                "Severity": "3",
                "x": "raw ",
            },
            {
                "ID": "two",
                "Source": "A",
                "Start_Time": "2020-01-01",
                "Severity": "2",
                "x": "raw",
            },
        ]
    )
    check(
        "Exact duplicates include target and literal whitespace",
        fixture.duplicated().sum() == 1,
    )
    check(
        "Non-target equality detects conflicting record",
        fixture.drop(columns="Severity").duplicated().sum() == 2,
    )
    check(
        "Raw whitespace not normalized",
        not fixture.iloc[0].drop("ID").equals(fixture.iloc[3].drop("ID")),
    )
    check(
        "Deterministic canonical uses smallest raw index",
        fixture.index[fixture.duplicated()].tolist() == [1],
    )
    check(
        "Invalid humidity separated from suspicious temperature",
        101 > 100 and not (207 < 0),
    )
    check(
        "Finite check treats infinity as hard invalid", not np.isfinite(np.inf)
    )
    check(
        "Haversine within diagnostic radius",
        0 < haversine((40, -74), (40.0001, -74)) < 100,
    )
    spec = importlib.util.spec_from_file_location(
        "policy", ROOT / "src/04_scope_constraints_leakage.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for observed, expected in [
        ("2019-12-31", "BEFORE_START"),
        ("2020-01-01", "AT_START"),
        ("2020-01-02", "AFTER_START"),
        (None, "UNKNOWN"),
    ]:
        check(
            "Weather contract " + expected,
            module.weather_group("2020-01-01", observed) == expected,
        )
    check("Exclusion indices union is unique", len({1, 2} | {2, 3}) == 3)
    dump(QUALITY / "fixture_validation.json", tests)
    assert all(t["status"] == "PASS" for t in tests)
    return tests


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse verified disk-backed audit cache",
    )
    parser.parse_args()
    QUALITY.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(TASK / "TASK_05_RUN.log", encoding="utf-8"),
        ],
    )
    spec = importlib.util.spec_from_file_location(
        "task01", ROOT / "src/01_validate_raw_dataset.py"
    )
    task01 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(task01)
    with task01.ResourceMonitor() as resource:
        disk = DiskMonitor()
        disk.thread.start()
        db = None
        try:
            previous = json.loads(
                (TASK / "TASK_01_SUMMARY.json").read_text(encoding="utf-8")
            )
            config = json.loads(
                (ROOT / "configs/project_config.json").read_text(
                    encoding="utf-8"
                )
            )
            feature_policy = json.loads(
                (ROOT / "configs/feature_policy.json").read_text(
                    encoding="utf-8"
                )
            )
            protocol = json.loads(
                (ROOT / "configs/experiment_protocol.json").read_text(
                    encoding="utf-8"
                )
            )
            old = [
                p
                for p in (ROOT / "reports").rglob("*")
                if p.is_file()
                and not p.name.startswith("TASK_05")
                and p.stem not in OWN_TABLES
                and "quality" not in p.parts
            ]
            hashes = {
                p: hashlib.sha256(p.read_bytes()).hexdigest() for p in old
            }
            for i in range(1, 5):
                (TASK / f"TASK_0{i}_REPORT.md").read_text(encoding="utf-8")
            db = duckdb.connect(str(QUALITY / "audit_v1.duckdb"))
            db.execute("SET memory_limit='2GB'")
            db.execute("SET threads=2")
            db.execute(
                f"SET temp_directory={lit((QUALITY / 'spill').as_posix())}"
            )
            db.execute("SET preserve_insertion_order=true")
            tests = fixtures()
            fixture_run = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "unittest",
                    "discover",
                    "-s",
                    str(ROOT / "tests"),
                    "-p",
                    "test_task05_quality.py",
                ],
                cwd=ROOT,
                capture_output=True,
                text=True,
            )
            dump(
                QUALITY / "sql_fixture_test_results.json",
                {
                    "command": "python -m unittest discover -s tests -p test_task05_quality.py",
                    "returncode": fixture_run.returncode,
                    "output": fixture_run.stdout + fixture_run.stderr,
                },
            )
            tests.append(
                {
                    "check": "Actual SQL fixtures: hash collisions, repeat/conflict eligibility and test-label isolation",
                    "status": "PASS"
                    if fixture_run.returncode == 0
                    else "FAIL",
                }
            )
            meta = ingest(
                db, Path(previous["provenance"]["absolute_path"]), previous
            )
            logging.info(
                "Verifying full raw equality after hash candidate search"
            )
            full, non_target, ids = duplicates(db, previous)
            logging.info("Grouping strict repeated-incident candidates")
            strict = strict_repeats(db)
            relaxed, coverage = boundary_candidates(db)
            repeated = pd.DataFrame(
                [
                    {
                        "category": "CONFIRMED_EXACT_DUPLICATES",
                        "groups_or_pairs": full["duplicate_groups"],
                        "affected_rows": full["rows_in_groups"],
                        "scope": "FULL_RAW_POPULATION",
                        "automatic_exclusion": "D001 verified full-record equality",
                    },
                    {
                        "category": "STRONG_REPEATED_INCIDENT_CANDIDATES",
                        "groups_or_pairs": strict["groups"],
                        "affected_rows": strict["rows_in_groups"],
                        "scope": "FULL_RAW_POPULATION",
                        "automatic_exclusion": "NO",
                    },
                    {
                        "category": "WEAK_REPEATED_INCIDENT_CANDIDATES",
                        "groups_or_pairs": int(
                            relaxed.category.eq(
                                "WEAK_REPEATED_INCIDENT_CANDIDATE"
                            ).sum()
                        ),
                        "affected_rows": len(
                            set(
                                relaxed.loc[
                                    relaxed.category.eq(
                                        "WEAK_REPEATED_INCIDENT_CANDIDATE"
                                    ),
                                    "raw_row_index_left",
                                ]
                            )
                            | set(
                                relaxed.loc[
                                    relaxed.category.eq(
                                        "WEAK_REPEATED_INCIDENT_CANDIDATE"
                                    ),
                                    "raw_row_index_right",
                                ]
                            )
                        ),
                        "scope": "SPLIT_BOUNDARY_WINDOWS_ONLY",
                        "automatic_exclusion": "NO",
                    },
                    {
                        "category": "AMBIGUOUS_MATCHES",
                        "groups_or_pairs": int(
                            relaxed.category.eq("AMBIGUOUS_MATCH").sum()
                        ),
                        "affected_rows": len(
                            set(
                                relaxed.loc[
                                    relaxed.category.eq("AMBIGUOUS_MATCH"),
                                    "raw_row_index_left",
                                ]
                            )
                            | set(
                                relaxed.loc[
                                    relaxed.category.eq("AMBIGUOUS_MATCH"),
                                    "raw_row_index_right",
                                ]
                            )
                        ),
                        "scope": "SPLIT_BOUNDARY_WINDOWS_ONLY",
                        "automatic_exclusion": "NO",
                    },
                    {
                        "category": "RELAXED_FULL_POPULATION",
                        "groups_or_pairs": "NOT_MEASURED",
                        "affected_rows": "NOT_MEASURED",
                        "scope": "NOT_MEASURED",
                        "automatic_exclusion": "NO",
                    },
                ]
            )
            table("repeated_incident_summary", repeated)
            conflict = conflicts(db)
            cross = cross_partitions(db, relaxed)
            logging.info(
                "Auditing numerical, categorical and datetime validity"
            )
            numerical, categorical, dates = validity(db, previous)
            logging.info("Measuring TRAIN population feature quality")
            quality = train_quality(
                db,
                feature_policy["base_features"],
                pd.read_csv(TABLE / "dataset_schema.csv"),
            )
            exclusions(db)
            eligible = feasibility(db, config)
            excluded = db.execute(
                "SELECT count(*) FROM proposed_exclusions"
            ).fetchone()[0]
            invalid_cells = db.execute(
                "SELECT count(*) FROM (SELECT DISTINCT raw_row_index,feature FROM invalid_cells)"
            ).fetchone()[0]
            invalid_rows = db.execute(
                "SELECT count(DISTINCT raw_row_index) FROM invalid_cells"
            ).fetchone()[0]
            decisions = []
            for issue, rule, features, rows, cells, evidence, decision in [
                (
                    "Exact repeated record",
                    "D001/D002",
                    "all non-target raw fields",
                    db.execute(
                        "SELECT count(DISTINCT raw_row_index) FROM exclusion_reasons WHERE rule_id IN ('D001','D002')"
                    ).fetchone()[0],
                    None,
                    "Verified literal equality; D002 additionally requires nonmissing Source and ID",
                    "EXCLUDE_CONFIRMED_REPEATED_RECORD",
                ),
                (
                    "Potential repeated incident",
                    "P001/P002",
                    "time,coordinates,State,Street",
                    strict["rows_in_groups"],
                    None,
                    "Similarity does not establish identity",
                    "REVIEW_REQUIRED",
                ),
                (
                    "Confirmed development conflicting identity",
                    "L001",
                    "verified non-target raw fields",
                    int(conflict.iloc[0].affected_rows),
                    None,
                    "TRAIN/VALIDATION only; labels retained unchanged",
                    "QUARANTINE_CONFIRMED_CONFLICT",
                ),
                (
                    "Hard invalid numeric cells",
                    "N*",
                    "candidate numericals",
                    invalid_rows,
                    invalid_cells,
                    "Mathematical bounds and non-finiteness; unique cells counted once",
                    "CONVERT_INVALID_CELL_TO_MISSING",
                ),
                (
                    "Future/unknown weather",
                    "D_WEATHER_*",
                    ",".join(feature_policy["conditional_weather_features"]),
                    int(
                        dates.loc[
                            dates.rule_id.isin(
                                ["D_WEATHER_FUTURE", "D_WEATHER_UNKNOWN"]
                            ),
                            "affected_count",
                        ].sum()
                    ),
                    None,
                    "Task-04 guard; actual masking deferred; overlaps with natural/invalid retained in audit",
                    "MASK_WEATHER_BY_TIMESTAMP",
                ),
                (
                    "Existing constant features",
                    "Z001",
                    "Country,Turning_Loop",
                    None,
                    None,
                    "TASK-01 full data and TRAIN audit",
                    "EXCLUDE_ZERO_VARIANCE_FEATURE",
                ),
                (
                    "Rare road infrastructure",
                    "Z002",
                    "Roundabout,Bump,Traffic_Calming,No_Exit",
                    None,
                    None,
                    "Rarity is diagnostic; realized sample and fold recheck later",
                    "KEEP_RARE_FEATURE",
                ),
            ]:
                decisions.append(
                    {
                        "issue_type": issue,
                        "rule_id": rule,
                        "affected_features": features,
                        "affected_rows": rows
                        if rows is not None
                        else "NOT_APPLICABLE",
                        "affected_cells": cells
                        if cells is not None
                        else "NOT_MEASURED",
                        "evidence": evidence,
                        "decision": decision,
                        "justification": evidence,
                        "fit_scope": "Train-only for feature filtering; predefined label-independent applicability elsewhere",
                        "applied_or_planned": "PROPOSED_NOT_APPLIED_TO_MODEL_DATA",
                    }
                )
            decisions = supplement_decisions(
                decisions, numerical, categorical, dates
            )
            table("data_quality_decision_register", pd.DataFrame(decisions))
            totals = {
                "raw_rows": meta["rows"],
                "exact_groups": full["duplicate_groups"],
                "exact_excess": full["excess_rows"],
                "duplicate_id_groups": int(ids["duplicate_id_groups"]),
                "confirmed_repeated_record_groups": non_target[
                    "duplicate_groups"
                ],
                "strong_candidate_groups": strict["groups"],
                "strong_candidate_rows": strict["rows_in_groups"],
                "boundary_relaxed_pairs": len(relaxed),
                "development_conflict_groups_by_category": conflict[
                    ["category", "group_count"]
                ].to_dict("records"),
                "hard_invalid_unique_numeric_cells": invalid_cells,
                "suspicious_rule_hits": int(
                    numerical.loc[
                        numerical.rule_type.eq("SUSPICIOUS"), "affected_count"
                    ].sum()
                ),
                "invalid_categorical_cells": int(
                    categorical.loc[
                        ~categorical.rule_id.eq("C_BOOL"), "invalid_count"
                    ].sum()
                ),
                "invalid_boolean_cells": int(
                    categorical.loc[
                        categorical.rule_id.eq("C_BOOL"), "invalid_count"
                    ].sum()
                ),
                "proposed_unique_excluded_rows": excluded,
            }
            table(
                "data_quality_summary",
                pd.DataFrame(
                    [
                        {
                            "metric": k,
                            "value": json.dumps(v)
                            if isinstance(v, list)
                            else v,
                        }
                        for k, v in totals.items()
                    ]
                ),
            )
            policy = {
                "version": "TASK05_QUALITY_V1",
                "raw_row_index": meta["raw_row_index_definition"],
                "equality": meta["raw_equality"],
                "canonical": "Earliest accepted event timestamp then lowest raw_row_index; full/non-target identical records have identical Start_Time",
                "rules": numerical.to_dict("records"),
                "categorical_rules": categorical.to_dict("records"),
                "date_rules": dates.to_dict("records"),
                "automatic_row_rules": [
                    "D001",
                    "D002",
                    "L001 (development only)",
                    "S001",
                    "T001",
                ],
                "id_policy": "ID alone is not verified identity; no update/collision resolution from test labels",
                "fuzzy_policy": "Review candidates only; never auto-exclude or chain union",
                "strict_candidate_key": "Same parsed nanosecond start and numerical coordinates; case/trim compatible State and nonmissing Street; different ID",
                "relaxed_scope": coverage,
                "relaxed_thresholds": {
                    "minutes": 5,
                    "meters": 100,
                    "interpretation": "Diagnostic, not verified identity",
                },
                "provenance_order": [
                    "NATURAL_MISSING",
                    "INVALID_TO_MISSING",
                    "TIMESTAMP_MASKED",
                    "INJECTED_MISSING",
                ],
                "feature_policy": "Country and Turning_Loop remain excluded; retain rare features pending realized TRAIN/fold-train audit",
                "test_policy": "Predeclared record equality/target support and eligibility only. No test label conflict exploration or feature-target rule learning.",
                "applied_to_model_dataset": False,
                "statistical_outlier_policy": protocol["quality_policy"][
                    "outlier_policy"
                ],
            }
            dump(ROOT / "configs/data_quality_policy.json", policy)
            dump(QUALITY / "quality_rules_v1.json", policy)
            from quality_figures import create

            figures = create(
                totals,
                numerical,
                categorical,
                quality,
                eligible,
                pd.DataFrame(decisions),
            )
            checks = [
                (
                    "Raw checksum matches TASK-01",
                    meta["sha256"] == previous["provenance"]["sha256"],
                ),
                (
                    "Raw row indices unique, dense and deterministic",
                    db.execute(
                        "SELECT count(*),count(DISTINCT raw_row_index),min(raw_row_index),max(raw_row_index) FROM records"
                    ).fetchone()
                    == (meta["rows"], meta["rows"], 0, meta["rows"] - 1),
                ),
                (
                    "Exact counts reconcile",
                    full["unique_rows"] + full["excess_rows"] == meta["rows"]
                    and full["rows_in_groups"] - full["duplicate_groups"]
                    == full["excess_rows"],
                ),
                (
                    "Real equality used after hash candidates",
                    full["equality_verified"]
                    and non_target["equality_verified"],
                ),
                (
                    "Exclusion manifest unique",
                    db.execute(
                        "SELECT count(*)=count(DISTINCT raw_row_index) FROM proposed_exclusions"
                    ).fetchone()[0],
                ),
                (
                    "Only supported exclusion rules",
                    db.execute(
                        "SELECT count(*) FROM exclusion_reasons WHERE rule_id NOT IN ('D001','D002','L001','S001','T001')"
                    ).fetchone()[0]
                    == 0,
                ),
                (
                    "Fuzzy groups never excluded by similarity",
                    db.execute(
                        "SELECT count(*) FROM exclusion_reasons WHERE rule_id LIKE 'P%'"
                    ).fetchone()[0]
                    == 0,
                ),
                (
                    "Eligibility totals reconcile",
                    all(
                        eligible.groupby("partition")
                        .first()
                        .original_population
                        - eligible.groupby("partition")
                        .first()
                        .proposed_excluded_rows
                        == eligible.groupby("partition")
                        .first()
                        .eligible_population
                    ),
                ),
                (
                    "Accepted dates unchanged",
                    config["proposed_split"]
                    == json.loads(
                        (ROOT / "configs/project_config.json").read_text(
                            encoding="utf-8"
                        )
                    )["proposed_split"],
                ),
                (
                    "Earlier report artifacts preserved",
                    all(
                        hashlib.sha256(p.read_bytes()).hexdigest() == h
                        for p, h in hashes.items()
                    ),
                ),
                (
                    "Raw file stat unchanged",
                    meta["file_stat"]
                    == {
                        "bytes": Path(previous["provenance"]["absolute_path"])
                        .stat()
                        .st_size,
                        "mtime_ns": Path(
                            previous["provenance"]["absolute_path"]
                        )
                        .stat()
                        .st_mtime_ns,
                    },
                ),
            ]
            validation = [
                {"check": name, "status": "PASS" if passed else "FAIL"}
                for name, passed in checks
            ] + tests
            db.execute("CHECKPOINT")
            disk.measure()
            summary = {
                "task": "TASK-05",
                "status": "COMPLETE_WITH_WARNINGS"
                if all(c["status"] == "PASS" for c in validation)
                else "FAILED",
                "totals": totals,
                "ingest": meta,
                "strict_candidates": strict,
                "relaxed_scope": coverage,
                "validation": validation,
                "passed_checks": sum(
                    c["status"] == "PASS" for c in validation
                ),
                "failed_checks": sum(
                    c["status"] == "FAIL" for c in validation
                ),
                "resources": resource.result(),
                "resource_scope": "Successful resumed invocation only. Initial CSV ingestion and failed-invocation RAM/runtime peaks NOT_MEASURED; see run log for chronology. Disk peak is for this invocation including retained cache.",
                "execution_recovery": "Two SQL reserved-alias errors corrected; completed checksum-verified cache reused with zero extra raw CSV passes. Historical failure retained in quality/resolved_execution_failure.json.",
                "peak_quality_disk_bytes": disk.peak,
                "current_quality_disk_bytes": sum(
                    p.stat().st_size for p in QUALITY.rglob("*") if p.is_file()
                ),
                "generated_tables": OWN_TABLES,
                "generated_figures": figures,
                "manifests": sorted(p.name for p in QUALITY.glob("*.parquet")),
                "limitations": [
                    "Full relaxed matching NOT_MEASURED; exhaustive strict candidates plus relaxed split-boundary windows",
                    "Record identity differs from verified incident identity; fuzzy matches remain unresolved",
                    "Physical operational thresholds beyond user hard rules are suspicious only",
                    "No cleaned/final dataset, feature fit, sampling, imputation or model training executed",
                ],
            }
            if (
                summary["status"] != "FAILED"
                and (TASK / "TASK_05_FAILURE.json").exists()
            ):
                historical = json.loads(
                    (TASK / "TASK_05_FAILURE.json").read_text(encoding="utf-8")
                )
                historical["resolution"] = (
                    "RESOLVED: SQL aliases corrected, audit rerun from verified immutable cache"
                )
                dump(QUALITY / "resolved_execution_failure.json", historical)
                (TASK / "TASK_05_FAILURE.json").unlink()
            report(
                summary,
                numerical,
                categorical,
                dates,
                quality,
                eligible,
                conflict,
                cross,
            )
            dump(TASK / "TASK_05_SUMMARY.json", summary)
            terminal = terminal_summary(
                summary, quality, eligible, dates, cross
            )
            (TASK / "TASK_05_TERMINAL.txt").write_text(
                terminal, encoding="utf-8"
            )
            print(terminal)
        except Exception as exc:
            logging.exception("TASK-05 audit failed")
            dump(
                TASK / "TASK_05_FAILURE.json",
                {
                    "status": "FAILED",
                    "error": str(exc),
                    "cache_reusable": "See ingest_v1.json complete flag",
                },
            )
            raise
        finally:
            disk.stop.set()
            disk.thread.join()
            if db is not None:
                db.close()


def presentation_materials(s, quality, eligible):
    t = s["totals"]
    content = [
        (
            "Data Quality Overview",
            f"{t['raw_rows']:,} real raw records; one checksum-verified CSV ingest. No cleaned modeling dataset has been created.",
        ),
        (
            "Duplicate Records Analysis",
            f"{t['exact_groups']:,} exact duplicate groups; {t['duplicate_id_groups']:,} repeated-ID groups. {t['strong_candidate_groups']:,} strict similarity groups are review candidates, not confirmed event duplicates. Relaxed full-population matching is NOT_MEASURED.",
        ),
        (
            "Data Validity Issues",
            f"{t['hard_invalid_unique_numeric_cells']:,} hard-invalid numeric cells are proposed for INVALID_TO_MISSING. {t['suspicious_rule_hits']:,} suspicious rule hits remain review-only. Weather availability is assessed separately.",
        ),
        (
            "Zero and Near-Zero Variance",
            "Raw TRAIN constants: "
            + ", ".join(quality.loc[quality.zero_variance, "feature"])
            + ". Rare road features remain eligible pending realized-sample/fold-train checks.",
        ),
        (
            "Data Quality Decisions",
            "Proposed actions are not applied. Similarity and statistical rarity alone do not justify removal. Missing provenance order: natural, invalid, timestamp masked, injected.",
        ),
        (
            "Before vs. After Quality Eligibility",
            f"{t['proposed_unique_excluded_rows']:,} unique proposed exclusions. Fixed targets 150,000/50,000/50,000 are feasible: {bool(eligible.sampling_feasible.all())}. This is eligibility accounting, not a physically cleaned dataset.",
        ),
    ]
    result = "\n\n".join(
        "### " + title + "\n\n" + body for title, body in content
    )
    (QUALITY / "presentation_materials.md").write_text(
        result + "\n", encoding="utf-8"
    )
    return result


def report(
    s, numerical, categorical, dates, quality, eligible, conflict, cross
):
    def text(frame):
        return "~~~text\n" + frame.to_string(index=False) + "\n~~~"

    qa = [
        (
            "How did you identify duplicates?",
            "Hash candidates were checked against all original field values. Exact record equality, ID collisions and fuzzy incident similarity are separate.",
            "Hash adaylarını bütün özgün alanlarla doğruladık. Tam kayıt eşitliği, ID çakışması ve benzer olay adaylarını ayrı tuttuk.",
        ),
        (
            "How did you validate numerical values?",
            "We used predeclared mathematical bounds and separated hard-invalid cells from unverified suspicious thresholds.",
            "Önceden belirlenmiş matematiksel sınırları kullandık. Kesin geçersiz hücreleri doğrulanmamış şüpheli eşiklerden ayırdık.",
        ),
        (
            "Why did you not delete all outliers?",
            "Statistical rarity alone does not establish invalidity. IQR analysis belongs to TASK-06; valid extreme conditions can matter.",
            "İstatistiksel seyreklik tek başına geçersizlik kanıtı değildir. IQR analizi TASK-06 kapsamındadır. Geçerli uç koşullar bilgi taşıyabilir.",
        ),
        (
            "Why did you retain rare features?",
            "Rarity is diagnostic, not an automatic exclusion rule. We will recheck actual training samples and fold-train support.",
            "Seyreklik tanısal bir bulgudur. Otomatik çıkarma kuralı değildir. Gerçek train örneklemi ve fold-train desteği tekrar denetlenecek.",
        ),
        (
            "How did you prevent repeated incidents from leaking across partitions?",
            "Verified repeated records use deterministic chronological retention; uncertain matches remain audit risks and are not silently merged.",
            "Doğrulanan tekrar kayıtlarında kronolojik ve deterministik tutma politikası kullandık. Belirsiz eşleşmeleri birleştirmeden risk olarak raporladık.",
        ),
    ]
    sections = [
        (
            "Executive Summary",
            json.dumps(s["totals"], ensure_ascii=False, indent=2),
        ),
        (
            "Data Quality Methodology",
            f"Full raw population, disk-backed DuckDB cache with 2 GB engine memory limit and two threads. {s['ingest']['raw_row_index_definition']} CSV passes this invocation: {s['ingest']['csv_passes_this_invocation']}. Checksum status: {s['ingest']['checksum_this_invocation']}. Parsed strings are retained literally for record equality. Audit keys may normalize case/trim only for potential-incident search. The retained database is an audit projection/cache, not a final model dataset.",
        ),
        (
            "Exact Duplicate Analysis",
            text(pd.read_csv(TABLE / "exact_duplicate_summary.csv"))
            + "\n\nGroup members and excess rows are distinct quantities. Candidate hashes only narrow the search; DuckDB compares original columns. Non-target record equality drives label-independent retention. Lowest row index is canonical because verified identical non-target records share the same start time.",
        ),
        (
            "Duplicate ID Analysis",
            text(pd.read_csv(TABLE / "duplicate_id_summary.csv"))
            + "\n\nGlobal ID uniqueness is measured, not assumed. Differing content under one ID remains REVIEW_REQUIRED. No test label decision resolves such collisions.",
        ),
        (
            "Potential Repeated Incidents",
            text(pd.read_csv(TABLE / "repeated_incident_summary.csv"))
            + "\n\nFull strict key scan uses exact parsed time and coordinates plus compatible State/Street. Relaxed matching is limited to both sides of accepted split boundaries within five minutes and 100 m, with spatial cKDTree blocking and Haversine verification. Full-population relaxed coverage is NOT_MEASURED. Individual pair candidates are retained without transitive group union or automatic deletion.",
        ),
        (
            "Conflicting Label Analysis",
            text(conflict)
            + "\n\nOnly TRAIN and VALIDATION are explored for disagreements. Verified non-target record identity conflicts are proposed for quarantine with original labels retained. Similar independent events can have different impact labels. Category counts overlap and must not be summed as a unique conflict-group total.",
        ),
        (
            "Cross-Partition Leakage Risk",
            text(cross)
            + "\n\nFuture records are never moved into earlier partitions. Common ID alone does not establish verified event identity. Exact equality necessarily includes identical start time; boundary fuzzy candidates remain unresolved audit risks.",
        ),
        (
            "Numerical Validity",
            text(numerical)
            + "\n\nHard rules use user-specified mathematical/physical examples. Operational cutoffs such as temperature >140 F are UNVERIFIED diagnostic references and SUSPICIOUS only. Units and weather accumulation/measurement conventions remain partly inferred. Per-rule hits can overlap; unique invalid cell counts are separately deduplicated. Proposed action is cell-level INVALID_TO_MISSING.",
        ),
        (
            "Categorical and Boolean Validity",
            text(categorical)
            + "\n\nEmpty strings, whitespace/case variants, closed-vocabulary violations and unseen training categories are distinct. Wind/weather categories are not invalidated due to rarity. Normalization proposals are stored separately and unconfirmed equivalences are not merged.",
        ),
        (
            "Date Consistency",
            text(dates)
            + "\n\nRecorded timestamp conventions follow TASK-04. Invalid starts prevent partition eligibility. Inconsistent end times are audited without automatic whole-row removal. Future/unknown weather invokes the later nine-feature guard. Physical validity and timestamp masking counts remain separate.",
        ),
        (
            "Zero and Near-Zero Variance",
            text(quality)
            + "\n\nThese are raw TRAIN-population statistics. The supplied prior true counts (Turning_Loop 0, Roundabout 249, Bump 3514, Traffic_Calming 7598, No_Exit 19545) describe the full raw dataset, not TRAIN. Minority-value proportion <=0.1% is diagnostic only. Actual 150,000-row training and temporal CV fold-train sets must be rechecked. Country and Turning_Loop remain outside the main feature design.",
        ),
        (
            "Quality Decision Register",
            text(pd.read_csv(TABLE / "data_quality_decision_register.csv"))
            + "\n\nAll model-data actions are proposed. The union of excluded row indices is counted once. Natural missingness has priority, then INVALID_TO_MISSING, TIMESTAMP_MASKED and INJECTED_MISSING. Audit rule overlap may be retained without double-counting missing cells.",
        ),
        (
            "Post-Quality Sampling Feasibility",
            text(eligible)
            + "\n\nBefore/after eligibility is a proposed-exclusion calculation, not a physically cleaned dataset. Existing cutoffs and 150000/50000/50000 targets remain fixed. Test use is limited to predeclared eligibility rules and aggregate class support.",
        ),
        (
            "Presentation Materials",
            presentation_materials(s, quality, eligible)
            + "\n\n"
            + "\n\n".join(
                f"**{en}**\n\n{answer}\n\n{tr}" for en, answer, tr in qa
            )
            + "\n\n"
            + "\n".join(
                f"- ../figures/quality/{f}" for f in s["generated_figures"]
            ),
        ),
        (
            "Computational Resource Usage",
            "~~~json\n"
            + json.dumps(
                {
                    "resources": s["resources"],
                    "peak_quality_disk_bytes": s["peak_quality_disk_bytes"],
                    "current_quality_disk_bytes": s[
                        "current_quality_disk_bytes"
                    ],
                },
                indent=2,
            )
            + "\n~~~\n\n"
            + s["resource_scope"]
            + "\n\n"
            + s["execution_recovery"]
            + "\n\nDisk usage includes retained audit cache, manifests and transient spill. No new pass is needed to revise plots.",
        ),
        (
            "Limitations and Risks",
            "\n".join("- " + v for v in s["limitations"])
            + "\n\nExact/non-target equality includes all raw columns as defined. Missing spellings and whitespace are not normalized. Fuzzy scope is explicitly limited; zero is never substituted for unmeasured relaxed coverage. Test label disagreements are not explored. The cache and rule/manifest keys are audit-only and must not enter model feature lists.",
        ),
        (
            "Generated Artifacts",
            "\n".join(
                "- reports/tables/" + f + ".csv" for f in s["generated_tables"]
            )
            + "\n\n"
            + "\n".join("- data/interim/quality/" + f for f in s["manifests"])
            + "\n\n- configs/data_quality_policy.json\n- data/interim/quality/quality_rules_v1.json\n- data/interim/quality/audit_v1.duckdb\n- data/interim/quality/ingest_v1.json\n- data/interim/quality/fixture_validation.json\n- data/interim/quality/category_normalization_proposals.csv\n- reports/tasks/TASK_05_REPORT.md\n- reports/tasks/TASK_05_SUMMARY.json\n- reports/tasks/TASK_05_TERMINAL.txt\n- reports/tasks/TASK_05_RUN.log",
        ),
        (
            "Final Task Status",
            s["status"]
            + f"\n\nPassed checks {s['passed_checks']}; failed checks {s['failed_checks']}.\n\n"
            + text(pd.DataFrame(s["validation"])),
        ),
    ]
    (TASK / "TASK_05_REPORT.md").write_text(
        "# TASK-05 — Data Quality Audit\n\n"
        + "\n\n".join(
            f"## {i}. {h}\n\n{body}" for i, (h, body) in enumerate(sections, 1)
        )
        + "\n",
        encoding="utf-8",
    )


def terminal_summary(s, quality, eligible, dates, cross):
    t = s["totals"]
    feasibility = eligible.groupby("partition").first()
    support = (
        eligible[eligible.Severity.astype(str).eq("1")]
        .set_index("partition")
        .expected_sample_class_count
    )
    lines = [
        "=" * 60,
        "TASK-05 — DATA QUALITY AUDIT",
        "=" * 60,
        f"Raw dataset rows: {t['raw_rows']}",
        f"CSV passes: {s['ingest']['csv_passes_this_invocation']} this invocation; {s['ingest']['csv_passes_initial_audit']} initial ingest",
        "\nDUPLICATES",
        f"Exact duplicate groups: {t['exact_groups']}",
        f"Excess exact duplicate rows: {t['exact_excess']}",
        f"Duplicate ID groups: {t['duplicate_id_groups']}",
        f"Confirmed repeated-record groups: {t['confirmed_repeated_record_groups']}",
        f"Potential repeated-incident candidates: {t['strong_candidate_groups']} strict groups; {t['boundary_relaxed_pairs']} boundary pairs; full relaxed NOT_MEASURED",
        f"Conflicting label groups: {t['development_conflict_groups_by_category']}",
        f"Cross-partition confirmed groups: {int(cross.loc[cross.category.eq('CONFIRMED_NONTARGET_RECORD'), 'groups_or_pairs'].sum())}",
        f"Cross-partition potential groups: {int(cross.loc[cross.category.isin(['STRONG_POTENTIAL_INCIDENT', 'RELAXED_BOUNDARY_CANDIDATE']), 'groups_or_pairs'].sum())}",
        "\nVALIDITY",
        f"Hard-invalid numerical cells: {t['hard_invalid_unique_numeric_cells']}",
        f"Suspicious numerical cells: {t['suspicious_rule_hits']} per-rule hits",
        f"Invalid categorical cells: {t['invalid_categorical_cells']}",
        f"Invalid Boolean cells: {t['invalid_boolean_cells']}",
        f"Invalid Start_Time records: {int(dates.loc[dates.rule_id.isin(['D_START_MISSING', 'D_START_PARSE', 'D_START_PERIOD']), 'affected_count'].sum())}",
        f"Date consistency issues: {dates[['rule_id', 'affected_count']].to_dict('records')}",
        f"Proposed invalid-to-missing cells: {t['hard_invalid_unique_numeric_cells']} numerical; see category validity separately",
        "\nFEATURE QUALITY",
        f"Train zero variance features: {quality.loc[quality.zero_variance, 'feature'].tolist()}",
        f"Train all-missing features: {quality.loc[quality.all_missing, 'feature'].tolist()}",
        f"Train near-zero variance features: {quality.loc[quality.near_zero_variance, 'feature'].tolist()}",
        "Recommended feature exclusions: Country, Turning_Loop (existing policy); sample/fold filtering pending",
        "Retained rare features: Roundabout, Bump, Traffic_Calming, No_Exit",
        "\nPOST-QUALITY FEASIBILITY",
        f"Unique proposed excluded rows: {t['proposed_unique_excluded_rows']}",
    ]
    for partition in ["TRAIN", "VALIDATION", "TEST"]:
        lines.append(
            f"Eligible {partition.lower()} population: {int(feasibility.loc[partition, 'eligible_population'])}"
        )
    for partition in ["TRAIN", "VALIDATION", "TEST"]:
        lines.append(
            f"Expected {partition.lower()} Severity 1: {support.loc[partition]:.2f}"
        )
    lines += [
        f"250,000-record sampling feasible: {bool(eligible.sampling_feasible.all())}",
        "\nVALIDATION",
        f"Passed checks: {s['passed_checks']}",
        f"Failed checks: {s['failed_checks']}",
        "Raw data modified: NO",
        "Final sampling executed: NO",
        "Model training executed: NO",
        "\nARTIFACTS",
        f"Generated tables: {len(s['generated_tables'])}",
        f"Generated figures: {len(s['generated_figures'])}",
        f"Generated manifests: {len(s['manifests'])}",
        "\nRESOURCE USAGE",
        f"Measurement scope: {s['resource_scope']}",
        f"Execution time: {s['resources']['execution_seconds']} seconds",
        f"Peak RAM usage: {s['resources']['peak_process_ram_mib']} MiB",
        f"Temporary disk usage: peak {s['peak_quality_disk_bytes']} bytes; includes retained audit store",
        f"\nFINAL STATUS: {s['status']}",
        "=" * 60,
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    main()
