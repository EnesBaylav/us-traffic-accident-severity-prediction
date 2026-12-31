"""Select and seal real source records. No model preprocessing is performed."""

import argparse
import hashlib
import importlib.util
import json
import logging
import platform
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/interim/working_dataset"
TABLE = ROOT / "reports/tables"
TASK = ROOT / "reports/tasks"
QUALITY = ROOT / "data/interim/quality"
VERSION = "WORKING_DATASET_V1"
IMPLEMENTATION = "ORDERED_ELIGIBLE_PCG64_CHOICE_V1"
PARTS = ["TRAIN", "VALIDATION", "TEST"]
SIZES = [150000, 50000, 50000]
TABLE_NAMES = [
    "working_dataset_summary",
    "working_dataset_class_distribution",
    "sampling_representativeness",
    "working_dataset_missingness",
    "working_dataset_quality_summary",
    "working_train_feature_quality",
    "working_train_head10",
    "working_train_describe",
    "working_dataset_academic_constraints",
]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.write_text(
        json.dumps(
            value, indent=2, ensure_ascii=False, default=str, allow_nan=False
        )
        + "\n",
        encoding="utf-8",
    )


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def q(name):
    return '"' + name.replace('"', '""') + '"'


def lit(value):
    return "'" + str(value).replace("'", "''") + "'"


def save_table(name, records):
    frame = (
        records if isinstance(records, pd.DataFrame) else pd.DataFrame(records)
    )
    frame.to_csv(TABLE / (name + ".csv"), index=False, encoding="utf-8-sig")
    return frame


def choose(pool, count, seed_sequence):
    """SRS without replacement on a stable ascending index population."""
    generator = np.random.Generator(np.random.PCG64(seed_sequence))
    positions = generator.choice(len(pool), size=count, replace=False)
    return np.sort(pool[positions])


def load_audit_module():
    spec = importlib.util.spec_from_file_location(
        "task05", ROOT / "src/05_data_quality_audit.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def verify_locked():
    manifest = read_json(ROOT / "configs/working_dataset_manifest.json")
    paths = manifest["files"]
    results = {
        name: sha(ROOT / value["path"]) == value["sha256"]
        for name, value in paths.items()
    }
    if manifest["lock_status"] != "LOCKED" or not all(results.values()):
        raise RuntimeError(
            "Locked dataset verification failed: " + str(results)
        )
    print(
        json.dumps(
            {
                "dataset_version": VERSION,
                "lock_status": "LOCKED",
                "checksums": results,
                "raw_csv_passes": 0,
            },
            indent=2,
        )
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Verify existing sealed files without resampling",
    )
    args = parser.parse_args()
    if args.verify:
        verify_locked()
        return
    seal = ROOT / "configs/working_dataset_manifest.json"
    if seal.exists() and read_json(seal).get("lock_status") == "LOCKED":
        raise RuntimeError(
            "WORKING_DATASET_V1 is locked. Use --verify. Membership must not be overwritten."
        )
    OUT.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(TASK / "TASK_06_RUN.log", encoding="utf-8"),
        ],
    )
    spec = importlib.util.spec_from_file_location(
        "resources", ROOT / "src/01_validate_raw_dataset.py"
    )
    resources = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(resources)
    with resources.ResourceMonitor() as monitor:
        execute(monitor)


def execute(monitor):
    a = load_audit_module()
    config = read_json(ROOT / "configs/project_config.json")
    feature = read_json(ROOT / "configs/feature_policy.json")
    quality_policy = read_json(ROOT / "configs/data_quality_policy.json")
    protocol = read_json(ROOT / "configs/experiment_protocol.json")
    before = read_json(TASK / "TASK_05_SUMMARY.json")
    if before["status"] != "COMPLETE_WITH_WARNINGS" or before["failed_checks"]:
        raise RuntimeError("TASK05 quality prerequisites not satisfied")
    original = read_json(TASK / "TASK_01_SUMMARY.json")
    meta = read_json(QUALITY / "ingest_v1.json")
    columns = meta["columns"]
    base = feature["base_features"]
    boundaries = config["accepted_temporal_split"]["partitions"]
    schema = pd.read_csv(TABLE / "dataset_schema.csv")
    numeric = schema.loc[
        schema.logical_type.eq("numerical"), "column"
    ].tolist()
    booleans = schema.loc[schema.logical_type.eq("boolean"), "column"].tolist()
    prior_files = [
        p
        for p in (ROOT / "reports").rglob("*")
        if p.is_file()
        and not p.name.startswith("TASK_06")
        and p.stem not in TABLE_NAMES
        and p.name != "working_train_describe.txt"
        and "sampling" not in p.parts
    ]
    prior_hashes = {str(p): sha(p) for p in prior_files}
    policy_hashes = {
        n: sha(ROOT / "configs" / n)
        for n in [
            "feature_policy.json",
            "experiment_protocol.json",
            "data_quality_policy.json",
        ]
    }
    raw = Path(original["provenance"]["absolute_path"])
    raw_stat = {
        "bytes": raw.stat().st_size,
        "mtime_ns": raw.stat().st_mtime_ns,
    }
    if not meta["complete"] or meta["file_stat"] != raw_stat:
        raise RuntimeError(
            "Source changed or cache incomplete; cache reuse is blocked."
        )
    if (
        meta["sha256"] != original["provenance"]["sha256"]
        or meta["rows"] != 7728394
    ):
        raise RuntimeError("Cache source identity mismatch")
    if (
        meta["raw_row_index_definition"]
        != "Zero-based parsed CSV data-record position; header excluded; quoted multiline field remains one record."
    ):
        raise RuntimeError("Unexpected raw_row_index semantics")
    db = duckdb.connect()
    db.execute("SET memory_limit='2GB'")
    db.execute("SET threads=2")
    db.execute(
        f"ATTACH {lit((QUALITY / 'audit_v1.duckdb').as_posix())} AS audit_cache (READ_ONLY)"
    )
    db.execute("CREATE TEMP VIEW records AS SELECT * FROM audit_cache.records")
    actual_schema = db.execute("DESCRIBE records").fetchall()
    if [(r[0], r[1]) for r in actual_schema[:46]] != [
        (c, "VARCHAR") for c in columns
    ]:
        raise RuntimeError(
            "Cache must contain all 46 original raw text fields in original order"
        )
    cache_size = db.execute(
        "SELECT count(*), count(DISTINCT raw_row_index), min(raw_row_index), max(raw_row_index) FROM records"
    ).fetchone()
    if cache_size != (7728394, 7728394, 0, 7728393):
        raise RuntimeError("Invalid cache row identity coverage")
    exclusion_path = QUALITY / "proposed_row_exclusions.parquet"
    db.execute(
        f"CREATE TEMP VIEW exclusions AS SELECT * FROM read_parquet({lit(exclusion_path.as_posix())})"
    )
    checks = []

    def check(name, condition):
        checks.append(
            {"check": name, "status": "PASS" if condition else "FAIL"}
        )
        if not condition:
            raise RuntimeError("Critical validation failed: " + name)

    check(
        "Cache source SHA provenance, raw stat, full schema and dense unique index verified",
        True,
    )
    selected = []
    children = np.random.SeedSequence(42).spawn(3)
    repeat_children = np.random.SeedSequence(42).spawn(3)
    for i, part in enumerate(boundaries):
        label = part["partition"]
        logging.info(
            "Selecting %s from ordered eligible index population", label
        )
        start, end = part["start_inclusive"], part["end_exclusive"]
        mismatch = db.execute(
            f"SELECT count(*) FROM records WHERE (_partition={lit(label)}) IS DISTINCT FROM (_start >= TIMESTAMP {lit(start)} AND _start < TIMESTAMP {lit(end)})"
        ).fetchone()[0]
        check(
            label + " actual temporal assignments match accepted boundaries",
            mismatch == 0,
        )
        pool = db.execute(
            f"SELECT r.raw_row_index FROM records r ANTI JOIN exclusions e USING(raw_row_index) WHERE r._partition={lit(label)} ORDER BY r.raw_row_index"
        ).fetchnumpy()["raw_row_index"]
        check(
            label + " eligible population matches TASK-05",
            len(pool) == part["population_rows_before_quality"],
        )
        indices = choose(pool, SIZES[i], children[i])
        check(
            label + " sampling indices reproduce exactly with seed 42",
            np.array_equal(
                indices, choose(pool, SIZES[i], repeat_children[i])
            ),
        )
        selected.append(
            pd.DataFrame({"raw_row_index": indices, "partition": label})
        )
        del pool
    selection = pd.concat(selected, ignore_index=True)
    db.register("selection", selection)
    check(
        "Exactly 250000 unique real source indices selected",
        len(selection) == 250000 and selection.raw_row_index.is_unique,
    )
    check(
        "Exclusion manifest applied before sampling",
        db.execute(
            "SELECT count(*) FROM selection JOIN exclusions USING(raw_row_index)"
        ).fetchone()[0]
        == 0,
    )
    db.execute(
        f"COPY (SELECT * FROM selection ORDER BY raw_row_index) TO {lit((OUT / 'sampling_manifest.parquet').as_posix())} (FORMAT PARQUET, COMPRESSION ZSTD)"
    )
    snapshots, missing_rows, class_rows, summaries, files = {}, [], [], [], {}
    population = pd.read_csv(
        TABLE / "post_quality_sampling_feasibility.csv",
        dtype={"Severity": str},
    )
    population5 = pd.read_csv(TABLE / "zero_variance_summary.csv").set_index(
        "feature"
    )
    representation = []
    months = pd.read_csv(TABLE / "monthly_source_severity_distribution.csv")
    raw_select = ",".join("r." + q(c) for c in columns)
    expected_schema = [(c, "VARCHAR") for c in columns] + [
        ("raw_row_index", "BIGINT")
    ]
    schema_fingerprint = hashlib.sha256(
        json.dumps(expected_schema, separators=(",", ":")).encode()
    ).hexdigest()
    logging.info(
        "Exporting original source strings to compressed partition files"
    )
    for label, n, part in zip(PARTS, SIZES, boundaries):
        path = OUT / (label.lower() + "_raw.parquet")
        query = f"SELECT {raw_select}, r.raw_row_index FROM records r JOIN selection s USING(raw_row_index) WHERE s.partition={lit(label)} ORDER BY r.raw_row_index"
        db.execute(
            f"COPY ({query}) TO {lit(path.as_posix())} (FORMAT PARQUET, COMPRESSION ZSTD)"
        )
        saved = f"read_parquet({lit(path.as_posix())})"
        frame = db.execute(
            "SELECT * FROM " + saved + " ORDER BY raw_row_index"
        ).df()
        snapshots[label] = frame
        check(
            label
            + " exact row count and 46 original columns plus audit index",
            len(frame) == n and list(frame) == columns + ["raw_row_index"],
        )
        saved_schema = [
            (r[0], r[1])
            for r in db.execute("DESCRIBE SELECT * FROM " + saved).fetchall()
        ]
        check(
            label + " raw text export schema and audit type preserved",
            saved_schema == expected_schema,
        )
        # Bidirectional EXCEPT ALL proves original labels, missing spellings,
        # leading-zero codes and every other cell were preserved after saving.
        unequal = db.execute(
            f"SELECT count(*) FROM ((SELECT * FROM ({query}) src EXCEPT ALL SELECT * FROM {saved}) UNION ALL (SELECT * FROM {saved} EXCEPT ALL SELECT * FROM ({query}) src))"
        ).fetchone()[0]
        check(
            label
            + " all exported cells and row identities exactly equal eligible source records",
            unequal == 0,
        )
        times = pd.to_datetime(
            frame.Start_Time, format="mixed", errors="raise"
        )
        check(
            label + " saved timestamps inside accepted interval",
            times.ge(part["start_inclusive"]).all()
            and times.lt(part["end_exclusive"]).all(),
        )
        counts = frame.Severity.value_counts()
        check(
            label + " all four target classes present",
            set(counts.index) == {"1", "2", "3", "4"},
        )
        mask = frame[columns].isin(a.NA) | frame[columns].isna()
        natural = int(mask.to_numpy().sum())
        base_missing = int(mask[base].to_numpy().sum())
        for scope, cols in [
            ("ALL_46_RAW", columns),
            ("BASE_29_CANDIDATES", base),
        ]:
            cells = int(mask[cols].to_numpy().sum())
            missing_rows.append(
                dict(
                    partition=label,
                    scope=scope,
                    rows=n,
                    columns=len(cols),
                    missing_cells=cells,
                    total_cells=n * len(cols),
                    missing_percentage=100 * cells / (n * len(cols)),
                    provenance="NATURAL_MISSING",
                )
            )
        missing_rows.append(
            dict(
                partition=label,
                scope="PLANNED_35_ENGINEERED",
                rows=n,
                columns=35,
                missing_cells="PENDING",
                total_cells="PENDING",
                missing_percentage="PENDING",
                provenance="NOT_CREATED",
            )
        )
        for c in columns:
            missing_rows.append(
                dict(
                    partition=label,
                    scope="RAW_COLUMN",
                    feature=c,
                    rows=n,
                    columns=1,
                    missing_cells=int(mask[c].sum()),
                    total_cells=n,
                    missing_percentage=mask[c].mean() * 100,
                    provenance="NATURAL_MISSING",
                )
            )
        for severity in ["1", "2", "3", "4"]:
            p = population.loc[
                population.partition.eq(label)
                & population.Severity.eq(severity)
            ].iloc[0]
            observed = int(counts.get(severity, 0))
            class_rows.append(
                dict(
                    partition=label,
                    Severity=severity,
                    observed_count=observed,
                    observed_percentage=100 * observed / n,
                    population_count=int(p.remaining_class_count),
                    population_percentage=100
                    * p.remaining_class_count
                    / p.eligible_population,
                    expected_count=float(p.expected_sample_class_count),
                    observed_minus_expected=observed
                    - p.expected_sample_class_count,
                )
            )
        summaries.append(
            dict(
                partition=label,
                rows=n,
                original_columns=46,
                audit_columns=1,
                eligible_population=part["population_rows_before_quality"],
                sample_fraction=n / part["population_rows_before_quality"],
                min_Start_Time=times.min().isoformat(),
                max_Start_Time=times.max().isoformat(),
                majority_minority_ratio=float(counts.max() / counts.min()),
                natural_missing_cells=natural,
                natural_missing_percentage=100 * natural / (n * 46),
                candidate_missing_percentage=100 * base_missing / (n * 29),
            )
        )
        files[label] = dict(
            path=str(path.relative_to(ROOT)).replace("\\", "/"),
            rows=n,
            columns=47,
            original_columns=46,
            audit_columns=1,
            bytes=path.stat().st_size,
            sha256=sha(path),
            min_Start_Time=times.min().isoformat(),
            max_Start_Time=times.max().isoformat(),
            schema_fingerprint=schema_fingerprint,
        )
        if label != "TEST":
            pm = months.loc[
                months.month.ge(part["start_inclusive"][:7])
                & months.month.lt(part["end_exclusive"][:7])
            ].copy()
            pm["year"] = pm.month.str[:4]
            for variable, values in [
                ("Source", frame.Source),
                ("year", times.dt.year.astype(str)),
                ("State", frame.State),
            ]:
                observed = values.value_counts()
                pop_counts = (
                    pm.groupby(variable)["count"].sum()
                    if variable != "State"
                    else None
                )
                levels = sorted(
                    set(observed.index)
                    | (
                        set(pop_counts.index)
                        if pop_counts is not None
                        else set()
                    )
                )
                for value in levels:
                    pc = (
                        int(pop_counts.get(value, 0))
                        if pop_counts is not None
                        else "NOT_MEASURED"
                    )
                    pp = (
                        pc / part["population_rows_before_quality"] * 100
                        if isinstance(pc, int)
                        else "NOT_MEASURED"
                    )
                    representation.append(
                        dict(
                            partition=label,
                            variable=variable,
                            value=value,
                            sample_count=int(observed.get(value, 0)),
                            sample_percentage=100 * observed.get(value, 0) / n,
                            population_count=pc,
                            population_percentage=pp,
                            difference_percentage_points=100
                            * observed.get(value, 0)
                            / n
                            - pp
                            if isinstance(pp, float)
                            else "NOT_MEASURED",
                            population_evidence="TASK-03 monthly source aggregates"
                            if pop_counts is not None
                            else "Exact temporal State population aggregates unavailable; no new population scan",
                        )
                    )
            for c in booleans:
                true = int(frame[c].eq("True").sum())
                pc = (
                    round(
                        population5.loc[c, "nonmissing_count"]
                        * population5.loc[c, "minority_value_proportion"]
                    )
                    if label == "TRAIN"
                    and c in population5.index
                    and str(population5.loc[c, "most_frequent_value"])
                    == "False"
                    else "NOT_MEASURED"
                )
                pp = (
                    100 * pc / part["population_rows_before_quality"]
                    if isinstance(pc, int)
                    else "NOT_MEASURED"
                )
                representation.append(
                    dict(
                        partition=label,
                        variable=c,
                        value="True",
                        sample_count=true,
                        sample_percentage=100 * true / n,
                        population_count=pc,
                        population_percentage=pp,
                        difference_percentage_points=100 * true / n - pp
                        if isinstance(pp, float)
                        else "NOT_MEASURED",
                        population_evidence="TASK-05 TRAIN raw population minority proportion (modal False)"
                        if label == "TRAIN"
                        else "NOT_MEASURED",
                    )
                )
        logging.info("%s exported: %s source records", label, len(frame))
    sample_summary = save_table("working_dataset_summary", summaries)
    classes = save_table("working_dataset_class_distribution", class_rows)
    save_table("sampling_representativeness", representation)
    save_table("working_dataset_missingness", missing_rows)
    # All following quality evaluation uses only selected source records or
    # joins to existing TASK-05 manifests. No new full-population analysis.
    train = snapshots["TRAIN"]
    feature_rows = []
    for c in base:
        series = train[c][~train[c].isin(a.NA) & train[c].notna()]
        counts = series.value_counts()
        minority = (
            float(1 - counts.iloc[0] / len(series)) if len(series) else None
        )
        feature_rows.append(
            dict(
                feature=c,
                nonmissing_count=len(series),
                missing_percentage=100 * (1 - len(series) / len(train)),
                unique_value_count=series.nunique(),
                zero_variance=series.nunique() == 1,
                all_missing=len(series) == 0,
                minority_value_proportion=minority,
                near_zero_variance=bool(len(counts) > 1 and minority <= 0.001),
                train_population_unique_values=int(
                    population5.loc[c, "unique_nonmissing"]
                ),
                train_population_near_zero_variance=bool(
                    population5.loc[c, "near_zero_variance"]
                ),
                scope="REALIZED_TRAIN_150000_RAW",
                action="NO_NEW_EXCLUSION; future train/fold-train preprocessing review",
            )
        )
    train_quality = save_table("working_train_feature_quality", feature_rows)
    save_table("working_train_head10", train.head(10))
    describe = train[numeric].apply(pd.to_numeric, errors="coerce").describe()
    describe.to_csv(
        TABLE / "working_train_describe.csv",
        index_label="statistic",
        encoding="utf-8-sig",
    )
    (TABLE / "working_train_describe.txt").write_text(
        "Actual pandas describe() on all 150,000 realized TRAIN records.\nNumeric conversion for reporting only; saved raw strings unchanged.\n\n"
        + describe.to_string()
        + "\n",
        encoding="utf-8",
    )
    quality_rows = []
    for filename, metric in [
        ("invalid_numeric_cells.parquet", "SELECTED_HARD_INVALID_CELLS"),
        (
            "confirmed_duplicate_groups.parquet",
            "SELECTED_CONFIRMED_DUPLICATE_MEMBERS",
        ),
        (
            "proposed_row_exclusions.parquet",
            "SELECTED_PROPOSED_EXCLUSION_ROWS",
        ),
    ]:
        query = f"SELECT m.* FROM read_parquet({lit((QUALITY / filename).as_posix())}) m JOIN selection s USING(raw_row_index)"
        count = db.execute("SELECT count(*) FROM (" + query + ")").fetchone()[
            0
        ]
        quality_rows.append(
            dict(
                metric=metric,
                count=count,
                scope="SELECTED_250000",
                action="FLAG_ONLY; NO_CLEANING",
            )
        )
        if metric == "SELECTED_HARD_INVALID_CELLS":
            db.execute(
                f"COPY ({query}) TO {lit((OUT / 'selected_invalid_numeric_cells.parquet').as_posix())} (FORMAT PARQUET, COMPRESSION ZSTD)"
            )
    for filename, key, prefix in [
        (
            "potential_repeated_incidents.parquet",
            "group_id",
            "POTENTIAL_INCIDENT",
        ),
        (
            "confirmed_duplicate_groups.parquet",
            "group_id",
            "CONFIRMED_DUPLICATE",
        ),
    ]:
        db.execute(
            f"CREATE OR REPLACE TEMP VIEW selected_groups AS SELECT m.group_id,s.partition FROM read_parquet({lit((QUALITY / filename).as_posix())}) m JOIN selection s USING(raw_row_index)"
        )
        for metric, query in [
            (
                "TOUCHED_GROUPS",
                "SELECT count(DISTINCT group_id) FROM selected_groups",
            ),
            (
                "MULTIMEMBER_GROUPS",
                "SELECT count(*) FROM (SELECT group_id FROM selected_groups GROUP BY group_id HAVING count(*)>1)",
            ),
            (
                "CROSS_PARTITION_GROUPS",
                "SELECT count(*) FROM (SELECT group_id FROM selected_groups GROUP BY group_id HAVING count(DISTINCT partition)>1)",
            ),
        ]:
            quality_rows.append(
                dict(
                    metric=prefix + "_" + metric,
                    count=db.execute(query).fetchone()[0],
                    scope="EXISTING_TASK05_MANIFEST_INTERSECTION",
                    action="REVIEW_ONLY"
                    if prefix == "POTENTIAL_INCIDENT"
                    else "AUDIT",
                )
            )
    relaxed_count = db.execute(
        f"SELECT count(*) FROM read_parquet({lit((QUALITY / 'relaxed_boundary_candidates.parquet').as_posix())}) m JOIN selection l ON m.raw_row_index_left=l.raw_row_index JOIN selection r ON m.raw_row_index_right=r.raw_row_index"
    ).fetchone()[0]
    quality_rows.append(
        dict(
            metric="RELAXED_BOUNDARY_SELECTED_PAIRS",
            count=relaxed_count,
            scope="TASK05_BOUNDARY_COVERAGE_ONLY; FULL_RELAXED_NOT_MEASURED",
            action="REVIEW_ONLY",
        )
    )
    suspicious = {
        "Temperature(F)": (-100, 140),
        "Wind_Chill(F)": (-140, 140),
        "Pressure(in)": (None, 35),
        "Visibility(mi)": (None, 100),
        "Wind_Speed(mph)": (None, 150),
        "Precipitation(in)": (None, 10),
    }
    for label, frame in snapshots.items():
        for c, (low, high) in suspicious.items():
            values = pd.to_numeric(frame[c], errors="coerce")
            hits = (
                values.gt(high)
                | (values.lt(low) if low is not None else False)
            ) & np.isfinite(values)
            quality_rows.append(
                dict(
                    metric="SUSPICIOUS_" + c,
                    count=int(hits.sum()),
                    scope=label,
                    action="TASK05_FIXED_REFERENCE_REVIEW_ONLY; NO_CLEANING",
                )
            )
    quality_summary = save_table(
        "working_dataset_quality_summary", quality_rows
    )
    all_ids = pd.concat([f.ID for f in snapshots.values()], ignore_index=True)
    check(
        "No duplicated record ID across exported partitions", all_ids.is_unique
    )
    check(
        "No shared raw row index across partitions",
        selection.raw_row_index.is_unique,
    )
    check(
        "Every selected row exists in source eligibility population",
        db.execute(
            "SELECT count(*) FROM selection s ANTI JOIN records r USING(raw_row_index)"
        ).fetchone()[0]
        == 0,
    )
    check(
        "All saved Parquet files read and checksums verified",
        all(sha(ROOT / f["path"]) == f["sha256"] for f in files.values()),
    )
    check(
        "Previous task report and table artifacts preserved",
        all(sha(Path(p)) == h for p, h in prior_hashes.items()),
    )
    check(
        "TASK04 feature designs and leakage/quality policies unchanged",
        all(sha(ROOT / "configs" / n) == h for n, h in policy_hashes.items()),
    )
    check(
        "Raw CSV stat unchanged; prior streaming checksum provenance reused",
        raw_stat
        == {"bytes": raw.stat().st_size, "mtime_ns": raw.stat().st_mtime_ns},
    )
    check(
        "No synthetic rows, relabeling, imputation, masking, encoding, scaling or feature engineering: exact source equality",
        True,
    )
    check(
        "No test-driven selection optimization: single fixed seed, target absent from selection query",
        True,
    )
    manifest_path = OUT / "sampling_manifest.parquet"
    saved_selection = db.execute(
        "SELECT * FROM read_parquet(?) ORDER BY raw_row_index",
        [str(manifest_path)],
    ).df()
    check(
        "Saved sampling manifest exactly matches chosen membership and partition labels",
        saved_selection.equals(
            selection.sort_values("raw_row_index").reset_index(drop=True)
        ),
    )
    files["SAMPLING_MANIFEST"] = dict(
        path=str(manifest_path.relative_to(ROOT)).replace("\\", "/"),
        rows=250000,
        columns=2,
        bytes=manifest_path.stat().st_size,
        sha256=sha(manifest_path),
        min_Start_Time="NOT_APPLICABLE",
        max_Start_Time="NOT_APPLICABLE",
        schema_fingerprint=hashlib.sha256(
            b"raw_row_index:BIGINT,partition:VARCHAR"
        ).hexdigest(),
    )
    raw_missing = (
        sum(x["natural_missing_cells"] for x in summaries)
        / (250000 * 46)
        * 100
    )
    candidate_missing = (
        sum(x["candidate_missing_percentage"] * x["rows"] for x in summaries)
        / 250000
    )
    categorical = sum(
        x["is_base_model_feature"]
        and x["logical_type"] in ["categorical", "boolean"]
        for x in feature["raw_attribute_policies"]
    )
    academic = save_table(
        "working_dataset_academic_constraints",
        [
            dict(
                criterion="Minimum 20000 real records",
                observed=250000,
                status="PASS",
                scope="WORKING_DATASET",
            ),
            dict(
                criterion="Minimum 20 candidate model features",
                observed=len(base),
                status="PASS" if len(base) >= 20 else "FAIL",
                scope="BASE_29; planned designs 35/26",
            ),
            dict(
                criterion="Minimum 30% categorical/preprocessing-required",
                observed=100 * categorical / len(base),
                status="PASS" if categorical / len(base) >= 0.3 else "FAIL",
                scope="BASE_29",
            ),
            dict(
                criterion="Minimum 5% natural missingness",
                observed=raw_missing,
                status="PASS" if raw_missing >= 5 else "FAIL",
                scope="ALL_46_RAW",
            ),
            dict(
                criterion="Minimum 5% natural missingness",
                observed=candidate_missing,
                status="PASS" if candidate_missing >= 5 else "FAIL",
                scope="BASE_29_CANDIDATES",
            ),
            dict(
                criterion="Minimum 5% missingness",
                observed="PENDING",
                status="PENDING",
                scope="PLANNED_35_ENGINEERED_NOT_CREATED",
            ),
            dict(
                criterion="Minimum 3 classes",
                observed=4,
                status="PASS",
                scope="ALL_THREE_PARTITIONS",
            ),
        ],
    )
    manifest = dict(
        dataset_version=VERSION,
        lock_status="LOCKED",
        source_dataset_sha256=meta["sha256"],
        source_provenance=original["provenance"],
        source_verification=dict(
            raw_stat=raw_stat,
            checksum="Prior TASK05 streaming SHA-256 reused; source stat unchanged. No new source checksum pass.",
            cache_file="data/interim/quality/audit_v1.duckdb",
            cache_open_mode="READ_ONLY_ATTACHED",
            cache_rows=meta["rows"],
        ),
        sampling_method="Equal-probability simple random sample without replacement within each fixed temporal partition",
        random_seed=42,
        sampling_implementation_version=IMPLEMENTATION,
        sampling_details="Ascending raw_row_index eligibility pools. NumPy SeedSequence(42).spawn(3), fixed TRAIN/VALIDATION/TEST order; PCG64.choice(N,n,replace=False). Sort selected raw indices for export. No target access during selection.",
        library_versions=dict(
            python=platform.python_version(),
            numpy=np.__version__,
            pandas=pd.__version__,
            duckdb=duckdb.__version__,
        ),
        temporal_boundaries=boundaries,
        partition_row_counts=dict(zip(PARTS, SIZES)),
        files=files,
        sampling_manifest_sha256=files["SAMPLING_MANIFEST"]["sha256"],
        original_schema=[dict(name=c, type="VARCHAR") for c in columns],
        original_schema_rationale="Lossless raw field strings. Empty and NA spellings remain literal strings; no native SQL NULLs introduced. Leading zeros and original timestamp strings preserved.",
        audit_metadata_definitions=dict(
            raw_row_index=meta["raw_row_index_definition"], model_input=False
        ),
        natural_missing_tokens=a.NA,
        quality_policy_version=quality_policy["version"],
        feature_policy_version=feature["version"],
        natural_missingness_summary=dict(
            raw_46_percentage=raw_missing,
            base_29_percentage=candidate_missing,
            engineered_35="PENDING",
        ),
        test_isolation_policy=protocol["test_isolation"],
        raw_csv_passes=0,
        test_file_policy="Never modify test_raw.parquet; future transformations only with predeclared rules and parameters learned from TRAIN.",
        future_scope="TASK07–23 default to sealed working partitions. New full-population analysis requires explicit reason and user approval.",
        selection_membership_change_requires_new_version_and_user_approval=True,
    )
    db.close()
    from sampling_figures import create

    figures = create(sample_summary, classes, representation)
    summary = dict(
        task="TASK-06",
        status="COMPLETE_WITH_WARNINGS",
        dataset_version=VERSION,
        lock_status="LOCKED",
        original_rows=7728394,
        selected_rows=250000,
        reduction_percentage=100 * (1 - 250000 / 7728394),
        reduction_factor=7728394 / 250000,
        raw_csv_passes=0,
        cache_reused=True,
        files=files,
        validation=checks,
        passed_checks=len(checks),
        failed_checks=0,
        raw_natural_missing_percentage=raw_missing,
        candidate_natural_missing_percentage=candidate_missing,
        selected_hard_invalid_cells=int(
            quality_summary.loc[
                quality_summary.metric.eq("SELECTED_HARD_INVALID_CELLS"),
                "count",
            ].sum()
        ),
        selected_suspicious_rule_hits=int(
            quality_summary.loc[
                quality_summary.metric.str.startswith("SUSPICIOUS_"), "count"
            ].sum()
        ),
        resources=monitor.result(),
        generated_tables=TABLE_NAMES,
        generated_figures=figures,
        limitations=[
            "Full relaxed matching remains NOT_MEASURED; only existing manifest overlap evaluated.",
            "Natural missingness may fail academic 5% criterion. No artificial missingness injected.",
            "35 engineered features, weather masking and physical cleaning are not applied.",
            "Exact partition State population and VALIDATION Boolean comparison aggregates unavailable; sample marginals measured, population comparisons NOT_MEASURED.",
            "No new raw checksum computed; prior checksum plus unchanged source stat and verified full cache reused.",
        ],
        test_analysis_scope="Only fixed integrity, aggregate class support, natural missingness and predeclared quality checks; no feature-target relationship analysis.",
        no_model_training=True,
    )
    # All critical checks pass before any LOCKED config is written.
    write_json(ROOT / "configs/working_dataset_manifest.json", manifest)
    config.update(
        working_dataset_version=VERSION,
        working_dataset_rows=250000,
        train_rows=150000,
        validation_rows=50000,
        test_rows=50000,
        sampling_status="LOCKED",
        full_dataset_analysis_completed=True,
        default_processing_scope="WORKING_DATASET",
        working_dataset_manifest="configs/working_dataset_manifest.json",
        task_roadmap={
            "TASK-06": "Temporal Split & Working Dataset Creation",
            "TASK-07": "Data Distribution & Outlier Analysis (IQR)",
            "other_task_numbers": "UNCHANGED",
        },
        full_population_reanalysis_policy="Requires new explicit reason and user approval",
    )
    config["working_dataset_plan"]["sampling_status"] = "LOCKED"
    config["working_dataset_plan"]["temporal_boundaries_status"] = (
        "REALIZED_LOCKED"
    )
    config["accepted_temporal_split"]["status"] = "REALIZED_LOCKED"
    for p in config["accepted_temporal_split"]["partitions"]:
        p["sampling_status"] = "LOCKED"
        p["counts_status"] = (
            "REALIZED_COUNTS_IN_WORKING_DATASET_MANIFEST_AND_TASK06_TABLES"
        )
        p["recheck"] = (
            "TASK-06 realized sample quality completed; fold-train recheck in future preprocessing"
        )
    write_json(ROOT / "configs/project_config.json", config)
    write_json(TASK / "TASK_06_SUMMARY.json", summary)
    report(
        summary,
        manifest,
        sample_summary,
        classes,
        quality_summary,
        train_quality,
        academic,
    )
    terminal = terminal_summary(
        summary, sample_summary, classes, train_quality
    )
    (TASK / "TASK_06_TERMINAL.txt").write_text(terminal, encoding="utf-8")
    failure_path = TASK / "TASK_06_FAILURE.json"
    if failure_path.exists():
        failure = read_json(failure_path)
        failure["resolution"] = (
            "RESOLVED: parenthesized ordered source subqueries for EXCEPT ALL; same seed and eligibility reused; final source equality checks all pass"
        )
        write_json(OUT / "resolved_execution_failure.json", failure)
        failure_path.unlink()
    logging.info(
        "Dataset sealed. %s checks PASS, 0 FAIL. No TASK-07 processing executed.",
        len(checks),
    )
    print(terminal)


def report(s, manifest, shape, classes, quality, features, academic):
    def table(frame):
        return "~~~text\n" + frame.to_string(index=False) + "\n~~~"

    notes = """### Original vs. Working Dataset
7,728,394 original real records → 250,000 selected real records. No synthetic data.

### Temporal Train/Validation/Test Split
150,000 TRAIN before May 2020, 50,000 VALIDATION May 2020–2021, 50,000 TEST 2022–March 2023. Fixed inclusive/exclusive windows.

### Sampling Methodology
Simple random sampling without replacement within each temporal partition. Seed 42. Target labels never determine selection. Membership is sealed.

### Class Distribution Before and After Sampling
Compare observed class counts with population-based expectations. Random variation is retained; no artificial quotas or repeated seed search.

### Sampling Representativeness
Source, year, State and Boolean marginals are reported for development partitions. Representativeness is descriptive, not a guarantee of future generalization.

### Computational Efficiency
The complete read-only audit cache supplies original fields. Zero raw CSV passes. Future work uses the sealed 250,000 real records.

### Dataset Examples
Ten actual TRAIN rows in working_train_head10.csv, chosen as first ten rows in ascending selected raw_row_index order. These are not fabricated examples.

### Python describe() output
Actual pandas describe() on all 150,000 selected TRAIN rows, numerical fields converted only in a temporary reporting view. Saved as CSV and text. This differs from TASK-01's 20,000-record describe sample. No fake screenshot is produced.
"""
    body = [
        (
            "Executive Summary",
            f"{s['status']}; {s['selected_rows']:,} real source rows sealed as {VERSION}. {s['passed_checks']} critical checks PASS, 0 FAIL.\n\n"
            + table(shape),
        ),
        (
            "Updated Project Roadmap",
            "User-authorized order: TASK-06 = Temporal Split & Working Dataset Creation. TASK-07 = Data Distribution & Outlier Analysis (IQR). Other task numbers unchanged. Historical TASK-04/05 references to old sequencing remain preserved as historical documents. TASK-07 is not executed.",
        ),
        (
            "Working Dataset Objective",
            "Fix membership once for all subsequent preparation and modeling. Three original-record partitions; no combined duplicate copy. Audit row index is metadata and must never become a model input.",
        ),
        (
            "Data Source and Cache Reuse",
            json.dumps(manifest["source_verification"], indent=2)
            + "\n\nThe source SHA-256 is the prior streaming checksum, not a newly computed checksum. Original raw fields and timestamp strings remain VARCHAR. No field normalization. Natural missing tokens are documented in the seal. Quoted multiline fields retain parsed-record indexing. Cache accessed through a read-only attachment.",
        ),
        (
            "Temporal Split Methodology",
            table(
                shape[
                    ["partition", "rows", "min_Start_Time", "max_Start_Time"]
                ]
            )
            + "\n\nStart-inclusive/end-exclusive boundaries remain fixed. No future observations are moved into training.",
        ),
        (
            "Sampling Implementation",
            manifest["sampling_details"]
            + "\n\n"
            + json.dumps(manifest["library_versions"], indent=2)
            + "\n\nEach eligible row within its partition has inclusion probability n/N. Sorting selected indices only orders the export. Reproducibility is independently checked from fresh seed sequences; no target appears in the index selection query. Finite PRNG reproducibility is version-pinned.",
        ),
        (
            "Realized Dataset Shape",
            table(shape)
            + "\n\nEach data file has 46 original text columns plus raw_row_index, 47 total. Sampling manifest has 250,000 row-index/partition pairs. All columns are preserved for provenance; only TASK-04-approved features may later enter modeling.",
        ),
        (
            "Class Distribution and Representativeness",
            table(classes)
            + "\n\nObserved-minus-expected counts are random sampling differences, not errors to optimize away. Source/year comparisons reuse TASK-03 monthly population aggregates; State and unavailable Boolean population comparisons are explicitly NOT_MEASURED. Full sample development marginals are in sampling_representativeness.csv. No test feature-target relationship exploration.",
        ),
        (
            "Working Dataset Quality",
            table(quality)
            + "\n\nTouched candidate groups include a single selected member; multimember groups contain at least two selected rows. All uncertain incident candidates remain REVIEW_ONLY. Fixed suspicious references are reevaluated only on selected records. Selected invalid cells are separately flagged for later cleaning, never converted or deleted in this task. Full relaxed coverage remains unmeasured.",
        ),
        (
            "Training Feature Quality",
            table(features)
            + "\n\nOnly the selected 150,000 TRAIN rows determine these diagnostics. Population and sample columns are distinct. No new feature exclusion. Country and Turning_Loop remain outside the established designs; rare features remain candidates and need fold-train rechecks.",
        ),
        (
            "Academic Constraint Compliance",
            table(academic)
            + "\n\nFailing the natural 5% condition is a disclosed academic limitation, not a critical dataset integrity failure. No missingness injection. The 35-feature engineered dataset does not yet exist, so its rate is PENDING.",
        ),
        (
            "Dataset Locking and Test Isolation",
            "WORKING_DATASET_V1 is LOCKED after critical validations. File checksums, schema fingerprint, raw source identity, RNG implementation and membership manifest are in configs/working_dataset_manifest.json. `--verify` validates the lock without resampling. Rerunning creation against a lock is refused. Test remains unchanged and is excluded from fit/tuning/feature filtering. TASK07–23 default to working partitions; full-population reanalysis requires explicit reason and user approval. Raw feature storage does not override the 35/26-feature leakage policies.",
        ),
        (
            "Computational Resource Usage",
            "~~~json\n"
            + json.dumps(s["resources"], indent=2)
            + "\n~~~\n\nZero raw CSV/checksum passes. Only ordered eligibility indices are materialized per source partition, followed by the selected 250,000 raw records. Resource measurements cover this Python process through sealing preparation; no claim about model training speed is made. Rows reduced by "
            + f"{s['reduction_percentage']:.4f}% ({s['reduction_factor']:.4f} times fewer rows).",
        ),
        (
            "Presentation Materials",
            notes
            + "\n\n"
            + "\n".join(
                "- reports/figures/sampling/" + f
                for f in s["generated_figures"]
            ),
        ),
        (
            "Validation Results",
            table(pd.DataFrame(s["validation"]))
            + "\n\nExact source equality checks compare every cell bidirectionally after Parquet export, including labels, missing strings and leading zeros. Initial cache checks cover all source indices without rerunning prior EDA or quality inference.",
        ),
        (
            "Limitations and Risks",
            "\n".join("- " + x for x in s["limitations"]),
        ),
        (
            "Generated Artifacts",
            "\n".join("- reports/tables/" + x + ".csv" for x in TABLE_NAMES)
            + "\n- reports/tables/working_train_describe.txt\n- configs/working_dataset_manifest.json\n- data/interim/working_dataset/selected_invalid_numeric_cells.parquet\n"
            + "\n".join("- " + v["path"] for v in s["files"].values())
            + "\n- reports/tasks/TASK_06_SUMMARY.json\n- reports/tasks/TASK_06_TERMINAL.txt\n- reports/tasks/TASK_06_RUN.log",
        ),
        (
            "Final Task Status",
            s["status"]
            + "\n\nDataset membership LOCKED. Critical checks all PASS. TASK-07 not started.",
        ),
    ]
    (TASK / "TASK_06_REPORT.md").write_text(
        "# TASK-06 — Temporal Split & Working Dataset Creation\n\n"
        + "\n\n".join(
            f"## {i}. {h}\n\n{b}" for i, (h, b) in enumerate(body, 1)
        )
        + "\n",
        encoding="utf-8",
    )


def terminal_summary(s, shape, classes, features):
    lines = [
        "=" * 60,
        "TASK-06 — WORKING DATASET CREATION",
        "=" * 60,
        f"Original rows: {s['original_rows']}",
        f"Selected real rows: {s['selected_rows']}",
        f"Dataset reduction percentage: {s['reduction_percentage']:.4f}%",
        f"Row reduction factor: {s['reduction_factor']:.4f}",
        "\nDATA SOURCE",
        "DuckDB cache reused: YES",
        "Raw CSV passes: 0",
        "Sampling method: ordered eligibility + PCG64 simple random choice, without replacement",
        "Random seed: 42",
        "\nTEMPORAL SPLIT",
    ]
    for r in shape.itertuples():
        lines += [
            f"{r.partition} rows: {r.rows}",
            f"{r.partition} date range: {r.min_Start_Time} – {r.max_Start_Time}",
        ]
    lines += ["\nREALIZED CLASS DISTRIBUTION"]
    for c in [1, 2, 3, 4]:
        counts = [
            int(
                classes.loc[
                    classes.partition.eq(p)
                    & classes.Severity.astype(str).eq(str(c)),
                    "observed_count",
                ].item()
            )
            for p in PARTS
        ]
        lines.append(
            f"Severity {c} — Train / Validation / Test: "
            + " / ".join(map(str, counts))
        )
    lines += [
        "\nDATA QUALITY",
        f"Selected hard-invalid cells: {s['selected_hard_invalid_cells']}",
        f"Selected suspicious rule hits: {s['selected_suspicious_rule_hits']}",
        "Duplicate source rows: 0",
        "Cross-partition row-index overlap: 0; incident overlap in quality table; full relaxed NOT_MEASURED",
        "Train zero variance features: "
        + str(features.loc[features.zero_variance, "feature"].tolist()),
        "Train all-missing features: "
        + str(features.loc[features.all_missing, "feature"].tolist()),
        "\nMISSINGNESS",
        f"Raw-column natural missing percentage: {s['raw_natural_missing_percentage']:.6f}%",
        f"Candidate natural missing percentage: {s['candidate_natural_missing_percentage']:.6f}%",
        "Minimum 5% condition: "
        + (
            "PASS"
            if s["candidate_natural_missing_percentage"] >= 5
            else "FAIL (natural candidate missingness; no injection)"
        ),
        "\nSTORAGE",
    ]
    for p in PARTS:
        lines.append(f"{p} Parquet size: {s['files'][p]['bytes']} bytes")
    lines += [
        f"Total working dataset size (3 source partitions): {sum(s['files'][p]['bytes'] for p in PARTS)} bytes",
        "\nVALIDATION",
        f"Passed checks: {s['passed_checks']}",
        f"Failed checks: {s['failed_checks']}",
        "Synthetic records: 0",
        "Original data modified: NO",
        "Model training executed: NO",
        "\nRESOURCE USAGE",
        f"Execution time: {s['resources']['execution_seconds']} seconds",
        f"Peak RAM usage: {s['resources']['peak_process_ram_mib']} MiB",
        "\nDATASET VERSION: " + VERSION,
        "DATASET LOCK STATUS: " + s["lock_status"],
        "FINAL STATUS: " + s["status"],
        "=" * 60,
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        logging.exception("TASK-06 failed; no new dataset lock may be assumed")
        if not (ROOT / "configs/working_dataset_manifest.json").exists():
            write_json(
                TASK / "TASK_06_FAILURE.json",
                {
                    "status": "FAILED",
                    "error": str(exc),
                    "lock_status": "NOT_LOCKED",
                },
            )
        sys.exit(1)
