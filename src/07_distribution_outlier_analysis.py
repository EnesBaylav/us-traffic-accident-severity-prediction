"""TASK07: sealed development partitions only; no full-source or test EDA."""

import hashlib
import importlib.util
import json
import logging
import subprocess
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from deterministic_preparation import (
    CAUSES,
    NUMERICAL,
    VERSION,
    prepare,
    provenance,
)
from outlier_methods import distribution, evaluate_iqr, finite, fit_iqr

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/interim/prepared"
TASK = ROOT / "reports/tasks"
TABLE = ROOT / "reports/tables"
NAMES = [
    "train_raw_numerical_distribution",
    "train_guarded_numerical_distribution",
    "train_iqr_summary",
    "validation_iqr_summary",
    "iqr_zero_analysis",
    "outlier_decision_summary",
    "weather_guard_summary",
    "guarded_missingness_summary",
    "presentation_iqr_summary",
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
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def table(name, value):
    frame = value if isinstance(value, pd.DataFrame) else pd.DataFrame(value)
    frame.to_csv(TABLE / (name + ".csv"), index=False, encoding="utf-8-sig")
    return frame


def literal(path):
    return "'" + str(path).replace("'", "''") + "'"


def write_parquet(frame, path):
    db = duckdb.connect()
    db.register("export_frame", frame)
    db.execute(
        f"COPY export_frame TO {literal(path.as_posix())} (FORMAT PARQUET, COMPRESSION ZSTD)"
    )
    schema = db.execute(
        f"DESCRIBE SELECT * FROM read_parquet({literal(path.as_posix())})"
    ).fetchall()
    restored = db.execute(
        f"SELECT * FROM read_parquet({literal(path.as_posix())})"
    ).df()
    restored = restored.astype(frame.dtypes.to_dict())
    pd.testing.assert_frame_equal(
        frame.reset_index(drop=True), restored, check_dtype=False
    )
    db.close()
    return dict(
        path=str(path.relative_to(ROOT)).replace("\\", "/"),
        rows=len(frame),
        columns=len(frame.columns),
        bytes=path.stat().st_size,
        sha256=sha(path),
        schema=[dict(name=r[0], type=r[1]) for r in schema],
        schema_fingerprint=hashlib.sha256(
            json.dumps([(r[0], r[1]) for r in schema]).encode()
        ).hexdigest(),
    )


def load_development(manifest, partition, access):
    if partition not in ["TRAIN", "VALIDATION"]:
        raise ValueError("TEST content analysis is forbidden in TASK07")
    path = ROOT / manifest["files"][partition]["path"]
    access.append(
        dict(
            operation="PARQUET_CONTENT_READ",
            partition=partition,
            path=str(path),
        )
    )
    with duckdb.connect() as db:
        return db.execute(
            f"SELECT * FROM read_parquet({literal(path.as_posix())}) ORDER BY raw_row_index"
        ).df()


def scope_guard(event, args):
    if event == "open" and args and isinstance(args[0], (str, bytes)):
        path = str(args[0]).lower()
        if path.endswith("us_accidents_march23.csv") or ".duckdb" in path:
            raise PermissionError(
                "TASK07 blocks all full-source CSV and disk DuckDB file access"
            )


def execute(resource):
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = read_json(ROOT / "configs/working_dataset_manifest.json")
    policy = read_json(ROOT / "configs/feature_policy.json")
    quality_policy = read_json(ROOT / "configs/data_quality_policy.json")
    read_json(ROOT / "configs/experiment_protocol.json")
    read_json(ROOT / "configs/project_config.json")
    for n in ["TASK_05_REPORT.md", "TASK_06_REPORT.md"]:
        (TASK / n).read_text(encoding="utf-8")
    for n in ["working_train_feature_quality", "working_train_describe"]:
        pd.read_csv(TABLE / (n + ".csv"))
    protected = [
        p
        for p in (ROOT / "reports").rglob("*")
        if p.is_file()
        and not p.name.startswith("TASK_07")
        and p.stem not in NAMES
        and "outliers" not in p.parts
    ]
    protected += [
        p
        for p in (ROOT / "configs").glob("*.json")
        if p.name
        not in ["outlier_policy.json", "guarded_dataset_manifest.json"]
    ]
    hashes = {str(p): sha(p) for p in protected}
    # Existing verification checks bytes/checksums of sealed files only. It never
    # reads test Parquet content through a data reader, nor accesses source CSV.
    verify = subprocess.run(
        [
            sys.executable,
            str(ROOT / "src/06_create_working_dataset.py"),
            "--verify",
        ],
        capture_output=True,
        text=True,
    )
    (OUT / "working_lock_verification.txt").write_text(
        verify.stdout + verify.stderr, encoding="utf-8"
    )
    checks = []

    def check(name, condition):
        checks.append(dict(check=name, status="PASS" if condition else "FAIL"))
        if not condition:
            raise RuntimeError("Critical validation failed: " + name)

    check(
        "WORKING_DATASET_V1 remains LOCKED; existing TASK06 checksum verifier passes",
        verify.returncode == 0
        and manifest["lock_status"] == "LOCKED"
        and manifest["dataset_version"] == "WORKING_DATASET_V1",
    )
    fixture = subprocess.run(
        [
            sys.executable,
            "-m",
            "unittest",
            "discover",
            "-s",
            str(ROOT / "tests"),
            "-p",
            "test_task07_preparation.py",
        ],
        capture_output=True,
        text=True,
        cwd=ROOT,
    )
    write_json(
        OUT / "fixture_results.json",
        dict(
            command="python -m unittest discover -s tests -p test_task07_preparation.py",
            returncode=fixture.returncode,
            output=fixture.stdout + fixture.stderr,
        ),
    )
    check(
        "Actual IQR, strict boundary equality, zero-IQR, timestamp and provenance fixtures pass",
        fixture.returncode == 0,
    )
    access = []
    data, prepared = {}, {}
    for partition, n in [("TRAIN", 150000), ("VALIDATION", 50000)]:
        logging.info(
            "Preparing %s using deterministic quality rules and timestamp guard",
            partition,
        )
        raw = load_development(manifest, partition, access)
        data[partition] = raw
        raw_digest = pd.util.hash_pandas_object(raw, index=True).to_numpy()
        result = prepare(
            raw, policy, manifest["natural_missing_tokens"], partition
        )
        prepared[partition] = result
        check(
            partition + " row count and membership preserved",
            len(result.features) == n
            and result.features.index.equals(
                pd.Index(raw.raw_row_index, name="raw_row_index")
            ),
        )
        check(
            partition + " approved 29 features only, audit index separate",
            list(result.features.columns) == policy["base_features"]
            and len(result.features.columns) == 29,
        )
        check(
            partition + " target labels unchanged in separate metadata",
            np.array_equal(
                result.metadata.Severity.to_numpy(), raw.Severity.to_numpy()
            ),
        )
        check(
            partition + " original working frame not mutated",
            np.array_equal(
                raw_digest,
                pd.util.hash_pandas_object(raw, index=True).to_numpy(),
            ),
        )
        check(
            partition
            + " missing causes exclusively reconcile to missing cells",
            result.causes.ne(0).equals(result.features.isna()),
        )
        check(
            partition + " natural missing cells retain original provenance",
            np.array_equal(
                result.causes.eq(1).to_numpy(),
                (
                    raw.set_index("raw_row_index")[
                        policy["base_features"]
                    ].isin(manifest["natural_missing_tokens"])
                    | raw.set_index("raw_row_index")[
                        policy["base_features"]
                    ].isna()
                ).to_numpy(),
            ),
        )
        blocked = result.metadata.Weather_Availability_Group.isin(
            ["AFTER_START", "UNKNOWN"]
        )
        check(
            partition + " no future or unknown weather survives",
            result.features.loc[
                blocked, policy["conditional_weather_features"]
            ]
            .isna()
            .all()
            .all(),
        )
        w = result.weather
        check(
            partition + " weather cells reconcile without double counting",
            w["weather_cells"]
            == w["already_missing_weather_cells"]
            + w["newly_masked_weather_cells"]
            + w["remaining_observed_weather_cells"],
        )
    selected_invalid_path = (
        ROOT
        / "data/interim/working_dataset/selected_invalid_numeric_cells.parquet"
    )
    with duckdb.connect() as db:
        invalid_selected = db.execute(
            f"SELECT count(*) FROM read_parquet({literal(selected_invalid_path.as_posix())})"
        ).fetchone()[0]
    converted = sum(
        int(r.causes[NUMERICAL].eq(2).to_numpy().sum())
        for r in prepared.values()
    )
    check(
        "Prepared numeric invalid conversions match zero selected TASK06 invalid cells",
        invalid_selected == 0 and converted == 0,
    )
    try:
        load_development(manifest, "TEST", access)
    except ValueError:
        test_blocked = True
    else:
        test_blocked = False
    check(
        "Test content reader explicitly denied; only TRAIN/VALIDATION content loaded",
        test_blocked
        and all(x["partition"] in ["TRAIN", "VALIDATION"] for x in access),
    )
    logging.info(
        "Fitting nine linear-quantile IQR fences on GUARDED_TRAIN_VIEW only"
    )
    train = prepared["TRAIN"]
    raw_stats = table(
        "train_raw_numerical_distribution",
        distribution(train.raw_numeric, "RAW_TRAIN_VIEW"),
    )
    guarded_stats = table(
        "train_guarded_numerical_distribution",
        distribution(train.features, "GUARDED_TRAIN_VIEW"),
    )
    thresholds = fit_iqr(train.features)
    frozen = json.dumps(thresholds, sort_keys=True)
    ti, train_flags, train_counts = evaluate_iqr(
        train.features, thresholds, "TRAIN"
    )
    vi, val_flags, val_counts = evaluate_iqr(
        prepared["VALIDATION"].features, thresholds, "VALIDATION"
    )
    table("train_iqr_summary", ti)
    table("validation_iqr_summary", vi)
    check(
        "Validation uses identical frozen TRAIN fences and never refits",
        frozen == json.dumps(thresholds, sort_keys=True)
        and ti[
            ["feature", "Q1", "Q3", "IQR", "lower_fence", "upper_fence"]
        ].equals(
            vi[["feature", "Q1", "Q3", "IQR", "lower_fence", "upper_fence"]]
        ),
    )
    check(
        "All thresholds fitted only on guarded TRAIN; nine numerical features",
        len(thresholds) == 9
        and all(v["fit_partition"] == "TRAIN" for v in thresholds.values()),
    )
    for label, iqr, flags, counts in [
        ("TRAIN", ti, train_flags, train_counts),
        ("VALIDATION", vi, val_flags, val_counts),
    ]:
        check(
            label + " IQR cell/row counts reconcile",
            int(iqr.total_outlier_count.sum())
            == counts["total_statistical_outlier_cells"]
            == int(flags.to_numpy().sum())
            and counts["unique_rows_with_outliers"]
            == int(flags.any(axis=1).sum())
            and counts["rows_with_multiple_outlier_cells"]
            == int(flags.sum(axis=1).gt(1).sum()),
        )
        check(
            label + " missing cells never flagged as IQR outliers",
            not (flags & prepared[label].features[NUMERICAL].isna())
            .any()
            .any(),
        )
    check(
        "Every zero-IQR feature explicitly identified and kept",
        ti.loc[ti.IQR.eq(0), "iqr_zero"].all()
        and ti.decision.str.startswith("KEEP").all(),
    )
    zero = []
    for feature in ["Precipitation(in)", "Visibility(mi)"]:
        s = finite(train.features[feature]).dropna()
        mode = s.mode().iloc[0] if len(s) else np.nan
        conditional = (
            s[s.gt(0)] if feature == "Precipitation(in)" else s[s.ne(mode)]
        )
        q1, median, q3 = conditional.quantile(
            [0.25, 0.5, 0.75], interpolation="linear"
        )
        conditional_iqr = q3 - q1
        lower, upper = q1 - 1.5 * conditional_iqr, q3 + 1.5 * conditional_iqr
        zero.append(
            dict(
                feature=feature,
                scope="GUARDED_TRAIN_VIEW",
                observed_count=len(s),
                zero_count=int(s.eq(0).sum()),
                zero_percentage_among_observed=float(100 * s.eq(0).mean()),
                dominant_value=float(mode),
                dominant_value_count=int(s.eq(mode).sum()),
                dominant_value_percentage=float(100 * s.eq(mode).mean()),
                classical_iqr=float(thresholds[feature]["IQR"]),
                classical_outlier_count=int(
                    ti.set_index("feature").loc[feature, "total_outlier_count"]
                ),
                conditional_scope="POSITIVE_PRECIPITATION_ONLY"
                if feature == "Precipitation(in)"
                else "NON_DOMINANT_VISIBILITY_ONLY",
                conditional_observed_count=len(conditional),
                conditional_Q1=float(q1),
                conditional_median=float(median),
                conditional_Q3=float(q3),
                conditional_IQR=float(conditional_iqr),
                conditional_lower_fence=float(lower),
                conditional_upper_fence=float(upper),
                conditional_outlier_count=int(
                    (conditional.lt(lower) | conditional.gt(upper)).sum()
                ),
                decision="Separate TRAIN diagnostic only; never replaces classical IQR or applies new invalidity/removal rule",
            )
        )
    zero = table("iqr_zero_analysis", zero)
    stages = table(
        "guarded_missingness_summary",
        [s for r in prepared.values() for s in r.stages],
    )
    weather = table(
        "weather_guard_summary", [r.weather for r in prepared.values()]
    )
    provenance_frames = [provenance(r, p) for p, r in prepared.items()]
    provenance_all = pd.concat(provenance_frames, ignore_index=True)
    check(
        "Provenance manifest has one exclusive cause per partition/row/feature",
        not provenance_all.duplicated(
            ["partition", "raw_row_index", "feature"]
        ).any()
        and set(provenance_all.cause.unique()) <= set(CAUSES.values()),
    )
    check(
        "Total provenance entries equal total guarded missing cells",
        len(provenance_all)
        == sum(
            int(r.features.isna().to_numpy().sum()) for r in prepared.values()
        ),
    )
    decision = []
    audit_flags = []
    iqr_manifest = []
    for label, result, flags, counts in [
        ("TRAIN", train, train_flags, train_counts),
        ("VALIDATION", prepared["VALIDATION"], val_flags, val_counts),
    ]:
        f = result.flags.copy()
        if len(f):
            f["guarded_value_observed"] = [
                bool(
                    pd.notna(
                        result.features.loc[int(r.raw_row_index), r.feature]
                    )
                )
                for r in f.itertuples()
            ]
            f["final_missing_cause"] = [
                CAUSES.get(
                    int(result.causes.loc[int(r.raw_row_index), r.feature]),
                    "OBSERVED",
                )
                for r in f.itertuples()
            ]
        else:
            f["guarded_value_observed"] = pd.Series(dtype=bool)
            f["final_missing_cause"] = pd.Series(dtype=str)
        audit_flags.append(f)
        suspicious = f.loc[f.category.eq("SUSPICIOUS")]
        for category, count, action in [
            (
                "HARD_INVALID",
                int(result.causes.eq(2).to_numpy().sum()),
                "CONVERT_CELL_TO_MISSING",
            ),
            (
                "SUSPICIOUS",
                len(suspicious),
                "KEEP_IF_AVAILABLE; otherwise timestamp-mask, not invalidation",
            ),
            (
                "SUSPICIOUS_OBSERVED_AFTER_GUARD",
                int(suspicious.guarded_value_observed.sum()),
                "KEEP",
            ),
            (
                "SUSPICIOUS_MASKED_BY_TIMESTAMP",
                int(
                    suspicious.final_missing_cause.eq("TIMESTAMP_MASKED").sum()
                ),
                "MASK_BY_AVAILABILITY_ONLY",
            ),
            (
                "STATISTICAL_OUTLIER",
                counts["total_statistical_outlier_cells"],
                "KEEP",
            ),
            (
                "UNIQUE_ROWS_WITH_OUTLIERS",
                counts["unique_rows_with_outliers"],
                "KEEP_ROWS",
            ),
            (
                "ROWS_WITH_MULTIPLE_OUTLIERS",
                counts["rows_with_multiple_outlier_cells"],
                "COUNT_ROWS_ONCE",
            ),
            (
                "NATURAL_MISSING",
                int(result.causes.eq(1).to_numpy().sum()),
                "PRESERVE_NATURAL_CAUSE",
            ),
            (
                "TIMESTAMP_MASKED",
                int(result.causes.eq(3).to_numpy().sum()),
                "MASK_BEFORE_LEARNED_PREPROCESSING",
            ),
            ("OUTLIER_ROWS_REMOVED", 0, "NO_REMOVAL"),
        ]:
            decision.append(
                dict(
                    partition=label,
                    category=category,
                    count=count,
                    action=action,
                )
            )
        rr, cc = np.nonzero(flags.to_numpy())
        out = pd.DataFrame(
            dict(
                raw_row_index=flags.index.to_numpy()[rr],
                partition=label,
                feature=flags.columns.to_numpy()[cc],
                category="STATISTICAL_OUTLIER",
                decision="KEEP",
            )
        )
        suspect_keys = set(zip(suspicious.raw_row_index, suspicious.feature))
        out["valid_extreme_candidate"] = [
            (r.raw_row_index, r.feature) not in suspect_keys
            for r in out.itertuples()
        ]
        out["valid_extreme_definition"] = (
            "Passes declared hard bounds and not flagged suspicious; authenticity remains unverified"
        )
        iqr_manifest.append(out)
        decision.append(
            dict(
                partition=label,
                category="VALID_EXTREME",
                count=int(out.valid_extreme_candidate.sum()),
                action="KEEP; operational candidate definition: passes declared hard bounds, not suspicious, statistical tail; not proof of authenticity",
            )
        )
    decisions = table("outlier_decision_summary", decision)
    audit_flags = pd.concat(audit_flags, ignore_index=True)
    presentation = ti[
        [
            "feature",
            "Q1",
            "Q3",
            "IQR",
            "lower_fence",
            "upper_fence",
            "total_outlier_count",
            "outlier_percentage_among_observed",
        ]
    ].rename(
        columns={
            "feature": "Feature",
            "lower_fence": "Lower Fence",
            "upper_fence": "Upper Fence",
            "total_outlier_count": "Outliers",
            "outlier_percentage_among_observed": "Outlier %",
        }
    )
    table("presentation_iqr_summary", presentation)
    files = {}
    logging.info(
        "Writing separate guarded feature, target/metadata and provenance artifacts"
    )
    for label, result in prepared.items():
        files[label] = write_parquet(
            result.features.reset_index(),
            OUT / (label.lower() + "_guarded.parquet"),
        )
        files[label + "_METADATA"] = write_parquet(
            result.metadata.reset_index(),
            OUT / (label.lower() + "_metadata.parquet"),
        )
    files["PROVENANCE"] = write_parquet(
        provenance_all, OUT / "missingness_provenance.parquet"
    )
    files["VALIDITY_FLAGS"] = write_parquet(
        audit_flags, OUT / "validity_audit_flags.parquet"
    )
    files["IQR_FLAGS"] = write_parquet(
        pd.concat(iqr_manifest, ignore_index=True),
        OUT / "statistical_outlier_flags.parquet",
    )
    check(
        "All prepared Parquet files round-trip successfully without lost cells",
        True,
    )
    check(
        "All saved checksums match prepared artifact manifests",
        all(sha(ROOT / f["path"]) == f["sha256"] for f in files.values()),
    )
    for label, f in manifest["files"].items():
        check(
            label + " original sealed Parquet bytes unchanged",
            sha(ROOT / f["path"]) == f["sha256"],
        )
    check(
        "Earlier task artifacts and existing policy configs preserved",
        all(sha(Path(p)) == h for p, h in hashes.items()),
    )
    from outlier_figures import create

    figures = create(train, prepared["VALIDATION"], ti, weather, stages)
    check(
        "All nine requested summary tables and seven scoped figures exist",
        all((TABLE / (n + ".csv")).exists() for n in NAMES)
        and len(figures) == 7
        and all(
            (ROOT / "reports/figures/outliers" / f).exists() for f in figures
        ),
    )
    policy_out = dict(
        version="TASK07_OUTLIER_V1",
        fit_partition="TRAIN",
        fit_view="GUARDED_TRAIN_VIEW",
        quantile_interpolation="linear",
        multiplier=1.5,
        definition="x < lower_fence OR x > upper_fence; equality and missing values excluded",
        thresholds=thresholds,
        validation="Apply frozen TRAIN thresholds; no refit",
        test="No test content accessed or prepared in TASK07",
        zero_iqr="Flag observed deviations from Q1=Q3 diagnostically; retain values and rows",
        statistical_outlier_action="KEEP",
        suspicious_action="KEEP unless independently blocked by timestamp guard",
        physical_invalid_action="Convert only established TASK05 hard-invalid cells to missing",
        valid_extreme_definition="Operational candidate: passes declared hard bounds, not suspicious, falls outside TRAIN IQR; genuine measurement not established",
        prohibited=[
            "winsorization",
            "clipping",
            "outlier row removal",
            "target changes",
            "new distribution-derived hard-invalid bounds",
        ],
        future_option="Evaluate RobustScaler later with train/fold-train fit; not applied here",
        missingness_priority=[
            "NATURAL_MISSING",
            "INVALID_TO_MISSING",
            "TIMESTAMP_MASKED",
        ],
        injected_missing=False,
    )
    write_json(ROOT / "configs/outlier_policy.json", policy_out)
    guarded_manifest = dict(
        version="GUARDED_DEVELOPMENT_V1",
        source_dataset_version="WORKING_DATASET_V1",
        source_manifest_path="configs/working_dataset_manifest.json",
        source_manifest_sha256=hashes[
            str(ROOT / "configs/working_dataset_manifest.json")
        ],
        source_partition_checksums={
            p: manifest["files"][p]["sha256"] for p in ["TRAIN", "VALIDATION"]
        },
        preparation_module="src/deterministic_preparation.py",
        preparation_version=VERSION,
        quality_policy_version=quality_policy["version"],
        feature_policy_version=policy["version"],
        feature_columns=policy["base_features"],
        feature_count=29,
        index_metadata="raw_row_index (not a feature)",
        target_metadata="Separate train_metadata/validation_metadata; Severity preserved as original string",
        files=files,
        missing_tokens=manifest["natural_missing_tokens"],
        missingness_codes=CAUSES,
        stages=stages.to_dict("records"),
        weather_guard=weather.to_dict("records"),
        numeric_types="float64",
        boolean_types="nullable Boolean, no numeric label encoding",
        categorical_types="nullable strings; no learned encoder",
        timestamp_semantics=policy["weather_guard"]["timestamp_convention"],
        publication_access_times="UNVERIFIED",
        future_unknown_weather="All nine features masked before any fit or learned transformation",
        test_prepared=False,
        engineered_35_missingness="PENDING",
        rows_removed=0,
        fit_parameters="None in deterministic preparation",
        no_imputation=True,
        no_scaling=True,
        no_learned_encoding=True,
        no_synthetic_data=True,
    )
    write_json(
        ROOT / "configs/guarded_dataset_manifest.json", guarded_manifest
    )
    write_json(
        OUT / "input_access_log.json",
        dict(
            operations=access,
            test="Checksum verification only; never loaded through content reader",
            full_source_csv_reads=0,
            disk_duckdb_database_connections=0,
            process_scope_guard="Python audit hook forbids full-source CSV and disk DuckDB opens; content reader permits only development partitions",
        ),
    )
    summary = dict(
        task="TASK-07",
        status="COMPLETE_WITH_WARNINGS",
        dataset_version="WORKING_DATASET_V1",
        dataset_lock_verified=True,
        train_rows=150000,
        validation_rows=50000,
        base_candidate_features=29,
        train_outliers=train_counts,
        validation_outliers=val_counts,
        iqr_zero_features=ti.loc[ti.iqr_zero, "feature"].tolist(),
        highest_outlier_ratio_feature=ti.sort_values(
            "outlier_percentage_among_observed", ascending=False
        )
        .iloc[0]
        .feature,
        hard_invalid_converted_cells=converted,
        suspicious_values_observed_after_guard=int(
            decisions.loc[
                decisions.category.eq("SUSPICIOUS_OBSERVED_AFTER_GUARD"),
                "count",
            ].sum()
        ),
        suspicious_wind_audit=audit_flags.loc[
            audit_flags.feature.eq("Wind_Speed(mph)")
            & audit_flags.category.eq("SUSPICIOUS")
        ].to_dict("records"),
        weather_guard=weather.to_dict("records"),
        missingness=stages.to_dict("records"),
        validation=checks,
        passed_checks=len(checks),
        failed_checks=0,
        files=files,
        generated_tables=NAMES,
        generated_figures=figures,
        resources=resource.result(),
        full_raw_dataset_accessed=False,
        test_content_analyzed=False,
        test_dataset_modified=False,
        academic_missingness_status="Guarded-input missingness only; natural/systematic injection compliance NOT_AUTOMATICALLY_ESTABLISHED",
        limitations=[
            "Recorded weather timestamp is not a verified publication/access time.",
            "IQR flags statistical rarity, not physical invalidity; zero-IQR fences can flag many valid values.",
            "No full-population or test analysis; fences describe TRAIN only.",
            "29-feature guarded missingness does not establish academic natural/injection compliance; engineered 35-feature view PENDING.",
            "Prepared development features are not imputed or encoded/scaled; temporal features and model fitting remain future tasks.",
        ],
    )
    write_json(TASK / "TASK_07_SUMMARY.json", summary)
    report(
        summary,
        ti,
        vi,
        raw_stats,
        guarded_stats,
        zero,
        decisions,
        presentation,
    )
    terminal = terminal_summary(summary, stages, weather)
    (TASK / "TASK_07_TERMINAL.txt").write_text(terminal, encoding="utf-8")
    print(terminal)
    logging.info("TASK07 complete; no TASK08 processing executed")


def report(
    s,
    train_iqr,
    val_iqr,
    raw_stats,
    guarded_stats,
    zero,
    decisions,
    presentation,
):
    def text(d):
        return "~~~text\n" + d.to_string(index=False) + "\n~~~"

    defense = """**Why did you not delete the outliers?**

English: IQR flags distribution tails, not measurement errors. We converted only predeclared hard-invalid cells to missing, applied the weather availability guard, and retained statistical outliers. Zero-inflated precipitation and concentrated visibility can have IQR zero, so automatic deletion would remove many plausible conditions. Coordinate tails can represent valid geography. Robust scaling can be evaluated later using training data only.

Türkçe: IQR, ölçüm hatasını değil dağılımın uçlarını işaretler. Yalnızca önceden belirlenmiş kesin geçersiz hücreleri eksik değere dönüştürdük ve hava verisine zaman erişilebilirliği kuralını uyguladık. İstatistiksel aykırıları koruduk. Yağışın sıfırda, görüş mesafesinin baskın değerde yoğunlaşması IQR değerini sıfıra indirebilir; otomatik silme gerçek koşulları kaybettirebilir. Koordinat uçları geçerli coğrafi bölgeleri gösterebilir. RobustScaler daha sonra yalnızca eğitim verisinde öğrenilerek değerlendirilebilir.
"""
    sections = [
        (
            "Executive Summary",
            f"{s['status']}. {s['passed_checks']} checks PASS; 0 FAIL. No rows removed. TRAIN/VALIDATION guarded feature files created, original lock unchanged.\n\n"
            + text(presentation),
        ),
        (
            "Working Dataset Scope",
            "Only WORKING_DATASET_V1 TRAIN 150,000 and VALIDATION 50,000 contents used. Test bytes accessed only for permitted SHA-256 verification. Full raw CSV and full disk DuckDB never opened. No resampling. Approved 29 base features; six cyclical components remain TASK-11. Audit index is a Parquet linkage field, excluded from model feature columns.",
        ),
        (
            "Deterministic Data Preparation",
            "Stateless src/deterministic_preparation.py selects approved fields, recognizes unchanged natural missing tokens while converting numeric float64/nullable Boolean/string types, converts only approved hard-invalid cells and applies the timestamp guard. Numeric parse failures are INVALID_TO_MISSING/PARSING_ERROR, never NATURAL_MISSING. State/timezone vocabulary issues remain REVIEW, without category merging. Target and timestamps/Source are separate metadata; no learned encoding. Separate statistical audit flags may overlap, but missingness causes are exclusive.",
        ),
        (
            "Weather Timestamp Guard",
            text(pd.DataFrame(s["weather_guard"]))
            + "\n\nBEFORE_START/AT_START preserve observed cells; AFTER_START/UNKNOWN mask all nine weather fields. Already-missing cells retain their natural/invalid cause. Pandas format=mixed, errors=coerce follows TASK05 recorded timestamp semantics, without timezone conversion. Publication and access times remain unverified. Weather-group and timestamps are audit-only.",
        ),
        (
            "Numerical Data Distribution",
            text(raw_stats)
            + "\n\n"
            + text(guarded_stats)
            + "\n\nRAW numeric observations mean finite parsable values, before physical rules/guard. Guarded results include validity and availability filtering. Missing values are excluded from moments/quantiles. Sample std ddof=1; pandas sample skew and Fisher excess kurtosis. No categorical or Boolean numerical IQR.",
        ),
        (
            "IQR Methodology and Results",
            'Q1 = pandas quantile(.25, interpolation="linear"); Q3 = quantile(.75). IQR = Q3-Q1. Fences = Q1-1.5×IQR and Q3+1.5×IQR. Strict < or > only; equality/missing values are not outliers. All thresholds fit once on GUARDED_TRAIN_VIEW. Validation applies those exact frozen thresholds. Each feature has its own IQR.\n\n'
            + text(train_iqr)
            + "\n\n"
            + text(val_iqr)
            + "\n\n"
            + text(
                pd.DataFrame([s["train_outliers"], s["validation_outliers"]])
            ),
        ),
        (
            "Zero-IQR and Zero-Inflated Features",
            text(zero)
            + "\n\nConditional positive precipitation/non-dominant visibility diagnostics are TRAIN-only and never replace classical IQR. When Q1=Q3, all observed deviations from that center can be flagged. Zero precipitation is not missing precipitation. Visibility values different from its dominant value are not automatically errors.",
        ),
        (
            "Outlier Retention Justification",
            text(decisions)
            + "\n\n"
            + defense
            + "\n\nWind audit:\n\n"
            + text(pd.DataFrame(s["suspicious_wind_audit"]))
            + "\n\nIf suspicious wind is masked, the reason is unavailable timing, not a new physical-invalidity decision. VALID_EXTREME is an operational candidate flag: passes declared hard bounds, not suspicious, statistically extreme; authenticity is not verified.",
        ),
        (
            "Missingness After Quality Preparation",
            text(pd.DataFrame(s["missingness"]))
            + "\n\nExclusive causes: NATURAL_MISSING → INVALID_TO_MISSING → TIMESTAMP_MASKED. No injection. Count unique row/feature keys once. A guarded rate above 5% is guarded-input missingness, not automatic evidence that a natural/systematic injection academic condition is met. 35 engineered feature missingness remains PENDING.",
        ),
        (
            "Presentation Materials",
            text(presentation)
            + "\n\n"
            + defense
            + "\n\n"
            + "\n".join(
                "- reports/figures/outliers/" + f
                for f in s["generated_figures"]
            )
            + "\n\nFigures are scoped English 300 DPI PNG. Full-range boxplots retain fliers; displayed histogram bins do not remove source observations.",
        ),
        (
            "Validation Results",
            text(pd.DataFrame(s["validation"]))
            + "\n\nDeterministic fixture outputs: data/interim/prepared/fixture_results.json. Fixtures are not synthetic model-training data. Original sealed file checksums remain unchanged.",
        ),
        (
            "Computational Resource Usage",
            "~~~json\n"
            + json.dumps(s["resources"], indent=2)
            + "\n~~~\n\nMeasurements cover the current analysis process through artifact generation, not child verification/test process peaks. Full-source passes: 0. Original test is not loaded into a dataframe.",
        ),
        (
            "Limitations and Risks",
            "\n".join("- " + v for v in s["limitations"])
            + "\n\nPrepared file checksums and schemas: configs/guarded_dataset_manifest.json. Frozen threshold policy: configs/outlier_policy.json. Detailed provenance and quality/IQR flags: data/interim/prepared/. No test prepared file is created.",
        ),
        (
            "Final Task Status",
            s["status"]
            + f"\n\n{s['passed_checks']} PASS, 0 FAIL. No clipping, winsorization, row exclusion, target modification, artificial missingness, imputation, scaling, learned encoding, synthetic generation or model training. TASK08 not started.",
        ),
    ]
    (TASK / "TASK_07_REPORT.md").write_text(
        "# TASK-07 — Data Distribution & Outlier Analysis (IQR)\n\n"
        + "\n\n".join(
            f"## {i}. {h}\n\n{b}" for i, (h, b) in enumerate(sections, 1)
        )
        + "\n",
        encoding="utf-8",
    )


def terminal_summary(s, stages, weather):
    rates = stages.set_index(["partition", "stage"]).missing_percentage
    w = weather.set_index("partition")
    train = s["train_outliers"]
    lines = [
        "=" * 60,
        "TASK-07 — DISTRIBUTION & OUTLIER ANALYSIS",
        "=" * 60,
        "Dataset version: " + s["dataset_version"],
        "Dataset lock verified: YES",
        "Train rows: 150000",
        "Validation rows: 50000",
        "Base candidate features: 29",
        "Full raw dataset accessed: NO",
        "\nWEATHER TIMESTAMP GUARD",
        f"Train before/at start: {w.loc['TRAIN', 'before_start_records'] + w.loc['TRAIN', 'at_start_records']}",
        f"Train after start: {w.loc['TRAIN', 'after_start_records']}",
        f"Train unknown: {w.loc['TRAIN', 'unknown_records']}",
        f"Train newly masked cells: {w.loc['TRAIN', 'newly_masked_weather_cells']}",
        f"Validation newly masked cells: {w.loc['VALIDATION', 'newly_masked_weather_cells']}",
        "\nMISSINGNESS",
        f"Train natural missing percentage: {rates.loc['TRAIN', 'RAW_29_NATURAL']:.6f}%",
        f"Train after validity percentage: {rates.loc['TRAIN', 'AFTER_VALIDITY']:.6f}%",
        f"Train after guard percentage: {rates.loc['TRAIN', 'AFTER_TIMESTAMP_GUARD']:.6f}%",
        f"Validation after guard percentage: {rates.loc['VALIDATION', 'AFTER_TIMESTAMP_GUARD']:.6f}%",
        "Academic missingness status: " + s["academic_missingness_status"],
        "\nIQR ANALYSIS",
        "Numerical features analyzed: 9",
        "IQR zero features: " + str(s["iqr_zero_features"]),
        "Highest outlier ratio feature: " + s["highest_outlier_ratio_feature"],
        f"Total outlier cells: {train['total_statistical_outlier_cells']}",
        f"Unique rows with outliers: {train['unique_rows_with_outliers']}",
        "Removed outlier rows: 0",
        "\nPREPARATION",
        f"Hard-invalid converted cells: {s['hard_invalid_converted_cells']}",
        f"Suspicious values retained (observed after guard): {s['suspicious_values_observed_after_guard']}",
        "Prepared train rows: 150000",
        "Prepared validation rows: 50000",
        "Test content analyzed: NO",
        "Test dataset modified: NO",
        "\nVALIDATION",
        f"Passed checks: {s['passed_checks']}",
        f"Failed checks: {s['failed_checks']}",
        "\nARTIFACTS",
        f"Generated tables: {len(s['generated_tables'])}",
        f"Generated figures: {len(s['generated_figures'])}",
        "Prepared dataset files: 2 feature files + 2 metadata + provenance/flags",
        "\nRESOURCE USAGE",
        f"Execution time: {s['resources']['execution_seconds']} seconds",
        f"Peak RAM usage: {s['resources']['peak_process_ram_mib']} MiB",
        "\nFINAL STATUS: " + s["status"],
        "=" * 60,
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    sys.addaudithook(scope_guard)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(TASK / "TASK_07_RUN.log", encoding="utf-8"),
        ],
    )
    spec = importlib.util.spec_from_file_location(
        "resources", ROOT / "src/01_validate_raw_dataset.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    try:
        with module.ResourceMonitor() as resource:
            execute(resource)
    except Exception as exc:
        logging.exception("TASK07 failed")
        write_json(
            TASK / "TASK_07_FAILURE.json",
            dict(status="FAILED", error=str(exc)),
        )
        raise
