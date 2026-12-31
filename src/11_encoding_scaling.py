"""TASK11: frozen imputer reuse, TRAIN-only encoding/scaling, temporal features."""

import os

for _key in [
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
]:
    os.environ[_key] = "2"

import gc
import inspect
import json
import logging
import platform
import subprocess
import sys
import time
from pathlib import Path

import duckdb
import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy import sparse
from sklearn.preprocessing import OneHotEncoder
from threadpoolctl import threadpool_limits

import feature_engineering_io as io
from deterministic_preparation import NUMERICAL
from feature_transformers import (
    BOOLEAN,
    CATEGORICAL,
    TEMPORAL,
    WEATHER,
    FeatureRepresentation,
    IndependentNoWeatherImputer,
    binary,
    temporal_features,
)
from imputation_components import batched_transform, check_completion

TABLES = [
    "temporal_feature_summary",
    "engineered_missingness_compliance",
    "categorical_vocabulary_summary",
    "category_normalization_audit",
    "encoding_feature_mapping",
    "unknown_category_summary",
    "scaling_statistics",
    "scaling_comparison",
    "zero_iqr_scaling_policy",
    "wind_scaling_sensitivity",
    "model_representation_summary",
    "presentation_preprocessing_examples",
]
CONFIGS = [
    "encoding_policy",
    "scaling_policy",
    "model_representation_manifest",
    "engineered_feature_manifest",
    "synthetic_input_schema",
]
VERSIONS = dict(
    python=platform.python_version(),
    sklearn=sklearn.__version__,
    numpy=np.__version__,
    pandas=pd.__version__,
    scipy=scipy.__version__,
    joblib=joblib.__version__,
)


def cause_counts(record, partition=None):
    io.guard(record["path"])
    with duckdb.connect() as c:
        sql = "SELECT cause, count(*) n FROM read_parquet(?)"
        args = [str(io.ROOT / record["path"])]
        if partition:
            sql += " WHERE partition=?"
            args.append(partition)
        rows = c.execute(sql + " GROUP BY cause", args).fetchall()
    return {name: int(n) for name, n in rows}


def numerical_stats(a):
    a = np.asarray(a, dtype=float)
    q = np.quantile(a, [0.25, 0.5, 0.75])
    return dict(
        mean=float(a.mean()),
        STD_population=float(a.std(ddof=0)),
        median=float(q[1]),
        Q1=float(q[0]),
        Q3=float(q[2]),
        IQR=float(q[2] - q[0]),
    )


def matrix_stats(matrix):
    if sparse.issparse(matrix):
        nnz = matrix.nnz
        memory = (
            matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes
        )
        fmt = "CSR_SPARSE"
    else:
        nnz = int(np.count_nonzero(matrix))
        memory = matrix.nbytes
        fmt = "DENSE"
    return dict(
        rows=matrix.shape[0],
        output_features=matrix.shape[1],
        matrix_shape=str(matrix.shape),
        dtype=str(matrix.dtype),
        format=fmt,
        nonzero_values=int(nnz),
        density=nnz / (matrix.shape[0] * matrix.shape[1]),
        measured_matrix_buffer_bytes=int(memory),
        memory_scope="Actual array/CSR buffers; excludes Python object overhead",
    )


def vocabulary(train, validation):
    vocab = []
    frequencies = {}
    normalization = []
    for c in CATEGORICAL:
        counts = train[c].dropna().value_counts()
        ties = counts.index[counts.eq(counts.max())]
        mode = sorted(ties.tolist())[0]
        rare = counts[counts < 10]
        vocab.append(
            dict(
                feature=c,
                observed_train_cardinality=len(counts),
                train_missing=int(train[c].isna().sum()),
                mode=mode,
                mode_count=int(counts[mode]),
                rare_threshold="count < 10",
                rare_category_count=len(rare),
                rare_rows=int(rare.sum()),
                policy="LITERAL_UNCHANGED",
            )
        )
        frequencies[c] = {str(k): int(v) for k, v in counts.items()}
        groups = {}
        for label, n in counts.items():
            groups.setdefault(str(label).strip().casefold(), []).append(
                (str(label), int(n))
            )
        variants = 0
        for canonical, members in groups.items():
            if len(members) > 1 or any(v != v.strip() for v, _ in members):
                variants += 1
                normalization.append(
                    dict(
                        feature=c,
                        canonical_candidate=canonical,
                        literal_variants=json.dumps(members),
                        collision_category_count=len(members),
                        rows=sum(n for _, n in members),
                        transformation="strip + casefold (diagnostic only)",
                        status="NOT_APPLIED",
                        risk="Different literal categories would collide; semantic equivalence unverified",
                    )
                )
        if not variants:
            normalization.append(
                dict(
                    feature=c,
                    canonical_candidate="NONE",
                    literal_variants="[]",
                    collision_category_count=0,
                    rows=0,
                    transformation="strip + casefold (diagnostic only)",
                    status="NOT_APPLIED",
                    risk="No TRAIN variants detected; no semantic synonym mapping",
                )
            )
    io.dump(io.OUT / "train_category_frequencies.json", frequencies)
    return (
        io.table(TABLES[2], vocab),
        io.table(TABLES[3], normalization),
        frequencies,
    )


def execute(resource):
    start = time.perf_counter()
    io.OUT.mkdir(parents=True, exist_ok=True)
    checks = []

    def check(name, value):
        checks.append(
            dict(check=name, status="PASS" if bool(value) else "FAIL")
        )
        if not value:
            raise RuntimeError("Critical validation failed: " + name)

    frozen = [
        p
        for p in (io.ROOT / "reports").rglob("*")
        if p.is_file()
        and not p.name.startswith("TASK_11")
        and p.stem not in TABLES
        and "encoding_scaling" not in p.parts
    ]
    frozen += [
        p
        for p in (io.ROOT / "configs").glob("*.json")
        if p.stem not in CONFIGS
    ]
    prior_hashes = {str(p): io.sha(p) for p in frozen}
    data_stats = {
        str(p): (p.stat().st_size, p.stat().st_mtime_ns)
        for p in (io.ROOT / "data/interim").rglob("*")
        if p.is_file() and not p.is_relative_to(io.OUT)
    }
    manifests = {
        n: io.load_json(io.ROOT / "configs" / (n + ".json"))
        for n in [
            "working_dataset_manifest",
            "guarded_dataset_manifest",
            "injection_experiment_manifest",
            "imputation_results_manifest",
            "imputation_strategy_recommendation",
            "feature_policy",
            "experiment_protocol",
            "outlier_policy",
        ]
    }
    working = manifests["working_dataset_manifest"]
    guarded = manifests["guarded_dataset_manifest"]
    academic = manifests["injection_experiment_manifest"]
    results = manifests["imputation_results_manifest"]
    policy = manifests["feature_policy"]
    base = policy["base_features"]
    (io.TASK / "TASK_10_REPORT.md").read_text(encoding="utf-8")
    check(
        "Locked WORKING_DATASET_V1 and TASK10 READY_FOR_TASK11",
        working["lock_status"] == "LOCKED"
        and results["status"] == "READY_FOR_TASK11",
    )
    check(
        "Installed OneHotEncoder supports sparse_output and unknown handling",
        {"sparse_output", "handle_unknown", "drop"}
        <= set(inspect.signature(OneHotEncoder).parameters),
    )
    records = [
        academic["files"]["TRAIN_FEATURES"],
        academic["files"]["PROVENANCE"],
        academic["files"]["MASK"],
        guarded["files"]["VALIDATION"],
        guarded["files"]["TRAIN_METADATA"],
        guarded["files"]["VALIDATION_METADATA"],
        guarded["files"]["PROVENANCE"],
    ]
    check(
        "Prepared input, metadata, provenance and injection mask checksums verified without truth",
        all(io.sha(io.ROOT / r["path"]) == r["sha256"] for r in records),
    )
    source = io.read(
        io.ROOT / academic["files"]["TRAIN_FEATURES"]["path"]
    ).set_index("raw_row_index")[base]
    val = io.read(io.ROOT / guarded["files"]["VALIDATION"]["path"]).set_index(
        "raw_row_index"
    )[base]
    check(
        "TRAIN/VALIDATION sizes, disjoint unique memberships and exact 29-column order",
        len(source) == 150000
        and len(val) == 50000
        and source.index.is_unique
        and val.index.is_unique
        and not source.index.isin(val.index).any()
        and list(source) == list(val) == base,
    )
    timestamps = {}
    temporal = {}
    components = {}
    tsrows = []
    for partition, frame in [("TRAIN", source), ("VALIDATION", val)]:
        metadata = io.read(
            io.ROOT / guarded["files"][partition + "_METADATA"]["path"],
            "raw_row_index, Start_Time",
        ).set_index("raw_row_index")
        check(
            partition + " metadata links one-to-one with unchanged membership",
            metadata.index.is_unique
            and set(metadata.index) == set(frame.index),
        )
        timestamps[partition] = metadata.reindex(frame.index).Start_Time
        temporal[partition], components[partition] = temporal_features(
            timestamps[partition]
        )
        t = temporal[partition]
        check(
            partition
            + " temporal missingness measured zero, finite and [-1,1]",
            t.notna().all().all()
            and np.isfinite(t.to_numpy()).all()
            and t.abs().le(1 + 1e-14).all().all(),
        )
        check(
            partition
            + " cyclical unit circles and identical timestamp invariance",
            all(
                np.allclose(
                    t.iloc[:, i] ** 2 + t.iloc[:, i + 1] ** 2, 1, atol=1e-12
                )
                for i in [0, 2, 4]
            )
            and t.groupby(timestamps[partition], dropna=False)
            .nunique()
            .le(1)
            .all()
            .all(),
        )
        for feature in TEMPORAL:
            tsrows.append(
                dict(
                    partition=partition,
                    feature=feature,
                    rows=len(t),
                    missing=int(t[feature].isna().sum()),
                    minimum=float(t[feature].min()),
                    maximum=float(t[feature].max()),
                    mean=float(t[feature].mean()),
                    recorded_timestamp_semantics="No timezone conversion; integer hour, Monday=0, month-1",
                )
            )
    io.table(TABLES[0], tsrows)
    membership = {}
    for partition, frame in [("TRAIN", source), ("VALIDATION", val)]:
        membership[partition] = previous_write(
            frame.index.to_frame(index=False),
            io.OUT / (partition.lower() + "_membership.parquet"),
        )
    causes = {
        "TRAIN": cause_counts(academic["files"]["PROVENANCE"]),
        "VALIDATION": cause_counts(
            guarded["files"]["PROVENANCE"], "VALIDATION"
        ),
    }
    compliance = []
    for p, frame in [("TRAIN", source), ("VALIDATION", val)]:
        n = len(frame)
        c = causes[p]
        check(
            p + " pre-imputation null count equals disjoint provenance causes",
            int(frame.isna().sum().sum()) == sum(c.values()),
        )
        compliance.append(
            dict(
                scope=p + "_35_PRE_IMPUTATION_MEASURED",
                rows=n,
                features=35,
                denominator=n * 35,
                natural=c.get("NATURAL_MISSING", 0),
                invalid=c.get("INVALID_TO_MISSING", 0),
                timestamp_masked=c.get("TIMESTAMP_MASKED", 0),
                injected=c.get("INJECTED_MISSING", 0),
                temporal_missing=int(temporal[p].isna().sum().sum()),
                all_cause_missing=sum(c.values()),
                all_cause_missing_percentage=100 * sum(c.values()) / (n * 35),
                natural_plus_injected_percentage=100
                * (c.get("NATURAL_MISSING", 0) + c.get("INJECTED_MISSING", 0))
                / (n * 35),
                status="MEASURED_DEVELOPMENT_VIEW",
            )
        )
    dev = {
        k: sum(r[k] for r in compliance)
        for k in [
            "rows",
            "denominator",
            "natural",
            "invalid",
            "timestamp_masked",
            "injected",
            "temporal_missing",
            "all_cause_missing",
        ]
    }
    compliance.append(
        dict(
            scope="TRAIN_VALIDATION_35_PRE_IMPUTATION_MEASURED",
            features=35,
            **dev,
            all_cause_missing_percentage=100
            * dev["all_cause_missing"]
            / dev["denominator"],
            natural_plus_injected_percentage=100
            * (dev["natural"] + dev["injected"])
            / dev["denominator"],
            status="MEASURED_DEVELOPMENT_ONLY",
        )
    )
    compliance += [
        dict(
            scope="WHOLE_WORKING_29_PRE_ENGINEERING_PRIOR_AGGREGATE",
            rows=250000,
            features=29,
            denominator=7250000,
            natural=237954,
            injected=124546,
            natural_plus_injected_percentage=5.0,
            status="PASS_PRESERVED",
        ),
        dict(
            scope="WHOLE_WORKING_35_CONDITIONAL_TEST_TEMPORAL_UNMEASURED",
            rows=250000,
            features=35,
            denominator=8750000,
            natural=237954,
            injected=124546,
            natural_plus_injected_percentage=100 * 362500 / 8750000,
            status="CONDITIONAL_4.142857_PERCENT_BELOW_5; WHOLE35_COMPLIANCE_PENDING",
        ),
    ]
    compliance = io.table(TABLES[1], compliance).fillna("NOT_MEASURED")
    check(
        "29-feature PASS preserved; 35-feature whole-working result explicitly conditional, no TEST read",
        academic["natural_plus_injected_cells"] == 362500
        and academic["denominator_cells"] == 7250000
        and int(
            temporal["TRAIN"].isna().sum().sum()
            + temporal["VALIDATION"].isna().sum().sum()
        )
        == 0,
    )
    vocab, norm, frequencies = vocabulary(source, val)
    fixtures = subprocess.run(
        [
            sys.executable,
            "-m",
            "unittest",
            "discover",
            "-s",
            "tests",
            "-p",
            "test_task11_features.py",
        ],
        cwd=io.ROOT,
        capture_output=True,
        text=True,
    )
    (io.OUT / "fixture_results.txt").write_text(
        fixtures.stdout + fixtures.stderr, encoding="utf-8"
    )
    check(
        "Six behavioral fixtures: time, unknown IDs, Boolean, zero-IQR, constants, isolation",
        fixtures.returncode == 0,
    )
    nwbase = [c for c in base if c not in WEATHER]
    check(
        "Primary 35 / No-Weather 26 feature sets match TASK04 policy",
        base + TEMPORAL == policy["feature_sets"]["FEATURE_SET_A"]["features"]
        and nwbase + TEMPORAL
        == policy["feature_sets"]["FEATURE_SET_B"]["features"]
        and len(base + TEMPORAL) == 35
        and len(nwbase + TEMPORAL) == 26,
    )
    forbidden = set(
        policy["prohibited_direct_inputs"]
        + policy["additional_prohibited_inputs"]
        + ["raw_row_index"]
    )
    check(
        "No target, absolute time, year, provenance, audit or leakage columns in model features",
        not set(base + TEMPORAL) & forbidden,
    )
    branches = {"PRIMARY": {}, "NO_WEATHER": {}}
    scalers = {}
    mappings = []
    unknown = []
    stats = []
    comparisons = []
    fallback = []
    wind = []
    matrices = []
    examples = []
    plot_samples = {}
    lineage = {}
    timings = {}
    imputation_validity = []
    ref_vocabulary = None
    nwimputer = IndependentNoWeatherImputer().fit(source[nwbase])
    check(
        "Independent No-Weather fit sees only 20 non-weather columns",
        len(nwimputer.columns_) == 20
        and not set(nwimputer.columns_) & set(WEATHER),
    )
    nwrecord = io.save(
        "NO_WEATHER_independent_imputer",
        nwimputer,
        dict(
            fit_scope="NON_WEATHER_ACADEMIC_TRAIN_ONLY",
            fit_rows=len(source),
            feature_order=nwbase,
            fit_membership=membership["TRAIN"],
            library_versions=VERSIONS,
            numeric_missing_before=source[
                [c for c in NUMERICAL if c in nwbase]
            ]
            .isna()
            .sum()
            .to_dict(),
            source_manifest_sha256=io.sha(
                io.ROOT / "configs/injection_experiment_manifest.json"
            ),
            weather_dependency=False,
        ),
    )
    for feature_set, method in [
        ("PRIMARY", "MVI-B0"),
        ("PRIMARY", "MVI-A1"),
        ("NO_WEATHER", "SHARED_INDEPENDENT"),
    ]:
        logging.info(
            "Preparing %s / %s; no classifier training", feature_set, method
        )
        cols = base if feature_set == "PRIMARY" else nwbase
        tick = time.perf_counter()
        if feature_set == "PRIMARY":
            record = results["methods"][method]["academic_train"]
            check(
                method
                + " frozen imputer scope, feature order, versions and source identity verified",
                record["fit_scope"] == "ACADEMIC_TRAIN_ONLY"
                and record["parameters"]["fit_rows"] == 150000
                and record["parameters"]["feature_columns"] == base
                and all(
                    record["library_versions"][k] == VERSIONS[k]
                    for k in record["library_versions"]
                )
                and record["source_manifest_sha256"]
                == io.sha(
                    io.ROOT / "configs/injection_experiment_manifest.json"
                ),
            )
            fitmember = record["fit_membership"]
            check(
                method
                + " frozen imputer membership checksum and order match academic TRAIN",
                io.sha(io.ROOT / fitmember["path"]) == fitmember["sha256"]
                and np.array_equal(
                    io.read(
                        io.ROOT / fitmember["path"]
                    ).raw_row_index.to_numpy(),
                    source.index.to_numpy(),
                ),
            )
            imputer = io.verified_load(record)
            check(
                method + " loaded imputer parameters match frozen record",
                previous_clean(imputer.parameters()) == record["parameters"],
            )
            train = batched_transform(imputer, source)
            valid = batched_transform(imputer, val)
            for p, before, after in [
                ("TRAIN", source, train),
                ("VALIDATION", val, valid),
            ]:
                audit = check_completion(before, after, imputer)
                imputation_validity.append(
                    dict(method_id=method, partition=p, **audit)
                )
                check(
                    method
                    + " "
                    + p
                    + " frozen transform preserves observed cells and valid completed values",
                    all(
                        audit[k] == 0
                        for k in [
                            "observed_values_modified",
                            "invalid_imputed_numeric_cells",
                            "nonfinite_imputed_numeric_cells",
                            "invalid_imputed_categories",
                            "fractional_boolean_predictions",
                            "remaining_missing_cells",
                        ]
                    ),
                )
        else:
            record = nwrecord
            imputer = nwimputer
            train = imputer.transform(source[nwbase])
            valid = imputer.transform(val[nwbase])
            altered = val.iloc[:64].copy()
            altered[WEATHER] = np.nan
            check(
                "No-Weather actual-data transform invariant to all weather cells being altered",
                train[cols].notna().all().all()
                and imputer.transform(altered).equals(valid.iloc[:64]),
            )
        timings[feature_set + "_" + method + "_imputer_transform_seconds"] = (
            time.perf_counter() - tick
        )
        check(
            feature_set + " " + method + " Boolean 0/1; rare flags retained",
            binary(train[BOOLEAN]).isin([0, 1]).all().all()
            and binary(valid[BOOLEAN]).isin([0, 1]).all().all()
            and all(
                c in cols for c in ["Bump", "Roundabout", "Traffic_Calming"]
            ),
        )
        tick = time.perf_counter()
        transform = FeatureRepresentation(cols).fit(train, temporal["TRAIN"])
        timings[
            feature_set + "_" + method + "_encoder_scalers_fit_seconds"
        ] = time.perf_counter() - tick
        catpolicy = {
            c: arr.tolist()
            for c, arr in zip(
                transform.categorical_, transform.encoder_.categories_
            )
        }
        if feature_set == "PRIMARY":
            if ref_vocabulary is None:
                ref_vocabulary = catpolicy
            else:
                check(
                    "B0/A1 exact same categorical vocabulary and transformed column ordering",
                    catpolicy == ref_vocabulary,
                )
        shared_meta = dict(
            fit_scope="ACADEMIC_TRAIN_ONLY",
            fit_rows=150000,
            fit_membership=membership["TRAIN"],
            feature_order=cols + TEMPORAL,
            library_versions=VERSIONS,
            feature_set=feature_set,
            method_id=method,
            temporal_cv="Refit every learned transformer on each fold-train; never reuse full-TRAIN fits",
            trusted_local_artifact_only=True,
        )
        trrecord = io.save(
            feature_set + "_" + method + "_representation",
            transform,
            shared_meta,
        )
        standardrecord = io.save(
            feature_set + "_" + method + "_standard_scaler",
            transform.standard_,
            dict(
                **shared_meta,
                numerical_feature_order=transform.numeric_,
                variance_ddof=0,
            ),
        )
        robustrecord = io.save(
            feature_set + "_" + method + "_robust_fallback_scaler",
            transform.robust_,
            dict(
                **shared_meta,
                numerical_feature_order=transform.numeric_,
                tolerance=1e-12,
                fallback_policy="IQR <= 1e-12 -> population StandardScaler center/scale; constant scale=1",
            ),
        )
        scalers[feature_set + "_" + method] = dict(
            standard=standardrecord,
            robust_fallback=robustrecord,
            constant_features=[
                c
                for c, b in zip(
                    transform.numeric_, transform.robust_.constant_
                )
                if b
            ],
            fallback_features=[
                c
                for c, b in zip(
                    transform.numeric_, transform.robust_.fallback_
                )
                if b
            ],
        )
        aliases = (
            [method] if feature_set == "PRIMARY" else ["MVI-B0", "MVI-A1"]
        )
        for alias in aliases:
            branches[feature_set][alias] = dict(
                imputer=record,
                transformer=trrecord,
                scalers=scalers[feature_set + "_" + method],
                shared_independent_no_weather=feature_set == "NO_WEATHER",
                input_feature_order=cols + TEMPORAL,
                source_base_feature_order=cols,
                representations={
                    k: dict(
                        feature_order=transform.tabnet_order_
                        if k == "P3_TABNET"
                        else transform.sparse_order_,
                        cat_idxs=transform.cat_idxs_
                        if k == "P3_TABNET"
                        else [],
                        cat_dims=transform.cat_dims_
                        if k == "P3_TABNET"
                        else [],
                        default_scaler="NONE"
                        if k == "P2_LIGHTGBM"
                        else "ROBUST_FALLBACK",
                        available_scalers=["NONE"]
                        if k == "P2_LIGHTGBM"
                        else ["ROBUST_FALLBACK", "STANDARD"],
                        numerical_feature_order=transform.numeric_,
                        categorical_feature_order=transform.categorical_,
                        categorical_index_dtype="integral entries in float64 matrix"
                        if k == "P3_TABNET"
                        else "ONE_HOT",
                    )
                    for k in ["P1_PERCEPTRON", "P2_LIGHTGBM", "P3_TABNET"]
                },
            )
        for c, categories in zip(
            transform.categorical_, transform.encoder_.categories_
        ):
            obs = source[c].dropna()
            unk = ~valid[c].isin(categories)
            original_unknown = val[c].notna() & ~val[c].isin(categories)
            unknown.append(
                dict(
                    feature_set=feature_set,
                    method_id=method,
                    feature=c,
                    validation_rows=len(val),
                    unknown_validation_rows=int(unk.sum()),
                    unknown_validation_percentage=100 * unk.mean(),
                    unknown_distinct_categories=int(
                        valid.loc[unk, c].nunique()
                    ),
                    unknown_observed_before_imputation=int(
                        original_unknown.sum()
                    ),
                    validation_missing_before_imputation=int(
                        val[c].isna().sum()
                    ),
                    unknown_labels=json.dumps(
                        sorted(valid.loc[unk, c].unique().tolist())
                    ),
                    policy="OHE all-zero category block; TabNet ID=0",
                )
            )
            for j, category in enumerate(categories):
                mappings.append(
                    dict(
                        feature_set=feature_set,
                        method_id=method,
                        attribute=c,
                        original_cardinality=obs.nunique(),
                        encoded_column_count=len(categories),
                        category=str(category),
                        onehot_column=c + "_" + str(category),
                        category_index=j + 1,
                        unknown_index=0,
                        cat_dim=len(categories) + 1,
                        unknown_validation_rows=int(unk.sum()),
                        unknown_validation_percentage=100 * unk.mean(),
                    )
                )
        for j, c in enumerate(transform.numeric_):
            st = numerical_stats(train[c])
            stats.append(
                dict(
                    feature_set=feature_set,
                    method_id=method,
                    feature=c,
                    fit_partition="ACADEMIC_TRAIN_ONLY",
                    fit_rows=len(train),
                    **st,
                )
            )
            rb = transform.robust_
            fallback.append(
                dict(
                    feature_set=feature_set,
                    method_id=method,
                    feature=c,
                    IQR=float(rb.iqr_[j]),
                    tolerance=rb.tolerance,
                    zero_or_small_IQR=bool(rb.fallback_[j]),
                    constant=bool(rb.constant_[j]),
                    policy=str(rb.strategy_[j]),
                    fitted_center=float(rb.center_[j]),
                    effective_denominator=float(rb.scale_[j]),
                    sklearn_robust_default_center=float(
                        rb.robust_default_.center_[j]
                    ),
                    sklearn_robust_default_denominator=float(
                        rb.robust_default_.scale_[j]
                    ),
                    default_robust_is_custom_policy=False,
                )
            )
            for scaler_name, scaler in [
                ("STANDARD", transform.standard_),
                ("ROBUST_FALLBACK", rb),
            ]:
                for p, frame in [("TRAIN", train), ("VALIDATION", valid)]:
                    z = scaler.transform(
                        frame[transform.numeric_].to_numpy(dtype=float)
                    )
                    restored = scaler.inverse_transform(z)
                    check(
                        feature_set
                        + " "
                        + method
                        + " "
                        + c
                        + " "
                        + p
                        + " "
                        + scaler_name
                        + " finite/invertible",
                        np.isfinite(z).all()
                        and np.allclose(
                            restored,
                            frame[transform.numeric_].to_numpy(dtype=float),
                            atol=1e-10,
                            rtol=1e-10,
                        ),
                    )
                    comparisons.append(
                        dict(
                            feature_set=feature_set,
                            method_id=method,
                            partition=p,
                            feature=c,
                            scaler=scaler_name,
                            fitted_center=float(
                                scaler.mean_[j]
                                if scaler_name == "STANDARD"
                                else scaler.center_[j]
                            ),
                            effective_denominator=float(scaler.scale_[j]),
                            transformed_minimum=float(z[:, j].min()),
                            transformed_maximum=float(z[:, j].max()),
                            **numerical_stats(z[:, j]),
                        )
                    )
        before_fit = joblib.hash(transform)
        for p, frame in [("TRAIN", train), ("VALIDATION", valid)]:
            for representation in [
                "P1_PERCEPTRON",
                "P2_LIGHTGBM",
                "P3_TABNET",
            ]:
                for scale in (
                    ["NONE"]
                    if representation == "P2_LIGHTGBM"
                    else ["ROBUST_FALLBACK", "STANDARD"]
                ):
                    matrix = transform.transform(
                        frame, temporal[p], representation, scale
                    )
                    check(
                        feature_set
                        + " "
                        + method
                        + " "
                        + p
                        + " "
                        + representation
                        + " "
                        + scale
                        + " shape and finite",
                        matrix.shape[0] == len(frame)
                        and matrix.shape[1]
                        == len(
                            transform.tabnet_order_
                            if representation == "P3_TABNET"
                            else transform.sparse_order_
                        )
                        and np.isfinite(
                            matrix.data if sparse.issparse(matrix) else matrix
                        ).all(),
                    )
                    measure = matrix_stats(matrix)
                    for alias in aliases:
                        matrices.append(
                            dict(
                                feature_set=feature_set,
                                method_id=alias,
                                partition=p,
                                representation=representation,
                                scaler=scale,
                                input_features=len(cols) + 6,
                                actual_transform_execution_method=method,
                                **measure,
                            )
                        )
                    del matrix
        check(
            feature_set
            + " "
            + method
            + " validation transforms cannot refit vocabulary/scalers",
            before_fit == joblib.hash(transform),
        )
        # Unknown behavior is checked on real rows where available and in fixtures otherwise.
        encoded = transform.encoder_.transform(valid[transform.categorical_])
        offset = 0
        for c, categories in zip(
            transform.categorical_, transform.encoder_.categories_
        ):
            mask = ~valid[c].isin(categories)
            check(
                feature_set
                + " "
                + method
                + " "
                + c
                + " unknown category all-zero OHE block",
                encoded[mask.to_numpy(), offset : offset + len(categories)].nnz
                == 0,
            )
            offset += len(categories)
        del encoded
        for rep in ["P1_PERCEPTRON", "P2_LIGHTGBM", "P3_TABNET"]:
            lineage[feature_set + "_" + method + "_" + rep] = (
                transform.lineage(rep)
            )
        if feature_set == "PRIMARY":
            row = 2638812
            check(
                method + " suspicious observed wind 703.1 preserved",
                row in train.index
                and train.loc[row, "Wind_Speed(mph)"]
                == source.loc[row, "Wind_Speed(mph)"]
                == 703.1,
            )
            for exclude in [False, True]:
                a = (
                    train.loc[train.index != row, "Wind_Speed(mph)"]
                    if exclude
                    else train["Wind_Speed(mph)"]
                )
                st = numerical_stats(a)
                denominator = (
                    st["IQR"]
                    if st["IQR"] > 1e-12
                    else (st["STD_population"] or 1)
                )
                wind.append(
                    dict(
                        method_id=method,
                        diagnostic="SENSITIVITY_ONLY_NOT_APPLIED",
                        raw_row_index=row,
                        condition="EXCLUDE_ONE_OBSERVATION_DIAGNOSTIC"
                        if exclude
                        else "MAIN_INCLUDE_703.1",
                        rows=len(a),
                        observed_wind_value=703.1,
                        **st,
                        standard_denominator=st["STD_population"] or 1,
                        robust_fallback_denominator=denominator,
                    )
                )
            sample = train.sample(n=2000, random_state=42)[NUMERICAL]
            zs = transform.standard_.transform(sample.to_numpy())
            zr = transform.robust_.transform(sample)
            plot_samples[method] = {
                c: dict(
                    before=sample[c].tolist(),
                    standard=zs[:, j].tolist(),
                    robust=zr[:, j].tolist(),
                )
                for j, c in enumerate(NUMERICAL)
            }
            positions = source.index[:4].tolist()
            holes = source.index[source.isna().any(axis=1)][:3].tolist()
            for idx in list(dict.fromkeys(positions + holes + [row])):
                for c in CATEGORICAL:
                    cats = transform.maps_[c]
                    examples.append(
                        dict(
                            method_id=method,
                            raw_row_index=int(idx),
                            feature=c,
                            kind="CATEGORICAL",
                            before=str(source.loc[idx, c]),
                            after_imputation=str(train.loc[idx, c]),
                            tabnet_category_id=cats[str(train.loc[idx, c])],
                            onehot_active_column=c
                            + "_"
                            + str(train.loc[idx, c]),
                            standard_value="NOT_APPLICABLE",
                            robust_fallback_value="NOT_APPLICABLE",
                        )
                    )
                for c in BOOLEAN:
                    examples.append(
                        dict(
                            method_id=method,
                            raw_row_index=int(idx),
                            feature=c,
                            kind="BOOLEAN",
                            before=str(source.loc[idx, c]),
                            after_imputation=str(train.loc[idx, c]),
                            binary_value=int(train.loc[idx, c]),
                        )
                    )
                v = train.loc[[idx], transform.numeric_].to_numpy(dtype=float)
                z1 = transform.standard_.transform(v)[0]
                z2 = transform.robust_.transform(v)[0]
                for j, c in enumerate(transform.numeric_):
                    examples.append(
                        dict(
                            method_id=method,
                            raw_row_index=int(idx),
                            feature=c,
                            kind="NUMERICAL",
                            before=str(source.loc[idx, c]),
                            after_imputation=float(train.loc[idx, c]),
                            standard_value=float(z1[j]),
                            robust_fallback_value=float(z2[j]),
                        )
                    )
                for c in TEMPORAL:
                    examples.append(
                        dict(
                            method_id=method,
                            raw_row_index=int(idx),
                            feature=c,
                            kind="TEMPORAL",
                            before=str(timestamps["TRAIN"].loc[idx]),
                            after_imputation=float(
                                temporal["TRAIN"].loc[idx, c]
                            ),
                            standard_value="UNSCALED",
                            robust_fallback_value="UNSCALED",
                        )
                    )
        del train, valid, transform, imputer
        gc.collect()
    check(
        "No-Weather numerical inputs complete before imputation; B0/A1 labels share an independent control",
        source[["Start_Lat", "Start_Lng"]].notna().all().all()
        and val[["Start_Lat", "Start_Lng"]].notna().all().all(),
    )
    for name, rows in [
        (TABLES[4], mappings),
        (TABLES[5], unknown),
        (TABLES[6], stats),
        (TABLES[7], comparisons),
        (TABLES[8], fallback),
        (TABLES[9], wind),
        (TABLES[10], matrices),
        (TABLES[11], examples),
    ]:
        io.table(name, rows)
    io.dump(io.OUT / "feature_lineage.json", lineage)
    io.dump(
        io.OUT / "plot_samples.json",
        dict(
            scope="Fixed seed-42 2,000 actual TRAIN rows per method; descriptive only",
            samples=plot_samples,
        ),
    )
    io.dump(io.OUT / "imputation_reuse_validity.json", imputation_validity)
    temporal_spec = dict(
        source="metadata Start_Time, raw_row_index one-to-one join",
        timezone_policy="Recorded timestamps only; no timezone conversion",
        hour="integer 0..23",
        weekday="Monday=0..Sunday=6",
        month="1..12; subtract one before cyclic transform",
        formula="sin/cos(2*pi*component/period); periods 24,7,12",
        features=TEMPORAL,
        scaled=False,
        added_to_iterative_imputer=False,
    )
    io.dump(
        io.ROOT / "configs/engineered_feature_manifest.json",
        dict(
            version="TASK11_ENGINEERED_V1",
            dataset_version="WORKING_DATASET_V1",
            status="READY_FOR_TASK12",
            base_feature_count=29,
            derived_feature_count=6,
            primary_features=base + TEMPORAL,
            no_weather_features=nwbase + TEMPORAL,
            primary_pre_encoding_count=35,
            no_weather_pre_encoding_count=26,
            temporal_spec=temporal_spec,
            source_manifests={
                n: io.sha(io.ROOT / "configs" / (n + ".json"))
                for n in manifests
            },
            memberships=membership,
            academic_compliance=dict(
                pre_engineering_29="PASS_PRESERVED",
                development_35="MEASURED_TRAIN_AND_VALIDATION",
                whole_working_35="CONDITIONAL_4.142857_PERCENT_BELOW_5; PENDING_TEST_TEMPORAL_MEASUREMENT_AND_RUBRIC",
                extra_masked_cells=0,
            ),
            no_test_access=True,
        ),
    )
    io.dump(
        io.ROOT / "configs/encoding_policy.json",
        dict(
            version="TASK11_LITERAL_ENCODING_V1",
            fit_scope="TRAIN_ONLY",
            categorical=CATEGORICAL,
            boolean=BOOLEAN,
            boolean_mapping={"False": 0, "True": 1},
            boolean_scaled=False,
            rare_booleans_retained=True,
            normalization="NOT_APPLIED; strip/casefold diagnostic only; Clear and Fair remain distinct",
            rare_category_threshold="count < 10; descriptive only, no grouping",
            one_hot=dict(
                handle_unknown="ignore",
                drop=None,
                sparse_output=True,
                categories=ref_vocabulary,
                order="sklearn sorted literal TRAIN categories",
                unknown_block="all zero for the affected categorical attribute",
            ),
            tabnet=dict(
                unknown_id=0,
                known_ids="1..K, same category order as OHE",
                scale_category_ids=False,
                model_created=False,
            ),
            no_validation_fit=True,
        ),
    )
    io.dump(
        io.ROOT / "configs/scaling_policy.json",
        dict(
            version="TASK11_SCALING_V1",
            fit_scope="Post-imputation academic TRAIN only, separate each branch",
            preferred_candidate="ROBUST_FALLBACK",
            comparison="STANDARD",
            final_model_based_selection=False,
            standard_variance_ddof=0,
            task10_reconstruction_std_ddof=1,
            robust_quantiles=[25, 75],
            robust_unit_variance=False,
            zero_iqr_tolerance=1e-12,
            fallback="IQR <= tolerance -> StandardScaler mean/population std; constant scale=1",
            default_RobustScaler_zero_scale_is_custom_fallback=False,
            continuous_features=NUMERICAL,
            unscaled=BOOLEAN
            + TEMPORAL
            + ["one-hot fields", "TabNet categorical IDs"],
            lightgbm_scaling=False,
            scaler_artifacts=scalers,
            wind_sensitivity="Diagnostic only; no permanent exclusion or new imputer",
            no_weather_independent=True,
        ),
    )
    io.dump(
        io.ROOT / "configs/model_representation_manifest.json",
        dict(
            version="TASK11_REPRESENTATIONS_V1",
            status="READY_FOR_TASK12",
            branches=branches,
            library_versions=VERSIONS,
            lineage_file="data/interim/feature_engineering/feature_lineage.json",
            matrix_summary="reports/tables/model_representation_summary.csv",
            matrix_persistence="On demand; all declared shapes/density/buffer sizes measured on actual generated matrices, full matrices not saved",
            load_api="feature_engineering_io.load_pipeline(method, feature_set).transform(features, start_times, kind, scaler)",
            fit_scope="TRAIN_ONLY",
            targets_loaded=False,
            temporal_cv="Refit imputer, encoder and scaler on each fold-train; full-TRAIN artifacts forbidden in CV",
            no_weather_policy="Shared independent control for B0/A1 labels; neither primary imputer nor its weather predictions used",
            classifiers_trained=False,
            tabnet_model_created=False,
        ),
    )
    synthschema = dict(
        version="TASK11_SYNTHETIC_INPUT_CONTRACT_V1",
        status="SCHEMA_ONLY_NO_SYNTHETIC_GENERATION",
        model_features=base + TEMPORAL,
        helper_components=dict(
            Hour=list(range(24)),
            DayOfWeek=list(range(7)),
            Month=list(range(1, 13)),
        ),
        helpers_counted_as_model_features=False,
        continuous_features=NUMERICAL,
        categorical_features=CATEGORICAL,
        boolean_features=BOOLEAN,
        nominal_domains=ref_vocabulary,
        boolean_domain=[0, 1],
        target=dict(
            name="Severity",
            allowed_uses=["resampling target", "conditional generation"],
            included_in_model_features=False,
        ),
        smotenc=dict(
            continuous_scaling="TRAIN-fitted ROBUST_FALLBACK with inverse_transform",
            input_order=NUMERICAL
            + CATEGORICAL
            + BOOLEAN
            + ["Hour", "DayOfWeek", "Month"],
            categorical_indices=list(range(9, 32)),
            categorical_columns=CATEGORICAL
            + BOOLEAN
            + ["Hour", "DayOfWeek", "Month"],
            inverse_checks="Finite numerical, imputed-only physical bounds, FIT categorical/Boolean domains, geo/state joint plausibility; reject invalid synthetic records",
            synthetic_temporal="Regenerate sin/cos from discrete components; never interpolate cyclical pairs independently",
        ),
        ctgan=dict(
            numerical_units="original units",
            discrete_columns=CATEGORICAL
            + BOOLEAN
            + ["Hour", "DayOfWeek", "Month"],
            conditional_target="Severity only when explicitly conditional; discrete target if included",
            cyclical_columns_supplied=False,
        ),
        provenance=dict(
            real_inputs="Preserve original missingness provenance and imputer method ID; imputed weather is not a measurement",
            references=[
                academic["files"]["PROVENANCE"],
                guarded["files"]["PROVENANCE"],
            ],
            synthetic_outputs="Mark SYNTHETIC, generator identity and parent/source provenance policy; do not claim recovered original weather",
        ),
        fold_policy="Fit preprocessors and generators only on fold-train",
        no_weather=dict(
            continuous_features=["Start_Lat", "Start_Lng"],
            categorical_features=[c for c in CATEGORICAL if c not in WEATHER],
            weather_dependency=False,
        ),
        generation_executed=False,
    )
    check(
        "Synthetic schema categorical index specification exactly matches columns",
        [
            synthschema["smotenc"]["input_order"][i]
            for i in synthschema["smotenc"]["categorical_indices"]
        ]
        == synthschema["smotenc"]["categorical_columns"],
    )
    io.dump(io.ROOT / "configs/synthetic_input_schema.json", synthschema)
    # End-to-end API reload verifies saved objects and correspondence to real examples.
    for feature_set in ["PRIMARY", "NO_WEATHER"]:
        for method in ["MVI-B0", "MVI-A1"]:
            pipeline = io.load_pipeline(method, feature_set)
            z = pipeline.transform(
                val.iloc[:32],
                timestamps["VALIDATION"].iloc[:32],
                kind="P3_TABNET",
            )
            check(
                feature_set
                + " "
                + method
                + " saved pipeline reload and transform works",
                z.shape == (32, 35 if feature_set == "PRIMARY" else 26)
                and np.isfinite(z).all(),
            )
    from feature_engineering_materials import figures, report

    fig_names = figures(
        io,
        temporal,
        components,
        pd.DataFrame(mappings),
        pd.DataFrame(unknown),
        pd.DataFrame(fallback),
        pd.DataFrame(wind),
        plot_samples,
        frequencies,
    )
    check(
        "All twelve tables, five configs and eight English 300-DPI figures exist",
        len(fig_names) == 8
        and all((io.TABLE / (n + ".csv")).exists() for n in TABLES)
        and all(
            (io.ROOT / "configs" / (n + ".json")).exists() for n in CONFIGS
        ),
    )
    check(
        "All prior reports/configs including TASK10 metrics/manifests remain byte-identical",
        all(io.sha(Path(p)) == h for p, h in prior_hashes.items()),
    )
    check(
        "All prior data, masks, frozen imputers and unread TEST/truth file stats unchanged",
        all(
            (Path(p).stat().st_size, Path(p).stat().st_mtime_ns) == v
            for p, v in data_stats.items()
        ),
    )
    check(
        "Prepared source checksums remain unchanged after all transforms",
        all(io.sha(io.ROOT / r["path"]) == r["sha256"] for r in records),
    )
    # Index new outputs only; no source/truth reads are needed here.
    artifacts = [
        io.artifact(p)
        for p in io.OUT.rglob("*")
        if p.is_file() and p.name != "artifact_index.json"
    ]
    check(
        "Every new fitted artifact checksum verified",
        all(io.sha(io.ROOT / a["path"]) == a["sha256"] for a in artifacts),
    )
    summary = dict(
        task="TASK-11",
        status="COMPLETE_WITH_WARNINGS",
        ready_for_task12=True,
        dataset_version="WORKING_DATASET_V1",
        train_rows=len(source),
        validation_rows=len(val),
        base_features=29,
        temporal_features=6,
        primary_pre_encoding=35,
        no_weather_pre_encoding=26,
        categorical_features=8,
        boolean_features=12,
        onehot_output_columns_primary=sum(
            len(a) for a in ref_vocabulary.values()
        ),
        primary_onehot_total_features=len(
            branches["PRIMARY"]["MVI-B0"]["representations"]["P1_PERCEPTRON"][
                "feature_order"
            ]
        ),
        tabnet_columns=35,
        no_weather_tabnet_columns=26,
        versions=VERSIONS,
        scalers=scalers,
        imputer_reuse="TASK10 academic TRAIN only; no refit or parameter changes",
        a1_convergence="NOT_CONVERGED_MAX_ITER preserved",
        categorical_normalization="NOT_APPLIED",
        academic_compliance=compliance.to_dict("records"),
        temporal_missing_train=0,
        temporal_missing_validation=0,
        validation=checks,
        passed_checks=len(checks),
        failed_checks=0,
        generated_tables=TABLES,
        generated_figures=fig_names,
        resources=resource.result(),
        timings=timings,
        execution_seconds_to_report=time.perf_counter() - start,
        test_content_accessed=False,
        truth_accessed=False,
        classifier_training_executed=False,
        synthetic_data_generated=False,
        new_injection_executed=False,
        task12_executed=False,
        source_data_modified=False,
        warnings=[
            "TASK10 academic A1 did not converge within 10 iterations; transform reused unchanged",
            "Literal vocabulary preserves category drift; no unverified normalization applied",
            "Whole-working 35-feature academic rate is conditional 4.142857%; no new 75000 masks",
            "Robust fallback is a preprocessing candidate, not a classifier-performance-selected winner",
        ],
    )
    summary["unknown_validation"] = pd.DataFrame(unknown).to_dict("records")
    io.dump(
        io.OUT / "artifact_index.json",
        dict(
            artifacts=artifacts,
            source_input_checksums=records,
            memberships=membership,
        ),
    )
    report(
        io,
        summary,
        pd.DataFrame(matrices),
        pd.DataFrame(fallback),
        pd.DataFrame(wind),
        pd.DataFrame(unknown),
    )
    io.dump(io.TASK / "TASK_11_SUMMARY.json", summary)
    print((io.TASK / "TASK_11_TERMINAL.txt").read_text(encoding="utf-8"))
    logging.info("TASK11 COMPLETE_WITH_WARNINGS; TASK12 not started")


def previous_write(frame, path):
    from imputation_run_utils import write_parquet

    return write_parquet(frame, path)


def previous_clean(value):
    from imputation_run_utils import clean

    return clean(value)


if __name__ == "__main__":
    io.configure()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(io.TASK / "TASK_11_RUN.log", encoding="utf-8"),
        ],
    )
    from imputation_run_utils import monitor_class

    try:
        with threadpool_limits(limits=2), monitor_class()() as resource:
            execute(resource)
    except Exception as exc:
        logging.exception("TASK11 failed; not ready for TASK12")
        io.dump(
            io.TASK / "TASK_11_FAILURE.json",
            dict(status="FAILED", ready_for_task12=False, error=str(exc)),
        )
        raise
