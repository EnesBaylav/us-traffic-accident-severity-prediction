"""SMOTENC adapter with training-only loading, explicit budgets and validity."""

import hashlib
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTENC

import feature_engineering_io as io
from deterministic_preparation import NUMERICAL
from feature_transformers import BOOLEAN, CATEGORICAL
from unified_preprocessing import (
    VERSIONS,
    CompletedMixed,
    UnifiedPreprocessor,
    membership_sha256,
)

OUT = io.ROOT / "data/interim/synthetic/smotenc"
EXPERIMENT = "SYN-SMOTENC-V1"
SUSPICIOUS = 2638812
HELPERS = ["Hour", "DayOfWeek", "Month"]
TOLERANCE = 1e-10


def guard(path):
    p = str(path).replace("\\", "/").lower()
    if ".duckdb" in p or p.endswith(".csv") and "us_accidents" in p:
        raise PermissionError("TASK13 raw CSV/full DuckDB forbidden")
    if (
        "/validation_outputs/" in p
        or p.endswith((".parquet", ".npy", ".npz"))
        and (
            "validation" in p
            or "test" in Path(p).name
            or "truth" in p
            or p.endswith("_raw.parquet")
            or "/reconstruction_benchmark/" in p
        )
    ):
        raise PermissionError(
            "TASK13 forbids VALIDATION, TEST, truth and raw data content"
        )


def read(path, columns="*"):
    guard(path)
    return io.read(path, columns)


def hook(event, args):
    if event == "open" and args and isinstance(args[0], (str, bytes)):
        guard(args[0])


def load_training_pipeline(scope):
    """Do not call TASK12 registry's evaluation-membership reader in TASK13."""
    manifest = io.load_json(
        io.ROOT / "configs/preprocessing_pipeline_manifest.json"
    )
    for p, h in manifest["implementation_checksums"].items():
        if io.sha(io.ROOT / p) != h:
            raise ValueError("Frozen pipeline code changed")
    pid = "P0_PRIMARY_B0__" + scope
    record = next(
        r for r in manifest["pipelines"] if Path(r["path"]).stem == pid
    )
    for ref in [record, record["metadata"]]:
        if io.sha(io.ROOT / ref["path"]) != ref["sha256"]:
            raise ValueError("Frozen pipeline checksum mismatch")
    p = record["provenance"]
    expected_scope = "FULL_TRAIN" if scope == "FULL_TRAIN" else "FOLD_TRAIN"
    if (
        p["fit_scope"] != expected_scope
        or p["fold_id"] != (None if expected_scope == "FULL_TRAIN" else scope)
        or p["source_view"] != "ACADEMIC_INJECTED"
        or p["config"]["imputation"] != "MVI-B0"
    ):
        raise PermissionError("Wrong source pipeline/scope")
    academic = io.load_json(
        io.ROOT / "configs/injection_experiment_manifest.json"
    )
    if (
        io.sha(io.ROOT / "configs/injection_experiment_manifest.json")
        != p["source_manifest_checksum"]
        or io.sha(io.ROOT / academic["files"]["TRAIN_FEATURES"]["path"])
        != p["source_features_checksum"]
    ):
        raise ValueError("Frozen source changed")
    if expected_scope == "FULL_TRAIN":
        member = io.load_json(
            io.ROOT / "configs/engineered_feature_manifest.json"
        )["memberships"]["TRAIN"]
    else:
        fold = next(
            f
            for f in io.load_json(
                io.ROOT / "configs/temporal_cv_manifest.json"
            )["folds"]
            if f["fold_id"] == scope
        )
        member = fold["fit_membership_file"]
    if io.sha(io.ROOT / member["path"]) != member["sha256"]:
        raise ValueError("Training membership checksum mismatch")
    ids = tuple(int(i) for i in read(io.ROOT / member["path"]).raw_row_index)
    if (
        membership_sha256(ids) != p["fit_membership_sha256"]
        or p["versions"] != VERSIONS
    ):
        raise ValueError("Membership/version mismatch")
    pipeline = joblib.load(io.ROOT / record["path"])
    if (
        not isinstance(pipeline, UnifiedPreprocessor)
        or pipeline.get_fit_provenance() != p
        or pipeline.context.fit_ids != ids
    ):
        raise ValueError("Trusted local pipeline metadata mismatch")
    return pipeline, record, member


def targets_and_k(y, budget):
    counts = {int(c): int(n) for c, n in pd.Series(y).value_counts().items()}
    targets = {
        c: counts.get(c, 0) + int(n) for c, n in budget.items() if n > 0
    }
    ks = {c: min(5, counts.get(c, 0) - 1) for c in targets}
    if any(k < 1 for k in ks.values()):
        raise ValueError(
            "UNSUPPORTED: fewer than two eligible donors for a target class"
        )
    return targets, ks, counts


def assert_prefix(original_x, original_y, resampled_x, resampled_y):
    n = len(original_x)
    if len(resampled_x) < n or list(resampled_x) != list(original_x):
        raise ValueError("SMOTENC output schema/order mismatch")
    for c in original_x:
        if not np.array_equal(
            original_x[c].to_numpy(), resampled_x.iloc[:n][c].to_numpy()
        ):
            raise ValueError("Unverified real-prefix ordering: " + c)
    if not np.array_equal(np.asarray(original_y), np.asarray(resampled_y)[:n]):
        raise ValueError("Unverified target-prefix ordering")


def sample(x, y, budget, categorical_indices, seed=42):
    if not x.index.equals(y.index):
        raise ValueError("Sampler X/y membership mismatch")
    if x.index.name != "raw_row_index" or not x.index.is_unique:
        raise ValueError("Sampler donors need unique real membership")
    targets, ks, counts = targets_and_k(y, budget)
    if not categorical_indices or set(categorical_indices) == set(
        range(x.shape[1])
    ):
        raise ValueError("Mixed continuous/categorical schema required")
    outputs = []
    labels = []
    runs = []
    # API has one k per sampler; group classes by predeclared eligible-count fallback.
    for k in sorted(set(ks.values())):
        strategy = {c: targets[c] for c in targets if ks[c] == k}
        sampler = SMOTENC(
            categorical_features=categorical_indices,
            sampling_strategy=strategy,
            random_state=seed,
            k_neighbors=k,
        )
        tick = time.perf_counter()
        xr, yr = sampler.fit_resample(x, y)
        seconds = time.perf_counter() - tick
        assert_prefix(x, y, xr, yr)
        synth = xr.iloc[len(x) :].copy()
        sy = np.asarray(yr)[len(x) :].astype("int64")
        expected = {c: budget[c] for c in strategy}
        actual = {
            int(c): int(n) for c, n in pd.Series(sy).value_counts().items()
        }
        if actual != expected:
            raise ValueError("SMOTENC synthetic suffix budget mismatch")
        if not np.array_equal(
            sampler.categorical_features_, np.array(categorical_indices)
        ):
            raise ValueError("SMOTENC categorical schema changed")
        outputs.append(synth)
        labels.append(sy)
        runs.append(
            dict(
                k_neighbors=k,
                sampling_strategy_final_counts=strategy,
                sampler_added_counts={
                    int(c): int(n)
                    for c, n in sampler.sampling_strategy_.items()
                },
                generation_seconds=seconds,
                real_prefix_verified=True,
                eligible_class_counts=counts,
            )
        )
    return pd.concat(outputs, ignore_index=True), np.concatenate(labels), runs


def frame_digest(frame, y=None):
    h = hashlib.sha256(json.dumps(list(frame), separators=(",", ":")).encode())
    for c in frame:
        if c in CATEGORICAL:
            h.update(
                json.dumps(
                    frame[c].astype(str).tolist(),
                    ensure_ascii=False,
                    separators=(",", ":"),
                ).encode()
            )
        else:
            a = frame[c].to_numpy(dtype="<f8", copy=True)
            a[a == 0] = 0
            h.update(a.tobytes())
    if y is not None:
        h.update(np.asarray(y, dtype="<i8").tobytes())
    return h.hexdigest()


def inverse_with_tolerance(pipeline, scaled, validate=True):
    original = scaled.copy()
    nums = pipeline.representation_.numeric_
    scaler = (
        pipeline.representation_.robust_
        if pipeline.config.scaler != "STANDARD"
        else pipeline.representation_.standard_
    )
    original[nums] = scaler.inverse_transform(
        original[nums].to_numpy(dtype=float)
    )
    corrections = []
    bounds = {
        "Start_Lat": (-90, 90),
        "Start_Lng": (-180, 180),
        "Humidity(%)": (0, 100),
        "Pressure(in)": (1e-6, np.inf),
        "Visibility(mi)": (0, np.inf),
        "Wind_Speed(mph)": (0, np.inf),
        "Precipitation(in)": (0, np.inf),
    }
    for c, (lo, hi) in bounds.items():
        values = original[c].to_numpy(dtype=float)
        low = (values < lo) & (values >= lo - TOLERANCE)
        high = (values > hi) & (values <= hi + TOLERANCE)
        for i in np.flatnonzero(low | high):
            corrections.append(
                dict(
                    synthetic_id=str(original.index[i]),
                    feature=c,
                    before=float(values[i]),
                    after=float(lo if low[i] else hi),
                    policy="Only absolute inverse roundoff <=1e-10 original units; no large clipping",
                )
            )
        original.loc[low, c] = lo
        original.loc[high, c] = hi
    mixed = CompletedMixed(
        original[pipeline.base_columns],
        original[HELPERS],
        pipeline.config.feature_set,
        "SYNTHETIC",
        dict(
            origin="SYNTHETIC",
            source_row_index=None,
            measurement_timestamp=None,
            generator="SMOTENC",
            weather_status="SYNTHETIC_FROM_IMPUTED_TRAIN_NOT_OBSERVED",
            inverse_tolerance=TOLERANCE,
        ),
    )
    # Validate through the registered public completed-mixed interface, no raw guard.
    if validate:
        pipeline.transform_completed_mixed_type(mixed, "P3_TABNET")
    return mixed, corrections


def canonical(frame):
    columns = NUMERICAL + CATEGORICAL + BOOLEAN + HELPERS
    out = frame[columns].copy()
    for c in NUMERICAL:
        out[c] = out[c].astype("float64")
        out.loc[out[c].eq(0), c] = 0.0
    for c in CATEGORICAL:
        out[c] = out[c].astype(str)
    for c in BOOLEAN + HELPERS:
        out[c] = out[c].astype("int64")
    return out


def duplicate_summary(real, synthetic, real_y, synthetic_y, scope):
    r = canonical(real).reset_index(drop=True)
    s = canonical(synthetic).reset_index(drop=True)
    columns = list(r)
    anymatch = (
        s.merge(r.drop_duplicates().assign(_hit=True), on=columns, how="left")[
            "_hit"
        ]
        .fillna(False)
        .to_numpy(dtype=bool)
    )
    sr = s.assign(_class=np.asarray(synthetic_y, dtype=int))
    rr = r.assign(_class=np.asarray(real_y, dtype=int))
    samematch = (
        sr.merge(
            rr.drop_duplicates().assign(_hit=True),
            on=columns + ["_class"],
            how="left",
        )["_hit"]
        .fillna(False)
        .to_numpy(dtype=bool)
    )
    repeated = s.duplicated(keep="first").to_numpy()
    members = s.duplicated(keep=False).to_numpy()
    byclass = sr.duplicated(keep="first").to_numpy()
    rows = []
    for c in [1, 4]:
        m = np.asarray(synthetic_y) == c
        rows.append(
            dict(
                scope=scope,
                target_class=c,
                generated_rows=int(m.sum()),
                synthetic_real_exact_match_rows=int(anymatch[m].sum()),
                same_class_real_exact_match_rows=int(samematch[m].sum()),
                synthetic_synthetic_repeated_after_first=int(
                    repeated[m].sum()
                ),
                within_class_repeated_after_first=int(byclass[m].sum()),
                synthetic_duplicate_group_member_rows=int(members[m].sum()),
                unique_feature_vectors=int(
                    s.loc[m].drop_duplicates().shape[0]
                ),
                numeric_policy="Exact float64 original units, -0=+0, no rounding/tolerance; literal categories; Boolean/helpers int64",
                duplicates_removed=False,
            )
        )
    total = dict(
        synthetic_real_exact_matches=int(anymatch.sum()),
        synthetic_synthetic_repeated_after_first=int(repeated.sum()),
        unique_synthetic_feature_vectors=int(s.drop_duplicates().shape[0]),
    )
    return rows, total
