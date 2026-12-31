"""One isolated TRAIN-only SMOTENC scope, with frozen preprocessing."""

import os

for _key in [
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
]:
    os.environ[_key] = "2"

import argparse
import gc
import time

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from threadpoolctl import threadpool_limits

import feature_engineering_io as io
from deterministic_preparation import NUMERICAL
from feature_transformers import BOOLEAN, CATEGORICAL
from imputation_run_utils import monitor_class, write_parquet
from smotenc_adapter import (
    EXPERIMENT,
    HELPERS,
    OUT,
    SUSPICIOUS,
    TOLERANCE,
    duplicate_summary,
    frame_digest,
    hook,
    inverse_with_tolerance,
    load_training_pipeline,
    read,
    sample,
)
from unified_preprocessing import (
    PreparedBatch,
    components_to_cyclical,
    membership_sha256,
)

EXPECTED = {
    "FULL_TRAIN": {1: 631, 4: 4616},
    "FOLD_1": {1: 25, 4: 2030},
    "FOLD_2": {1: 30, 4: 2843},
    "FOLD_3": {1: 32, 4: 3794},
}


def validity(frame, targets, scope):
    rows = []
    bad = pd.Series(False, index=frame.index)
    bounds = {
        "Start_Lat": (-90, 90),
        "Start_Lng": (-180, 180),
        "Humidity(%)": (0, 100),
        "Pressure(in)": (1e-6, np.inf),
        "Visibility(mi)": (0, np.inf),
        "Wind_Speed(mph)": (0, np.inf),
        "Precipitation(in)": (0, np.inf),
    }
    for c in frame:
        s = frame[c]
        m = s.isna()
        if c in NUMERICAL:
            a = s.to_numpy(dtype=float)
            m = m | ~np.isfinite(a)
            if c in bounds:
                m = m | ~s.between(*bounds[c])
            lo = float(s.min())
            hi = float(s.max())
        elif c in BOOLEAN:
            m = m | ~s.isin([0, 1])
            lo = float(s.min())
            hi = float(s.max())
        elif c in HELPERS:
            shift = 1 if c == "Month" else 0
            period = {"Hour": 24, "DayOfWeek": 7, "Month": 12}[c]
            a = s.to_numpy(dtype=float)
            m = (
                m
                | ~np.isfinite(a)
                | (a != np.floor(a))
                | (a < shift)
                | (a >= shift + period)
            )
            lo = float(s.min())
            hi = float(s.max())
        else:
            lo = hi = "NOT_APPLICABLE"
        bad |= m
        rows.append(
            dict(
                scope=scope,
                feature=c,
                missing_cells=int(s.isna().sum()),
                invalid_cells=int(m.sum()),
                minimum=lo,
                maximum=hi,
                unique_values=int(s.nunique()),
            )
        )
    bad |= ~pd.Series(targets, index=frame.index).isin([1, 4])
    return rows, bad


def scope_run(scope, resource):
    start = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    pipeline, record, membership = load_training_pipeline(scope)
    frozen_state = joblib.hash(pipeline)
    academic = io.load_json(
        io.ROOT / "configs/injection_experiment_manifest.json"
    )
    guarded = io.load_json(io.ROOT / "configs/guarded_dataset_manifest.json")
    frame = (
        read(io.ROOT / academic["files"]["TRAIN_FEATURES"]["path"])
        .set_index("raw_row_index")
        .loc[list(pipeline.context.fit_ids), pipeline.base_columns]
    )
    metadata = (
        read(
            io.ROOT / guarded["files"]["TRAIN_METADATA"]["path"],
            "raw_row_index, Start_Time, Severity",
        )
        .set_index("raw_row_index")
        .loc[frame.index]
    )
    y = metadata.Severity.astype("int64")
    real_counts = {int(c): int(n) for c, n in y.value_counts().items()}
    assert all(real_counts[c] == n for c, n in EXPECTED[scope].items())
    assert (
        len(frame)
        == {
            "FULL_TRAIN": 150000,
            "FOLD_1": 60000,
            "FOLD_2": 90000,
            "FOLD_3": 120000,
        }[scope]
    )
    batch = PreparedBatch(
        frame,
        metadata[["Start_Time"]],
        "ACADEMIC_INJECTED",
        "TRAIN" if scope == "FULL_TRAIN" else "FOLD_TRAIN",
        "ACADEMIC_INJECTED",
        dict(
            source_features=academic["files"]["TRAIN_FEATURES"],
            missingness_provenance=academic["files"]["PROVENANCE"],
        ),
    )
    completed = pipeline.transform_mixed_type(batch)
    g = pipeline.generator_input(completed, "SMOTENC", y)
    assert (
        len(g.features.columns) == 32
        and len(g.contract["continuous_columns"]) == 9
        and len(g.contract["categorical_indices"]) == 23
    )
    assert set(g.features.index) == set(pipeline.context.fit_ids)
    exclude = g.features.index == SUSPICIOUS
    excluded = []
    if exclude.any():
        assert (
            frame.loc[SUSPICIOUS, "Wind_Speed(mph)"]
            == completed.features.loc[SUSPICIOUS, "Wind_Speed(mph)"]
            == 703.1
        )
        excluded.append(
            dict(
                raw_row_index=SUSPICIOUS,
                observed_wind_speed=703.1,
                scope=scope,
                policy="GENERATOR_ONLY_EXCLUSION; real TRAIN preserved; frozen scaler not refitted",
                target_class=int(y.loc[SUSPICIOUS]),
            )
        )
    donors = g.features.loc[~exclude].copy()
    donor_y = y.loc[donors.index]
    assert (
        set(donors.index) <= set(pipeline.context.fit_ids)
        and SUSPICIOUS not in donors.index
    )
    donor_record = write_parquet(
        donors.index.to_frame(index=False),
        OUT / "memberships" / (scope.lower() + "_eligible_donors.parquet"),
    )
    budgets = {1: 4 * real_counts[1], 4: 2 * real_counts[4]}
    raw, synthetic_y, runs = sample(
        donors, donor_y, budgets, g.contract["categorical_indices"]
    )
    expected_hash = frame_digest(raw, synthetic_y)
    repeat, repeat_y, repeatruns = sample(
        donors, donor_y, budgets, g.contract["categorical_indices"]
    )
    assert frame_digest(repeat, repeat_y) == expected_hash
    del repeat, repeat_y
    gc.collect()
    prefix = "FULL" if scope == "FULL_TRAIN" else scope.replace("_", "")
    raw.index = pd.Index(
        [f"SMOTENC_V1_{prefix}_{i + 1:06d}" for i in range(len(raw))],
        name="synthetic_id",
    )
    mixed, corrections = inverse_with_tolerance(pipeline, raw, validate=False)
    stored = pd.concat([mixed.features, mixed.components], axis=1)
    vr, bad = validity(stored, synthetic_y, scope)
    for c in CATEGORICAL:
        outside = ~stored[c].isin(pipeline.representation_.maps_[c])
        bad |= outside
        next(r for r in vr if r["feature"] == c)["invalid_cells"] = int(
            outside.sum()
        )
    if bad.any():
        write_parquet(
            stored.loc[bad]
            .assign(Severity=synthetic_y[bad.to_numpy()])
            .reset_index(),
            OUT / "invalid" / (scope.lower() + "_invalid_synthetic.parquet"),
        )
        io.dump(
            OUT / "worker_results" / (scope + ".json"),
            dict(
                status="FAILED_INVALID_OUTPUT",
                invalid_records=int(bad.sum()),
                scope=scope,
            ),
        )
        raise ValueError(
            "Synthetic validity violation; invalid records saved; budget not silently filled"
        )
    temporal = components_to_cyclical(mixed.components)
    assert all(
        np.allclose(
            temporal.iloc[:, j] ** 2 + temporal.iloc[:, j + 1] ** 2,
            1,
            atol=1e-12,
        )
        for j in [0, 2, 4]
    )
    representation = []
    for rep in ["P1_PERCEPTRON", "P2_LIGHTGBM", "P3_TABNET"]:
        matrix = pipeline.transform_completed_mixed_type(mixed, rep)
        assert matrix.shape == (
            sum(budgets.values()),
            len(pipeline.get_feature_names(rep)),
        )
        values = matrix.data if sparse.issparse(matrix) else matrix
        assert np.isfinite(values).all()
        buffers = (
            matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes
            if sparse.issparse(matrix)
            else matrix.nbytes
        )
        representation.append(
            dict(
                scope=scope,
                representation=rep,
                rows=matrix.shape[0],
                columns=matrix.shape[1],
                shape=str(matrix.shape),
                dtype=str(matrix.dtype),
                format="CSR_SPARSE" if sparse.issparse(matrix) else "DENSE",
                measured_matrix_buffer_bytes=int(buffers),
                feature_names=pipeline.get_feature_names(rep),
            )
        )
        del matrix
    real_original_units = pd.concat(
        [completed.features, completed.components], axis=1
    )
    duplicate_rows, duplicates = duplicate_summary(
        real_original_units, stored, y, synthetic_y, scope
    )
    # Limited train-support diagnostics; not verified geographical/meteorological truth.
    support = completed.features.groupby("State").agg(
        {"Start_Lat": ["min", "max"], "Start_Lng": ["min", "max"]}
    )
    outside = 0
    for state_label, group in stored.groupby("State"):
        b = support.loc[state_label]
        outside += int(
            (
                ~group.Start_Lat.between(
                    b[("Start_Lat", "min")] - TOLERANCE,
                    b[("Start_Lat", "max")] + TOLERANCE,
                )
                | ~group.Start_Lng.between(
                    b[("Start_Lng", "min")] - TOLERANCE,
                    b[("Start_Lng", "max")] + TOLERANCE,
                )
            ).sum()
        )
    pairs = set(
        zip(completed.components.Hour, completed.features.Sunrise_Sunset)
    )
    unseen_pairs = sum(
        (h, label) not in pairs
        for h, label in zip(stored.Hour, stored.Sunrise_Sunset)
    )
    diagnostics = dict(
        state_coordinate_outside_observed_train_bounding_box=outside,
        unseen_train_hour_sunrise_sunset_pairs=unseen_pairs,
        interpretation="Statistical support diagnostics only; neither confirmed state-border invalidity nor verified daylight-hour inconsistency; not automatic rejection",
    )
    # Frozen learned state is checked before any output persistence.
    assert joblib.hash(pipeline) == frozen_state
    outputname = (
        "full_train_synthetic.parquet"
        if scope == "FULL_TRAIN"
        else scope.lower() + "_synthetic.parquet"
    )
    output = write_parquet(
        stored.assign(Severity=synthetic_y).reset_index(), OUT / outputname
    )
    provenance = pd.DataFrame(
        dict(
            synthetic_id=stored.index,
            experiment_id=EXPERIMENT,
            generation_method="SMOTENC",
            fit_scope=pipeline.config.fit_scope,
            fold_id=pipeline.config.fold_id or "NOT_APPLICABLE",
            target_class=synthetic_y,
            random_seed=42,
            source_pipeline_checksum=record["sha256"],
            donor_membership_checksum=donor_record["sha256"],
            imputation_method="MVI-B0",
            exact_donor_neighbor_ancestry="NOT_AVAILABLE",
            weather_observation_status="SYNTHETIC_FROM_IMPUTED_TRAIN_NOT_MEASURED",
        )
    )
    provrecord = write_parquet(
        provenance,
        OUT / "provenance" / (scope.lower() + "_provenance.parquet"),
    )
    after = {c: real_counts[c] + budgets.get(c, 0) for c in real_counts}
    examples = []
    for c in [1, 4]:
        rid = y.index[y.eq(c)][0]
        sid = stored.index[np.asarray(synthetic_y) == c][0]
        for kind, index, values in [
            ("REAL_IMPUTED_TRAIN", int(rid), real_original_units.loc[rid]),
            ("SYNTHETIC_SMOTENC", sid, stored.loc[sid]),
        ]:
            examples.append(
                dict(
                    scope=scope,
                    record_kind=kind,
                    record_id=str(index),
                    Severity=c,
                    **values.to_dict(),
                )
            )
    result = dict(
        scope=scope,
        status="COMPLETE",
        source_pipeline=record,
        fit_membership=membership,
        fit_membership_sha256=membership_sha256(frame.index),
        donor_membership=donor_record,
        donor_membership_sha256=membership_sha256(donors.index),
        real_rows=len(frame),
        eligible_donors=len(donors),
        excluded_donors=excluded,
        real_class_counts=real_counts,
        synthetic_budgets=budgets,
        synthetic_rows=len(stored),
        augmented_rows=len(frame) + len(stored),
        final_class_counts=after,
        imbalance_ratio_before=max(real_counts.values())
        / min(real_counts.values()),
        imbalance_ratio_after=max(after.values()) / min(after.values()),
        sampling_runs=runs,
        reproducibility_runs=repeatruns,
        scaled_synthetic_digest=expected_hash,
        same_seed_reproducible=True,
        output=output,
        provenance=provrecord,
        validity=vr,
        invalid_synthetic_records=int(bad.sum()),
        missing_synthetic_cells=int(stored.isna().sum().sum()),
        roundoff_corrections=corrections,
        duplicate_rows=duplicate_rows,
        duplicates=duplicates,
        relation_diagnostics=diagnostics,
        temporal_unit_circle=True,
        representations=representation,
        preprocessing_state_unchanged=True,
        examples=examples,
        generation_seconds=sum(r["generation_seconds"] for r in runs),
        reproduction_generation_seconds=sum(
            r["generation_seconds"] for r in repeatruns
        ),
        scope_seconds_to_outputs=time.perf_counter() - start,
        resources=resource.result(),
        generator_api_parameters=g.contract,
        no_evaluation_features_read=True,
        exact_ancestry="NOT_AVAILABLE",
    )
    io.dump(OUT / "worker_results" / (scope + ".json"), result)
    print(
        scope, "COMPLETE", len(stored), "synthetic rows; same-seed replay PASS"
    )


if __name__ == "__main__":
    import sys

    sys.addaudithook(hook)
    parser = argparse.ArgumentParser()
    parser.add_argument("--scope", choices=list(EXPECTED), required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=2), monitor_class()() as resource:
        scope_run(args.scope, resource)
