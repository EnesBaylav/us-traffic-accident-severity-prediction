"""TASK-14A — CTGAN Checkpoint Sampling Recovery (Severity 1 only, 0 retraining)."""

import os

for _key in [
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
]:
    os.environ[_key] = "4"

import gc
import logging
import struct
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from ctgan import CTGAN
from scipy import sparse
from threadpoolctl import threadpool_limits

import feature_engineering_io as io
from ctgan_adapter import (
    HELPERS,
    TOLERANCE,
    build_completed_mixed,
    duplicate_summary,
    frame_digest,
    hook,
    load_training_pipeline,
    read,
    set_all_seeds,
    validate_candidates,
)
from deterministic_preparation import NUMERICAL
from feature_transformers import CATEGORICAL
from imputation_run_utils import monitor_class, write_parquet
from smotenc_worker import validity
from unified_preprocessing import PreparedBatch, components_to_cyclical

RECOVERY_OUT = io.ROOT / "data/interim/synthetic/ctgan_recovery"
RECOVERY_EXP = "SYN-CTGAN-V1-SAMPLING-EXTENSION"
RECOVERY_SEED = 43
MAX_BATCH_SIZE = 5000
SCOPE_TIME_LIMIT_SECONDS = 600.0
REPLAY_PREFIX_SIZE = 5000

RECOVERY_PLAN = {
    "FULL_TRAIN": dict(additional_target=570, max_candidates=100000, target_total_sev1=2524, target_sev4=9232),
    "FOLD_1": dict(additional_target=96, max_candidates=300000, target_total_sev1=100, target_sev4=4060),
    "FOLD_2": dict(additional_target=117, max_candidates=500000, target_total_sev1=120, target_sev4=5686),
    "FOLD_3": dict(additional_target=126, max_candidates=800000, target_total_sev1=128, target_sev4=7588),
}

SCOPES = ["FULL_TRAIN", "FOLD_1", "FOLD_2", "FOLD_3"]
TABLES = [
    "ctgan_recovery_summary",
    "ctgan_recovery_acceptance",
    "ctgan_extended_class_distribution",
    "ctgan_recovery_quality_comparison",
    "ctgan_recovery_resource_usage",
]


def _table(name, rows):
    df = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    df.to_csv(io.TABLE / (name + ".csv"), index=False, encoding="utf-8-sig", na_rep="NOT_MEASURED")
    return df


def _check_png_300dpi(path):
    b = path.read_bytes()
    offset = 8
    dpi = None
    while offset < len(b):
        n = struct.unpack(">I", b[offset : offset + 4])[0]
        kind = b[offset + 4 : offset + 8]
        data = b[offset + 8 : offset + 8 + n]
        if kind == b"pHYs":
            x, z, unit = struct.unpack(">IIB", data)
            dpi = [x * 0.0254, z * 0.0254] if unit else None
        offset += n + 12
    return bool(dpi and all(abs(v - 300) < 0.2 for v in dpi))


def _compute_quality(
    scope,
    partition_label,
    stored,
    synth_y,
    real_original_units,
    real_y,
    support_bbox,
    train_hour_daylight_pairs,
    pipeline,
):
    """Compute unified TASK-14 quality & by-class relational diagnostics."""
    n = len(stored)
    if n == 0:
        return dict(
            scope=scope,
            partition=partition_label,
            rows=0,
            hard_invalid_records=0,
            missing_nonfinite_cells=0,
            temporal_unit_circle=True,
            exact_real_matches=0,
            exact_real_match_pct=0.0,
            synth_repeats=0,
            synth_repeat_pct=0.0,
            unique_vectors=0,
            state_bbox_outside=0,
            state_bbox_outside_pct=0.0,
            unseen_daylight=0,
            unseen_daylight_pct=0.0,
            sev1_rows=0,
            sev1_state_bbox_outside=0,
            sev1_state_bbox_outside_pct=0.0,
            sev1_unseen_daylight=0,
            sev1_unseen_daylight_pct=0.0,
            sev4_rows=0,
            sev4_state_bbox_outside=0,
            sev4_state_bbox_outside_pct=0.0,
            sev4_unseen_daylight=0,
            sev4_unseen_daylight_pct=0.0,
        )

    vr, bad = validity(stored, synth_y, scope)
    for c in CATEGORICAL:
        bad |= ~stored[c].isin(pipeline.representation_.maps_[c])
    missing_nonfinite = int(stored.isna().sum().sum()) + sum(
        int((~np.isfinite(stored[c].to_numpy(dtype=float))).sum()) for c in NUMERICAL
    )
    temporal = components_to_cyclical(stored[HELPERS])
    unit_ok = all(
        np.allclose(temporal.iloc[:, j] ** 2 + temporal.iloc[:, j + 1] ** 2, 1.0, atol=1e-12)
        for j in [0, 2, 4]
    )
    _, dup_total = duplicate_summary(real_original_units, stored, real_y, synth_y, scope)

    # Row-level relational flags
    bbox_flag = np.zeros(n, dtype=bool)
    for state_label, idx_grp in stored.groupby("State").groups.items():
        b = support_bbox.loc[state_label]
        g = stored.loc[idx_grp]
        pos = stored.index.get_indexer(idx_grp)
        bbox_flag[pos] = (
            ~g.Start_Lat.between(b[("Start_Lat", "min")] - TOLERANCE, b[("Start_Lat", "max")] + TOLERANCE)
            | ~g.Start_Lng.between(b[("Start_Lng", "min")] - TOLERANCE, b[("Start_Lng", "max")] + TOLERANCE)
        ).to_numpy()
    day_flag = np.array(
        [(h, lbl) not in train_hour_daylight_pairs for h, lbl in zip(stored.Hour, stored.Sunrise_Sunset)],
        dtype=bool,
    )

    y_arr = np.asarray(synth_y, dtype=int)
    m1 = y_arr == 1
    m4 = y_arr == 4
    n1, n4 = int(m1.sum()), int(m4.sum())
    s1_bbox = int(bbox_flag[m1].sum())
    s4_bbox = int(bbox_flag[m4].sum())
    s1_day = int(day_flag[m1].sum())
    s4_day = int(day_flag[m4].sum())

    return dict(
        scope=scope,
        partition=partition_label,
        rows=n,
        hard_invalid_records=int(bad.sum()),
        missing_nonfinite_cells=int(missing_nonfinite),
        temporal_unit_circle=bool(unit_ok),
        exact_real_matches=int(dup_total["synthetic_real_exact_matches"]),
        exact_real_match_pct=round(100.0 * dup_total["synthetic_real_exact_matches"] / n, 4),
        synth_repeats=int(dup_total["synthetic_synthetic_repeated_after_first"]),
        synth_repeat_pct=round(100.0 * dup_total["synthetic_synthetic_repeated_after_first"] / n, 4),
        unique_vectors=int(dup_total["unique_synthetic_feature_vectors"]),
        state_bbox_outside=int(bbox_flag.sum()),
        state_bbox_outside_pct=round(100.0 * bbox_flag.sum() / n, 3),
        unseen_daylight=int(day_flag.sum()),
        unseen_daylight_pct=round(100.0 * day_flag.sum() / n, 3),
        sev1_rows=n1,
        sev1_state_bbox_outside=s1_bbox,
        sev1_state_bbox_outside_pct=round(100.0 * s1_bbox / n1, 3) if n1 else 0.0,
        sev1_unseen_daylight=s1_day,
        sev1_unseen_daylight_pct=round(100.0 * s1_day / n1, 3) if n1 else 0.0,
        sev4_rows=n4,
        sev4_state_bbox_outside=s4_bbox,
        sev4_state_bbox_outside_pct=round(100.0 * s4_bbox / n4, 3) if n4 else 0.0,
        sev4_unseen_daylight=s4_day,
        sev4_unseen_daylight_pct=round(100.0 * s4_day / n4, 3) if n4 else 0.0,
    )


def _recover_scope(scope, ctgan_manifest):
    """Run bounded Severity-1 checkpoint recovery for one scope."""
    t_scope0 = time.perf_counter()
    deadline = time.monotonic() + SCOPE_TIME_LIMIT_SECONDS
    plan = RECOVERY_PLAN[scope]
    sc_ref = ctgan_manifest["scopes"][scope]

    # 1. Verify frozen pipeline, generator checkpoint & fit membership checksums
    pipeline, pipe_rec, _ = load_training_pipeline(scope)
    frozen_pipe_hash = joblib.hash(pipeline)
    assert pipe_rec["sha256"] == sc_ref["source_pipeline"]["sha256"]

    gen_ref = sc_ref["generator_artifact"]
    gen_path = io.ROOT / gen_ref["path"]
    assert io.sha(gen_path) == gen_ref["sha256"], f"{scope} generator checksum mismatch"

    fit_mem_ref = sc_ref["ctgan_fit_membership"]
    assert io.sha(io.ROOT / fit_mem_ref["path"]) == fit_mem_ref["sha256"]

    orig_out_ref = sc_ref["output"]
    assert io.sha(io.ROOT / orig_out_ref["path"]) == orig_out_ref["sha256"]

    # 2. Load real authorized TRAIN rows (for quality diagnostics & representation checks only)
    academic = io.load_json(io.ROOT / "configs/injection_experiment_manifest.json")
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
    real_y = metadata.Severity.astype("int64")
    real_counts = {int(c): int(n) for c, n in real_y.value_counts().items()}
    batch = PreparedBatch(
        frame,
        metadata[["Start_Time"]],
        "ACADEMIC_INJECTED",
        "TRAIN" if scope == "FULL_TRAIN" else "FOLD_TRAIN",
        "ACADEMIC_INJECTED",
    )
    completed_real = pipeline.transform_mixed_type(batch)
    real_original_units = pd.concat([completed_real.features, completed_real.components], axis=1)
    support_bbox = completed_real.features.groupby("State").agg(
        {"Start_Lat": ["min", "max"], "Start_Lng": ["min", "max"]}
    )
    train_hour_daylight_pairs = set(
        zip(completed_real.components.Hour, completed_real.features.Sunrise_Sunset)
    )

    # 3. Load original V1 synthetic partition (read-only)
    orig_df = read(io.ROOT / orig_out_ref["path"]).set_index("synthetic_id")
    orig_y = orig_df["Severity"].astype("int64").to_numpy()
    feature_order = (
        pipeline.representation_.numeric_
        + pipeline.representation_.categorical_
        + pipeline.representation_.boolean_
        + HELPERS
    )
    orig_features = orig_df[feature_order].copy()
    orig_sev1 = int((orig_y == 1).sum())
    orig_sev4 = int((orig_y == 4).sum())
    assert orig_sev4 == plan["target_sev4"]
    assert orig_sev1 + plan["additional_target"] == plan["target_total_sev1"]

    nominal_domains = {c: set(pipeline.representation_.maps_[c]) for c in CATEGORICAL}

    # 4. Reload frozen CTGAN checkpoint (NO retraining!) and set seed=43 ONCE
    model = CTGAN.load(str(gen_path))
    set_all_seeds(seed=RECOVERY_SEED, cpu_threads=4)
    model.set_random_state(RECOVERY_SEED)

    target_add = plan["additional_target"]
    max_cand = plan["max_candidates"]

    accepted_parts = []
    accepted_batches = []
    total_gen = 0
    total_wrong = 0
    total_invalid = 0
    total_valid = 0
    all_roundoff = []
    batch_idx = 0
    timed_out = False
    first_batch_digest = None
    first_batch_n = 0

    t_samp0 = time.perf_counter()
    while total_valid < target_add and total_gen < max_cand:
        if time.monotonic() >= deadline:
            timed_out = True
            break
        remaining = max_cand - total_gen
        ask = min(MAX_BATCH_SIZE, remaining)
        batch_idx += 1
        cand = model.sample(ask, condition_column="Severity", condition_value=1)
        if batch_idx == 1:
            first_batch_n = len(cand)
            first_batch_digest = frame_digest(cand[feature_order], cand["Severity"])
        total_gen += len(cand)
        valid_df, n_wrong, n_inv, r_corr = validate_candidates(
            cand,
            target_class=1,
            feature_order=feature_order,
            nominal_domains=nominal_domains,
        )
        total_wrong += n_wrong
        total_invalid += n_inv
        total_valid += len(valid_df)
        all_roundoff.extend(r_corr)
        if len(valid_df) > 0:
            accepted_parts.append(valid_df)
            accepted_batches.extend([f"{scope}_EXT_B{batch_idx:04d}"] * len(valid_df))
    sampling_seconds = time.perf_counter() - t_samp0

    # Verify generator file checksum untouched after sampling
    assert io.sha(gen_path) == gen_ref["sha256"]

    if accepted_parts:
        all_valid = pd.concat(accepted_parts, ignore_index=True)
    else:
        all_valid = pd.DataFrame(columns=feature_order)

    accepted_n = min(len(all_valid), target_add)
    unused_surplus = max(0, len(all_valid) - target_add)
    shortfall = max(0, target_add - accepted_n)
    rec_df = all_valid.iloc[:accepted_n].copy()
    rec_batches = accepted_batches[:accepted_n]
    rec_y = np.ones(accepted_n, dtype="int64")

    prefix = "FULL" if scope == "FULL_TRAIN" else scope.replace("_", "")
    rec_df.index = pd.Index(
        [f"CTGAN_V1_EXT_{prefix}_{i + 1:06d}" for i in range(accepted_n)],
        name="synthetic_id",
    )

    # 5. Fixed sampling prefix replay verification (first batch only, clearly scoped!)
    t_rep0 = time.perf_counter()
    reloaded = CTGAN.load(str(gen_path))
    set_all_seeds(seed=RECOVERY_SEED, cpu_threads=4)
    reloaded.set_random_state(RECOVERY_SEED)
    replay_b1 = reloaded.sample(
        first_batch_n, condition_column="Severity", condition_value=1
    )
    replay_digest = frame_digest(replay_b1[feature_order], replay_b1["Severity"])
    replay_exact = replay_digest == first_batch_digest
    replay_seconds = time.perf_counter() - t_rep0
    del model, reloaded, replay_b1
    gc.collect()

    # 6. Build combined extended partition (Original V1 + Recovery)
    ext_features = pd.concat([orig_features, rec_df], axis=0)
    ext_y = np.concatenate([orig_y, rec_y])
    assert ext_features.index.is_unique

    # 7. Quality metrics for Original V1, Recovery-Only, and Extended Combined
    q_orig = _compute_quality(
        scope, "ORIGINAL_V1", orig_features, orig_y,
        real_original_units, real_y, support_bbox, train_hour_daylight_pairs, pipeline,
    )
    q_rec = _compute_quality(
        scope, "RECOVERY_ONLY", rec_df, rec_y,
        real_original_units, real_y, support_bbox, train_hour_daylight_pairs, pipeline,
    )
    q_ext = _compute_quality(
        scope, "EXTENDED_COMBINED", ext_features, ext_y,
        real_original_units, real_y, support_bbox, train_hour_daylight_pairs, pipeline,
    )
    assert q_rec["hard_invalid_records"] == 0 and q_ext["hard_invalid_records"] == 0
    assert q_rec["temporal_unit_circle"] and q_ext["temporal_unit_circle"]

    # 8. Frozen model representation verification on Extended Combined
    ext_mixed = build_completed_mixed(pipeline, ext_features)
    rep_checks = []
    for rep in ["P1_PERCEPTRON", "P2_LIGHTGBM", "P3_TABNET"]:
        mat = pipeline.transform_completed_mixed_type(ext_mixed, rep)
        expected_cols = len(pipeline.get_feature_names(rep))
        assert mat.shape == (len(ext_features), expected_cols)
        vals = mat.data if sparse.issparse(mat) else mat
        assert np.isfinite(vals).all()
        rep_checks.append(dict(scope=scope, representation=rep, rows=mat.shape[0], columns=mat.shape[1]))
        del mat
    assert joblib.hash(pipeline) == frozen_pipe_hash

    # 9. Persist recovery-only, extended combined & recovery provenance under ctgan_recovery/
    rec_only_record = write_parquet(
        rec_df.assign(Severity=rec_y).reset_index(),
        RECOVERY_OUT / "recovery_only" / (scope.lower() + "_recovery_sev1.parquet"),
    )
    ext_name = (
        "full_train_extended_synthetic.parquet"
        if scope == "FULL_TRAIN"
        else scope.lower() + "_extended_synthetic.parquet"
    )
    ext_record = write_parquet(
        ext_features.assign(Severity=ext_y).reset_index(),
        RECOVERY_OUT / ext_name,
    )
    rec_prov_df = pd.DataFrame(
        dict(
            experiment_id=RECOVERY_EXP,
            synthetic_id=rec_df.index,
            method="CTGAN",
            original_generator_checksum=gen_ref["sha256"],
            fit_membership_checksum=fit_mem_ref["sha256"],
            source_pipeline_checksum=pipe_rec["sha256"],
            scope=scope,
            fold_id="NOT_APPLICABLE" if scope == "FULL_TRAIN" else scope,
            actual_generated_severity=rec_y,
            recovery_seed=RECOVERY_SEED,
            sampling_batch_identity=rec_batches,
            exact_donor_ancestry="NOT_APPLICABLE_GENERATIVE_MODEL",
            weather_observation_status="SYNTHETIC_FROM_IMPUTED_TRAIN_NOT_OBSERVED",
        )
    )
    rec_prov_record = write_parquet(
        rec_prov_df,
        RECOVERY_OUT / "provenance" / (scope.lower() + "_recovery_provenance.parquet"),
    )

    acc_stats = dict(
        scope=scope,
        target_class=1,
        additional_target=target_add,
        max_additional_candidates=max_cand,
        generated_candidate_rows=int(total_gen),
        rejected_wrong_class_rows=int(total_wrong),
        rejected_invalid_domain_rows=int(total_invalid),
        valid_candidates=int(total_valid),
        accepted_final_rows=int(accepted_n),
        unused_valid_surplus=int(unused_surplus),
        acceptance_rate=round(float(total_valid / total_gen), 6) if total_gen > 0 else 0.0,
        remaining_shortfall=int(shortfall),
        sampling_batches=int(batch_idx),
        sampling_seconds=round(sampling_seconds, 4),
        timed_out=bool(timed_out),
    )

    ext_sev1 = orig_sev1 + accepted_n
    ext_total = len(ext_features)
    after_counts = {
        1: real_counts[1] + ext_sev1,
        2: real_counts[2],
        3: real_counts[3],
        4: real_counts[4] + orig_sev4,
    }
    scope_elapsed = time.perf_counter() - t_scope0
    logging.info(
        "%s recovery: accepted %d/%d (shortfall=%d), cand=%d/%d, rate=%.4f%%, %.1fs, replay_prefix_exact=%s",
        scope, accepted_n, target_add, shortfall, total_gen, max_cand,
        acc_stats["acceptance_rate"] * 100.0, sampling_seconds, replay_exact,
    )

    return dict(
        scope=scope,
        status="COMPLETE" if shortfall == 0 else "PARTIAL",
        real_rows=len(frame),
        real_class_counts=real_counts,
        original_sev1_rows=orig_sev1,
        original_sev4_rows=orig_sev4,
        recovery_target=target_add,
        recovery_accepted=accepted_n,
        remaining_shortfall=shortfall,
        extended_sev1_rows=ext_sev1,
        extended_sev4_rows=orig_sev4,
        extended_total_synthetic=ext_total,
        extended_augmented_rows=len(frame) + ext_total,
        final_class_counts=after_counts,
        recovery_acceptance=acc_stats,
        roundoff_corrections_count=len(all_roundoff),
        prefix_replay_scope=f"FIRST_{first_batch_n}_CANDIDATE_BATCH_PREFIX",
        prefix_replay_exact=bool(replay_exact),
        prefix_replay_seconds=round(replay_seconds, 4),
        original_quality=q_orig,
        recovery_quality=q_rec,
        extended_quality=q_ext,
        representations=rep_checks,
        recovery_only_artifact=rec_only_record,
        extended_artifact=ext_record,
        recovery_provenance_artifact=rec_prov_record,
        generator_checksum=gen_ref["sha256"],
        fit_membership_checksum=fit_mem_ref["sha256"],
        source_pipeline_checksum=pipe_rec["sha256"],
        scope_elapsed_seconds=round(scope_elapsed, 4),
    )


def execute(resource):
    RECOVERY_OUT.mkdir(parents=True, exist_ok=True)

    # Snapshot ALL prior TASK01-14 files before touching anything
    protected = [
        p for p in (io.ROOT / "reports").rglob("*")
        if p.is_file()
        and not p.name.startswith("TASK_14A")
        and p.stem not in TABLES
        and "ctgan_recovery" not in p.parts
    ]
    protected += [
        p for p in (io.ROOT / "configs").glob("*.json")
        if p.stem != "ctgan_sampling_recovery_manifest"
    ]
    protected += [
        p for p in (io.ROOT / "src").glob("*.py")
        if p.name not in ["14a_ctgan_sampling_recovery.py", "ctgan_recovery_materials.py"]
    ]
    protected += [
        io.ROOT / "requirements.txt",
        io.ROOT / "requirements-task13.txt",
        io.ROOT / "requirements-task14.txt",
        io.ROOT / "README_TASK14.md",
    ]
    frozen_files = {str(p): io.sha(p) for p in protected}
    frozen_interim = {
        str(p): (p.stat().st_size, p.stat().st_mtime_ns)
        for p in (io.ROOT / "data/interim").rglob("*")
        if p.is_file() and not p.is_relative_to(RECOVERY_OUT)
    }

    checks = []
    failed_checks = 0

    def check(name, condition, critical=True):
        nonlocal failed_checks
        ok = bool(condition)
        checks.append(dict(check=name, status="PASS" if ok else "FAIL"))
        if not ok:
            failed_checks += 1
            if critical:
                raise RuntimeError("Critical TASK-14A check failed: " + name)

    # Pre-flight contract checks
    working = io.load_json(io.ROOT / "configs/working_dataset_manifest.json")
    t14_summary = io.load_json(io.TASK / "TASK_14_SUMMARY.json")
    ctgan_manifest = io.load_json(io.ROOT / "configs/ctgan_generation_manifest.json")
    aug_budget = io.load_json(io.ROOT / "configs/synthetic_augmentation_budget.json")
    util_budget_sha_before = io.sha(io.ROOT / "configs/synthetic_utility_budget.json")

    check("WORKING_DATASET_V1 remains LOCKED", working["lock_status"] == "LOCKED")
    check(
        "Original TASK-14 PARTIAL status preserved before recovery",
        t14_summary["status"] == "PARTIAL" and not t14_summary["ready_for_task15"],
    )

    # Run bounded recovery sequentially across all 4 scopes (0 generator retraining!)
    results = {}
    for scope in SCOPES:
        results[scope] = _recover_scope(scope, ctgan_manifest)

    summary_rows = []
    acceptance_rows = []
    class_rows = []
    quality_rows = []
    resource_rows = []
    all_ext_ids = []
    prov_frames = []

    for scope in SCOPES:
        r = results[scope]
        plan = RECOVERY_PLAN[scope]
        acc = r["recovery_acceptance"]

        check(
            f"{scope} recovery candidate cap & time budget respected",
            acc["generated_candidate_rows"] <= plan["max_candidates"]
            and acc["accepted_final_rows"] <= plan["additional_target"]
            and acc["sampling_seconds"] <= SCOPE_TIME_LIMIT_SECONDS + 15.0,
        )
        check(
            f"{scope} recovery target budget reached (shortfall == 0)",
            r["remaining_shortfall"] == 0
            and r["extended_sev1_rows"] == plan["target_total_sev1"]
            and r["extended_sev4_rows"] == plan["target_sev4"],
            critical=False,
        )
        check(
            f"{scope} zero hard-invalid or wrong-class accepted records & unit-circle PASS",
            r["recovery_quality"]["hard_invalid_records"] == 0
            and r["extended_quality"]["hard_invalid_records"] == 0
            and r["extended_quality"]["missing_nonfinite_cells"] == 0
            and r["extended_quality"]["temporal_unit_circle"],
        )
        check(
            f"{scope} fixed 5000-candidate prefix replay exact match verified",
            r["prefix_replay_exact"],
        )
        check(
            f"{scope} extended representation dimensions match frozen pipeline",
            all(
                v["columns"]
                == (
                    35
                    if v["representation"] == "P3_TABNET"
                    else (182 if scope == "FULL_TRAIN" else {"FOLD_1": 153, "FOLD_2": 154, "FOLD_3": 172}[scope])
                )
                for v in r["representations"]
            ),
        )
        for art in [
            r["recovery_only_artifact"],
            r["extended_artifact"],
            r["recovery_provenance_artifact"],
        ]:
            check(
                f"{scope} {Path(art['path']).name} checksum verified",
                io.sha(io.ROOT / art["path"]) == art["sha256"],
            )

        ext_df = read(io.ROOT / r["extended_artifact"]["path"])
        all_ext_ids.extend(ext_df.synthetic_id.tolist())
        prov_frames.append(read(io.ROOT / r["recovery_provenance_artifact"]["path"]))

        summary_rows.append(
            dict(
                scope=scope,
                status=r["status"],
                original_sev1_rows=r["original_sev1_rows"],
                recovery_target=r["recovery_target"],
                recovery_accepted=r["recovery_accepted"],
                remaining_shortfall=r["remaining_shortfall"],
                extended_sev1_rows=r["extended_sev1_rows"],
                target_total_sev1=plan["target_total_sev1"],
                extended_sev4_rows=r["extended_sev4_rows"],
                extended_total_synthetic=r["extended_total_synthetic"],
                extended_augmented_rows=r["extended_augmented_rows"],
                prefix_replay_scope=r["prefix_replay_scope"],
                prefix_replay_exact=r["prefix_replay_exact"],
            )
        )
        acceptance_rows.append(acc)
        for c in [1, 2, 3, 4]:
            syn_c = r["extended_sev1_rows"] if c == 1 else (r["extended_sev4_rows"] if c == 4 else 0)
            class_rows.append(
                dict(
                    scope=scope,
                    Severity=c,
                    real_count=r["real_class_counts"][c],
                    original_ctgan_v1_synthetic=r["original_sev1_rows"] if c == 1 else (r["original_sev4_rows"] if c == 4 else 0),
                    recovery_additional_synthetic=r["recovery_accepted"] if c == 1 else 0,
                    extended_ctgan_synthetic=syn_c,
                    extended_augmented_count=r["final_class_counts"][c],
                    matched_smotenc_budget=(
                        syn_c == int(aug_budget["budgets"][scope].get(str(c), 0))
                    ),
                )
            )
        quality_rows.extend([r["original_quality"], r["recovery_quality"], r["extended_quality"]])
        resource_rows.append(
            dict(
                scope=scope,
                generated_candidates=acc["generated_candidate_rows"],
                sampling_batches=acc["sampling_batches"],
                sampling_seconds=acc["sampling_seconds"],
                prefix_replay_seconds=r["prefix_replay_seconds"],
                scope_elapsed_seconds=r["scope_elapsed_seconds"],
                cpu_threads=4,
            )
        )

    check(
        "All extended synthetic IDs globally unique across all 4 partitions",
        len(all_ext_ids) == len(set(all_ext_ids)),
    )
    comb_prov = write_parquet(
        pd.concat(prov_frames, ignore_index=True),
        RECOVERY_OUT / "recovery_provenance_combined.parquet",
    )
    check(
        "Combined recovery provenance checksum verified",
        io.sha(io.ROOT / comb_prov["path"]) == comb_prov["sha256"],
    )

    # Write 5 required CSV tables
    t_summary = _table(TABLES[0], summary_rows)
    t_accept = _table(TABLES[1], acceptance_rows)
    t_class = _table(TABLES[2], class_rows)
    t_quality = _table(TABLES[3], quality_rows)
    t_resource = _table(TABLES[4], resource_rows)

    # Verify ALL prior TASK01-14 files, checkpoints, and utility budget unchanged
    check(
        "All prior TASK01-14 reports, configs, checkpoints, scripts & utility budget unchanged",
        all(io.sha(Path(p)) == h for p, h in frozen_files.items())
        and io.sha(io.ROOT / "configs/synthetic_utility_budget.json") == util_budget_sha_before,
    )
    check(
        "All prior data/interim files (including TASK-14 checkpoints & V1 synthetic) unchanged",
        all((Path(p).stat().st_size, Path(p).stat().st_mtime_ns) == v for p, v in frozen_interim.items()),
    )

    # Generate 3 required English 300 DPI figures
    from ctgan_recovery_materials import figures, report

    fig_names = figures(t_summary, t_accept, t_quality)
    fig_dir = io.ROOT / "reports/figures/ctgan_recovery"
    check(
        "All 5 CSV tables and 3 English 300 DPI figures exist and verify",
        len(fig_names) == 3
        and all((io.TABLE / (n + ".csv")).exists() for n in TABLES)
        and all(_check_png_300dpi(fig_dir / fn) for fn in fig_names),
    )

    total_recovered = sum(results[sc]["recovery_accepted"] for sc in SCOPES)
    total_shortfall = sum(results[sc]["remaining_shortfall"] for sc in SCOPES)
    total_candidates = sum(results[sc]["recovery_acceptance"]["generated_candidate_rows"] for sc in SCOPES)
    total_sampling_sec = sum(results[sc]["recovery_acceptance"]["sampling_seconds"] for sc in SCOPES)
    matched_smotenc = total_shortfall == 0

    if matched_smotenc and failed_checks == 0:
        status = "COMPLETE_WITH_WARNINGS"
        banner = "COMPLETE_WITH_WARNINGS — READY_FOR_TASK15"
        ready_for_task15 = True
    else:
        status = "PARTIAL"
        banner = "PARTIAL — RECOVERY_BUDGET_EXHAUSTED"
        ready_for_task15 = False

    summary = dict(
        task="TASK-14A",
        experiment_id=RECOVERY_EXP,
        original_task14_status="PARTIAL",
        status=status,
        ready_for_task15=ready_for_task15,
        final_status_banner=banner,
        generators_reused=4,
        generators_retrained=0,
        recovery_seed=RECOVERY_SEED,
        total_recovered=total_recovered,
        total_remaining_shortfall=total_shortfall,
        total_recovery_candidates=total_candidates,
        total_sampling_seconds=round(total_sampling_sec, 4),
        matched_smotenc_budgets=matched_smotenc,
        total_extended_invalid_records=sum(
            results[sc]["extended_quality"]["hard_invalid_records"] for sc in SCOPES
        ),
        scopes_detail=results,
        validation=checks,
        passed_checks=sum(1 for c in checks if c["status"] == "PASS"),
        failed_checks=failed_checks,
        generated_tables=TABLES,
        generated_figures=fig_names,
        resources=resource.result(),
        generator_training_executed=False,
        classifier_training_executed=False,
        test_accessed=False,
        utility_pool_generated=False,
        task15_executed=False,
    )

    manifest = dict(
        version="SYN_CTGAN_V1_SAMPLING_EXTENSION",
        experiment_id=RECOVERY_EXP,
        status=banner,
        ready_for_task15=ready_for_task15,
        original_task14_manifest="configs/ctgan_generation_manifest.json",
        original_task14_status="PARTIAL",
        generators_retrained=0,
        recovery_seed=RECOVERY_SEED,
        max_batch_size=MAX_BATCH_SIZE,
        scope_time_limit_seconds=SCOPE_TIME_LIMIT_SECONDS,
        recovery_plan=RECOVERY_PLAN,
        future_comparison_contract=dict(
            original_ctgan_v1_role="partial_generation_baseline",
            extended_ctgan_v1_role=(
                "matched_budget_augmentation_candidate"
                if matched_smotenc
                else "partial_recovery_candidate_with_remaining_shortfall"
            ),
            smotenc_equal_budget_comparison_candidate=(
                "SYN-CTGAN-V1-SAMPLING-EXTENSION" if matched_smotenc else None
            ),
            caveat="Matching augmentation counts does not eliminate structural differences from CTGAN's 30,000 fit cap or heavy rejection sampling.",
            future_utility_budget_contract="configs/synthetic_utility_budget.json (unchanged, 8000 rows, not generated)",
        ),
        scopes={
            sc: dict(
                status=r["status"],
                original_generator_checksum=r["generator_checksum"],
                fit_membership_checksum=r["fit_membership_checksum"],
                source_pipeline_checksum=r["source_pipeline_checksum"],
                recovery_only_artifact=r["recovery_only_artifact"],
                extended_artifact=r["extended_artifact"],
                recovery_provenance_artifact=r["recovery_provenance_artifact"],
                recovery_acceptance=r["recovery_acceptance"],
                prefix_replay_scope=r["prefix_replay_scope"],
                prefix_replay_exact=r["prefix_replay_exact"],
                representations=r["representations"],
            )
            for sc, r in results.items()
        },
        combined_recovery_provenance=comb_prov,
        implementation_checksums={
            p: io.sha(io.ROOT / p)
            for p in [
                "src/14a_ctgan_sampling_recovery.py",
                "src/ctgan_recovery_materials.py",
            ]
        },
    )
    io.dump(io.ROOT / "configs/ctgan_sampling_recovery_manifest.json", manifest)

    report(summary, t_summary, t_accept, t_class, t_quality, t_resource)
    io.dump(io.TASK / "TASK_14A_SUMMARY.json", summary)

    print((io.TASK / "TASK_14A_TERMINAL.txt").read_text(encoding="utf-8"))
    logging.info("TASK-14A %s; TASK-15 not started", banner)


if __name__ == "__main__":
    sys.addaudithook(hook)
    torch.set_num_threads(4)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(io.TASK / "TASK_14A_RUN.log", encoding="utf-8"),
        ],
    )
    try:
        with threadpool_limits(limits=4), monitor_class()() as resource:
            execute(resource)
    except Exception as exc:
        logging.exception("TASK-14A FAILED")
        io.dump(
            io.TASK / "TASK_14A_FAILURE.json",
            dict(status="FAILED", ready_for_task15=False, error=str(exc)),
        )
        raise
