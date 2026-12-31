"""Isolated TRAIN-only CTGAN worker (3-epoch feasibility pilot or full/fold scope)."""

import os

for _key in [
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
]:
    os.environ[_key] = "4"

import argparse
import gc
import time
import warnings

import joblib
import numpy as np
import pandas as pd
import torch
from ctgan import CTGAN
from scipy import sparse
from threadpoolctl import threadpool_limits

import feature_engineering_io as io
from ctgan_adapter import (
    CTGAN_CONFIG,
    EXPERIMENT,
    FIT_CAP,
    HELPERS,
    MAX_CANDIDATE_MULTIPLIER,
    OUT,
    SCOPE_BUDGET_SECONDS,
    SUSPICIOUS,
    TOLERANCE,
    build_completed_mixed,
    build_ctgan_model,
    conditional_rejection_sample,
    duplicate_summary,
    frame_digest,
    hook,
    load_training_pipeline,
    prepare_ctgan_training_table,
    read,
    select_ctgan_fit_subset,
    set_all_seeds,
)
from deterministic_preparation import NUMERICAL
from feature_transformers import BOOLEAN, CATEGORICAL
from imputation_run_utils import monitor_class, write_parquet
from smotenc_worker import EXPECTED, validity
from unified_preprocessing import (
    PreparedBatch,
    components_to_cyclical,
    membership_sha256,
)

EXPECTED_TOTAL_ROWS = {
    "FULL_TRAIN": 150000,
    "FOLD_1": 60000,
    "FOLD_2": 90000,
    "FOLD_3": 120000,
}


def _load_authorized_scope(scope):
    """Load frozen P0_PRIMARY_B0 pipeline and authorized real TRAIN rows only."""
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
    assert len(frame) == EXPECTED_TOTAL_ROWS[scope]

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
    g = pipeline.generator_input(completed, "CTGAN", y)
    assert (
        len(g.features.columns) == 32
        and g.contract["numeric_units"] == "original"
        and len(g.contract["continuous_columns"]) == 9
        and len(g.contract["discrete_columns"]) == 23
        and not g.contract["direct_cyclical_columns"]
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

    # Verify eligible donor membership matches TASK-13 identically
    smotenc_donor_path = (
        io.ROOT
        / "data/interim/synthetic/smotenc/memberships"
        / (scope.lower() + "_eligible_donors.parquet")
    )
    smotenc_donors = read(smotenc_donor_path).raw_row_index
    assert set(donors.index) == set(smotenc_donors) and len(donors) == len(
        smotenc_donors
    )

    return (
        pipeline,
        record,
        membership,
        frozen_state,
        frame,
        completed,
        g,
        y,
        real_counts,
        donors,
        donor_y,
        excluded,
    )


def _extract_loss_history(model, scope, epochs_configured):
    """Extract real per-epoch generator & discriminator loss from CTGAN."""
    lv = getattr(model, "loss_values", None)
    rows = []
    nonfinite = 0
    if isinstance(lv, pd.DataFrame) and len(lv) > 0:
        for _, r in lv.iterrows():
            ep = int(r["Epoch"]) + 1
            gl = float(r["Generator Loss"])
            dl = float(r["Discriminator Loss"])
            if not (np.isfinite(gl) and np.isfinite(dl)):
                nonfinite += 1
            rows.append(
                dict(
                    scope=scope,
                    epoch=ep,
                    generator_loss=gl,
                    discriminator_loss=dl,
                    nonfinite_loss=not (np.isfinite(gl) and np.isfinite(dl)),
                )
            )
    return rows, nonfinite


def pilot_run(resource):
    """3-epoch computational feasibility pilot on Full-TRAIN 30k fit subset.

    Never used as the final generator.
    """
    t0 = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    (
        pipeline,
        _,
        _,
        frozen_state,
        _,
        _,
        g,
        _,
        _,
        donors,
        donor_y,
        _,
    ) = _load_authorized_scope("FULL_TRAIN")
    fit_x, fit_y, eligible_counts, fit_counts = select_ctgan_fit_subset(
        donors, donor_y, max_rows=FIT_CAP, seed=42
    )
    train_table, ctgan_discrete = prepare_ctgan_training_table(
        fit_x, fit_y, g.contract["discrete_columns"]
    )
    model, cfg = build_ctgan_model(epochs=3, seed=42)

    captured_warnings = []
    with warnings.catch_warnings(record=True) as wlist:
        warnings.simplefilter("always")
        t_fit0 = time.perf_counter()
        model.fit(train_table, discrete_columns=ctgan_discrete)
        fit_sec = time.perf_counter() - t_fit0
        captured_warnings = [str(w.message) for w in wlist]

    loss_rows, nonfinite = _extract_loss_history(model, "PILOT_FULL_TRAIN", 3)
    mean_epoch_sec = fit_sec / max(1, len(loss_rows))
    est_50_epoch_sec = mean_epoch_sec * 50.0

    # Conditional sampling smoke test (100 candidates for Severity 1 & 4)
    t_samp0 = time.perf_counter()
    c1 = model.sample(100, condition_column="Severity", condition_value=1)
    c4 = model.sample(100, condition_column="Severity", condition_value=4)
    samp_sec = time.perf_counter() - t_samp0

    assert joblib.hash(pipeline) == frozen_state
    res = resource.result()
    pilot_result = dict(
        mode="FEASIBILITY_PILOT_3_EPOCHS",
        used_as_final_generator=False,
        scope="FULL_TRAIN",
        actual_fit_rows=len(train_table),
        eligible_class_counts=eligible_counts,
        fit_class_counts=fit_counts,
        pilot_epochs=3,
        completed_epochs=len(loss_rows),
        pilot_fit_seconds=round(fit_sec, 4),
        mean_seconds_per_epoch=round(mean_epoch_sec, 4),
        estimated_50_epoch_fit_seconds=round(est_50_epoch_sec, 2),
        estimated_50_epoch_fit_minutes=round(est_50_epoch_sec / 60.0, 2),
        within_30_min_scope_budget_estimate=bool(
            est_50_epoch_sec < SCOPE_BUDGET_SECONDS
        ),
        pilot_conditional_sample_seconds=round(samp_sec, 4),
        pilot_c1_matching_severity=int((c1["Severity"] == 1).sum()),
        pilot_c4_matching_severity=int((c4["Severity"] == 4).sum()),
        nonfinite_losses=nonfinite,
        loss_history=loss_rows,
        warning_count=len(captured_warnings),
        warnings_sample=captured_warnings[:5],
        total_pilot_seconds=round(time.perf_counter() - t0, 4),
        resources=res,
        ctgan_config=cfg,
        status="PILOT_PASS" if nonfinite == 0 and len(loss_rows) == 3 else "PILOT_WARN",
    )
    io.dump(OUT / "worker_results" / "PILOT.json", pilot_result)
    print(
        f"PILOT COMPLETE: 3 epochs in {fit_sec:.2f}s "
        f"({mean_epoch_sec:.2f}s/epoch -> est 50 epochs = {est_50_epoch_sec / 60:.2f} min), "
        f"peak RAM {res['peak_process_ram_mib']:.1f} MiB, "
        f"c1_match={pilot_result['pilot_c1_matching_severity']}/100, "
        f"c4_match={pilot_result['pilot_c4_matching_severity']}/100"
    )


def scope_run(scope, resource):
    """Run one isolated 50-epoch CTGAN scope with bounded rejection sampling & replay."""
    t_scope0 = time.perf_counter()
    deadline = time.monotonic() + SCOPE_BUDGET_SECONDS
    OUT.mkdir(parents=True, exist_ok=True)

    (
        pipeline,
        record,
        membership,
        frozen_state,
        frame,
        completed,
        g,
        y,
        real_counts,
        donors,
        donor_y,
        excluded,
    ) = _load_authorized_scope(scope)

    budget_manifest = io.load_json(
        io.ROOT / "configs/synthetic_augmentation_budget.json"
    )
    budgets = {int(k): int(v) for k, v in budget_manifest["budgets"][scope].items()}
    assert budgets == {1: 4 * real_counts[1], 4: 2 * real_counts[4]}

    # Deterministic 30,000-row fit subsampling (CTGAN fit ONLY)
    fit_x, fit_y, eligible_counts, fit_counts = select_ctgan_fit_subset(
        donors, donor_y, max_rows=FIT_CAP, seed=42
    )
    fit_member_record = write_parquet(
        pd.DataFrame(
            {
                "raw_row_index": fit_x.index.to_numpy(dtype="int64"),
                "Severity": fit_y.to_numpy(dtype="int64"),
            }
        ),
        OUT / "memberships" / (scope.lower() + "_ctgan_fit_membership.parquet"),
    )
    fit_member_sha = membership_sha256(fit_x.index)

    train_table, ctgan_discrete = prepare_ctgan_training_table(
        fit_x, fit_y, g.contract["discrete_columns"]
    )

    # Save/reuse fitted generator checkpoint if already cleanly trained?
    # Note: Controller skips calling worker if full worker_result is COMPLETE & verified.
    gen_path = OUT / "generators" / (scope.lower() + "_ctgan.pkl")
    gen_path.parent.mkdir(parents=True, exist_ok=True)

    model, cfg = build_ctgan_model(epochs=CTGAN_CONFIG["epochs"], seed=42)
    captured_warnings = []
    with warnings.catch_warnings(record=True) as wlist:
        warnings.simplefilter("always")
        t_fit0 = time.perf_counter()
        model.fit(train_table, discrete_columns=ctgan_discrete)
        fit_seconds = time.perf_counter() - t_fit0
        captured_warnings = [str(w.message) for w in wlist]

    loss_rows, nonfinite_losses = _extract_loss_history(
        model, scope, CTGAN_CONFIG["epochs"]
    )
    completed_epochs = len(loss_rows)
    mean_epoch_sec = fit_seconds / max(1, completed_epochs)

    # Save training loss history immediately
    loss_hist_record = write_parquet(
        pd.DataFrame(loss_rows),
        OUT / "loss_histories" / (scope.lower() + "_loss_history.parquet"),
    )

    # Persist fitted generator immediately so downstream errors never force retraining
    model.save(str(gen_path))
    gen_record = io.artifact(gen_path)

    # Nominal domains from frozen pipeline vocabulary
    nominal_domains = {
        c: set(pipeline.representation_.maps_[c]) for c in CATEGORICAL
    }
    feature_order = list(g.contract["input_order"])

    # Conditional bounded rejection sampling (Severity 1 then Severity 4)
    def _sample_fn(n_ask, cls_val):
        return model.sample(
            n_ask, condition_column="Severity", condition_value=int(cls_val)
        )

    set_all_seeds(seed=42, cpu_threads=4)
    model.set_random_state(42)

    accepted_parts = []
    accepted_labels = []
    accepted_batch_ids = []
    acceptance_stats = []
    all_roundoff = []

    for cls_val in [1, 4]:
        req_n = budgets[cls_val]
        df_c, b_ids, st = conditional_rejection_sample(
            _sample_fn,
            target_class=cls_val,
            target_count=req_n,
            feature_order=feature_order,
            nominal_domains=nominal_domains,
            max_multiplier=MAX_CANDIDATE_MULTIPLIER,
            deadline_monotonic=deadline,
        )
        st["scope"] = scope
        all_roundoff.extend(st.pop("roundoff_corrections"))
        acceptance_stats.append(st)
        if len(df_c) > 0:
            accepted_parts.append(df_c)
            accepted_labels.append(np.full(len(df_c), cls_val, dtype="int64"))
            accepted_batch_ids.extend(
                [f"{scope}_C{cls_val}_{b}" for b in b_ids]
            )

    total_sampling_seconds = sum(s["sampling_seconds"] for s in acceptance_stats)
    total_shortfall = sum(s["budget_shortfall"] for s in acceptance_stats)
    any_timeout = any(s["timed_out"] for s in acceptance_stats)

    if accepted_parts:
        stored_raw = pd.concat(accepted_parts, ignore_index=True)
        synthetic_y = np.concatenate(accepted_labels)
    else:
        stored_raw = pd.DataFrame(columns=feature_order)
        synthetic_y = np.array([], dtype="int64")

    # Saved-checkpoint reload & conditional sampling replay verification
    t_rep0 = time.perf_counter()
    reloaded = CTGAN.load(str(gen_path))
    # Replay 200 conditional samples for Sev 1 and 200 for Sev 4 in identical call order
    set_all_seeds(seed=42, cpu_threads=4)
    model.set_random_state(42)
    r1_a = model.sample(200, condition_column="Severity", condition_value=1)
    r4_a = model.sample(200, condition_column="Severity", condition_value=4)
    ref_replay = pd.concat([r1_a, r4_a], ignore_index=True)

    set_all_seeds(seed=42, cpu_threads=4)
    reloaded.set_random_state(42)
    r1_b = reloaded.sample(200, condition_column="Severity", condition_value=1)
    r4_b = reloaded.sample(200, condition_column="Severity", condition_value=4)
    chk_replay = pd.concat([r1_b, r4_b], ignore_index=True)
    replay_seconds = time.perf_counter() - t_rep0

    d_ref = frame_digest(ref_replay[feature_order], ref_replay["Severity"])
    d_chk = frame_digest(chk_replay[feature_order], chk_replay["Severity"])
    max_num_diff = float(
        max(
            np.max(
                np.abs(
                    ref_replay[c].to_numpy(dtype=float)
                    - chk_replay[c].to_numpy(dtype=float)
                )
            )
            for c in NUMERICAL
        )
    )
    cat_exact_equal = all(
        np.array_equal(
            ref_replay[c].astype(str).to_numpy(),
            chk_replay[c].astype(str).to_numpy(),
        )
        for c in CATEGORICAL + BOOLEAN + HELPERS + ["Severity"]
    )
    replay_exact = (d_ref == d_chk) and (max_num_diff == 0.0) and cat_exact_equal
    del reloaded, r1_a, r4_a, r1_b, r4_b, ref_replay, chk_replay
    gc.collect()

    # Assign unique CTGAN synthetic IDs
    prefix = "FULL" if scope == "FULL_TRAIN" else scope.replace("_", "")
    stored_raw.index = pd.Index(
        [f"CTGAN_V1_{prefix}_{i + 1:06d}" for i in range(len(stored_raw))],
        name="synthetic_id",
    )

    # Wrap via CompletedMixed and re-verify hard validity with TASK-13 validity()
    mixed = build_completed_mixed(pipeline, stored_raw)
    stored = pd.concat([mixed.features, mixed.components], axis=1)
    vr, bad = validity(stored, synthetic_y, scope)
    for c in CATEGORICAL:
        outside = ~stored[c].isin(pipeline.representation_.maps_[c])
        bad |= outside
        next(r for r in vr if r["feature"] == c)["invalid_cells"] = int(
            outside.sum()
        )

    # Measure values outside real TRAIN min/max separately (diagnostic, NOT hard-invalid)
    real_original_units = pd.concat(
        [completed.features, completed.components], axis=1
    )
    out_of_train_range_total = 0
    for r in vr:
        feat = r["feature"]
        if feat in NUMERICAL and len(stored) > 0:
            tr_min = float(real_original_units[feat].min())
            tr_max = float(real_original_units[feat].max())
            oob = int(
                (
                    (stored[feat] < tr_min - TOLERANCE)
                    | (stored[feat] > tr_max + TOLERANCE)
                ).sum()
            )
            r["real_train_min"] = tr_min
            r["real_train_max"] = tr_max
            r["outside_real_train_minmax_rows"] = oob
            out_of_train_range_total += oob
        else:
            r["real_train_min"] = "NOT_APPLICABLE"
            r["real_train_max"] = "NOT_APPLICABLE"
            r["outside_real_train_minmax_rows"] = 0

    assert int(bad.sum()) == 0, f"Accepted CTGAN rows failed hard validity: {int(bad.sum())}"

    # Temporal cyclical unit-circle verification
    temporal = components_to_cyclical(mixed.components)
    unit_circle_ok = all(
        np.allclose(
            temporal.iloc[:, j] ** 2 + temporal.iloc[:, j + 1] ** 2,
            1.0,
            atol=1e-12,
        )
        for j in [0, 2, 4]
    )
    assert unit_circle_ok

    # Frozen model representation integration (P1, P2, P3)
    representations = []
    for rep in ["P1_PERCEPTRON", "P2_LIGHTGBM", "P3_TABNET"]:
        matrix = pipeline.transform_completed_mixed_type(mixed, rep)
        assert matrix.shape == (
            len(stored),
            len(pipeline.get_feature_names(rep)),
        )
        values = matrix.data if sparse.issparse(matrix) else matrix
        assert np.isfinite(values).all()
        buffers = (
            matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes
            if sparse.issparse(matrix)
            else matrix.nbytes
        )
        representations.append(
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

    # Exact duplicate analysis (same policy & reference as TASK-13)
    duplicate_rows, duplicates = duplicate_summary(
        real_original_units, stored, y, synthetic_y, scope
    )

    # Relational diagnostics (same scope, reference, and policy as TASK-13)
    support = completed.features.groupby("State").agg(
        {"Start_Lat": ["min", "max"], "Start_Lng": ["min", "max"]}
    )
    outside_bbox = 0
    for state_label, group in stored.groupby("State"):
        b = support.loc[state_label]
        outside_bbox += int(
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
        state_coordinate_outside_observed_train_bounding_box=int(outside_bbox),
        unseen_train_hour_sunrise_sunset_pairs=int(unseen_pairs),
        outside_real_train_minmax_numeric_cells=int(out_of_train_range_total),
        interpretation="Statistical support diagnostics only; neither confirmed state-border invalidity nor verified daylight-hour inconsistency; not automatic rejection",
    )

    # Preliminary category diversity / mode-collapse diagnostics
    cat_diversity = {}
    for c in CATEGORICAL:
        real_u = int(real_original_units[c].nunique())
        syn_u = int(stored[c].nunique())
        cat_diversity[c] = dict(
            real_unique=real_u,
            synthetic_unique=syn_u,
            coverage_ratio=round(syn_u / max(1, real_u), 4),
        )

    # Verify frozen preprocessing state completely unchanged
    assert joblib.hash(pipeline) == frozen_state

    # Persist ONLY synthetic records + provenance
    outputname = (
        "full_train_synthetic.parquet"
        if scope == "FULL_TRAIN"
        else scope.lower() + "_synthetic.parquet"
    )
    output_record = write_parquet(
        stored.assign(Severity=synthetic_y).reset_index(), OUT / outputname
    )

    provenance_df = pd.DataFrame(
        dict(
            experiment_id=EXPERIMENT,
            synthetic_id=stored.index,
            method="CTGAN",
            target_class=synthetic_y,
            fit_scope=pipeline.config.fit_scope,
            fold_id=pipeline.config.fold_id or "NOT_APPLICABLE",
            seed=42,
            generator_checksum=gen_record["sha256"],
            fit_membership_checksum=fit_member_record["sha256"],
            source_pipeline_checksum=record["sha256"],
            sampling_batch_identity=accepted_batch_ids,
            imputation_method="MVI-B0",
            exact_donor_ancestry="NOT_APPLICABLE_GENERATIVE_MODEL",
            weather_observation_status="SYNTHETIC_FROM_IMPUTED_TRAIN_NOT_OBSERVED",
        )
    )
    prov_record = write_parquet(
        provenance_df,
        OUT / "provenance" / (scope.lower() + "_provenance.parquet"),
    )

    actual_syn_counts = {
        int(c): int((synthetic_y == c).sum()) for c in [1, 4]
    }
    after_counts = {
        c: real_counts[c] + actual_syn_counts.get(c, 0) for c in real_counts
    }

    # Presentation examples (REAL_IMPUTED_TRAIN vs SYNTHETIC_CTGAN)
    examples = []
    for c in [1, 4]:
        rid = y.index[y.eq(c)][0]
        syn_mask = np.asarray(synthetic_y) == c
        if syn_mask.any():
            sid = stored.index[syn_mask][0]
            for kind, idx_val, vals in [
                ("REAL_IMPUTED_TRAIN", int(rid), real_original_units.loc[rid]),
                ("SYNTHETIC_CTGAN", sid, stored.loc[sid]),
            ]:
                examples.append(
                    dict(
                        scope=scope,
                        record_kind=kind,
                        record_id=str(idx_val),
                        Severity=c,
                        **vals.to_dict(),
                    )
                )

    scope_status = (
        "PARTIAL"
        if (total_shortfall > 0 or any_timeout or completed_epochs < CTGAN_CONFIG["epochs"])
        else "COMPLETE"
    )
    result = dict(
        scope=scope,
        status=scope_status,
        training_completion_label=(
            "TRAINING_COMPLETED"
            if completed_epochs == CTGAN_CONFIG["epochs"]
            else "TRAINING_INCOMPLETE"
        ),
        source_pipeline=record,
        fit_membership=membership,
        fit_membership_sha256=membership_sha256(frame.index),
        ctgan_fit_membership=fit_member_record,
        ctgan_fit_membership_sha256=fit_member_sha,
        generator_artifact=gen_record,
        loss_history_artifact=loss_hist_record,
        real_rows=len(frame),
        eligible_donors=len(donors),
        actual_ctgan_fit_rows=len(train_table),
        excluded_donors=excluded,
        real_class_counts=real_counts,
        eligible_class_counts=eligible_counts,
        ctgan_fit_class_counts=fit_counts,
        synthetic_budgets=budgets,
        actual_synthetic_class_counts=actual_syn_counts,
        synthetic_rows=len(stored),
        augmented_rows=len(frame) + len(stored),
        final_class_counts=after_counts,
        imbalance_ratio_before=max(real_counts.values())
        / min(real_counts.values()),
        imbalance_ratio_after=max(after_counts.values())
        / min(after_counts.values()),
        ctgan_config=cfg,
        completed_epochs=completed_epochs,
        fit_seconds=round(fit_seconds, 4),
        mean_epoch_seconds=round(mean_epoch_sec, 4),
        sampling_seconds=round(total_sampling_seconds, 4),
        replay_seconds=round(replay_seconds, 4),
        nonfinite_losses=nonfinite_losses,
        warning_count=len(captured_warnings),
        warnings_sample=captured_warnings[:5],
        loss_history=loss_rows,
        acceptance_stats=acceptance_stats,
        total_budget_shortfall=int(total_shortfall),
        any_timeout=bool(any_timeout),
        checkpoint_reload_verified=True,
        checkpoint_sampling_replay_exact=bool(replay_exact),
        checkpoint_replay_digest_ref=d_ref,
        checkpoint_replay_digest_reloaded=d_chk,
        checkpoint_replay_max_numeric_diff=max_num_diff,
        independent_retraining_determinism="NOT_MEASURED",
        output=output_record,
        provenance=prov_record,
        validity=vr,
        invalid_synthetic_records=int(bad.sum()),
        missing_synthetic_cells=int(stored.isna().sum().sum()),
        roundoff_corrections=all_roundoff,
        duplicate_rows=duplicate_rows,
        duplicates=duplicates,
        relation_diagnostics=diagnostics,
        category_diversity=cat_diversity,
        temporal_unit_circle=bool(unit_circle_ok),
        representations=representations,
        preprocessing_state_unchanged=True,
        examples=examples,
        scope_seconds_to_outputs=round(time.perf_counter() - t_scope0, 4),
        resources=resource.result(),
        generator_api_parameters=g.contract,
        no_evaluation_features_read=True,
        exact_ancestry="NOT_APPLICABLE_GENERATIVE_MODEL",
    )
    io.dump(OUT / "worker_results" / (scope + ".json"), result)
    print(
        f"{scope} {scope_status}: fit={fit_seconds:.1f}s ({completed_epochs} ep), "
        f"sample={total_sampling_seconds:.1f}s, synth={len(stored)}/{sum(budgets.values())}, "
        f"replay_exact={replay_exact}, peak_ram={result['resources']['peak_process_ram_mib']:.1f} MiB"
    )


if __name__ == "__main__":
    import sys

    sys.addaudithook(hook)
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["pilot", "scope"], required=True)
    parser.add_argument("--scope", choices=list(EXPECTED), default="FULL_TRAIN")
    args = parser.parse_args()
    torch.set_num_threads(4)
    with threadpool_limits(limits=4), monitor_class()() as resource:
        if args.mode == "pilot":
            pilot_run(resource)
        else:
            scope_run(args.scope, resource)
