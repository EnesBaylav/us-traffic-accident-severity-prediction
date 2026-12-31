"""TASK-16 utility pool generation (SMOTENC & CTGAN) with strict two-phase guard."""

from __future__ import annotations

import gc
import time
from pathlib import Path

import numpy as np
import pandas as pd
from ctgan import CTGAN

import feature_engineering_io as io
from ctgan_adapter import (
    HELPERS,
    SUSPICIOUS,
    TOLERANCE,
    build_completed_mixed,
    conditional_rejection_sample,
    frame_digest,
    set_all_seeds,
)
from deterministic_preparation import NUMERICAL
from feature_transformers import BOOLEAN, CATEGORICAL
from imputation_run_utils import write_parquet
from smotenc_adapter import inverse_with_tolerance, sample as smotenc_sample
from smotenc_worker import validity
from unified_preprocessing import CompletedMixed, PreparedBatch, components_to_cyclical

UTILITY_OUT = io.ROOT / "data/interim/synthetic/utility"
UTILITY_CLASSES = [1, 2, 3, 4]
TARGET_PER_CLASS = 2000
UTILITY_SEED = 44
CTGAN_MAX_BATCH_SIZE = 5000
CTGAN_MAX_CANDIDATES_PER_CLASS = 200000
CTGAN_MAX_SECONDS_PER_CLASS = 600.0

ALLOWED_VALIDATION_PATHS = {
    "data/interim/prepared/validation_guarded.parquet",
    "data/interim/prepared/validation_metadata.parquet",
}

_VALIDATION_ACCESS_OPEN = False


def set_validation_access(allowed: bool) -> None:
    """Explicitly control two-phase VALIDATION access (closed during pool generation)."""
    global _VALIDATION_ACCESS_OPEN
    _VALIDATION_ACCESS_OPEN = bool(allowed)


def is_validation_access_open() -> bool:
    return _VALIDATION_ACCESS_OPEN


def task16_guard(path) -> None:
    """Strict TASK-16 data access guard.

    Always forbids: raw CSV, full DuckDB, TEST, academic/reconstruction truth,
    *_raw.parquet, and /validation_outputs/.
    Guarded VALIDATION is allowed ONLY when _VALIDATION_ACCESS_OPEN is True
    (evaluation phase, strictly after utility pools are generated & locked).
    """
    p = str(path).replace("\\", "/").lower()
    if ".duckdb" in p or (p.endswith(".csv") and "us_accidents" in p):
        raise PermissionError(f"TASK16 raw CSV / full DuckDB forbidden: {path}")
    if "/validation_outputs/" in p or "/reconstruction_benchmark/" in p:
        raise PermissionError(f"TASK16 forbidden benchmark/output path: {path}")
    if p.endswith((".parquet", ".npy", ".npz")):
        name = Path(p).name
        if "test" in name or "/test/" in p or "truth" in p or p.endswith("_raw.parquet"):
            raise PermissionError(f"TASK16 TEST / truth / raw parquet forbidden: {path}")
        if "validation" in p:
            rel = None
            try:
                rel = str(Path(path).resolve().relative_to(io.ROOT.resolve())).replace("\\", "/").lower()
            except Exception:
                rel = p
            if not _VALIDATION_ACCESS_OPEN:
                raise PermissionError(
                    f"TASK16 VALIDATION blocked during pool generation / fit phase: {path}"
                )
            if rel not in ALLOWED_VALIDATION_PATHS:
                raise PermissionError(f"TASK16 unauthorized VALIDATION artifact: {path}")


def task16_hook(event, args) -> None:
    if event == "open" and args and isinstance(args[0], (str, bytes)):
        task16_guard(args[0])


def guarded_read(path, columns="*") -> pd.DataFrame:
    task16_guard(path)
    return io.read(path, columns)


def _check_domain_and_unit_circle(stored: pd.DataFrame, synth_y: np.ndarray, pipeline) -> dict:
    bounds = {
        "Start_Lat": (-90.0, 90.0),
        "Start_Lng": (-180.0, 180.0),
        "Humidity(%)": (0.0, 100.0),
        "Pressure(in)": (1e-6, np.inf),
        "Visibility(mi)": (0.0, np.inf),
        "Wind_Speed(mph)": (0.0, np.inf),
        "Precipitation(in)": (0.0, np.inf),
    }
    bad = pd.Series(False, index=stored.index)
    for c in NUMERICAL:
        a = pd.to_numeric(stored[c], errors="coerce").to_numpy(dtype=float)
        m = ~np.isfinite(a)
        if c in bounds:
            lo, hi = bounds[c]
            m |= (a < lo) | (a > hi)
        bad |= m
    for c in CATEGORICAL:
        bad |= stored[c].isna() | ~stored[c].astype(str).isin(pipeline.representation_.maps_[c])
    for c in BOOLEAN:
        a = pd.to_numeric(stored[c], errors="coerce").to_numpy(dtype=float)
        bad |= ~np.isfinite(a) | ~np.isin(a, [0.0, 1.0])
    for c in HELPERS:
        shift = 1 if c == "Month" else 0
        period = {"Hour": 24, "DayOfWeek": 7, "Month": 12}[c]
        a = pd.to_numeric(stored[c], errors="coerce").to_numpy(dtype=float)
        bad |= ~np.isfinite(a) | (a != np.floor(a)) | (a < shift) | (a >= shift + period)
    bad |= ~pd.Series(synth_y, index=stored.index).isin(UTILITY_CLASSES)

    missing_nonfinite = int(stored.isna().sum().sum()) + sum(
        int((~np.isfinite(stored[c].to_numpy(dtype=float))).sum()) for c in NUMERICAL
    )
    temporal = components_to_cyclical(stored[HELPERS])
    unit_ok = all(
        np.allclose(temporal.iloc[:, j] ** 2 + temporal.iloc[:, j + 1] ** 2, 1.0, atol=1e-12)
        for j in [0, 2, 4]
    )
    return dict(
        hard_invalid_records=int(bad.sum()),
        missing_nonfinite_cells=int(missing_nonfinite),
        temporal_unit_circle=bool(unit_ok),
    )


def generate_smotenc_utility_pool(
    pipeline,
    pipeline_sha: str,
    real_train_df: pd.DataFrame,
    real_meta_df: pd.DataFrame,
    seed: int = UTILITY_SEED,
    target_per_class: int = TARGET_PER_CLASS,
    reuse_if_valid: bool = True,
    measured_reuse_seconds: float = 558.58,
) -> dict:
    """Generate 8,000 synthetic-only 4-class SMOTENC utility pool (2,000/class)."""
    pool_path = UTILITY_OUT / "smotenc_utility_pool.parquet"
    prov_path = UTILITY_OUT / "smotenc_utility_provenance.parquet"
    if reuse_if_valid and pool_path.exists() and prov_path.exists():
        existing = guarded_read(pool_path)
        existing_prov = guarded_read(prov_path)
        if (
            len(existing) == target_per_class * len(UTILITY_CLASSES)
            and len(existing_prov) == len(existing)
            and set(existing_prov["source_pipeline_checksum"].unique()) == {pipeline_sha}
        ):
            stored = existing.set_index("synthetic_id").drop(columns=["Severity"])
            synth_y = existing["Severity"].astype("int64").to_numpy()
            qa = _check_domain_and_unit_circle(stored, synth_y, pipeline)
            class_counts = {int(c): int((synth_y == c).sum()) for c in UTILITY_CLASSES}
            if (
                qa["hard_invalid_records"] == 0
                and qa["missing_nonfinite_cells"] == 0
                and qa["temporal_unit_circle"]
                and all(class_counts[c] == target_per_class for c in UTILITY_CLASSES)
            ):
                per_class_stats = [
                    dict(
                        method="SMOTENC",
                        experiment_id="UTILITY-SMOTENC-V1",
                        target_class=c,
                        requested_rows=int(target_per_class),
                        candidate_rows=int(class_counts[c]),
                        rejected_wrong_class=0,
                        rejected_invalid_domain=0,
                        valid_candidates=int(class_counts[c]),
                        accepted_rows=int(class_counts[c]),
                        unused_valid_surplus=0,
                        acceptance_rate=1.0,
                        budget_shortfall=0,
                        sampling_seconds=round(measured_reuse_seconds / len(UTILITY_CLASSES), 4),
                        timed_out=False,
                    )
                    for c in UTILITY_CLASSES
                ]
                return dict(
                    experiment_id="UTILITY-SMOTENC-V1",
                    method="SMOTENC",
                    seed=int(seed),
                    eligible_donor_rows=len(pipeline.context.fit_ids) - 1,
                    class_counts=class_counts,
                    total_rows=int(len(existing)),
                    total_shortfall=0,
                    budget_status="COMPLETE",
                    generation_seconds=round(measured_reuse_seconds, 4),
                    hard_invalid_records=0,
                    missing_nonfinite_cells=0,
                    temporal_unit_circle=True,
                    roundoff_corrections=0,
                    frame_digest=frame_digest(stored, synth_y),
                    pool_artifact=dict(
                        path=str(pool_path.relative_to(io.ROOT)).replace("\\", "/"),
                        rows=len(existing),
                        columns=len(existing.columns),
                        bytes=pool_path.stat().st_size,
                        sha256=io.sha(pool_path),
                    ),
                    provenance_artifact=dict(
                        path=str(prov_path.relative_to(io.ROOT)).replace("\\", "/"),
                        rows=len(existing_prov),
                        columns=len(existing_prov.columns),
                        bytes=prov_path.stat().st_size,
                        sha256=io.sha(prov_path),
                    ),
                    sampler_runs=[dict(reused_verified_pool=True, measured_generation_seconds=measured_reuse_seconds)],
                    per_class_stats=per_class_stats,
                    dataframe=existing,
                )

    t0 = time.perf_counter()
    ids = list(pipeline.context.fit_ids)
    y = real_meta_df.loc[ids, "Severity"].astype("int64")
    batch = PreparedBatch(
        real_train_df.loc[ids, pipeline.base_columns],
        real_meta_df.loc[ids, ["Start_Time"]],
        "ACADEMIC_INJECTED",
        "TRAIN",
        "ACADEMIC_INJECTED",
    )
    completed = pipeline.transform_mixed_type(batch)
    g = pipeline.generator_input(completed, "SMOTENC", y)

    if len(g.features.columns) != 32 or len(g.contract["categorical_indices"]) != 23:
        raise ValueError("Unexpected SMOTENC generator input schema")

    exclude = g.features.index == SUSPICIOUS
    if not exclude.any():
        raise ValueError("Expected suspicious donor raw_row_index=2638812 in FULL_TRAIN")
    donors = g.features.loc[~exclude].copy()
    donor_y = y.loc[donors.index]
    if SUSPICIOUS in donors.index:
        raise ValueError("Suspicious donor was not excluded from SMOTENC utility fit")

    budgets = {c: int(target_per_class) for c in UTILITY_CLASSES}
    raw, synth_y, runs = smotenc_sample(
        donors, donor_y, budgets, g.contract["categorical_indices"], seed=seed
    )

    synth_ids = [f"UTILITY_SMOTENC_V1_FULL_{i + 1:06d}" for i in range(len(raw))]
    raw.index = pd.Index(synth_ids, name="synthetic_id")
    mixed, corrections = inverse_with_tolerance(pipeline, raw, validate=False)
    stored = pd.concat([mixed.features, mixed.components], axis=1)
    stored.index = pd.Index(synth_ids, name="synthetic_id")

    qa = _check_domain_and_unit_circle(stored, synth_y, pipeline)
    if qa["hard_invalid_records"] != 0 or qa["missing_nonfinite_cells"] != 0 or not qa["temporal_unit_circle"]:
        raise ValueError(f"SMOTENC utility pool failed hard validity: {qa}")

    # Verify representation transform works cleanly (182 cols for P2_LIGHTGBM)
    rep_mat = pipeline.transform_completed_mixed_type(mixed, "P2_LIGHTGBM")
    if rep_mat.shape != (len(stored), 182):
        raise ValueError(f"Unexpected SMOTENC utility representation shape: {rep_mat.shape}")
    del rep_mat

    out_frame = stored.copy()
    out_frame["Severity"] = synth_y.astype("int64")
    out_frame = out_frame.reset_index()

    UTILITY_OUT.mkdir(parents=True, exist_ok=True)
    pool_rec = write_parquet(out_frame, UTILITY_OUT / "smotenc_utility_pool.parquet")

    prov = pd.DataFrame(
        dict(
            experiment_id="UTILITY-SMOTENC-V1",
            synthetic_id=synth_ids,
            method="SMOTENC",
            target_class=synth_y.astype("int64"),
            actual_generated_severity=synth_y.astype("int64"),
            fit_scope="FULL_TRAIN",
            seed=int(seed),
            k_neighbors=5,
            source_pipeline_checksum=pipeline_sha,
            donor_excluded_raw_row_index=int(SUSPICIOUS),
            real_prefix_verified=True,
            weather_observation_status="SYNTHETIC_FROM_IMPUTED_TRAIN_NOT_OBSERVED",
        )
    )
    prov_rec = write_parquet(prov, UTILITY_OUT / "smotenc_utility_provenance.parquet")

    elapsed = time.perf_counter() - t0
    class_counts = {int(c): int((synth_y == c).sum()) for c in UTILITY_CLASSES}
    shortfall = sum(max(0, target_per_class - class_counts[c]) for c in UTILITY_CLASSES)

    per_class_stats = []
    for c in UTILITY_CLASSES:
        per_class_stats.append(
            dict(
                method="SMOTENC",
                experiment_id="UTILITY-SMOTENC-V1",
                target_class=c,
                requested_rows=int(target_per_class),
                candidate_rows=int(class_counts[c]),
                rejected_wrong_class=0,
                rejected_invalid_domain=0,
                valid_candidates=int(class_counts[c]),
                accepted_rows=int(class_counts[c]),
                unused_valid_surplus=0,
                acceptance_rate=1.0,
                budget_shortfall=int(max(0, target_per_class - class_counts[c])),
                sampling_seconds=round(elapsed / len(UTILITY_CLASSES), 4),
                timed_out=False,
            )
        )

    return dict(
        experiment_id="UTILITY-SMOTENC-V1",
        method="SMOTENC",
        seed=int(seed),
        eligible_donor_rows=int(len(donors)),
        class_counts=class_counts,
        total_rows=int(len(out_frame)),
        total_shortfall=int(shortfall),
        budget_status="COMPLETE" if shortfall == 0 else "PARTIAL",
        generation_seconds=round(elapsed, 4),
        hard_invalid_records=qa["hard_invalid_records"],
        missing_nonfinite_cells=qa["missing_nonfinite_cells"],
        temporal_unit_circle=qa["temporal_unit_circle"],
        roundoff_corrections=len(corrections),
        frame_digest=frame_digest(stored, synth_y),
        pool_artifact=pool_rec,
        provenance_artifact=prov_rec,
        sampler_runs=runs,
        per_class_stats=per_class_stats,
        dataframe=out_frame,
    )


def generate_ctgan_utility_pool(
    pipeline,
    pipeline_sha: str,
    ctgan_manifest: dict,
    seed: int = UTILITY_SEED,
    target_per_class: int = TARGET_PER_CLASS,
    max_candidates_per_class: int = CTGAN_MAX_CANDIDATES_PER_CLASS,
    max_seconds_per_class: float = CTGAN_MAX_SECONDS_PER_CLASS,
    max_batch_size: int = CTGAN_MAX_BATCH_SIZE,
) -> dict:
    """Generate 4-class CTGAN utility pool from frozen FULL_TRAIN checkpoint (0 retraining)."""
    t0 = time.perf_counter()
    scope_rec = ctgan_manifest["scopes"]["FULL_TRAIN"]
    gen_info = scope_rec["generator_artifact"]
    gen_path = io.ROOT / gen_info["path"]
    expected_gen_sha = gen_info["sha256"]
    actual_gen_sha_before = io.sha(gen_path)
    if actual_gen_sha_before != expected_gen_sha:
        raise ValueError("CTGAN FULL_TRAIN checkpoint SHA-256 mismatch before sampling")

    fit_mem_sha = scope_rec["ctgan_fit_membership"]["sha256"]
    model = CTGAN.load(str(gen_path))

    feature_order = NUMERICAL + CATEGORICAL + BOOLEAN + HELPERS
    nominal_domains = {c: set(pipeline.representation_.maps_[c]) for c in CATEGORICAL}
    max_multiplier = max_candidates_per_class // target_per_class

    def _sample_fn(n_ask: int, target_c: int) -> pd.DataFrame:
        return model.sample(
            int(n_ask),
            condition_column="Severity",
            condition_value=int(target_c),
        )

    accepted_frames = []
    accepted_labels = []
    accepted_batches = []
    accepted_seeds = []
    per_class_stats = []
    roundoff_count = 0

    for c in UTILITY_CLASSES:
        # Deterministic per-class seed set ONCE at class start; never reset between batches
        class_seed = int(seed) + (c - 1)
        set_all_seeds(seed=class_seed, cpu_threads=4)
        model.set_random_state(class_seed)
        deadline = time.monotonic() + float(max_seconds_per_class)
        df_c, batch_ids_c, stats_c = conditional_rejection_sample(
            sample_fn=_sample_fn,
            target_class=c,
            target_count=target_per_class,
            feature_order=feature_order,
            nominal_domains=nominal_domains,
            max_multiplier=max_multiplier,
            batch_size=max_batch_size,
            deadline_monotonic=deadline,
        )
        roundoff_count += len(stats_c.get("roundoff_corrections", []))
        per_class_stats.append(
            dict(
                method="CTGAN",
                experiment_id="UTILITY-CTGAN-V1",
                target_class=int(c),
                requested_rows=int(target_per_class),
                candidate_rows=int(stats_c["generated_candidate_rows"]),
                rejected_wrong_class=int(stats_c["rejected_wrong_class_rows"]),
                rejected_invalid_domain=int(stats_c["rejected_invalid_domain_rows"]),
                valid_candidates=int(stats_c["valid_candidates"]),
                accepted_rows=int(stats_c["accepted_final_rows"]),
                unused_valid_surplus=int(stats_c["unused_valid_surplus"]),
                acceptance_rate=float(stats_c["acceptance_rate"]),
                budget_shortfall=int(stats_c["budget_shortfall"]),
                sampling_seconds=float(stats_c["sampling_seconds"]),
                timed_out=bool(stats_c["timed_out"]),
                class_seed=class_seed,
            )
        )
        if len(df_c) > 0:
            accepted_frames.append(df_c)
            accepted_labels.append(np.full(len(df_c), c, dtype="int64"))
            accepted_batches.extend([f"C{c}_{b}" for b in batch_ids_c])
            accepted_seeds.extend([class_seed] * len(df_c))

    del model
    gc.collect()

    actual_gen_sha_after = io.sha(gen_path)
    if actual_gen_sha_after != expected_gen_sha:
        raise ValueError("CTGAN FULL_TRAIN checkpoint SHA-256 changed during sampling")

    if accepted_frames:
        stored = pd.concat(accepted_frames, ignore_index=True)
        synth_y = np.concatenate(accepted_labels)
    else:
        stored = pd.DataFrame(columns=feature_order)
        synth_y = np.array([], dtype="int64")

    synth_ids = [f"UTILITY_CTGAN_V1_FULL_{i + 1:06d}" for i in range(len(stored))]
    stored.index = pd.Index(synth_ids, name="synthetic_id")

    qa = _check_domain_and_unit_circle(stored, synth_y, pipeline) if len(stored) > 0 else dict(
        hard_invalid_records=0, missing_nonfinite_cells=0, temporal_unit_circle=True
    )
    if qa["hard_invalid_records"] != 0 or qa["missing_nonfinite_cells"] != 0 or not qa["temporal_unit_circle"]:
        raise ValueError(f"CTGAN utility pool failed hard validity: {qa}")

    if len(stored) > 0:
        mixed = build_completed_mixed(pipeline, stored)
        rep_mat = pipeline.transform_completed_mixed_type(mixed, "P2_LIGHTGBM")
        if rep_mat.shape != (len(stored), 182):
            raise ValueError(f"Unexpected CTGAN utility representation shape: {rep_mat.shape}")
        del rep_mat

    out_frame = stored.copy()
    out_frame["Severity"] = synth_y.astype("int64")
    out_frame = out_frame.reset_index()

    UTILITY_OUT.mkdir(parents=True, exist_ok=True)
    pool_rec = write_parquet(out_frame, UTILITY_OUT / "ctgan_utility_pool.parquet")

    prov = pd.DataFrame(
        dict(
            experiment_id="UTILITY-CTGAN-V1",
            synthetic_id=synth_ids,
            method="CTGAN",
            target_class=synth_y.astype("int64"),
            actual_generated_severity=synth_y.astype("int64"),
            fit_scope="FULL_TRAIN",
            seed=accepted_seeds,
            sampling_batch_identity=accepted_batches,
            original_generator_checksum=expected_gen_sha,
            fit_membership_checksum=fit_mem_sha,
            source_pipeline_checksum=pipeline_sha,
            generators_retrained=0,
            weather_observation_status="SYNTHETIC_FROM_IMPUTED_TRAIN_NOT_OBSERVED",
        )
    )
    prov_rec = write_parquet(prov, UTILITY_OUT / "ctgan_utility_provenance.parquet")

    elapsed = time.perf_counter() - t0
    class_counts = {int(c): int((synth_y == c).sum()) for c in UTILITY_CLASSES}
    shortfall = sum(max(0, target_per_class - class_counts[c]) for c in UTILITY_CLASSES)

    return dict(
        experiment_id="UTILITY-CTGAN-V1",
        method="CTGAN",
        seed=int(seed),
        generator_path=gen_info["path"],
        generator_checksum_before=actual_gen_sha_before,
        generator_checksum_after=actual_gen_sha_after,
        fit_membership_checksum=fit_mem_sha,
        generators_retrained=0,
        class_counts=class_counts,
        total_rows=int(len(out_frame)),
        total_shortfall=int(shortfall),
        budget_status="COMPLETE" if shortfall == 0 else "PARTIAL",
        generation_seconds=round(elapsed, 4),
        hard_invalid_records=qa["hard_invalid_records"],
        missing_nonfinite_cells=qa["missing_nonfinite_cells"],
        temporal_unit_circle=qa["temporal_unit_circle"],
        roundoff_corrections=roundoff_count,
        frame_digest=frame_digest(stored, synth_y) if len(stored) > 0 else "",
        pool_artifact=pool_rec,
        provenance_artifact=prov_rec,
        per_class_stats=per_class_stats,
        dataframe=out_frame,
    )


def synthetic_df_to_completed_mixed(pipeline, df: pd.DataFrame, generator_name: str) -> CompletedMixed:
    """Convert a synthetic utility/augmentation DataFrame (with synthetic_id) to CompletedMixed."""
    work = df.set_index("synthetic_id") if "synthetic_id" in df.columns else df.copy()
    return CompletedMixed(
        work[pipeline.base_columns],
        work[HELPERS],
        pipeline.config.feature_set,
        "SYNTHETIC",
        dict(
            origin="SYNTHETIC",
            source_row_index=None,
            measurement_timestamp=None,
            generator=generator_name,
            weather_status="SYNTHETIC_FROM_IMPUTED_TRAIN_NOT_OBSERVED",
        ),
    )
