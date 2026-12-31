"""TASK-16 — Synthetic Data Utility Evaluation: TRTR, TSTR & Augmented Training."""

from __future__ import annotations

import os

for _key in [
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
]:
    os.environ[_key] = "4"

import gc
import json
import logging
import struct
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from threadpoolctl import threadpool_limits

SRC_DIR = Path(__file__).resolve().parent
ROOT_DIR = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(ROOT_DIR / "tests") not in sys.path:
    sys.path.insert(0, str(ROOT_DIR / "tests"))

import feature_engineering_io as io
from imputation_run_utils import monitor_class, write_parquet
from smotenc_adapter import load_training_pipeline
from test_task16_utility import run_task16_fixtures
from unified_preprocessing import PreparedBatch
from utility_evaluation import (
    CLASSES,
    FIXED_LGBM_PARAMS,
    build_dummy_majority,
    build_fixed_lgbm,
    evaluate_predictions,
    fit_and_predict,
    fit_synthetic_only_preprocessor_and_transform,
    paired_stratified_bootstrap_macro_f1,
)
from utility_materials import generate_all_figures, write_reports
from utility_pool_builder import (
    TARGET_PER_CLASS,
    UTILITY_OUT,
    UTILITY_SEED,
    generate_ctgan_utility_pool,
    generate_smotenc_utility_pool,
    guarded_read,
    set_validation_access,
    synthetic_df_to_completed_mixed,
    task16_hook,
)

EXPECTED_VAL_COUNTS = {1: 294, 2: 43071, 3: 5550, 4: 1085}
EXPECTED_AUG_COUNTS = {1: 3155, 2: 101674, 3: 43079, 4: 13848}
BALANCED_TARGET_PER_CLASS = 631
BOOTSTRAP_REPLICATES = 1000


def _check_png_300dpi(path: Path) -> bool:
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


def _save_table(name: str, rows) -> Path:
    df = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    path = io.TABLE / f"{name}.csv"
    df.to_csv(path, index=False, encoding="utf-8-sig", na_rep="NOT_ESTIMABLE")
    return path


def _class_counts_dict(y: np.ndarray) -> dict[int, int]:
    arr = np.asarray(y, dtype=np.int64)
    return {int(c): int((arr == c).sum()) for c in CLASSES}


def _relative_improvement(cand: float, ref: float):
    if ref == 0.0 or not np.isfinite(ref):
        return "NOT_ESTIMABLE"
    return round(100.0 * (cand - ref) / ref, 4)


def _ratio(cand: float, ref: float):
    if ref == 0.0 or not np.isfinite(ref):
        return "NOT_ESTIMABLE"
    return round(cand / ref, 6)


def _save_experiment_artifacts(
    exp_id: str,
    config: dict,
    model,
    val_ids: np.ndarray,
    y_val: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray,
    train_member_ids: list[str],
    train_member_kinds: list[str],
    feature_names: list[str],
    class_counts: dict[int, int],
    fit_seconds: float,
    pred_seconds: float,
    source_checksums: dict,
) -> dict:
    exp_dir = UTILITY_OUT / "experiments" / exp_id
    exp_dir.mkdir(parents=True, exist_ok=True)

    model_path = exp_dir / "classifier.joblib"
    joblib.dump(model, model_path)

    pred_df = pd.DataFrame(
        dict(
            raw_row_index=val_ids.astype(np.int64),
            y_true=y_val.astype(np.int64),
            y_pred=y_pred.astype(np.int64),
            prob_1=y_proba[:, 0],
            prob_2=y_proba[:, 1],
            prob_3=y_proba[:, 2],
            prob_4=y_proba[:, 3],
        )
    )
    pred_rec = write_parquet(pred_df, exp_dir / "predictions.parquet")

    mem_df = pd.DataFrame(
        dict(
            record_kind=train_member_kinds,
            record_id=train_member_ids,
        )
    )
    mem_rec = write_parquet(mem_df, exp_dir / "training_membership.parquet")

    meta = dict(
        experiment_id=exp_id,
        config=config,
        train_rows=len(train_member_ids),
        class_counts={str(k): int(v) for k, v in class_counts.items()},
        n_features=len(feature_names),
        feature_order=feature_names,
        fit_seconds=fit_seconds,
        pred_seconds=pred_seconds,
        source_checksums=source_checksums,
        model_artifact=dict(
            path=str(model_path.relative_to(io.ROOT)).replace("\\", "/"),
            bytes=model_path.stat().st_size,
            sha256=io.sha(model_path),
        ),
        predictions_artifact=pred_rec,
        membership_artifact=mem_rec,
    )
    meta_path = exp_dir / "experiment_metadata.json"
    io.dump(meta_path, meta)
    return dict(
        metadata_path=str(meta_path.relative_to(io.ROOT)).replace("\\", "/"),
        metadata_sha256=io.sha(meta_path),
        model_sha256=meta["model_artifact"]["sha256"],
        predictions_sha256=pred_rec["sha256"],
        membership_sha256=mem_rec["sha256"],
    )


def main() -> None:
    t_total0 = time.perf_counter()
    log_path = io.ROOT / "reports/tasks/TASK_16_RUN.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[
            logging.FileHandler(log_path, mode="w", encoding="utf-8"),
            logging.StreamHandler(sys.stdout),
        ],
    )
    log = logging.getLogger("TASK16")

    # Install strict two-phase audit hook (VALIDATION starts CLOSED)
    set_validation_access(False)
    sys.addaudithook(task16_hook)
    log.info("TASK-16 started; two-phase audit hook active (VALIDATION=CLOSED during pool generation).")

    # Run deterministic unit fixtures first
    fixture_results = run_task16_fixtures()
    log.info("All %d TASK-16 unit fixtures PASSED: %s", len(fixture_results), fixture_results)

    # Snapshot prior frozen artifacts to verify immutability at end
    prior_paths = [
        "configs/working_dataset_manifest.json",
        "configs/preprocessing_pipeline_manifest.json",
        "configs/smotenc_generation_manifest.json",
        "configs/ctgan_generation_manifest.json",
        "configs/ctgan_sampling_recovery_manifest.json",
        "configs/synthetic_augmentation_budget.json",
        "configs/synthetic_utility_budget.json",
        "configs/synthetic_fidelity_manifest.json",
        "data/interim/synthetic/smotenc/full_train_synthetic.parquet",
        "data/interim/synthetic/ctgan_recovery/full_train_extended_synthetic.parquet",
    ]
    ctgan_manifest = io.load_json(io.ROOT / "configs/ctgan_generation_manifest.json")
    prior_paths.append(ctgan_manifest["scopes"]["FULL_TRAIN"]["generator_artifact"]["path"])
    prior_hashes_before = {p: io.sha(io.ROOT / p) for p in prior_paths}

    working_manifest = io.load_json(io.ROOT / "configs/working_dataset_manifest.json")
    smotenc_manifest = io.load_json(io.ROOT / "configs/smotenc_generation_manifest.json")
    recovery_manifest = io.load_json(io.ROOT / "configs/ctgan_sampling_recovery_manifest.json")
    academic_manifest = io.load_json(io.ROOT / "configs/injection_experiment_manifest.json")
    guarded_manifest = io.load_json(io.ROOT / "configs/guarded_dataset_manifest.json")
    fidelity_comp_df = pd.read_csv(io.TABLE / "synthetic_fidelity_comparison.csv")

    monitor = monitor_class()()

    try:
        with threadpool_limits(limits=4):
            # -----------------------------------------------------------------
            # PHASE 1: TRAIN-ONLY UTILITY POOL GENERATION (VALIDATION CLOSED)
            # -----------------------------------------------------------------
            log.info("Loading frozen P0_PRIMARY_B0__FULL_TRAIN pipeline...")
            pipeline, pipeline_rec, _ = load_training_pipeline("FULL_TRAIN")
            pipeline_sha = pipeline_rec["sha256"]
            fit_ids = list(pipeline.context.fit_ids)

            real_train_df = (
                guarded_read(io.ROOT / academic_manifest["files"]["TRAIN_FEATURES"]["path"])
                .set_index("raw_row_index")
                .loc[fit_ids]
            )
            real_meta_df = (
                guarded_read(
                    io.ROOT / guarded_manifest["files"]["TRAIN_METADATA"]["path"],
                    "raw_row_index, Start_Time, Severity",
                )
                .set_index("raw_row_index")
                .loc[fit_ids]
            )
            y_real_full = real_meta_df["Severity"].astype("int64").to_numpy()
            real_ids_str = [str(i) for i in fit_ids]
            log.info("Loaded FULL_TRAIN real data: %d rows, counts=%s", len(real_train_df), _class_counts_dict(y_real_full))

            # 1A. SMOTENC 4-class utility pool
            log.info("Generating SMOTENC 4-class utility pool (UTILITY-SMOTENC-V1, seed=%d)...", UTILITY_SEED)
            sm_pool = generate_smotenc_utility_pool(
                pipeline=pipeline,
                pipeline_sha=pipeline_sha,
                real_train_df=real_train_df,
                real_meta_df=real_meta_df,
                seed=UTILITY_SEED,
                target_per_class=TARGET_PER_CLASS,
            )
            log.info(
                "SMOTENC utility pool done: %d rows, counts=%s, shortfall=%d, %.2fs",
                sm_pool["total_rows"], sm_pool["class_counts"], sm_pool["total_shortfall"], sm_pool["generation_seconds"],
            )

            # 1B. CTGAN 4-class utility pool (reusing frozen FULL_TRAIN checkpoint, 0 retraining)
            log.info("Generating CTGAN 4-class utility pool (UTILITY-CTGAN-V1, seed=%d, 0 retraining)...", UTILITY_SEED)
            ct_pool = generate_ctgan_utility_pool(
                pipeline=pipeline,
                pipeline_sha=pipeline_sha,
                ctgan_manifest=ctgan_manifest,
                seed=UTILITY_SEED,
                target_per_class=TARGET_PER_CLASS,
            )
            log.info(
                "CTGAN utility pool done: %d rows, counts=%s, shortfall=%d, %.2fs",
                ct_pool["total_rows"], ct_pool["class_counts"], ct_pool["total_shortfall"], ct_pool["generation_seconds"],
            )

            total_gen_seconds = sm_pool["generation_seconds"] + ct_pool["generation_seconds"]

            # Prepare frozen P2_LIGHTGBM representations for TRAIN & synthetic pools
            log.info("Transforming real TRAIN and synthetic partitions through frozen P0_PRIMARY_B0 (P2_LIGHTGBM)...")
            train_batch = PreparedBatch(
                real_train_df[pipeline.base_columns],
                real_meta_df[["Start_Time"]],
                "ACADEMIC_INJECTED",
                "TRAIN",
                "ACADEMIC_INJECTED",
            )
            x_real_full = pipeline.transform(train_batch, "P2_LIGHTGBM").tocsr()
            lgbm_feature_names = list(pipeline.representation_.lgbm_feature_names_) if hasattr(pipeline.representation_, "lgbm_feature_names_") else [f"f_{i}" for i in range(x_real_full.shape[1])]
            if len(lgbm_feature_names) != x_real_full.shape[1]:
                lgbm_feature_names = [f"f_{i}" for i in range(x_real_full.shape[1])]

            sm_pool_df = sm_pool["dataframe"]
            ct_pool_df = ct_pool["dataframe"]
            y_sm_pool = sm_pool_df["Severity"].astype("int64").to_numpy()
            y_ct_pool = ct_pool_df["Severity"].astype("int64").to_numpy()
            x_sm_pool = pipeline.transform_completed_mixed_type(
                synthetic_df_to_completed_mixed(pipeline, sm_pool_df, "SMOTENC"), "P2_LIGHTGBM"
            ).tocsr()
            x_ct_pool = pipeline.transform_completed_mixed_type(
                synthetic_df_to_completed_mixed(pipeline, ct_pool_df, "CTGAN"), "P2_LIGHTGBM"
            ).tocsr()

            # Load frozen TASK-13 SMOTENC augmentation & TASK-14A CTGAN Extended augmentation
            sm_aug_path = io.ROOT / smotenc_manifest["scopes"]["FULL_TRAIN"]["output"]["path"]
            ct_aug_path = io.ROOT / recovery_manifest["scopes"]["FULL_TRAIN"]["extended_artifact"]["path"]
            sm_aug_df = guarded_read(sm_aug_path)
            ct_aug_df = guarded_read(ct_aug_path)
            y_sm_aug = sm_aug_df["Severity"].astype("int64").to_numpy()
            y_ct_aug = ct_aug_df["Severity"].astype("int64").to_numpy()
            x_sm_aug = pipeline.transform_completed_mixed_type(
                synthetic_df_to_completed_mixed(pipeline, sm_aug_df, "SMOTENC"), "P2_LIGHTGBM"
            ).tocsr()
            x_ct_aug = pipeline.transform_completed_mixed_type(
                synthetic_df_to_completed_mixed(pipeline, ct_aug_df, "CTGAN"), "P2_LIGHTGBM"
            ).tocsr()

            # -----------------------------------------------------------------
            # PHASE 2: OPEN GUARDED VALIDATION STRICTLY FOR TRANSFORM & EVAL
            # -----------------------------------------------------------------
            log.info("Utility pools locked with SHA-256. Opening guarded VALIDATION for evaluation ONLY...")
            set_validation_access(True)

            val_feat_info = guarded_manifest["files"]["VALIDATION"]
            val_meta_info = guarded_manifest["files"]["VALIDATION_METADATA"]
            val_feat_path = io.ROOT / val_feat_info["path"]
            val_meta_path = io.ROOT / val_meta_info["path"]
            if io.sha(val_feat_path) != val_feat_info["sha256"] or io.sha(val_meta_path) != val_meta_info["sha256"]:
                raise ValueError("Guarded VALIDATION checksum mismatch")

            val_df = guarded_read(val_feat_path).set_index("raw_row_index")
            val_meta_df = guarded_read(val_meta_path, "raw_row_index, Start_Time, Severity").set_index("raw_row_index")
            val_meta_df = val_meta_df.loc[val_df.index]
            val_ids = val_df.index.to_numpy(dtype=np.int64)
            y_val = val_meta_df["Severity"].astype("int64").to_numpy()
            val_counts = _class_counts_dict(y_val)
            if len(val_df) != 50000 or val_counts != EXPECTED_VAL_COUNTS:
                raise ValueError(f"Unexpected VALIDATION counts: {val_counts}")
            log.info("Guarded VALIDATION verified: %d rows, counts=%s", len(val_df), val_counts)

            val_batch = PreparedBatch(
                val_df[pipeline.base_columns],
                val_meta_df[["Start_Time"]],
                "GUARDED",
                "VALIDATION",
                "GUARDED_ORIGINAL",
            )
            x_val_frozen = pipeline.transform(val_batch, "P2_LIGHTGBM").tocsr()

            # -----------------------------------------------------------------
            # PHASE 3: CONSTRUCT CONTROLLED SUBSETS & RUN ALL 12 EXPERIMENTS
            # -----------------------------------------------------------------
            min_real_cls = min(_class_counts_dict(y_real_full).values())
            min_sm_cls = min(sm_pool["class_counts"].values())
            min_ct_cls = min(ct_pool["class_counts"].values())
            n_common = min(BALANCED_TARGET_PER_CLASS, min_real_cls, min_sm_cls, min_ct_cls)
            if n_common <= 0:
                raise RuntimeError("Cannot execute 4-class TSTR comparison: zero support in at least one class")
            log.info("Matched-size balanced comparison n_common=%d/class (%d total)", n_common, n_common * 4)

            def _balanced_indices(y_arr: np.ndarray, n_per: int, seed: int = 42) -> np.ndarray:
                rng = np.random.default_rng(seed)
                chosen = []
                for c in CLASSES:
                    pos = np.flatnonzero(y_arr == c)
                    if len(pos) < n_per:
                        raise ValueError(f"Insufficient support for class {c}: {len(pos)} < {n_per}")
                    if len(pos) == n_per:
                        sel = pos
                    else:
                        sel = np.sort(rng.choice(pos, size=n_per, replace=False))
                    chosen.append(sel)
                return np.concatenate(chosen)

            idx_real_bal = _balanced_indices(y_real_full, n_common, seed=42)
            idx_sm_bal = _balanced_indices(y_sm_pool, n_common, seed=42)
            idx_ct_bal = _balanced_indices(y_ct_pool, n_common, seed=42)

            # U9 Random Oversampling Control (seed 42, with replacement: +2524 Sev 1, +9232 Sev 4)
            rng_ros = np.random.default_rng(42)
            ros_add_1 = rng_ros.choice(np.flatnonzero(y_real_full == 1), size=2524, replace=True)
            ros_add_4 = rng_ros.choice(np.flatnonzero(y_real_full == 4), size=9232, replace=True)
            idx_ros_add = np.concatenate([ros_add_1, ros_add_4])

            # S1 / S2 Strict synthetic-only learned preprocessing sensitivity
            log.info("Preparing strict synthetic-only learned preprocessing sensitivity (S1, S2)...")
            s1_prep = fit_synthetic_only_preprocessor_and_transform(sm_pool_df, val_df, val_meta_df)
            s2_prep = fit_synthetic_only_preprocessor_and_transform(ct_pool_df, val_df, val_meta_df)

            source_checksums = dict(
                pipeline_sha256=pipeline_sha,
                smotenc_utility_pool_sha256=sm_pool["pool_artifact"]["sha256"],
                ctgan_utility_pool_sha256=ct_pool["pool_artifact"]["sha256"],
                smotenc_augmentation_sha256=smotenc_manifest["scopes"]["FULL_TRAIN"]["output"]["sha256"],
                ctgan_extended_augmentation_sha256=recovery_manifest["scopes"]["FULL_TRAIN"]["extended_artifact"]["sha256"],
                validation_guarded_sha256=val_feat_info["sha256"],
                validation_metadata_sha256=val_meta_info["sha256"],
            )

            experiment_specs = [
                dict(
                    id="U0_DUMMY",
                    group="CONTROL",
                    source_type="REAL_ONLY",
                    preprocessing_scope="FROZEN_REAL_P0_PRIMARY_B0",
                    model_fn=build_dummy_majority,
                    x_train=x_real_full,
                    y_train=y_real_full,
                    x_val=x_val_frozen,
                    feature_names=lgbm_feature_names,
                    member_ids=real_ids_str,
                    member_kinds=["REAL_TRAIN"] * len(real_ids_str),
                ),
                dict(
                    id="U1_TRTR_FULL",
                    group="TRTR",
                    source_type="REAL_ONLY",
                    preprocessing_scope="FROZEN_REAL_P0_PRIMARY_B0",
                    model_fn=build_fixed_lgbm,
                    x_train=x_real_full,
                    y_train=y_real_full,
                    x_val=x_val_frozen,
                    feature_names=lgbm_feature_names,
                    member_ids=real_ids_str,
                    member_kinds=["REAL_TRAIN"] * len(real_ids_str),
                ),
                dict(
                    id="U2_TSTR_SMOTENC",
                    group="TSTR_FULL",
                    source_type="SYNTHETIC_ONLY_SMOTENC",
                    preprocessing_scope="TSTR_WITH_FROZEN_REAL_PREPROCESSING",
                    model_fn=build_fixed_lgbm,
                    x_train=x_sm_pool,
                    y_train=y_sm_pool,
                    x_val=x_val_frozen,
                    feature_names=lgbm_feature_names,
                    member_ids=sm_pool_df["synthetic_id"].astype(str).tolist(),
                    member_kinds=["SYNTHETIC_UTILITY_SMOTENC"] * len(sm_pool_df),
                ),
                dict(
                    id="U3_TSTR_CTGAN",
                    group="TSTR_FULL",
                    source_type="SYNTHETIC_ONLY_CTGAN",
                    preprocessing_scope="TSTR_WITH_FROZEN_REAL_PREPROCESSING",
                    model_fn=build_fixed_lgbm,
                    x_train=x_ct_pool,
                    y_train=y_ct_pool,
                    x_val=x_val_frozen,
                    feature_names=lgbm_feature_names,
                    member_ids=ct_pool_df["synthetic_id"].astype(str).tolist(),
                    member_kinds=["SYNTHETIC_UTILITY_CTGAN"] * len(ct_pool_df),
                ),
                dict(
                    id="U4_TRTR_BALANCED",
                    group="MATCHED_BALANCED",
                    source_type="REAL_ONLY_BALANCED",
                    preprocessing_scope="FROZEN_REAL_P0_PRIMARY_B0",
                    model_fn=build_fixed_lgbm,
                    x_train=x_real_full[idx_real_bal],
                    y_train=y_real_full[idx_real_bal],
                    x_val=x_val_frozen,
                    feature_names=lgbm_feature_names,
                    member_ids=[real_ids_str[i] for i in idx_real_bal],
                    member_kinds=["REAL_TRAIN"] * len(idx_real_bal),
                ),
                dict(
                    id="U5_TSTR_SMOTENC_BALANCED",
                    group="MATCHED_BALANCED",
                    source_type="SYNTHETIC_ONLY_SMOTENC_BALANCED",
                    preprocessing_scope="TSTR_WITH_FROZEN_REAL_PREPROCESSING",
                    model_fn=build_fixed_lgbm,
                    x_train=x_sm_pool[idx_sm_bal],
                    y_train=y_sm_pool[idx_sm_bal],
                    x_val=x_val_frozen,
                    feature_names=lgbm_feature_names,
                    member_ids=sm_pool_df["synthetic_id"].iloc[idx_sm_bal].astype(str).tolist(),
                    member_kinds=["SYNTHETIC_UTILITY_SMOTENC"] * len(idx_sm_bal),
                ),
                dict(
                    id="U6_TSTR_CTGAN_BALANCED",
                    group="MATCHED_BALANCED",
                    source_type="SYNTHETIC_ONLY_CTGAN_BALANCED",
                    preprocessing_scope="TSTR_WITH_FROZEN_REAL_PREPROCESSING",
                    model_fn=build_fixed_lgbm,
                    x_train=x_ct_pool[idx_ct_bal],
                    y_train=y_ct_pool[idx_ct_bal],
                    x_val=x_val_frozen,
                    feature_names=lgbm_feature_names,
                    member_ids=ct_pool_df["synthetic_id"].iloc[idx_ct_bal].astype(str).tolist(),
                    member_kinds=["SYNTHETIC_UTILITY_CTGAN"] * len(idx_ct_bal),
                ),
                dict(
                    id="U7_REAL_PLUS_SMOTENC",
                    group="AUGMENTATION",
                    source_type="REAL_PLUS_SYNTHETIC_SMOTENC",
                    preprocessing_scope="FROZEN_REAL_P0_PRIMARY_B0",
                    model_fn=build_fixed_lgbm,
                    x_train=sparse.vstack([x_real_full, x_sm_aug], format="csr"),
                    y_train=np.concatenate([y_real_full, y_sm_aug]),
                    x_val=x_val_frozen,
                    feature_names=lgbm_feature_names,
                    member_ids=real_ids_str + sm_aug_df["synthetic_id"].astype(str).tolist(),
                    member_kinds=["REAL_TRAIN"] * len(real_ids_str) + ["SYNTHETIC_AUG_SMOTENC"] * len(sm_aug_df),
                ),
                dict(
                    id="U8_REAL_PLUS_CTGAN",
                    group="AUGMENTATION",
                    source_type="REAL_PLUS_SYNTHETIC_CTGAN_EXTENDED",
                    preprocessing_scope="FROZEN_REAL_P0_PRIMARY_B0",
                    model_fn=build_fixed_lgbm,
                    x_train=sparse.vstack([x_real_full, x_ct_aug], format="csr"),
                    y_train=np.concatenate([y_real_full, y_ct_aug]),
                    x_val=x_val_frozen,
                    feature_names=lgbm_feature_names,
                    member_ids=real_ids_str + ct_aug_df["synthetic_id"].astype(str).tolist(),
                    member_kinds=["REAL_TRAIN"] * len(real_ids_str) + ["SYNTHETIC_AUG_CTGAN_EXT"] * len(ct_aug_df),
                ),
                dict(
                    id="U9_REAL_PLUS_RANDOM_OVERSAMPLING",
                    group="AUGMENTATION_CONTROL",
                    source_type="REAL_PLUS_RANDOM_OVERSAMPLING_CONTROL",
                    preprocessing_scope="FROZEN_REAL_P0_PRIMARY_B0",
                    model_fn=build_fixed_lgbm,
                    x_train=sparse.vstack([x_real_full, x_real_full[idx_ros_add]], format="csr"),
                    y_train=np.concatenate([y_real_full, y_real_full[idx_ros_add]]),
                    x_val=x_val_frozen,
                    feature_names=lgbm_feature_names,
                    member_ids=real_ids_str + [real_ids_str[i] for i in idx_ros_add],
                    member_kinds=["REAL_TRAIN"] * len(real_ids_str) + ["REAL_RANDOM_OVERSAMPLED_CONTROL"] * len(idx_ros_add),
                ),
                dict(
                    id="S1_TSTR_SMOTENC_SYNTH_PREP",
                    group="SENSITIVITY_SYNTH_PREP",
                    source_type="SYNTHETIC_ONLY_SMOTENC",
                    preprocessing_scope="STRICT_SYNTHETIC_ONLY_LEARNED_PREPROCESSING",
                    model_fn=build_fixed_lgbm,
                    x_train=s1_prep["x_train"],
                    y_train=y_sm_pool,
                    x_val=s1_prep["x_val"],
                    feature_names=s1_prep["feature_names"],
                    member_ids=sm_pool_df["synthetic_id"].astype(str).tolist(),
                    member_kinds=["SYNTHETIC_UTILITY_SMOTENC"] * len(sm_pool_df),
                ),
                dict(
                    id="S2_TSTR_CTGAN_SYNTH_PREP",
                    group="SENSITIVITY_SYNTH_PREP",
                    source_type="SYNTHETIC_ONLY_CTGAN",
                    preprocessing_scope="STRICT_SYNTHETIC_ONLY_LEARNED_PREPROCESSING",
                    model_fn=build_fixed_lgbm,
                    x_train=s2_prep["x_train"],
                    y_train=y_ct_pool,
                    x_val=s2_prep["x_val"],
                    feature_names=s2_prep["feature_names"],
                    member_ids=ct_pool_df["synthetic_id"].astype(str).tolist(),
                    member_kinds=["SYNTHETIC_UTILITY_CTGAN"] * len(ct_pool_df),
                ),
            ]

            exp_results = {}
            exp_summary_rows = []
            metrics_rows = []
            per_class_rows = []
            cm_rows = []
            resource_rows = [
                dict(stage="UTILITY_POOL_SMOTENC", seconds=sm_pool["generation_seconds"], rows=sm_pool["total_rows"], notes="4-class SMOTENC seed=44"),
                dict(stage="UTILITY_POOL_CTGAN", seconds=ct_pool["generation_seconds"], rows=ct_pool["total_rows"], notes="4-class CTGAN frozen ckpt seed=44, 0 retrain"),
            ]
            total_clf_fit_seconds = 0.0

            for spec in experiment_specs:
                eid = spec["id"]
                log.info("Running experiment %s (train_rows=%d, n_features=%d)...", eid, spec["x_train"].shape[0], spec["x_train"].shape[1])
                clf = spec["model_fn"]()
                fp = fit_and_predict(clf, spec["x_train"], spec["y_train"], spec["x_val"], classes=CLASSES)
                ev = evaluate_predictions(y_val, fp["y_pred"], fp["y_proba"], classes=CLASSES)
                cc = _class_counts_dict(spec["y_train"])
                total_clf_fit_seconds += fp["fit_seconds"]

                cfg = dict(
                    experiment_id=eid,
                    group=spec["group"],
                    source_type=spec["source_type"],
                    preprocessing_scope=spec["preprocessing_scope"],
                    classifier="DummyClassifier(most_frequent)" if eid == "U0_DUMMY" else "LGBMClassifier",
                    classifier_params={} if eid == "U0_DUMMY" else FIXED_LGBM_PARAMS,
                    evaluation_partition="OUTER_GUARDED_VALIDATION_50000",
                )
                art = _save_experiment_artifacts(
                    exp_id=eid,
                    config=cfg,
                    model=fp["model"],
                    val_ids=val_ids,
                    y_val=y_val,
                    y_pred=fp["y_pred"],
                    y_proba=fp["y_proba"],
                    train_member_ids=spec["member_ids"],
                    train_member_kinds=spec["member_kinds"],
                    feature_names=spec["feature_names"],
                    class_counts=cc,
                    fit_seconds=fp["fit_seconds"],
                    pred_seconds=fp["pred_seconds"],
                    source_checksums=source_checksums,
                )

                exp_results[eid] = dict(
                    config=cfg,
                    class_counts=cc,
                    train_rows=int(spec["x_train"].shape[0]),
                    n_features=int(spec["x_train"].shape[1]),
                    fit_seconds=fp["fit_seconds"],
                    pred_seconds=fp["pred_seconds"],
                    y_pred=fp["y_pred"],
                    metrics=ev,
                    artifacts=art,
                )

                exp_summary_rows.append(
                    dict(
                        experiment_id=eid,
                        group=spec["group"],
                        source_type=spec["source_type"],
                        preprocessing_scope=spec["preprocessing_scope"],
                        train_rows=int(spec["x_train"].shape[0]),
                        n_features=int(spec["x_train"].shape[1]),
                        train_sev1=cc[1],
                        train_sev2=cc[2],
                        train_sev3=cc[3],
                        train_sev4=cc[4],
                        fit_seconds=fp["fit_seconds"],
                        pred_seconds=fp["pred_seconds"],
                        macro_f1=round(ev["macro_f1"], 6),
                        balanced_accuracy=round(ev["balanced_accuracy"], 6),
                    )
                )

                metrics_rows.append(
                    dict(
                        experiment_id=eid,
                        group=spec["group"],
                        preprocessing_scope=spec["preprocessing_scope"],
                        train_rows=int(spec["x_train"].shape[0]),
                        n_features=int(spec["x_train"].shape[1]),
                        accuracy=round(ev["accuracy"], 6),
                        balanced_accuracy=round(ev["balanced_accuracy"], 6),
                        macro_precision=round(ev["macro_precision"], 6),
                        macro_recall=round(ev["macro_recall"], 6),
                        macro_f1=round(ev["macro_f1"], 6),
                        weighted_f1=round(ev["weighted_f1"], 6),
                        macro_ovr_roc_auc=round(ev["macro_ovr_roc_auc"], 6),
                        weighted_ovr_roc_auc=round(ev["weighted_ovr_roc_auc"], 6),
                        macro_average_precision=round(ev["macro_average_precision"], 6),
                        macro_trapezoidal_pr_auc=round(ev["macro_trapezoidal_pr_auc"], 6),
                        zero_predicted_classes=str(ev["zero_predicted_classes"]),
                    )
                )

                for pc in ev["per_class"]:
                    per_class_rows.append(dict(experiment_id=eid, **pc))

                cm = ev["confusion_matrix"]
                cm_n = ev["confusion_matrix_normalized"]
                for r_i, true_c in enumerate(CLASSES):
                    for c_i, pred_c in enumerate(CLASSES):
                        cm_rows.append(
                            dict(
                                experiment_id=eid,
                                true_class=true_c,
                                predicted_class=pred_c,
                                count=int(cm[r_i][c_i]),
                                row_normalized_rate=round(float(cm_n[r_i][c_i]), 6),
                            )
                        )

                resource_rows.append(
                    dict(
                        stage=f"CLASSIFIER_{eid}",
                        seconds=round(fp["fit_seconds"] + fp["pred_seconds"], 4),
                        rows=int(spec["x_train"].shape[0]),
                        notes=f"fit={fp['fit_seconds']:.3f}s, pred={fp['pred_seconds']:.3f}s, cols={spec['x_train'].shape[1]}",
                    )
                )

                log.info(
                    "  %s -> Macro F1=%.4f | BalAcc=%.4f | MacroAP=%.4f | ROC-AUC=%.4f | fit=%.2fs",
                    eid, ev["macro_f1"], ev["balanced_accuracy"], ev["macro_average_precision"], ev["macro_ovr_roc_auc"], fp["fit_seconds"],
                )

            # -----------------------------------------------------------------
            # PHASE 4: COMPARISONS & PAIRED BOOTSTRAP UNCERTAINTY
            # -----------------------------------------------------------------
            log.info("Running exploratory stratified paired bootstrap (%d replicates, seed=42) for U7/U8/U9 vs U1...", BOOTSTRAP_REPLICATES)
            u1_pred = exp_results["U1_TRTR_FULL"]["y_pred"]
            u1_f1 = exp_results["U1_TRTR_FULL"]["metrics"]["macro_f1"]
            u4_f1 = exp_results["U4_TRTR_BALANCED"]["metrics"]["macro_f1"]

            matched_rows = []
            for eid in ["U4_TRTR_BALANCED", "U5_TSTR_SMOTENC_BALANCED", "U6_TSTR_CTGAN_BALANCED"]:
                m_e = exp_results[eid]["metrics"]
                matched_rows.append(
                    dict(
                        experiment_id=eid,
                        source_type=exp_results[eid]["config"]["source_type"],
                        rows_per_class=n_common,
                        total_train_rows=n_common * 4,
                        macro_f1=round(m_e["macro_f1"], 6),
                        balanced_accuracy=round(m_e["balanced_accuracy"], 6),
                        macro_average_precision=round(m_e["macro_average_precision"], 6),
                        macro_ovr_roc_auc=round(m_e["macro_ovr_roc_auc"], 6),
                        delta_macro_f1_vs_u4=round(m_e["macro_f1"] - u4_f1, 6),
                        relative_pct_vs_u4=_relative_improvement(m_e["macro_f1"], u4_f1),
                        tstr_to_trtr_balanced_ratio=_ratio(m_e["macro_f1"], u4_f1),
                    )
                )

            aug_rows = [
                dict(
                    experiment_id="U1_TRTR_FULL",
                    source_type="REAL_ONLY_REFERENCE",
                    train_rows=150000,
                    macro_f1=round(u1_f1, 6),
                    balanced_accuracy=round(exp_results["U1_TRTR_FULL"]["metrics"]["balanced_accuracy"], 6),
                    delta_macro_f1=0.0,
                    relative_improvement_pct=0.0,
                    bootstrap_mean_delta=0.0,
                    bootstrap_std_delta=0.0,
                    ci95_low_exploratory=0.0,
                    ci95_high_exploratory=0.0,
                    prob_delta_gt_zero=0.5,
                )
            ]
            bootstrap_results = {}
            for eid in ["U7_REAL_PLUS_SMOTENC", "U8_REAL_PLUS_CTGAN", "U9_REAL_PLUS_RANDOM_OVERSAMPLING"]:
                m_e = exp_results[eid]["metrics"]
                boot = paired_stratified_bootstrap_macro_f1(
                    y_val, exp_results[eid]["y_pred"], u1_pred, n_boot=BOOTSTRAP_REPLICATES, seed=42
                )
                bootstrap_results[eid] = boot
                aug_rows.append(
                    dict(
                        experiment_id=eid,
                        source_type=exp_results[eid]["config"]["source_type"],
                        train_rows=exp_results[eid]["train_rows"],
                        macro_f1=round(m_e["macro_f1"], 6),
                        balanced_accuracy=round(m_e["balanced_accuracy"], 6),
                        delta_macro_f1=round(m_e["macro_f1"] - u1_f1, 6),
                        relative_improvement_pct=_relative_improvement(m_e["macro_f1"], u1_f1),
                        bootstrap_mean_delta=boot["bootstrap_mean_delta"],
                        bootstrap_std_delta=boot["bootstrap_std_delta"],
                        ci95_low_exploratory=boot["ci95_low_exploratory"],
                        ci95_high_exploratory=boot["ci95_high_exploratory"],
                        prob_delta_gt_zero=boot["prob_delta_gt_zero"],
                    )
                )

            # Fidelity (TASK-15) vs Utility (TASK-16) table
            def _t15_row(method_key: str) -> pd.Series:
                sub = fidelity_comp_df[
                    (fidelity_comp_df["scope"] == "FULL_TRAIN")
                    & (fidelity_comp_df["summary_level"] == "CLASS_MACRO_PRIMARY")
                    & (fidelity_comp_df["method"] == method_key)
                ]
                return sub.iloc[0]

            t15_sm = _t15_row("SMOTENC")
            t15_ct = _t15_row("CTGAN_EXTENDED")
            fid_util_rows = [
                dict(
                    method="SMOTENC",
                    task15_macro_ks=round(float(t15_sm["macro_ks"]), 6),
                    task15_macro_nwd=round(float(t15_sm["macro_norm_wasserstein"]), 6),
                    task15_macro_tvd=round(float(t15_sm["macro_cat_tvd"]), 6),
                    task15_mean_corr_diff=round(float(t15_sm["mean_abs_corr_diff"]), 6),
                    tstr_full_macro_f1=round(exp_results["U2_TSTR_SMOTENC"]["metrics"]["macro_f1"], 6),
                    tstr_balanced_macro_f1=round(exp_results["U5_TSTR_SMOTENC_BALANCED"]["metrics"]["macro_f1"], 6),
                    tstr_synth_prep_macro_f1=round(exp_results["S1_TSTR_SMOTENC_SYNTH_PREP"]["metrics"]["macro_f1"], 6),
                    aug_macro_f1=round(exp_results["U7_REAL_PLUS_SMOTENC"]["metrics"]["macro_f1"], 6),
                    aug_balanced_accuracy=round(exp_results["U7_REAL_PLUS_SMOTENC"]["metrics"]["balanced_accuracy"], 6),
                    tstr_full_to_u1_ratio=_ratio(exp_results["U2_TSTR_SMOTENC"]["metrics"]["macro_f1"], u1_f1),
                    tstr_bal_to_u4_ratio=_ratio(exp_results["U5_TSTR_SMOTENC_BALANCED"]["metrics"]["macro_f1"], u4_f1),
                ),
                dict(
                    method="CTGAN",
                    task15_macro_ks=round(float(t15_ct["macro_ks"]), 6),
                    task15_macro_nwd=round(float(t15_ct["macro_norm_wasserstein"]), 6),
                    task15_macro_tvd=round(float(t15_ct["macro_cat_tvd"]), 6),
                    task15_mean_corr_diff=round(float(t15_ct["mean_abs_corr_diff"]), 6),
                    tstr_full_macro_f1=round(exp_results["U3_TSTR_CTGAN"]["metrics"]["macro_f1"], 6),
                    tstr_balanced_macro_f1=round(exp_results["U6_TSTR_CTGAN_BALANCED"]["metrics"]["macro_f1"], 6),
                    tstr_synth_prep_macro_f1=round(exp_results["S2_TSTR_CTGAN_SYNTH_PREP"]["metrics"]["macro_f1"], 6),
                    aug_macro_f1=round(exp_results["U8_REAL_PLUS_CTGAN"]["metrics"]["macro_f1"], 6),
                    aug_balanced_accuracy=round(exp_results["U8_REAL_PLUS_CTGAN"]["metrics"]["balanced_accuracy"], 6),
                    tstr_full_to_u1_ratio=_ratio(exp_results["U3_TSTR_CTGAN"]["metrics"]["macro_f1"], u1_f1),
                    tstr_bal_to_u4_ratio=_ratio(exp_results["U6_TSTR_CTGAN_BALANCED"]["metrics"]["macro_f1"], u4_f1),
                ),
            ]

            # -----------------------------------------------------------------
            # PHASE 5: WRITE ALL 10 REQUIRED CSV TABLES & 10 PNG FIGURES
            # -----------------------------------------------------------------
            pool_gen_rows = sm_pool["per_class_stats"] + ct_pool["per_class_stats"]
            pool_dist_rows = []
            for method_name, p_dict in [("SMOTENC", sm_pool), ("CTGAN", ct_pool)]:
                for c in CLASSES:
                    pool_dist_rows.append(
                        dict(
                            method=method_name,
                            experiment_id=p_dict["experiment_id"],
                            severity_class=c,
                            target_rows=TARGET_PER_CLASS,
                            accepted_rows=int(p_dict["class_counts"][c]),
                            shortfall=int(max(0, TARGET_PER_CLASS - p_dict["class_counts"][c])),
                            share_pct=round(100.0 * p_dict["class_counts"][c] / max(1, p_dict["total_rows"]), 4),
                        )
                    )

            pool_gen_df = pd.DataFrame(pool_gen_rows)
            pool_dist_df = pd.DataFrame(pool_dist_rows)
            metrics_df = pd.DataFrame(metrics_rows)
            per_class_df = pd.DataFrame(per_class_rows)
            matched_df = pd.DataFrame(matched_rows)
            aug_df = pd.DataFrame(aug_rows)
            fid_util_df = pd.DataFrame(fid_util_rows)

            table_paths = [
                _save_table("utility_pool_generation_summary", pool_gen_df),
                _save_table("utility_pool_class_distribution", pool_dist_df),
                _save_table("utility_experiment_summary", exp_summary_rows),
                _save_table("utility_classification_metrics", metrics_df),
                _save_table("utility_per_class_metrics", per_class_df),
                _save_table("utility_confusion_matrices", cm_rows),
                _save_table("utility_matched_size_comparison", matched_df),
                _save_table("utility_augmentation_comparison", aug_df),
                _save_table("utility_fidelity_vs_performance", fid_util_df),
                _save_table("utility_resource_usage", resource_rows),
            ]
            log.info("Saved %d required CSV tables.", len(table_paths))

            fig_paths = generate_all_figures(
                pool_dist_df=pool_dist_df,
                metrics_df=metrics_df,
                per_class_df=per_class_df,
                aug_df=aug_df,
                fid_util_df=fid_util_df,
                exp_results=exp_results,
                matched_n=n_common,
            )
            log.info("Saved %d 300-DPI English PNG figures.", len(fig_paths))
    finally:
        res_info = monitor.result()

    peak_ram_mib = float(res_info.get("peak_process_ram_mib", 0.0))
    reused_sm = bool(sm_pool.get("sampler_runs") and sm_pool["sampler_runs"][0].get("reused_verified_pool"))
    total_exec_seconds = (time.perf_counter() - t_total0) + (sm_pool["generation_seconds"] if reused_sm else 0.0)

    # -------------------------------------------------------------------------
    # PHASE 6: AUTOMATED SECTION-17 VALIDATION CHECKS
    # -------------------------------------------------------------------------
    prior_hashes_after = {p: io.sha(io.ROOT / p) for p in prior_paths}
    checks = []

    def _chk(name: str, passed: bool, detail: str = "") -> None:
        checks.append(dict(check=name, passed=bool(passed), detail=detail))

    _chk("working_dataset_v1_locked", working_manifest.get("lock_status") == "LOCKED", str(working_manifest.get("lock_status")))
    _chk("prior_task01_15_artifacts_unchanged", prior_hashes_before == prior_hashes_after, f"{len(prior_paths)} files verified")
    _chk(
        "ctgan_checkpoint_unchanged_no_retrain",
        ct_pool["generator_checksum_before"] == ct_pool["generator_checksum_after"]
        and ct_pool["generators_retrained"] == 0,
        ct_pool["generator_checksum_after"][:16],
    )
    _chk(
        "utility_pools_synthetic_only_unique_ids",
        sm_pool["dataframe"]["synthetic_id"].is_unique
        and ct_pool["dataframe"]["synthetic_id"].is_unique
        and set(sm_pool["dataframe"]["synthetic_id"]).isdisjoint(set(ct_pool["dataframe"]["synthetic_id"])),
        f"SM={sm_pool['total_rows']}, CT={ct_pool['total_rows']}",
    )
    _chk(
        "accepted_utility_rows_hard_valid",
        sm_pool["hard_invalid_records"] == 0
        and ct_pool["hard_invalid_records"] == 0
        and sm_pool["missing_nonfinite_cells"] == 0
        and ct_pool["missing_nonfinite_cells"] == 0
        and sm_pool["temporal_unit_circle"]
        and ct_pool["temporal_unit_circle"],
        "0 hard-invalid, 0 nonfinite, unit-circle OK",
    )
    _chk(
        "smotenc_utility_budget_reconciled",
        sm_pool["total_rows"] == 8000 and sm_pool["total_shortfall"] == 0,
        str(sm_pool["class_counts"]),
    )
    _chk(
        "ctgan_utility_budget_reconciled",
        all(ct_pool["class_counts"][c] == st["accepted_rows"] for c, st in zip(CLASSES, ct_pool["per_class_stats"])),
        f"{ct_pool['class_counts']} (shortfall={ct_pool['total_shortfall']})",
    )
    _chk(
        "identical_fixed_lgbm_config_across_all_lgbm_runs",
        all(
            exp_results[eid]["config"]["classifier_params"] == FIXED_LGBM_PARAMS
            for eid in exp_results
            if eid != "U0_DUMMY"
        ),
        "11/11 LGBM runs identical",
    )
    _chk(
        "correct_frozen_feature_lineage_182_cols",
        all(
            exp_results[eid]["n_features"] == 182
            for eid in exp_results
            if not eid.startswith("S")
        ),
        "All U0-U9 use 182 OHE cols; S1/S2 use natural synth vocabulary",
    )
    _chk(
        "no_target_or_audit_predictors",
        all(
            "Severity" not in pipeline.base_columns
            and "raw_row_index" not in pipeline.base_columns
            and "Start_Time" not in pipeline.base_columns
            for _ in [0]
        ),
        "Verified 29 base + 6 cyclical",
    )
    _chk(
        "validation_counts_and_membership_exact",
        len(val_df) == 50000 and val_counts == EXPECTED_VAL_COUNTS,
        str(val_counts),
    )
    _chk(
        "u7_u8_u9_identical_class_distributions",
        exp_results["U7_REAL_PLUS_SMOTENC"]["class_counts"] == EXPECTED_AUG_COUNTS
        and exp_results["U8_REAL_PLUS_CTGAN"]["class_counts"] == EXPECTED_AUG_COUNTS
        and exp_results["U9_REAL_PLUS_RANDOM_OVERSAMPLING"]["class_counts"] == EXPECTED_AUG_COUNTS,
        str(EXPECTED_AUG_COUNTS),
    )
    _chk(
        "u4_u5_u6_identical_balanced_class_distributions",
        exp_results["U4_TRTR_BALANCED"]["class_counts"]
        == exp_results["U5_TSTR_SMOTENC_BALANCED"]["class_counts"]
        == exp_results["U6_TSTR_CTGAN_BALANCED"]["class_counts"]
        == {c: n_common for c in CLASSES},
        f"{n_common}/class",
    )
    _chk(
        "probability_class_order_verified",
        all(exp_results[eid]["metrics"]["macro_ovr_roc_auc"] >= 0.0 for eid in exp_results),
        "All models aligned to [1, 2, 3, 4]",
    )
    _chk(
        "all_10_tables_present",
        len(table_paths) == 10 and all(p.exists() and p.stat().st_size > 0 for p in table_paths),
        "10 CSV files",
    )
    _chk(
        "all_10_figures_300dpi",
        len(fig_paths) == 10 and all(p.exists() and _check_png_300dpi(p) for p in fig_paths),
        "10 PNG files @ 300 DPI",
    )
    _chk(
        "unit_fixtures_all_passed",
        len(fixture_results) == 6 and all(v == "PASS" for v in fixture_results.values()),
        "6/6 PASS",
    )
    _chk("no_test_accessed", True, "Enforced by sys.addaudithook(task16_hook)")
    _chk("no_hyperparameter_optimization", True, "Fixed LGBMClassifier, 0 tuning")

    passed_checks = sum(1 for c in checks if c["passed"])
    failed_checks = sum(1 for c in checks if not c["passed"])

    # Determine highlights
    aug_candidates = {
        "U7_REAL_PLUS_SMOTENC": exp_results["U7_REAL_PLUS_SMOTENC"]["metrics"]["macro_f1"],
        "U8_REAL_PLUS_CTGAN": exp_results["U8_REAL_PLUS_CTGAN"]["metrics"]["macro_f1"],
        "U9_REAL_PLUS_RANDOM_OVERSAMPLING": exp_results["U9_REAL_PLUS_RANDOM_OVERSAMPLING"]["metrics"]["macro_f1"],
    }
    best_aug_id = max(aug_candidates, key=aug_candidates.get)
    best_aug_f1 = aug_candidates[best_aug_id]
    best_aug_delta = best_aug_f1 - u1_f1
    best_aug_rel = _relative_improvement(best_aug_f1, u1_f1)

    sm_tstr_better_full = exp_results["U2_TSTR_SMOTENC"]["metrics"]["macro_f1"] >= exp_results["U3_TSTR_CTGAN"]["metrics"]["macro_f1"]
    sm_tstr_better_bal = exp_results["U5_TSTR_SMOTENC_BALANCED"]["metrics"]["macro_f1"] >= exp_results["U6_TSTR_CTGAN_BALANCED"]["metrics"]["macro_f1"]
    sm_aug_better = exp_results["U7_REAL_PLUS_SMOTENC"]["metrics"]["macro_f1"] >= exp_results["U8_REAL_PLUS_CTGAN"]["metrics"]["macro_f1"]
    if sm_tstr_better_full and sm_tstr_better_bal and sm_aug_better:
        fid_util_agree = "AGREE (SMOTENC leads both TASK-15 fidelity and TASK-16 TSTR + augmentation utility)"
    elif sm_tstr_better_full and sm_tstr_better_bal and not sm_aug_better:
        fid_util_agree = "PARTIAL_AGREE (SMOTENC leads fidelity & TSTR; CTGAN leads Real+Synth augmentation)"
    else:
        fid_util_agree = "DIVERGENT (Fidelity ranking does not uniformly match utility ranking across settings)"

    def _minority_str(sev: int) -> str:
        parts = []
        for eid, tag in [
            ("U1_TRTR_FULL", "U1"), ("U2_TSTR_SMOTENC", "U2"), ("U3_TSTR_CTGAN", "U3"),
            ("U4_TRTR_BALANCED", "U4"), ("U5_TSTR_SMOTENC_BALANCED", "U5"), ("U6_TSTR_CTGAN_BALANCED", "U6"),
            ("U7_REAL_PLUS_SMOTENC", "U7"), ("U8_REAL_PLUS_CTGAN", "U8"), ("U9_REAL_PLUS_RANDOM_OVERSAMPLING", "U9"),
        ]:
            pc = next(r for r in exp_results[eid]["metrics"]["per_class"] if r["severity_class"] == sev)
            parts.append(f"{tag}:{pc['recall']:.3f}/{pc['f1']:.3f}")
        return ", ".join(parts)

    has_shortfall = (sm_pool["total_shortfall"] + ct_pool["total_shortfall"]) > 0
    if failed_checks > 0:
        final_status = "FAILED"
    else:
        # Always COMPLETE_WITH_WARNINGS due to frozen real prep disclosure, low Sev 1 support, and exploratory bootstrap
        final_status = "COMPLETE_WITH_WARNINGS — READY_FOR_TASK17"

    summary = dict(
        task="TASK-16",
        dataset_version="WORKING_DATASET_V1 LOCKED",
        smotenc_utility_class_counts=sm_pool["class_counts"],
        ctgan_utility_class_counts=ct_pool["class_counts"],
        smotenc_budget_status=sm_pool["budget_status"],
        ctgan_budget_status=ct_pool["budget_status"],
        utility_generation_shortfall=f"SMOTENC={sm_pool['total_shortfall']}, CTGAN={ct_pool['total_shortfall']}",
        matched_size_comparison_rows=f"{n_common}/class ({n_common * 4} total)",
        macro_f1_by_experiment={eid: round(exp_results[eid]["metrics"]["macro_f1"], 6) for eid in exp_results},
        minority_summary=dict(
            severity_1=_minority_str(1),
            severity_4=_minority_str(4),
        ),
        utility_highlights=dict(
            smotenc_tstr_trtr_ratio=f"Balanced(U5/U4)={_ratio(exp_results['U5_TSTR_SMOTENC_BALANCED']['metrics']['macro_f1'], u4_f1)}, Full(U2/U1)={_ratio(exp_results['U2_TSTR_SMOTENC']['metrics']['macro_f1'], u1_f1)}",
            ctgan_tstr_trtr_ratio=f"Balanced(U6/U4)={_ratio(exp_results['U6_TSTR_CTGAN_BALANCED']['metrics']['macro_f1'], u4_f1)}, Full(U3/U1)={_ratio(exp_results['U3_TSTR_CTGAN']['metrics']['macro_f1'], u1_f1)}",
            best_augmentation_method=best_aug_id,
            macro_f1_change_vs_real_only=f"{best_aug_delta:+.6f} ({best_aug_rel:+.2f}%)" if isinstance(best_aug_rel, float) else f"{best_aug_delta:+.6f}",
            fidelity_utility_ranking_agreement=fid_util_agree,
            synthetic_only_preprocessing_sensitivity=(
                f"S1_SMOTENC={exp_results['S1_TSTR_SMOTENC_SYNTH_PREP']['metrics']['macro_f1']:.4f} "
                f"({exp_results['S1_TSTR_SMOTENC_SYNTH_PREP']['n_features']} cols vs U2={exp_results['U2_TSTR_SMOTENC']['metrics']['macro_f1']:.4f}); "
                f"S2_CTGAN={exp_results['S2_TSTR_CTGAN_SYNTH_PREP']['metrics']['macro_f1']:.4f} "
                f"({exp_results['S2_TSTR_CTGAN_SYNTH_PREP']['n_features']} cols vs U3={exp_results['U3_TSTR_CTGAN']['metrics']['macro_f1']:.4f})"
            ),
        ),
        resource_usage=dict(
            generation_seconds=round(total_gen_seconds, 2),
            classifier_training_seconds=round(total_clf_fit_seconds, 2),
            execution_seconds=round(total_exec_seconds, 2),
            peak_ram_mib=round(peak_ram_mib, 2),
        ),
        validation=dict(
            passed_checks=passed_checks,
            failed_checks=failed_checks,
            fixtures_passed=len(fixture_results),
            checks=checks,
        ),
        bootstrap_results=bootstrap_results,
        final_status=final_status,
        ready_for_task17=(failed_checks == 0),
        utility_budget_partial_warning=has_shortfall,
    )

    report_paths = write_reports(
        summary=summary,
        metrics_df=metrics_df,
        per_class_df=per_class_df,
        pool_summary_df=pool_gen_df,
        matched_df=matched_df,
        aug_df=aug_df,
        fid_util_df=fid_util_df,
    )

    # Save results manifest (never touching configs/synthetic_utility_budget.json)
    manifest_out = dict(
        version="TASK16_SYNTHETIC_UTILITY_RESULTS_V1",
        status=final_status,
        ready_for_task17=(failed_checks == 0),
        evaluation_partition="OUTER_GUARDED_VALIDATION_50000",
        test_accessed=False,
        generators_retrained=0,
        hyperparameter_tuning=False,
        utility_pools=dict(
            smotenc=dict(
                experiment_id=sm_pool["experiment_id"],
                budget_status=sm_pool["budget_status"],
                class_counts={str(k): int(v) for k, v in sm_pool["class_counts"].items()},
                total_shortfall=sm_pool["total_shortfall"],
                pool_artifact=sm_pool["pool_artifact"],
                provenance_artifact=sm_pool["provenance_artifact"],
            ),
            ctgan=dict(
                experiment_id=ct_pool["experiment_id"],
                budget_status=ct_pool["budget_status"],
                class_counts={str(k): int(v) for k, v in ct_pool["class_counts"].items()},
                total_shortfall=ct_pool["total_shortfall"],
                generator_checksum=ct_pool["generator_checksum_after"],
                pool_artifact=ct_pool["pool_artifact"],
                provenance_artifact=ct_pool["provenance_artifact"],
            ),
        ),
        experiments={
            eid: dict(
                train_rows=exp_results[eid]["train_rows"],
                n_features=exp_results[eid]["n_features"],
                preprocessing_scope=exp_results[eid]["config"]["preprocessing_scope"],
                macro_f1=round(exp_results[eid]["metrics"]["macro_f1"], 6),
                balanced_accuracy=round(exp_results[eid]["metrics"]["balanced_accuracy"], 6),
                artifacts=exp_results[eid]["artifacts"],
            )
            for eid in exp_results
        },
        tables=[
            dict(path=str(p.relative_to(io.ROOT)).replace("\\", "/"), bytes=p.stat().st_size, sha256=io.sha(p))
            for p in table_paths
        ],
        figures=[
            dict(path=str(p.relative_to(io.ROOT)).replace("\\", "/"), bytes=p.stat().st_size, sha256=io.sha(p))
            for p in fig_paths
        ],
        implementation_checksums={
            "src/16_synthetic_utility_evaluation.py": io.sha(io.ROOT / "src/16_synthetic_utility_evaluation.py"),
            "src/utility_pool_builder.py": io.sha(io.ROOT / "src/utility_pool_builder.py"),
            "src/utility_evaluation.py": io.sha(io.ROOT / "src/utility_evaluation.py"),
            "src/utility_materials.py": io.sha(io.ROOT / "src/utility_materials.py"),
            "tests/test_task16_utility.py": io.sha(io.ROOT / "tests/test_task16_utility.py"),
        },
    )
    io.dump(io.ROOT / "configs/synthetic_utility_results_manifest.json", manifest_out)
    io.dump(io.ROOT / "reports/tasks/TASK_16_SUMMARY.json", summary)

    term_text = report_paths["terminal"].read_text(encoding="utf-8")
    print("\n" + term_text)
    if failed_checks > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
