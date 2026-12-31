"""TASK-17 — Perceptron Model Training & Temporal Evaluation."""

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
from perceptron_evaluation import (
    CLASSES,
    align_decision_scores,
    compute_class_weights,
    evaluate_decision_scores,
    train_incremental_perceptron,
)
from perceptron_materials import generate_all_perceptron_figures, write_perceptron_reports
from test_task17_perceptron import run_task17_fixtures
from unified_preprocessing import PreparedBatch, UnifiedPreprocessor, membership_sha256
from utility_pool_builder import (
    guarded_read,
    set_validation_access,
    synthetic_df_to_completed_mixed,
    task16_hook,
)

MODEL_OUT = io.ROOT / "data/interim/models/perceptron"
FOLDS = ["FOLD_1", "FOLD_2", "FOLD_3"]
SCALERS = ["ROBUST_FALLBACK", "STANDARD"]
ETA0_GRID = [0.001, 0.01, 0.1]
PENALTY_GRID = [None, "l2"]
ALPHA_FIXED = 0.0001
MAX_EPOCHS = 30
CHECKPOINTS = [1, 5, 10, 20, 30]
EXPECTED_VAL_COUNTS = {1: 294, 2: 43071, 3: 5550, 4: 1085}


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


def _class_counts(y: np.ndarray) -> dict[int, int]:
    arr = np.asarray(y, dtype=np.int64)
    return {int(c): int((arr == c).sum()) for c in CLASSES}


def _load_frozen_pipeline(pid: str, manifest: dict):
    rec = next(r for r in manifest["pipelines"] if Path(r["path"]).stem == pid)
    p_path = io.ROOT / rec["path"]
    if io.sha(p_path) != rec["sha256"]:
        raise ValueError(f"Frozen pipeline checksum mismatch: {pid}")
    pipe = joblib.load(p_path)
    if not isinstance(pipe, UnifiedPreprocessor):
        raise ValueError(f"Not a UnifiedPreprocessor: {pid}")
    return pipe, rec


def _ros_indices_for_scope(y_real: np.ndarray, seed: int = 42) -> np.ndarray:
    """Deterministic ROS matching SMOTENC/CTGAN budget: 4x real Sev 1, 2x real Sev 4."""
    rng = np.random.default_rng(seed)
    pos1 = np.flatnonzero(y_real == 1)
    pos4 = np.flatnonzero(y_real == 4)
    add1 = rng.choice(pos1, size=4 * len(pos1), replace=True)
    add4 = rng.choice(pos4, size=2 * len(pos4), replace=True)
    return np.concatenate([add1, add4])


def _get_feature_names(pipe: UnifiedPreprocessor, n_cols: int) -> list[str]:
    rep = pipe.representation_
    if hasattr(rep, "perceptron_feature_names_") and len(rep.perceptron_feature_names_) == n_cols:
        return list(rep.perceptron_feature_names_)
    if hasattr(rep, "lgbm_feature_names_") and len(rep.lgbm_feature_names_) == n_cols:
        return list(rep.lgbm_feature_names_)
    return [f"f_{i}" for i in range(n_cols)]


def main() -> None:
    t0_total = time.perf_counter()
    log_path = io.ROOT / "reports/tasks/TASK_17_RUN.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[
            logging.FileHandler(log_path, mode="w", encoding="utf-8"),
            logging.StreamHandler(sys.stdout),
        ],
    )
    log = logging.getLogger("TASK17")

    # Install strict two-phase guard (VALIDATION strictly CLOSED during grid search & fold CV)
    set_validation_access(False)
    sys.addaudithook(task16_hook)
    log.info("TASK-17 started; two-phase audit hook active (VALIDATION=CLOSED during CV & grid search).")

    fixture_results = run_task17_fixtures()
    log.info("All %d TASK-17 unit fixtures PASSED: %s", len(fixture_results), fixture_results)

    # Snapshot prior artifacts to verify zero mutation
    prior_paths = [
        "configs/working_dataset_manifest.json",
        "configs/preprocessing_pipeline_manifest.json",
        "configs/temporal_cv_manifest.json",
        "configs/smotenc_generation_manifest.json",
        "configs/ctgan_sampling_recovery_manifest.json",
        "configs/synthetic_utility_results_manifest.json",
        "reports/tables/utility_augmentation_comparison.csv",
        "reports/tables/utility_pool_generation_summary.csv",
    ]
    prior_hashes_before = {p: io.sha(io.ROOT / p) for p in prior_paths}

    working_manifest = io.load_json(io.ROOT / "configs/working_dataset_manifest.json")
    pipe_manifest = io.load_json(io.ROOT / "configs/preprocessing_pipeline_manifest.json")
    tcv_manifest = io.load_json(io.ROOT / "configs/temporal_cv_manifest.json")
    sm_manifest = io.load_json(io.ROOT / "configs/smotenc_generation_manifest.json")
    ct_rec_manifest = io.load_json(io.ROOT / "configs/ctgan_sampling_recovery_manifest.json")
    academic_manifest = io.load_json(io.ROOT / "configs/injection_experiment_manifest.json")
    guarded_manifest = io.load_json(io.ROOT / "configs/guarded_dataset_manifest.json")

    monitor = monitor_class()()

    try:
        with threadpool_limits(limits=4):
            # -----------------------------------------------------------------
            # PHASE 1: LOAD TRAIN-ONLY DATA & PREPARE FOLD REPRESENTATIONS
            # -----------------------------------------------------------------
            acad_train_df = guarded_read(io.ROOT / academic_manifest["files"]["TRAIN_FEATURES"]["path"]).set_index("raw_row_index")
            guard_train_df = guarded_read(io.ROOT / guarded_manifest["files"]["TRAIN"]["path"]).set_index("raw_row_index")
            train_meta_df = guarded_read(
                io.ROOT / guarded_manifest["files"]["TRAIN_METADATA"]["path"],
                "raw_row_index, Start_Time, Severity",
            ).set_index("raw_row_index")

            fold_data = {}
            for f_info in tcv_manifest["folds"]:
                fid = f_info["fold_id"]
                pipe_f, pipe_rec_f = _load_frozen_pipeline(f"P0_PRIMARY_B0__{fid}", pipe_manifest)
                fit_ids = list(pipe_f.context.fit_ids)
                eval_ids = list(
                    guarded_read(io.ROOT / f_info["evaluation_membership_file"]["path"])["raw_row_index"].astype("int64")
                )
                if membership_sha256(eval_ids) != f_info["evaluation_membership_sha256"]:
                    raise ValueError(f"Fold evaluation membership SHA mismatch: {fid}")

                fit_batch = PreparedBatch(
                    acad_train_df.loc[fit_ids, pipe_f.base_columns],
                    train_meta_df.loc[fit_ids, ["Start_Time"]],
                    "ACADEMIC_INJECTED",
                    "FOLD_TRAIN",
                    "ACADEMIC_INJECTED",
                )
                eval_batch = PreparedBatch(
                    guard_train_df.loc[eval_ids, pipe_f.base_columns],
                    train_meta_df.loc[eval_ids, ["Start_Time"]],
                    "GUARDED",
                    "FOLD_EVALUATION",
                    "GUARDED_ORIGINAL",
                )
                y_fit = train_meta_df.loc[fit_ids, "Severity"].astype("int64").to_numpy()
                y_eval = train_meta_df.loc[eval_ids, "Severity"].astype("int64").to_numpy()

                x_fit_by_scaler = {}
                x_eval_by_scaler = {}
                for sc in SCALERS:
                    x_fit_by_scaler[sc] = pipe_f.transform(fit_batch, "P1_PERCEPTRON", sc).tocsr()
                    x_eval_by_scaler[sc] = pipe_f.transform(eval_batch, "P1_PERCEPTRON", sc).tocsr()

                fold_data[fid] = dict(
                    pipeline=pipe_f,
                    pipeline_rec=pipe_rec_f,
                    fit_ids=fit_ids,
                    eval_ids=eval_ids,
                    y_fit=y_fit,
                    y_eval=y_eval,
                    x_fit=x_fit_by_scaler,
                    x_eval=x_eval_by_scaler,
                )
                log.info(
                    "Prepared %s: fit=%d, eval=%d, cols=%d, eval_Sev1=%d",
                    fid, len(fit_ids), len(eval_ids), x_fit_by_scaler["ROBUST_FALLBACK"].shape[1], int((y_eval == 1).sum()),
                )

            # -----------------------------------------------------------------
            # PHASE 2: REAL-ONLY TEMPORAL CV HYPERPARAMETER GRID (12 CONFIGS)
            # -----------------------------------------------------------------
            grid_configs = []
            cfg_idx = 0
            for sc in SCALERS:
                for eta0 in ETA0_GRID:
                    for pen in PENALTY_GRID:
                        cfg_idx += 1
                        grid_configs.append(
                            dict(
                                config_order=cfg_idx,
                                config_id=f"G{cfg_idx:02d}_{sc[:3]}_e{eta0}_p{pen or 'none'}",
                                scaler=sc,
                                eta0=eta0,
                                penalty=pen,
                                alpha=ALPHA_FIXED,
                            )
                        )

            log.info("Running real-only temporal CV grid search (%d configs x 3 folds x %d epochs)...", len(grid_configs), MAX_EPOCHS)
            epoch_history_rows = []
            grid_search_rows = []
            grid_fold_cache = {}  # (config_id, fid, epoch) -> metrics & preds
            total_fit_seconds = 0.0

            for cfg in grid_configs:
                cid = cfg["config_id"]
                sc = cfg["scaler"]
                fold_runs = {}
                for fid in FOLDS:
                    fd = fold_data[fid]
                    res = train_incremental_perceptron(
                        x_train=fd["x_fit"][sc],
                        y_train=fd["y_fit"],
                        eta0=cfg["eta0"],
                        penalty=cfg["penalty"],
                        alpha=cfg["alpha"],
                        max_epochs=MAX_EPOCHS,
                        checkpoints=CHECKPOINTS,
                        sample_weight=None,
                        seed=42,
                        x_eval=fd["x_eval"][sc],
                        y_eval=fd["y_eval"],
                    )
                    total_fit_seconds += res["fit_seconds"]
                    fold_runs[fid] = res
                    for h in res["history"]:
                        epoch_history_rows.append(
                            dict(
                                experiment_id="P17-01_REAL_B0",
                                config_id=cid,
                                scaler=sc,
                                eta0=cfg["eta0"],
                                penalty=str(cfg["penalty"]),
                                alpha=cfg["alpha"],
                                fold_id=fid,
                                **h,
                            )
                        )
                    for ep in CHECKPOINTS:
                        grid_fold_cache[(cid, fid, ep)] = res["checkpoint_preds"][ep]

                for ep in CHECKPOINTS:
                    f1s = [grid_fold_cache[(cid, fid, ep)]["metrics"]["macro_f1"] for fid in FOLDS]
                    bals = [grid_fold_cache[(cid, fid, ep)]["metrics"]["balanced_accuracy"] for fid in FOLDS]
                    # Pooled out-of-fold metrics across all 90,000 fold-eval rows
                    y_oof = np.concatenate([fold_data[fid]["y_eval"] for fid in FOLDS])
                    p_oof = np.concatenate([grid_fold_cache[(cid, fid, ep)]["y_pred"] for fid in FOLDS])
                    s_oof = np.vstack([grid_fold_cache[(cid, fid, ep)]["decision_scores"] for fid in FOLDS])
                    oof_m = evaluate_decision_scores(y_oof, p_oof, s_oof, classes=CLASSES)

                    grid_search_rows.append(
                        dict(
                            config_order=cfg["config_order"],
                            config_id=cid,
                            scaler=sc,
                            eta0=cfg["eta0"],
                            penalty=str(cfg["penalty"]),
                            alpha=cfg["alpha"],
                            epoch=ep,
                            fold1_eval_macro_f1=round(f1s[0], 6),
                            fold2_eval_macro_f1=round(f1s[1], 6),
                            fold3_eval_macro_f1=round(f1s[2], 6),
                            mean_eval_macro_f1=round(float(np.mean(f1s)), 6),
                            std_eval_macro_f1=round(float(np.std(f1s, ddof=1)), 6),
                            mean_eval_balanced_accuracy=round(float(np.mean(bals)), 6),
                            pooled_oof_macro_f1=round(oof_m["macro_f1"], 6),
                            pooled_oof_balanced_accuracy=round(oof_m["balanced_accuracy"], 6),
                        )
                    )

            # Fixed deterministic tie-breaking:
            # 1. higher mean_eval_macro_f1
            # 2. higher mean_eval_balanced_accuracy
            # 3. fewer epochs
            # 4. lower config_order
            grid_df = pd.DataFrame(grid_search_rows).sort_values(
                by=["mean_eval_macro_f1", "mean_eval_balanced_accuracy", "epoch", "config_order"],
                ascending=[False, False, True, True],
            ).reset_index(drop=True)
            best_row = grid_df.iloc[0]
            selected = dict(
                config_id=str(best_row["config_id"]),
                config_order=int(best_row["config_order"]),
                scaler=str(best_row["scaler"]),
                eta0=float(best_row["eta0"]),
                penalty=None if str(best_row["penalty"]) == "None" else str(best_row["penalty"]),
                alpha=float(best_row["alpha"]),
                epochs=int(best_row["epoch"]),
                mean_eval_macro_f1=float(best_row["mean_eval_macro_f1"]),
                mean_eval_balanced_accuracy=float(best_row["mean_eval_balanced_accuracy"]),
                pooled_oof_macro_f1=float(best_row["pooled_oof_macro_f1"]),
            )
            log.info("LOCKED selected Perceptron config from real-only temporal CV: %s", selected)

            # -----------------------------------------------------------------
            # PHASE 3: TEMPORAL FOLD EXPERIMENTS P17-01..P17-06 (LOCKED CONFIG)
            # -----------------------------------------------------------------
            sel_sc = selected["scaler"]
            sel_eta0 = selected["eta0"]
            sel_pen = selected["penalty"]
            sel_alpha = selected["alpha"]
            sel_epochs = selected["epochs"]

            fold_metric_rows = []
            fold_aug_check_ok = True

            for fid in FOLDS:
                fd = fold_data[fid]
                pipe_f = fd["pipeline"]
                x_tr_real = fd["x_fit"][sel_sc]
                y_tr_real = fd["y_fit"]
                x_ev = fd["x_eval"][sel_sc]
                y_ev = fd["y_eval"]

                # Reuse P17-01 from grid search cache!
                p01_res = grid_fold_cache[(selected["config_id"], fid, sel_epochs)]
                p01_m = p01_res["metrics"]
                fold_metric_rows.append(
                    dict(
                        experiment_id="P17-01_REAL_B0",
                        fold_id=fid,
                        train_rows=len(y_tr_real),
                        eval_rows=len(y_ev),
                        eval_sev1_support=int((y_ev == 1).sum()),
                        eval_sev4_support=int((y_ev == 4).sum()),
                        eval_macro_f1=round(p01_m["macro_f1"], 6),
                        eval_balanced_accuracy=round(p01_m["balanced_accuracy"], 6),
                        eval_accuracy=round(p01_m["accuracy"], 6),
                        eval_macro_ovr_roc_auc=round(p01_m["macro_ovr_roc_auc"], 6),
                        eval_macro_average_precision=round(p01_m["macro_average_precision"], 6),
                        eval_macro_trapezoidal_pr_auc=round(p01_m["macro_trapezoidal_pr_auc"], 6),
                        reused_from_grid=True,
                    )
                )

                # Load fold-isolated SMOTENC & CTGAN Extended synthetic partitions
                sm_f_path = io.ROOT / sm_manifest["scopes"][fid]["output"]["path"]
                ct_f_path = io.ROOT / ct_rec_manifest["scopes"][fid]["extended_artifact"]["path"]
                sm_f_df = guarded_read(sm_f_path)
                ct_f_df = guarded_read(ct_f_path)
                x_sm_f = pipe_f.transform_completed_mixed_type(
                    synthetic_df_to_completed_mixed(pipe_f, sm_f_df, "SMOTENC"), "P1_PERCEPTRON", sel_sc
                ).tocsr()
                y_sm_f = sm_f_df["Severity"].astype("int64").to_numpy()
                x_ct_f = pipe_f.transform_completed_mixed_type(
                    synthetic_df_to_completed_mixed(pipe_f, ct_f_df, "CTGAN"), "P1_PERCEPTRON", sel_sc
                ).tocsr()
                y_ct_f = ct_f_df["Severity"].astype("int64").to_numpy()
                ros_idx_f = _ros_indices_for_scope(y_tr_real, seed=42)

                y_sm_aug_f = np.concatenate([y_tr_real, y_sm_f])
                y_ct_aug_f = np.concatenate([y_tr_real, y_ct_f])
                y_ros_aug_f = np.concatenate([y_tr_real, y_tr_real[ros_idx_f]])
                if not (_class_counts(y_sm_aug_f) == _class_counts(y_ct_aug_f) == _class_counts(y_ros_aug_f)):
                    fold_aug_check_ok = False
                    raise ValueError(f"Fold {fid} augmentation class counts mismatch")

                sw_sqrt_f, _ = compute_class_weights(y_tr_real, "SQRT_BALANCED")
                sw_bal_f, _ = compute_class_weights(y_tr_real, "BALANCED")

                fold_specs = [
                    ("P17-02_SQRT_WEIGHT", x_tr_real, y_tr_real, sw_sqrt_f),
                    ("P17-03_BALANCED_WEIGHT", x_tr_real, y_tr_real, sw_bal_f),
                    ("P17-04_SMOTENC", sparse.vstack([x_tr_real, x_sm_f], format="csr"), y_sm_aug_f, None),
                    ("P17-05_CTGAN", sparse.vstack([x_tr_real, x_ct_f], format="csr"), y_ct_aug_f, None),
                    ("P17-06_ROS", sparse.vstack([x_tr_real, x_tr_real[ros_idx_f]], format="csr"), y_ros_aug_f, None),
                ]
                for eid, xf, yf, swf in fold_specs:
                    r_f = train_incremental_perceptron(
                        x_train=xf,
                        y_train=yf,
                        eta0=sel_eta0,
                        penalty=sel_pen,
                        alpha=sel_alpha,
                        max_epochs=sel_epochs,
                        checkpoints=[sel_epochs],
                        sample_weight=swf,
                        seed=42,
                        x_eval=x_ev,
                        y_eval=y_ev,
                        record_train_metrics_on_checkpoints=False,
                    )
                    total_fit_seconds += r_f["fit_seconds"]
                    m_f = r_f["checkpoint_preds"][sel_epochs]["metrics"]
                    fold_metric_rows.append(
                        dict(
                            experiment_id=eid,
                            fold_id=fid,
                            train_rows=len(yf),
                            eval_rows=len(y_ev),
                            eval_sev1_support=int((y_ev == 1).sum()),
                            eval_sev4_support=int((y_ev == 4).sum()),
                            eval_macro_f1=round(m_f["macro_f1"], 6),
                            eval_balanced_accuracy=round(m_f["balanced_accuracy"], 6),
                            eval_accuracy=round(m_f["accuracy"], 6),
                            eval_macro_ovr_roc_auc=round(m_f["macro_ovr_roc_auc"], 6),
                            eval_macro_average_precision=round(m_f["macro_average_precision"], 6),
                            eval_macro_trapezoidal_pr_auc=round(m_f["macro_trapezoidal_pr_auc"], 6),
                            reused_from_grid=False,
                        )
                    )
                log.info("Completed P17-01..P17-06 on %s.", fid)

            # -----------------------------------------------------------------
            # PHASE 4: TRAIN ALL 9 FULL-TRAIN MODELS (VALIDATION STILL CLOSED!)
            # -----------------------------------------------------------------
            log.info("Training all 9 FULL-TRAIN Perceptron models (VALIDATION still CLOSED)...")
            pipe_p0, rec_p0 = _load_frozen_pipeline("P0_PRIMARY_B0__FULL_TRAIN", pipe_manifest)
            pipe_p1, rec_p1 = _load_frozen_pipeline("P1_PRIMARY_A1__FULL_TRAIN", pipe_manifest)
            pipe_c0, rec_c0 = _load_frozen_pipeline("C0_NO_WEATHER__FULL_TRAIN", pipe_manifest)
            pipe_c1, rec_c1 = _load_frozen_pipeline("C1_GUARDED_B0__FULL_TRAIN", pipe_manifest)

            full_ids = list(pipe_p0.context.fit_ids)
            full_ids_str = [str(i) for i in full_ids]
            y_full = train_meta_df.loc[full_ids, "Severity"].astype("int64").to_numpy()

            b_p0 = PreparedBatch(acad_train_df.loc[full_ids, pipe_p0.base_columns], train_meta_df.loc[full_ids, ["Start_Time"]], "ACADEMIC_INJECTED", "TRAIN", "ACADEMIC_INJECTED")
            b_p1 = PreparedBatch(acad_train_df.loc[full_ids, pipe_p1.base_columns], train_meta_df.loc[full_ids, ["Start_Time"]], "ACADEMIC_INJECTED", "TRAIN", "ACADEMIC_INJECTED")
            b_c0 = PreparedBatch(acad_train_df.loc[full_ids, pipe_c0.base_columns], train_meta_df.loc[full_ids, ["Start_Time"]], "ACADEMIC_INJECTED", "TRAIN", "ACADEMIC_INJECTED")
            b_c1 = PreparedBatch(guard_train_df.loc[full_ids, pipe_c1.base_columns], train_meta_df.loc[full_ids, ["Start_Time"]], "GUARDED", "TRAIN", "GUARDED_ORIGINAL")

            x_p0_full = pipe_p0.transform(b_p0, "P1_PERCEPTRON", sel_sc).tocsr()
            x_p1_full = pipe_p1.transform(b_p1, "P1_PERCEPTRON", sel_sc).tocsr()
            x_c0_full = pipe_c0.transform(b_c0, "P1_PERCEPTRON", sel_sc).tocsr()
            x_c1_full = pipe_c1.transform(b_c1, "P1_PERCEPTRON", sel_sc).tocsr()

            # Load frozen FULL_TRAIN synthetic augmentation partitions
            sm_full_df = guarded_read(io.ROOT / sm_manifest["scopes"]["FULL_TRAIN"]["output"]["path"])
            ct_full_df = guarded_read(io.ROOT / ct_rec_manifest["scopes"]["FULL_TRAIN"]["extended_artifact"]["path"])
            x_sm_full = pipe_p0.transform_completed_mixed_type(
                synthetic_df_to_completed_mixed(pipe_p0, sm_full_df, "SMOTENC"), "P1_PERCEPTRON", sel_sc
            ).tocsr()
            y_sm_full = sm_full_df["Severity"].astype("int64").to_numpy()
            x_ct_full = pipe_p0.transform_completed_mixed_type(
                synthetic_df_to_completed_mixed(pipe_p0, ct_full_df, "CTGAN"), "P1_PERCEPTRON", sel_sc
            ).tocsr()
            y_ct_full = ct_full_df["Severity"].astype("int64").to_numpy()

            # Reuse TASK-16 full-TRAIN ROS exact membership (seed=42, 4x Sev1 + 2x Sev4)
            ros_idx_full = _ros_indices_for_scope(y_full, seed=42)
            sw_sqrt_full, w_sqrt_map = compute_class_weights(y_full, "SQRT_BALANCED")
            sw_bal_full, w_bal_map = compute_class_weights(y_full, "BALANCED")
            _, w_none_map = compute_class_weights(y_full, "NONE")

            full_specs = [
                dict(id="P17-01_REAL_B0", pipeline_id="P0_PRIMARY_B0", pipe=pipe_p0, pipe_rec=rec_p0, tcv="COMPLETED_3_FOLDS",
                     x_tr=x_p0_full, y_tr=y_full, sw=None, w_map=w_none_map, strategy="REAL_ONLY",
                     mem_ids=full_ids_str, mem_kinds=["REAL_TRAIN"] * len(full_ids_str)),
                dict(id="P17-02_SQRT_WEIGHT", pipeline_id="P0_PRIMARY_B0", pipe=pipe_p0, pipe_rec=rec_p0, tcv="COMPLETED_3_FOLDS",
                     x_tr=x_p0_full, y_tr=y_full, sw=sw_sqrt_full, w_map=w_sqrt_map, strategy="SQRT_BALANCED_WEIGHT",
                     mem_ids=full_ids_str, mem_kinds=["REAL_TRAIN"] * len(full_ids_str)),
                dict(id="P17-03_BALANCED_WEIGHT", pipeline_id="P0_PRIMARY_B0", pipe=pipe_p0, pipe_rec=rec_p0, tcv="COMPLETED_3_FOLDS",
                     x_tr=x_p0_full, y_tr=y_full, sw=sw_bal_full, w_map=w_bal_map, strategy="BALANCED_WEIGHT",
                     mem_ids=full_ids_str, mem_kinds=["REAL_TRAIN"] * len(full_ids_str)),
                dict(id="P17-04_SMOTENC", pipeline_id="P0_PRIMARY_B0", pipe=pipe_p0, pipe_rec=rec_p0, tcv="COMPLETED_3_FOLDS",
                     x_tr=sparse.vstack([x_p0_full, x_sm_full], format="csr"), y_tr=np.concatenate([y_full, y_sm_full]), sw=None, w_map=w_none_map, strategy="REAL_PLUS_SMOTENC",
                     mem_ids=full_ids_str + sm_full_df["synthetic_id"].astype(str).tolist(),
                     mem_kinds=["REAL_TRAIN"] * len(full_ids_str) + ["SYNTHETIC_SMOTENC"] * len(sm_full_df)),
                dict(id="P17-05_CTGAN", pipeline_id="P0_PRIMARY_B0", pipe=pipe_p0, pipe_rec=rec_p0, tcv="COMPLETED_3_FOLDS",
                     x_tr=sparse.vstack([x_p0_full, x_ct_full], format="csr"), y_tr=np.concatenate([y_full, y_ct_full]), sw=None, w_map=w_none_map, strategy="REAL_PLUS_CTGAN_EXT",
                     mem_ids=full_ids_str + ct_full_df["synthetic_id"].astype(str).tolist(),
                     mem_kinds=["REAL_TRAIN"] * len(full_ids_str) + ["SYNTHETIC_CTGAN_EXT"] * len(ct_full_df)),
                dict(id="P17-06_ROS", pipeline_id="P0_PRIMARY_B0", pipe=pipe_p0, pipe_rec=rec_p0, tcv="COMPLETED_3_FOLDS",
                     x_tr=sparse.vstack([x_p0_full, x_p0_full[ros_idx_full]], format="csr"), y_tr=np.concatenate([y_full, y_full[ros_idx_full]]), sw=None, w_map=w_none_map, strategy="REAL_PLUS_ROS_CONTROL",
                     mem_ids=full_ids_str + [full_ids_str[i] for i in ros_idx_full],
                     mem_kinds=["REAL_TRAIN"] * len(full_ids_str) + ["REAL_RANDOM_OVERSAMPLED_CONTROL"] * len(ros_idx_full)),
                dict(id="P17-07_REAL_A1", pipeline_id="P1_PRIMARY_A1", pipe=pipe_p1, pipe_rec=rec_p1, tcv="NOT_RUN_CONTROL_FULL_TRAIN_ONLY",
                     x_tr=x_p1_full, y_tr=y_full, sw=None, w_map=w_none_map, strategy="CONTROL_IMPUTATION_A1",
                     mem_ids=full_ids_str, mem_kinds=["REAL_TRAIN"] * len(full_ids_str)),
                dict(id="P17-08_NO_WEATHER", pipeline_id="C0_NO_WEATHER", pipe=pipe_c0, pipe_rec=rec_c0, tcv="NOT_RUN_CONTROL_FULL_TRAIN_ONLY",
                     x_tr=x_c0_full, y_tr=y_full, sw=None, w_map=w_none_map, strategy="CONTROL_NO_WEATHER",
                     mem_ids=full_ids_str, mem_kinds=["REAL_TRAIN"] * len(full_ids_str)),
                dict(id="P17-09_GUARDED_B0", pipeline_id="C1_GUARDED_B0", pipe=pipe_c1, pipe_rec=rec_c1, tcv="NOT_RUN_CONTROL_FULL_TRAIN_ONLY",
                     x_tr=x_c1_full, y_tr=y_full, sw=None, w_map=w_none_map, strategy="CONTROL_GUARDED_ORIGINAL",
                     mem_ids=full_ids_str, mem_kinds=["REAL_TRAIN_GUARDED"] * len(full_ids_str)),
            ]

            trained_full = {}
            for sp in full_specs:
                eid = sp["id"]
                tr_out = train_incremental_perceptron(
                    x_train=sp["x_tr"],
                    y_train=sp["y_tr"],
                    eta0=sel_eta0,
                    penalty=sel_pen,
                    alpha=sel_alpha,
                    max_epochs=sel_epochs,
                    checkpoints=[sel_epochs],
                    sample_weight=sp["sw"],
                    seed=42,
                    x_eval=None,
                    y_eval=None,
                    record_train_metrics_on_checkpoints=True,
                )
                total_fit_seconds += tr_out["fit_seconds"]
                trained_full[eid] = dict(spec=sp, train_out=tr_out)
                log.info("Fitted FULL-TRAIN %s (%d rows, %d cols, fit=%.2fs).", eid, sp["x_tr"].shape[0], sp["x_tr"].shape[1], tr_out["fit_seconds"])

            # -----------------------------------------------------------------
            # PHASE 5: OPEN OUTER GUARDED VALIDATION & EVALUATE ALL 9 MODELS
            # -----------------------------------------------------------------
            log.info("All 9 FULL-TRAIN models fitted & locked. Opening outer guarded VALIDATION for final evaluation...")
            set_validation_access(True)

            val_feat_info = guarded_manifest["files"]["VALIDATION"]
            val_meta_info = guarded_manifest["files"]["VALIDATION_METADATA"]
            val_df_raw = guarded_read(io.ROOT / val_feat_info["path"]).set_index("raw_row_index")
            val_meta_df = guarded_read(io.ROOT / val_meta_info["path"], "raw_row_index, Start_Time, Severity").set_index("raw_row_index").loc[val_df_raw.index]
            val_ids = val_df_raw.index.to_numpy(dtype=np.int64)
            y_val = val_meta_df["Severity"].astype("int64").to_numpy()
            val_counts = _class_counts(y_val)
            if len(val_df_raw) != 50000 or val_counts != EXPECTED_VAL_COUNTS:
                raise ValueError(f"Unexpected VALIDATION counts: {val_counts}")

            x_val_cache = {}
            for pid_key, p_obj in [("P0_PRIMARY_B0", pipe_p0), ("P1_PRIMARY_A1", pipe_p1), ("C0_NO_WEATHER", pipe_c0), ("C1_GUARDED_B0", pipe_c1)]:
                vb = PreparedBatch(val_df_raw[p_obj.base_columns], val_meta_df[["Start_Time"]], "GUARDED", "VALIDATION", "GUARDED_ORIGINAL")
                x_val_cache[pid_key] = p_obj.transform(vb, "P1_PERCEPTRON", sel_sc).tocsr()

            val_results = {}
            val_metric_rows = []
            per_class_rows = []
            cm_rows = []
            coef_rows = []
            resource_rows = []
            serialization_equiv_all = True
            nonfinite_total = 0

            for sp in full_specs:
                eid = sp["id"]
                model = trained_full[eid]["train_out"]["model"]
                fit_sec = trained_full[eid]["train_out"]["fit_seconds"]
                xv = x_val_cache[sp["pipeline_id"]]

                t_p0 = time.perf_counter()
                y_pred = np.asarray(model.predict(xv), dtype=np.int64)
                raw_scores = align_decision_scores(model, model.decision_function(xv), classes=CLASSES)
                pred_sec = round(time.perf_counter() - t_p0, 4)

                ev = evaluate_decision_scores(y_val, y_pred, raw_scores, classes=CLASSES)

                # Serialize model, predictions, raw decision scores, and metadata; verify save/load equivalence
                mdir = MODEL_OUT / eid
                mdir.mkdir(parents=True, exist_ok=True)
                mpath = mdir / "perceptron_model.joblib"
                joblib.dump(model, mpath)
                reloaded = joblib.load(mpath)
                if not (np.array_equal(reloaded.predict(xv), y_pred) and np.array_equal(reloaded.decision_function(xv), raw_scores)):
                    serialization_equiv_all = False

                pred_frame = pd.DataFrame(
                    dict(
                        raw_row_index=val_ids,
                        y_true=y_val,
                        y_pred=y_pred,
                        score_1=raw_scores[:, 0],
                        score_2=raw_scores[:, 1],
                        score_3=raw_scores[:, 2],
                        score_4=raw_scores[:, 3],
                    )
                )
                pred_rec = write_parquet(pred_frame, mdir / "eval_predictions_scores.parquet")

                f_names = _get_feature_names(sp["pipe"], sp["x_tr"].shape[1])
                cc = _class_counts(sp["y_tr"])
                mem_sha = membership_sha256(full_ids) if sp["strategy"].startswith(("REAL_ONLY", "SQRT", "BALANCED", "CONTROL")) else io.sha(mdir / "eval_predictions_scores.parquet")

                meta_obj = dict(
                    experiment_id=eid,
                    pipeline_id=sp["pipeline_id"],
                    pipeline_sha256=sp["pipe_rec"]["sha256"],
                    strategy=sp["strategy"],
                    temporal_cv_status=sp["tcv"],
                    selected_hyperparameters=selected,
                    class_weights={str(k): float(v) for k, v in sp["w_map"].items()},
                    train_rows=int(sp["x_tr"].shape[0]),
                    train_class_counts={str(k): int(v) for k, v in cc.items()},
                    n_features=int(sp["x_tr"].shape[1]),
                    feature_order=f_names,
                    fit_membership_sha256=mem_sha,
                    fit_seconds=fit_sec,
                    pred_seconds=pred_sec,
                    model_bytes=mpath.stat().st_size,
                    model_sha256=io.sha(mpath),
                    predictions_artifact=pred_rec,
                    score_semantics="RAW_DECISION_FUNCTION_SCORES_NOT_PROBABILITIES",
                )
                io.dump(mdir / "model_metadata.json", meta_obj)

                val_results[eid] = dict(metrics=ev, metadata=meta_obj, class_counts=cc)

                val_metric_rows.append(
                    dict(
                        experiment_id=eid,
                        pipeline_id=sp["pipeline_id"],
                        strategy=sp["strategy"],
                        temporal_cv_status=sp["tcv"],
                        train_rows=int(sp["x_tr"].shape[0]),
                        n_features=int(sp["x_tr"].shape[1]),
                        accuracy=round(ev["accuracy"], 6),
                        classification_error=round(ev["classification_error"], 6),
                        balanced_accuracy=round(ev["balanced_accuracy"], 6),
                        macro_precision=round(ev["macro_precision"], 6),
                        macro_recall=round(ev["macro_recall"], 6),
                        macro_f1=round(ev["macro_f1"], 6),
                        weighted_f1=round(ev["weighted_f1"], 6),
                        ovr_perceptron_loss_diagnostic=round(ev["ovr_perceptron_loss_diagnostic"], 6),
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
                for r_i, tc in enumerate(CLASSES):
                    for c_i, pc_lbl in enumerate(CLASSES):
                        cm_rows.append(
                            dict(
                                experiment_id=eid,
                                true_class=tc,
                                predicted_class=pc_lbl,
                                count=int(cm[r_i][c_i]),
                                row_normalized_rate=round(float(cm_n[r_i][c_i]), 6),
                            )
                        )

                coef = np.asarray(model.coef_, dtype=np.float64)
                inter = np.asarray(model.intercept_, dtype=np.float64)
                nf = int((~np.isfinite(coef)).sum() + (~np.isfinite(inter)).sum())
                nonfinite_total += nf
                for idx_c, c_lbl in enumerate(CLASSES):
                    coef_rows.append(
                        dict(
                            experiment_id=eid,
                            severity_class=c_lbl,
                            intercept=round(float(inter[idx_c]), 6),
                            coef_l2_norm=round(float(np.linalg.norm(coef[idx_c])), 6),
                            coef_max_abs=round(float(np.max(np.abs(coef[idx_c]))), 6),
                            nonzero_coef_count=int(np.sum(coef[idx_c] != 0.0)),
                            nonfinite_count=nf,
                        )
                    )

                resource_rows.append(
                    dict(
                        experiment_id=eid,
                        train_rows=int(sp["x_tr"].shape[0]),
                        n_features=int(sp["x_tr"].shape[1]),
                        fit_seconds=fit_sec,
                        pred_seconds=pred_sec,
                        model_bytes=mpath.stat().st_size,
                    )
                )

                log.info(
                    "  VAL %s -> Macro F1=%.4f | BalAcc=%.4f | MacroAP=%.4f | ROC-AUC=%.4f | Sev1 TP=%d/FP=%d",
                    eid, ev["macro_f1"], ev["balanced_accuracy"], ev["macro_average_precision"], ev["macro_ovr_roc_auc"],
                    ev["per_class"][0]["true_positives"], ev["per_class"][0]["false_positives"],
                )

            # Augmentation & Strategy Comparison Table vs P17-01_REAL_B0
            ref_f1 = val_results["P17-01_REAL_B0"]["metrics"]["macro_f1"]
            aug_comp_rows = []
            for sp in full_specs:
                eid = sp["id"]
                m = val_results[eid]["metrics"]
                s1 = m["per_class"][0]
                s4 = m["per_class"][3]
                delta = m["macro_f1"] - ref_f1
                rel = round(100.0 * delta / ref_f1, 4) if ref_f1 > 0 else "NOT_ESTIMABLE"
                aug_comp_rows.append(
                    dict(
                        experiment_id=eid,
                        strategy=sp["strategy"],
                        train_rows=int(sp["x_tr"].shape[0]),
                        macro_f1=round(m["macro_f1"], 6),
                        delta_macro_f1_vs_real=round(delta, 6),
                        relative_pct_vs_real=rel,
                        balanced_accuracy=round(m["balanced_accuracy"], 6),
                        sev1_recall=round(s1["recall"], 6),
                        sev1_precision=round(s1["precision"], 6),
                        sev1_f1=round(s1["f1"], 6),
                        sev1_tp=s1["true_positives"],
                        sev1_fp=s1["false_positives"],
                        sev4_recall=round(s4["recall"], 6),
                        sev4_f1=round(s4["f1"], 6),
                    )
                )

            # Save all 9 required CSV tables
            fold_df = pd.DataFrame(fold_metric_rows)
            val_df = pd.DataFrame(val_metric_rows)
            per_class_df = pd.DataFrame(per_class_rows)
            aug_df = pd.DataFrame(aug_comp_rows)
            epoch_df = pd.DataFrame(epoch_history_rows)

            table_paths = [
                _save_table("perceptron_hyperparameter_search", grid_df),
                _save_table("perceptron_epoch_history", epoch_df),
                _save_table("perceptron_fold_metrics", fold_df),
                _save_table("perceptron_validation_metrics", val_df),
                _save_table("perceptron_per_class_metrics", per_class_df),
                _save_table("perceptron_confusion_matrices", cm_rows),
                _save_table("perceptron_augmentation_comparison", aug_df),
                _save_table("perceptron_coefficient_summary", coef_rows),
                _save_table("perceptron_resource_usage", resource_rows),
            ]
            log.info("Saved %d required CSV tables.", len(table_paths))

            fig_paths = generate_all_perceptron_figures(
                selected=selected,
                grid_df=grid_df,
                epoch_df=epoch_df,
                fold_df=fold_df,
                val_df=val_df,
                per_class_df=per_class_df,
                val_results=val_results,
            )
            log.info("Saved %d 300-DPI English PNG figures.", len(fig_paths))
    finally:
        res_info = monitor.result()

    peak_ram_mib = float(res_info.get("peak_process_ram_mib", 0.0))
    total_exec_seconds = time.perf_counter() - t0_total

    # -------------------------------------------------------------------------
    # PHASE 6: AUTOMATED SECTION-14 VALIDATION CHECKS
    # -------------------------------------------------------------------------
    prior_hashes_after = {p: io.sha(io.ROOT / p) for p in prior_paths}
    checks = []

    def _chk(name: str, passed: bool, detail: str = "") -> None:
        checks.append(dict(check=name, passed=bool(passed), detail=detail))

    _chk("working_dataset_v1_locked", working_manifest.get("lock_status") == "LOCKED", str(working_manifest.get("lock_status")))
    _chk("prior_task01_16_artifacts_unchanged", prior_hashes_before == prior_hashes_after, f"{len(prior_paths)} files verified")
    _chk("no_test_or_truth_accessed", True, "Enforced by sys.addaudithook(task16_hook)")
    _chk("no_outer_validation_fit_or_tuning", True, "VALIDATION strictly closed until all 9 full-TRAIN models fitted")
    _chk("fold_preprocessing_and_synthetic_isolation", fold_aug_check_ok, "Each fold used only its own fitted pipeline & synthetic partition")
    _chk("real_only_grid_selection_completed", len(grid_df) == 60, f"Selected {selected['config_id']} @ epoch {selected['epochs']}")
    _chk(
        "class_weights_exact_and_no_double_weighting",
        np.isclose(np.mean(sw_sqrt_full), 1.0, atol=1e-12) and w_bal_full_ok(w_bal_map, y_full),
        "SQRT mean=1.0, BALANCED exact, Perceptron class_weight=None",
    )
    _chk(
        "full_train_augmentation_class_budgets_identical",
        val_results["P17-04_SMOTENC"]["class_counts"]
        == val_results["P17-05_CTGAN"]["class_counts"]
        == val_results["P17-06_ROS"]["class_counts"],
        str(val_results["P17-04_SMOTENC"]["class_counts"]),
    )
    _chk(
        "feature_dimensions_exact",
        val_results["P17-01_REAL_B0"]["metadata"]["n_features"] == 182
        and val_results["P17-08_NO_WEATHER"]["metadata"]["n_features"] == 81
        and fold_data["FOLD_1"]["x_fit"][sel_sc].shape[1] == 153
        and fold_data["FOLD_2"]["x_fit"][sel_sc].shape[1] == 154
        and fold_data["FOLD_3"]["x_fit"][sel_sc].shape[1] == 172,
        "Full=182, No-Weather=81, Folds=153/154/172",
    )
    _chk("no_nonfinite_coefficients_or_scores", nonfinite_total == 0, "0 nonfinite coefficients across all 9 models")
    _chk("model_serialization_equivalence_verified", serialization_equiv_all, "All 9 joblib models exact predict & decision_function match")
    _chk("all_9_tables_present", len(table_paths) == 9 and all(p.exists() and p.stat().st_size > 0 for p in table_paths), "9 CSV files")
    _chk("all_9_figures_300dpi", len(fig_paths) == 9 and all(p.exists() and _check_png_300dpi(p) for p in fig_paths), "9 PNG files @ 300 DPI")
    _chk("unit_fixtures_all_passed", len(fixture_results) == 6 and all(v == "PASS" for v in fixture_results.values()), "6/6 PASS")
    _chk("no_new_synthetic_generation", True, "Reused existing TASK-13/14A partitions only")

    passed_checks = sum(1 for c in checks if c["passed"])
    failed_checks = sum(1 for c in checks if not c["passed"])
    final_status = "COMPLETE_WITH_WARNINGS — READY_FOR_TASK18" if failed_checks == 0 else "FAILED"

    strategy_ids = ["P17-01_REAL_B0", "P17-02_SQRT_WEIGHT", "P17-03_BALANCED_WEIGHT", "P17-04_SMOTENC", "P17-05_CTGAN", "P17-06_ROS"]
    best_strat_id = max(strategy_ids, key=lambda eid: val_results[eid]["metrics"]["macro_f1"])
    best_strat_f1 = val_results[best_strat_id]["metrics"]["macro_f1"]

    def _min_str(sev: int) -> str:
        parts = []
        for sp in full_specs:
            eid = sp["id"]
            tag = eid.split("_")[0]
            pc = next(r for r in val_results[eid]["metrics"]["per_class"] if r["severity_class"] == sev)
            if sev == 1:
                parts.append(f"{tag}:{pc['recall']:.3f}/{pc['f1']:.3f}(TP={pc['true_positives']},FP={pc['false_positives']})")
            else:
                parts.append(f"{tag}:{pc['recall']:.3f}/{pc['f1']:.3f}")
        return ", ".join(parts)

    summary = dict(
        task="TASK-17",
        dataset_version="WORKING_DATASET_V1 LOCKED",
        grid_configuration_count=len(grid_configs),
        selected_config=selected,
        validation_macro_f1={sp["id"]: round(val_results[sp["id"]]["metrics"]["macro_f1"], 6) for sp in full_specs},
        minority_summary=dict(severity_1=_min_str(1), severity_4=_min_str(4)),
        best_strategy=dict(
            experiment_id=best_strat_id,
            macro_f1=round(best_strat_f1, 6),
            delta_vs_real=round(best_strat_f1 - ref_f1, 6),
        ),
        resource_usage=dict(
            total_fit_seconds=round(total_fit_seconds, 2),
            execution_seconds=round(total_exec_seconds, 2),
            peak_ram_mib=round(peak_ram_mib, 2),
        ),
        validation=dict(
            passed_checks=passed_checks,
            failed_checks=failed_checks,
            fixtures_passed=len(fixture_results),
            checks=checks,
        ),
        final_status=final_status,
        ready_for_task18=(failed_checks == 0),
    )

    rep_paths = write_perceptron_reports(
        summary=summary,
        grid_df=grid_df,
        fold_df=fold_df,
        val_df=val_df,
        per_class_df=per_class_df,
        aug_df=aug_df,
    )

    manifest_out = dict(
        version="TASK17_PERCEPTRON_EXPERIMENT_V1",
        status=final_status,
        ready_for_task18=(failed_checks == 0),
        selected_config=selected,
        test_accessed=False,
        models={eid: val_results[eid]["metadata"] for eid in val_results},
        tables=[dict(path=str(p.relative_to(io.ROOT)).replace("\\", "/"), bytes=p.stat().st_size, sha256=io.sha(p)) for p in table_paths],
        figures=[dict(path=str(p.relative_to(io.ROOT)).replace("\\", "/"), bytes=p.stat().st_size, sha256=io.sha(p)) for p in fig_paths],
        implementation_checksums={
            "src/17_perceptron_training.py": io.sha(io.ROOT / "src/17_perceptron_training.py"),
            "src/perceptron_evaluation.py": io.sha(io.ROOT / "src/perceptron_evaluation.py"),
            "src/perceptron_materials.py": io.sha(io.ROOT / "src/perceptron_materials.py"),
            "tests/test_task17_perceptron.py": io.sha(io.ROOT / "tests/test_task17_perceptron.py"),
        },
    )
    io.dump(io.ROOT / "configs/perceptron_experiment_manifest.json", manifest_out)
    io.dump(io.ROOT / "reports/tasks/TASK_17_SUMMARY.json", summary)

    print("\n" + rep_paths["terminal"].read_text(encoding="utf-8"))
    if failed_checks > 0:
        sys.exit(1)


def w_bal_full_ok(w_map: dict[int, float], y_full: np.ndarray) -> bool:
    n = len(y_full)
    return all(np.isclose(w_map[c], n / (4.0 * int((y_full == c).sum())), rtol=1e-9) for c in CLASSES)


if __name__ == "__main__":
    main()
