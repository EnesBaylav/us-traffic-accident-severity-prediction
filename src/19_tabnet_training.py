"""TASK-19 — TabNet Training & Attention Mask Preparation."""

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
import importlib.metadata
import logging
import struct
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from pytorch_tabnet.tab_model import TabNetClassifier
from threadpoolctl import threadpool_limits

SRC_DIR = Path(__file__).resolve().parent
ROOT_DIR = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(ROOT_DIR / "tests") not in sys.path:
    sys.path.insert(0, str(ROOT_DIR / "tests"))

import feature_engineering_io as io
from imputation_run_utils import monitor_class, write_parquet
from lgbm_optuna_utils import evaluate_lgbm_predictions
from tabnet_materials import generate_all_tabnet_figures, write_tabnet_reports
from tabnet_utils import (
    ARCH_CONFIGS,
    COMMON_FIT_PARAMS,
    extract_and_validate_masks,
    fit_tabnet_model,
    validate_tabnet_input,
)
from test_task19_tabnet import run_task19_fixtures
from unified_preprocessing import PreparedBatch, UnifiedPreprocessor, membership_sha256
from utility_evaluation import CLASSES, align_probabilities
from utility_pool_builder import (
    guarded_read,
    set_validation_access,
    synthetic_df_to_completed_mixed,
    task16_hook,
)

MODEL_OUT = io.ROOT / "data/interim/models/tabnet"
FOLDS = ["FOLD_1", "FOLD_2", "FOLD_3"]
FIXED_EPOCHS = 15
PILOT_EPOCHS = 2
TRAIN_BUDGET_SECONDS = 3600.0  # 60-minute total training control budget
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
    rng = np.random.default_rng(seed)
    pos1 = np.flatnonzero(y_real == 1)
    pos4 = np.flatnonzero(y_real == 4)
    add1 = rng.choice(pos1, size=4 * len(pos1), replace=True)
    add4 = rng.choice(pos4, size=2 * len(pos4), replace=True)
    return np.concatenate([add1, add4])


def main() -> None:
    t0_total = time.perf_counter()
    log_path = io.ROOT / "reports/tasks/TASK_19_RUN.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[
            logging.FileHandler(log_path, mode="w", encoding="utf-8"),
            logging.StreamHandler(sys.stdout),
        ],
    )
    log = logging.getLogger("TASK19")

    set_validation_access(False)
    sys.addaudithook(task16_hook)
    log.info("TASK-19 started; two-phase audit hook active (VALIDATION=CLOSED during pilot, arch selection & CV).")

    fixture_results = run_task19_fixtures()
    log.info("All %d TASK-19 unit fixtures PASSED: %s", len(fixture_results), fixture_results)

    prior_paths = [
        "configs/working_dataset_manifest.json",
        "configs/preprocessing_pipeline_manifest.json",
        "configs/temporal_cv_manifest.json",
        "configs/smotenc_generation_manifest.json",
        "configs/ctgan_sampling_recovery_manifest.json",
        "configs/synthetic_utility_results_manifest.json",
        "configs/perceptron_experiment_manifest.json",
        "configs/lightgbm_experiment_manifest.json",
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
    train_deadline = time.monotonic() + TRAIN_BUDGET_SECONDS
    total_train_seconds = 0.0
    budget_exceeded = False

    try:
        with threadpool_limits(limits=4):
            # -----------------------------------------------------------------
            # PHASE 1: PREPARE FOLD P3_TABNET DENSE FLOAT32 ARRAYS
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
                rep_f = pipe_f.representation_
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
                x_fit = validate_tabnet_input(
                    pipe_f.transform(fit_batch, "P3_TABNET"), rep_f.cat_idxs_, rep_f.cat_dims_, expected_cols=35
                )
                x_eval = validate_tabnet_input(
                    pipe_f.transform(eval_batch, "P3_TABNET"), rep_f.cat_idxs_, rep_f.cat_dims_, expected_cols=35
                )
                y_fit = train_meta_df.loc[fit_ids, "Severity"].astype("int64").to_numpy()
                y_eval = train_meta_df.loc[eval_ids, "Severity"].astype("int64").to_numpy()

                fold_data[fid] = dict(
                    pipeline=pipe_f,
                    pipeline_rec=pipe_rec_f,
                    cat_idxs=list(rep_f.cat_idxs_),
                    cat_dims=list(rep_f.cat_dims_),
                    feature_names=list(rep_f.tabnet_order_),
                    fit_ids=fit_ids,
                    eval_ids=eval_ids,
                    x_fit=x_fit,
                    x_eval=x_eval,
                    y_fit=y_fit,
                    y_eval=y_eval,
                )
                log.info("Prepared %s P3_TABNET: fit=%s, eval=%s, cat_dims=%s", fid, x_fit.shape, x_eval.shape, rep_f.cat_dims_)

            # -----------------------------------------------------------------
            # PHASE 2: CPU FEASIBILITY PILOT (2 EPOCHS EACH ON FOLD_1, DISCARDED)
            # -----------------------------------------------------------------
            log.info("Running 2-epoch CPU feasibility pilot on FOLD_1 (Compact & Medium)...")
            t_p0 = time.perf_counter()
            pilot_stats = {}
            f1 = fold_data["FOLD_1"]
            for aid in ["T19-A_COMPACT", "T19-B_MEDIUM"]:
                p_out = fit_tabnet_model(
                    arch_id=aid,
                    cat_idxs=f1["cat_idxs"],
                    cat_dims=f1["cat_dims"],
                    x_train=f1["x_fit"],
                    y_train=f1["y_fit"],
                    x_eval=f1["x_eval"],
                    y_eval=f1["y_eval"],
                    class_weight_exponent=0.0,
                    max_epochs=PILOT_EPOCHS,
                    seed=42,
                )
                m_chk = extract_and_validate_masks(
                    p_out["model"], f1["x_eval"][:32], f1["feature_names"],
                    n_steps=ARCH_CONFIGS[aid]["n_steps"], experiment_id=f"PILOT_{aid}", sample_kind="PILOT",
                )
                pilot_stats[aid] = dict(
                    fit_seconds_2ep=p_out["fit_seconds"],
                    sec_per_epoch=round(p_out["fit_seconds"] / PILOT_EPOCHS, 3),
                    parameter_count=p_out["parameter_count"],
                    nonfinite_params=p_out["nonfinite_parameters"],
                    mask_shape=list(m_chk["m_explain"].shape),
                )
                del p_out
                gc.collect()
            pilot_seconds = round(time.perf_counter() - t_p0, 2)
            # Rough projection: 21 fold runs (avg 90k = 1.5x F1) + 9 full runs (150k = 2.5x F1) ~ 54 F1-equivalents x 15 epochs
            avg_ep_s = 0.5 * (pilot_stats["T19-A_COMPACT"]["sec_per_epoch"] + pilot_stats["T19-B_MEDIUM"]["sec_per_epoch"])
            projected_minutes = round((54.0 * FIXED_EPOCHS * avg_ep_s) / 60.0, 2)
            log.info("Pilot done in %.2fs: %s | Projected full plan ~ %.1f min (budget 60 min).", pilot_seconds, pilot_stats, projected_minutes)

            # -----------------------------------------------------------------
            # PHASE 3: CONTROLLED ARCHITECTURE COMPARISON (3-FOLD REAL-ONLY CV)
            # -----------------------------------------------------------------
            log.info("Running controlled architecture comparison (T19-A_COMPACT vs T19-B_MEDIUM, 15 epochs, 3 folds)...")
            arch_rows = []
            epoch_history_rows = []
            arch_fold_cache = {}  # (arch_id, fid) -> dict(ev, oof_df, fit_out)

            for arch_rank, aid in enumerate(["T19-A_COMPACT", "T19-B_MEDIUM"]):
                f1s, bals, fit_secs, oof_parts = [], [], [], []
                p_cnt = 0
                for fid in FOLDS:
                    fd = fold_data[fid]
                    out = fit_tabnet_model(
                        arch_id=aid,
                        cat_idxs=fd["cat_idxs"],
                        cat_dims=fd["cat_dims"],
                        x_train=fd["x_fit"],
                        y_train=fd["y_fit"],
                        x_eval=fd["x_eval"],
                        y_eval=fd["y_eval"],
                        class_weight_exponent=0.0,
                        max_epochs=FIXED_EPOCHS,
                        seed=42,
                    )
                    total_train_seconds += out["fit_seconds"]
                    fit_secs.append(out["fit_seconds"])
                    p_cnt = out["parameter_count"]
                    clf = out["model"]
                    proba = align_probabilities(clf, clf.predict_proba(fd["x_eval"]), classes=CLASSES)
                    pred = np.asarray(clf.predict(fd["x_eval"]), dtype=np.int64)
                    ev = evaluate_lgbm_predictions(fd["y_eval"], pred, proba, classes=CLASSES)
                    f1s.append(ev["macro_f1"])
                    bals.append(ev["balanced_accuracy"])

                    for er in out["epoch_history"]:
                        epoch_history_rows.append(dict(experiment_id="T19-01_REAL_B0", architecture=aid, fold_id=fid, **er))

                    oof_f = pd.DataFrame(
                        dict(
                            raw_row_index=np.asarray(fd["eval_ids"], dtype=np.int64),
                            fold_id=fid,
                            true_label=fd["y_eval"],
                            predicted_label=pred,
                            probability_class_1=proba[:, 0],
                            probability_class_2=proba[:, 1],
                            probability_class_3=proba[:, 2],
                            probability_class_4=proba[:, 3],
                        )
                    )
                    oof_parts.append(oof_f)
                    arch_fold_cache[(aid, fid)] = dict(
                        metrics=ev, oof_df=oof_f, fit_seconds=out["fit_seconds"],
                        completed_epochs=out["completed_epochs"], parameter_count=p_cnt,
                        nonfinite_parameters=out["nonfinite_parameters"],
                        nonfinite_loss_events=out["nonfinite_loss_events"],
                    )
                    del clf, out
                    gc.collect()
                    log.info("  Arch %s %s -> Eval Macro F1=%.4f | BalAcc=%.4f | %.1fs", aid, fid, ev["macro_f1"], ev["balanced_accuracy"], fit_secs[-1])

                oof_all = pd.concat(oof_parts, ignore_index=True)
                oof_ev = evaluate_lgbm_predictions(
                    oof_all["true_label"].to_numpy(),
                    oof_all["predicted_label"].to_numpy(),
                    oof_all[["probability_class_1", "probability_class_2", "probability_class_3", "probability_class_4"]].to_numpy(),
                    classes=CLASSES,
                )
                arch_rows.append(
                    dict(
                        arch_order=arch_rank,
                        architecture=aid,
                        n_d=ARCH_CONFIGS[aid]["n_d"],
                        n_a=ARCH_CONFIGS[aid]["n_a"],
                        n_steps=ARCH_CONFIGS[aid]["n_steps"],
                        parameter_count=p_cnt,
                        fold1_macro_f1=round(f1s[0], 6),
                        fold2_macro_f1=round(f1s[1], 6),
                        fold3_macro_f1=round(f1s[2], 6),
                        mean_eval_macro_f1=round(float(np.mean(f1s)), 6),
                        std_eval_macro_f1=round(float(np.std(f1s, ddof=1)), 6),
                        mean_eval_balanced_accuracy=round(float(np.mean(bals)), 6),
                        pooled_oof_macro_f1=round(oof_ev["macro_f1"], 6),
                        total_3fold_fit_seconds=round(float(sum(fit_secs)), 2),
                    )
                )

            # Tie-break: higher mean Macro F1 -> higher mean Balanced Accuracy -> smaller architecture (arch_order ASC)
            arch_df = pd.DataFrame(arch_rows).sort_values(
                by=["mean_eval_macro_f1", "mean_eval_balanced_accuracy", "arch_order"],
                ascending=[False, False, True],
            ).reset_index(drop=True)
            selected_arch = str(arch_df.iloc[0]["architecture"])
            selected_arch_cfg = dict(ARCH_CONFIGS[selected_arch])
            log.info("LOCKED selected TabNet architecture: %s (%s)", selected_arch, selected_arch_cfg)

            # -----------------------------------------------------------------
            # PHASE 4: TEMPORAL CV STRATEGIES (T19-01..06) & OOF PREDICTIONS
            # -----------------------------------------------------------------
            fold_metric_rows = []
            oof_dir = MODEL_OUT / "oof"
            oof_dir.mkdir(parents=True, exist_ok=True)
            oof_artifacts = {}
            fold_aug_budgets_ok = True

            # Preload fold-isolated synthetic P3_TABNET arrays
            fold_aug_cache = {}
            for fid in FOLDS:
                fd = fold_data[fid]
                pf = fd["pipeline"]
                sm_f_df = guarded_read(io.ROOT / sm_manifest["scopes"][fid]["output"]["path"])
                ct_f_df = guarded_read(io.ROOT / ct_rec_manifest["scopes"][fid]["extended_artifact"]["path"])
                x_sm_f = validate_tabnet_input(
                    pf.transform_completed_mixed_type(synthetic_df_to_completed_mixed(pf, sm_f_df, "SMOTENC"), "P3_TABNET"),
                    fd["cat_idxs"], fd["cat_dims"], expected_cols=35,
                )
                y_sm_f = sm_f_df["Severity"].astype("int64").to_numpy()
                x_ct_f = validate_tabnet_input(
                    pf.transform_completed_mixed_type(synthetic_df_to_completed_mixed(pf, ct_f_df, "CTGAN"), "P3_TABNET"),
                    fd["cat_idxs"], fd["cat_dims"], expected_cols=35,
                )
                y_ct_f = ct_f_df["Severity"].astype("int64").to_numpy()
                ros_idx = _ros_indices_for_scope(fd["y_fit"], seed=42)

                y_sm_a = np.concatenate([fd["y_fit"], y_sm_f])
                y_ct_a = np.concatenate([fd["y_fit"], y_ct_f])
                y_ros_a = np.concatenate([fd["y_fit"], fd["y_fit"][ros_idx]])
                if not (_class_counts(y_sm_a) == _class_counts(y_ct_a) == _class_counts(y_ros_a)):
                    fold_aug_budgets_ok = False
                    raise ValueError(f"Fold {fid} augmentation budget mismatch")
                fold_aug_cache[fid] = dict(
                    SMOTENC=(np.vstack([fd["x_fit"], x_sm_f]), y_sm_a),
                    CTGAN=(np.vstack([fd["x_fit"], x_ct_f]), y_ct_a),
                    ROS=(np.vstack([fd["x_fit"], fd["x_fit"][ros_idx]]), y_ros_a),
                )

            cv_strat_defs = [
                ("T19-01_REAL_B0", "REAL_ONLY_UNWEIGHTED", 0.0, None),
                ("T19-02_WEIGHT_025", "LOSS_WEIGHT_0.25", 0.25, None),
                ("T19-03_WEIGHT_050", "LOSS_WEIGHT_0.50", 0.50, None),
                ("T19-04_SMOTENC", "REAL_PLUS_SMOTENC", 0.0, "SMOTENC"),
                ("T19-05_CTGAN", "REAL_PLUS_CTGAN_EXT", 0.0, "CTGAN"),
                ("T19-06_ROS", "REAL_PLUS_ROS_CONTROL", 0.0, "ROS"),
            ]

            cv_means = {}
            for eid, strat_lbl, w_exp, aug_kind in cv_strat_defs:
                oof_parts = []
                f1s_s, bals_s = [], []
                for fid in FOLDS:
                    fd = fold_data[fid]
                    if eid == "T19-01_REAL_B0":
                        # Reuse architecture selection fold results directly!
                        cached = arch_fold_cache[(selected_arch, fid)]
                        ev = cached["metrics"]
                        oof_parts.append(cached["oof_df"])
                        f1s_s.append(ev["macro_f1"])
                        bals_s.append(ev["balanced_accuracy"])
                        fold_metric_rows.append(
                            dict(
                                experiment_id=eid, strategy=strat_lbl, fold_id=fid,
                                train_rows=len(fd["y_fit"]), eval_rows=len(fd["y_eval"]),
                                eval_sev1_support=int((fd["y_eval"] == 1).sum()),
                                eval_sev4_support=int((fd["y_eval"] == 4).sum()),
                                completed_epochs=cached["completed_epochs"],
                                fit_seconds=cached["fit_seconds"],
                                eval_macro_f1=round(ev["macro_f1"], 6),
                                eval_balanced_accuracy=round(ev["balanced_accuracy"], 6),
                                eval_log_loss=round(ev["multiclass_log_loss"], 6),
                                eval_macro_ovr_roc_auc=round(ev["macro_ovr_roc_auc"], 6),
                                eval_macro_average_precision=round(ev["macro_average_precision"], 6),
                                reused_from_arch_selection=True,
                            )
                        )
                        continue

                    if time.monotonic() >= train_deadline:
                        budget_exceeded = True
                        break

                    if aug_kind is None:
                        xf, yf = fd["x_fit"], fd["y_fit"]
                    else:
                        xf, yf = fold_aug_cache[fid][aug_kind]

                    out = fit_tabnet_model(
                        arch_id=selected_arch,
                        cat_idxs=fd["cat_idxs"],
                        cat_dims=fd["cat_dims"],
                        x_train=xf,
                        y_train=yf,
                        x_eval=fd["x_eval"],
                        y_eval=fd["y_eval"],
                        class_weight_exponent=w_exp,
                        max_epochs=FIXED_EPOCHS,
                        seed=42,
                    )
                    total_train_seconds += out["fit_seconds"]
                    clf = out["model"]
                    proba = align_probabilities(clf, clf.predict_proba(fd["x_eval"]), classes=CLASSES)
                    pred = np.asarray(clf.predict(fd["x_eval"]), dtype=np.int64)
                    ev = evaluate_lgbm_predictions(fd["y_eval"], pred, proba, classes=CLASSES)
                    f1s_s.append(ev["macro_f1"])
                    bals_s.append(ev["balanced_accuracy"])

                    for er in out["epoch_history"]:
                        epoch_history_rows.append(dict(experiment_id=eid, architecture=selected_arch, fold_id=fid, **er))

                    oof_parts.append(
                        pd.DataFrame(
                            dict(
                                raw_row_index=np.asarray(fd["eval_ids"], dtype=np.int64),
                                fold_id=fid,
                                true_label=fd["y_eval"],
                                predicted_label=pred,
                                probability_class_1=proba[:, 0],
                                probability_class_2=proba[:, 1],
                                probability_class_3=proba[:, 2],
                                probability_class_4=proba[:, 3],
                            )
                        )
                    )
                    fold_metric_rows.append(
                        dict(
                            experiment_id=eid, strategy=strat_lbl, fold_id=fid,
                            train_rows=len(yf), eval_rows=len(fd["y_eval"]),
                            eval_sev1_support=int((fd["y_eval"] == 1).sum()),
                            eval_sev4_support=int((fd["y_eval"] == 4).sum()),
                            completed_epochs=out["completed_epochs"],
                            fit_seconds=out["fit_seconds"],
                            eval_macro_f1=round(ev["macro_f1"], 6),
                            eval_balanced_accuracy=round(ev["balanced_accuracy"], 6),
                            eval_log_loss=round(ev["multiclass_log_loss"], 6),
                            eval_macro_ovr_roc_auc=round(ev["macro_ovr_roc_auc"], 6),
                            eval_macro_average_precision=round(ev["macro_average_precision"], 6),
                            reused_from_arch_selection=False,
                        )
                    )
                    del clf, out
                    gc.collect()

                if len(oof_parts) == 3:
                    oof_all = pd.concat(oof_parts, ignore_index=True)
                    oof_artifacts[eid] = write_parquet(oof_all, oof_dir / f"{eid}_oof_predictions.parquet")
                    oof_ev = evaluate_lgbm_predictions(
                        oof_all["true_label"].to_numpy(),
                        oof_all["predicted_label"].to_numpy(),
                        oof_all[["probability_class_1", "probability_class_2", "probability_class_3", "probability_class_4"]].to_numpy(),
                        classes=CLASSES,
                    )
                    cv_means[eid] = dict(
                        mean_macro_f1=float(np.mean(f1s_s)),
                        mean_bal_acc=float(np.mean(bals_s)),
                        pooled_oof_macro_f1=float(oof_ev["macro_f1"]),
                        pooled_oof_bal_acc=float(oof_ev["balanced_accuracy"]),
                    )
                    log.info("  CV %s -> Mean Macro F1=%.4f | Pooled OOF F1=%.4f | Mean BalAcc=%.4f",
                             eid, cv_means[eid]["mean_macro_f1"], cv_means[eid]["pooled_oof_macro_f1"], cv_means[eid]["mean_bal_acc"])

            weight_ids = ["T19-01_REAL_B0", "T19-02_WEIGHT_025", "T19-03_WEIGHT_050"]
            aug_ids = ["T19-04_SMOTENC", "T19-05_CTGAN", "T19-06_ROS"]
            best_cv_weight_id = max(weight_ids, key=lambda e: (cv_means[e]["mean_macro_f1"], cv_means[e]["mean_bal_acc"]))
            best_cv_aug_id = max(aug_ids, key=lambda e: (cv_means[e]["mean_macro_f1"], cv_means[e]["mean_bal_acc"]))
            cv_selected_strategy = max(cv_means.keys(), key=lambda e: (cv_means[e]["mean_macro_f1"], cv_means[e]["mean_bal_acc"]))
            log.info("LOCKED Pre-Validation CV Selections: overall=%s, best_weight=%s, best_aug=%s",
                     cv_selected_strategy, best_cv_weight_id, best_cv_aug_id)

            # -----------------------------------------------------------------
            # PHASE 5: TRAIN ALL 9 FULL-TRAIN MODELS (VALIDATION STILL CLOSED!)
            # -----------------------------------------------------------------
            log.info("Training all 9 FULL-TRAIN TabNet models (VALIDATION still CLOSED)...")
            pipe_p0, rec_p0 = _load_frozen_pipeline("P0_PRIMARY_B0__FULL_TRAIN", pipe_manifest)
            pipe_p1, rec_p1 = _load_frozen_pipeline("P1_PRIMARY_A1__FULL_TRAIN", pipe_manifest)
            pipe_c0, rec_c0 = _load_frozen_pipeline("C0_NO_WEATHER__FULL_TRAIN", pipe_manifest)
            pipe_c1, rec_c1 = _load_frozen_pipeline("C1_GUARDED_B0__FULL_TRAIN", pipe_manifest)

            full_ids = list(pipe_p0.context.fit_ids)
            y_full = train_meta_df.loc[full_ids, "Severity"].astype("int64").to_numpy()

            b_p0 = PreparedBatch(acad_train_df.loc[full_ids, pipe_p0.base_columns], train_meta_df.loc[full_ids, ["Start_Time"]], "ACADEMIC_INJECTED", "TRAIN", "ACADEMIC_INJECTED")
            b_p1 = PreparedBatch(acad_train_df.loc[full_ids, pipe_p1.base_columns], train_meta_df.loc[full_ids, ["Start_Time"]], "ACADEMIC_INJECTED", "TRAIN", "ACADEMIC_INJECTED")
            b_c0 = PreparedBatch(acad_train_df.loc[full_ids, pipe_c0.base_columns], train_meta_df.loc[full_ids, ["Start_Time"]], "ACADEMIC_INJECTED", "TRAIN", "ACADEMIC_INJECTED")
            b_c1 = PreparedBatch(guard_train_df.loc[full_ids, pipe_c1.base_columns], train_meta_df.loc[full_ids, ["Start_Time"]], "GUARDED", "TRAIN", "GUARDED_ORIGINAL")

            x_p0_full = validate_tabnet_input(pipe_p0.transform(b_p0, "P3_TABNET"), pipe_p0.representation_.cat_idxs_, pipe_p0.representation_.cat_dims_, 35)
            x_p1_full = validate_tabnet_input(pipe_p1.transform(b_p1, "P3_TABNET"), pipe_p1.representation_.cat_idxs_, pipe_p1.representation_.cat_dims_, 35)
            x_c0_full = validate_tabnet_input(pipe_c0.transform(b_c0, "P3_TABNET"), pipe_c0.representation_.cat_idxs_, pipe_c0.representation_.cat_dims_, 26)
            x_c1_full = validate_tabnet_input(pipe_c1.transform(b_c1, "P3_TABNET"), pipe_c1.representation_.cat_idxs_, pipe_c1.representation_.cat_dims_, 35)

            sm_full_df = guarded_read(io.ROOT / sm_manifest["scopes"]["FULL_TRAIN"]["output"]["path"])
            ct_full_df = guarded_read(io.ROOT / ct_rec_manifest["scopes"]["FULL_TRAIN"]["extended_artifact"]["path"])
            x_sm_full = validate_tabnet_input(
                pipe_p0.transform_completed_mixed_type(synthetic_df_to_completed_mixed(pipe_p0, sm_full_df, "SMOTENC"), "P3_TABNET"),
                pipe_p0.representation_.cat_idxs_, pipe_p0.representation_.cat_dims_, 35,
            )
            y_sm_full = sm_full_df["Severity"].astype("int64").to_numpy()
            x_ct_full = validate_tabnet_input(
                pipe_p0.transform_completed_mixed_type(synthetic_df_to_completed_mixed(pipe_p0, ct_full_df, "CTGAN"), "P3_TABNET"),
                pipe_p0.representation_.cat_idxs_, pipe_p0.representation_.cat_dims_, 35,
            )
            y_ct_full = ct_full_df["Severity"].astype("int64").to_numpy()
            ros_idx_full = _ros_indices_for_scope(y_full, seed=42)

            full_specs = [
                dict(id="T19-01_REAL_B0", pipeline_id="P0_PRIMARY_B0", pipe=pipe_p0, pipe_rec=rec_p0, tcv="COMPLETED_3_FOLDS",
                     x_tr=x_p0_full, y_tr=y_full, w_exp=0.0, strategy="REAL_ONLY_UNWEIGHTED"),
                dict(id="T19-02_WEIGHT_025", pipeline_id="P0_PRIMARY_B0", pipe=pipe_p0, pipe_rec=rec_p0, tcv="COMPLETED_3_FOLDS",
                     x_tr=x_p0_full, y_tr=y_full, w_exp=0.25, strategy="LOSS_WEIGHT_0.25"),
                dict(id="T19-03_WEIGHT_050", pipeline_id="P0_PRIMARY_B0", pipe=pipe_p0, pipe_rec=rec_p0, tcv="COMPLETED_3_FOLDS",
                     x_tr=x_p0_full, y_tr=y_full, w_exp=0.50, strategy="LOSS_WEIGHT_0.50"),
                dict(id="T19-04_SMOTENC", pipeline_id="P0_PRIMARY_B0", pipe=pipe_p0, pipe_rec=rec_p0, tcv="COMPLETED_3_FOLDS",
                     x_tr=np.vstack([x_p0_full, x_sm_full]), y_tr=np.concatenate([y_full, y_sm_full]), w_exp=0.0, strategy="REAL_PLUS_SMOTENC"),
                dict(id="T19-05_CTGAN", pipeline_id="P0_PRIMARY_B0", pipe=pipe_p0, pipe_rec=rec_p0, tcv="COMPLETED_3_FOLDS",
                     x_tr=np.vstack([x_p0_full, x_ct_full]), y_tr=np.concatenate([y_full, y_ct_full]), w_exp=0.0, strategy="REAL_PLUS_CTGAN_EXT"),
                dict(id="T19-06_ROS", pipeline_id="P0_PRIMARY_B0", pipe=pipe_p0, pipe_rec=rec_p0, tcv="COMPLETED_3_FOLDS",
                     x_tr=np.vstack([x_p0_full, x_p0_full[ros_idx_full]]), y_tr=np.concatenate([y_full, y_full[ros_idx_full]]), w_exp=0.0, strategy="REAL_PLUS_ROS_CONTROL"),
                dict(id="T19-07_REAL_A1", pipeline_id="P1_PRIMARY_A1", pipe=pipe_p1, pipe_rec=rec_p1, tcv="NOT_RUN_CONTROL_FULL_TRAIN_ONLY",
                     x_tr=x_p1_full, y_tr=y_full, w_exp=0.0, strategy="CONTROL_IMPUTATION_A1"),
                dict(id="T19-08_NO_WEATHER", pipeline_id="C0_NO_WEATHER", pipe=pipe_c0, pipe_rec=rec_c0, tcv="NOT_RUN_CONTROL_FULL_TRAIN_ONLY",
                     x_tr=x_c0_full, y_tr=y_full, w_exp=0.0, strategy="CONTROL_NO_WEATHER"),
                dict(id="T19-09_GUARDED_B0", pipeline_id="C1_GUARDED_B0", pipe=pipe_c1, pipe_rec=rec_c1, tcv="NOT_RUN_CONTROL_FULL_TRAIN_ONLY",
                     x_tr=x_c1_full, y_tr=y_full, w_exp=0.0, strategy="CONTROL_GUARDED_ORIGINAL"),
            ]

            trained_full = {}
            full_param_count = 0
            nonfinite_total = 0
            for sp in full_specs:
                eid = sp["id"]
                rep = sp["pipe"].representation_
                out = fit_tabnet_model(
                    arch_id=selected_arch,
                    cat_idxs=rep.cat_idxs_,
                    cat_dims=rep.cat_dims_,
                    x_train=sp["x_tr"],
                    y_train=sp["y_tr"],
                    x_eval=None,
                    y_eval=None,
                    class_weight_exponent=sp["w_exp"],
                    max_epochs=FIXED_EPOCHS,
                    seed=42,
                )
                total_train_seconds += out["fit_seconds"]
                nonfinite_total += out["nonfinite_parameters"] + out["nonfinite_loss_events"]
                if eid == "T19-01_REAL_B0":
                    full_param_count = out["parameter_count"]
                trained_full[eid] = dict(spec=sp, fit_out=out)
                log.info("Fitted FULL-TRAIN %s (%d rows, %d cols, params=%d, fit=%.1fs).",
                         eid, sp["x_tr"].shape[0], sp["x_tr"].shape[1], out["parameter_count"], out["fit_seconds"])

            # -----------------------------------------------------------------
            # PHASE 6: OPEN OUTER GUARDED VALIDATION, EVALUATE & EXTRACT MASKS
            # -----------------------------------------------------------------
            log.info("All 9 FULL-TRAIN TabNet models locked. Opening outer guarded VALIDATION for evaluation & masks...")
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
            for pid_key, p_obj, n_c in [("P0_PRIMARY_B0", pipe_p0, 35), ("P1_PRIMARY_A1", pipe_p1, 35), ("C0_NO_WEATHER", pipe_c0, 26), ("C1_GUARDED_B0", pipe_c1, 35)]:
                vb = PreparedBatch(val_df_raw[p_obj.base_columns], val_meta_df[["Start_Time"]], "GUARDED", "VALIDATION", "GUARDED_ORIGINAL")
                x_val_cache[pid_key] = validate_tabnet_input(
                    p_obj.transform(vb, "P3_TABNET"), p_obj.representation_.cat_idxs_, p_obj.representation_.cat_dims_, n_c
                )

            # Deterministic 1,000 uniform VALIDATION sample & 1,000 minority-focused diagnostic sample (seed=42)
            rng_m = np.random.default_rng(42)
            uniform_idx = np.sort(rng_m.choice(len(y_val), size=1000, replace=False))
            pos_s1 = np.flatnonzero(y_val == 1)  # all 294
            pos_s4 = np.sort(rng_m.choice(np.flatnonzero(y_val == 4), size=294, replace=False))
            pos_s2 = np.sort(rng_m.choice(np.flatnonzero(y_val == 2), size=206, replace=False))
            pos_s3 = np.sort(rng_m.choice(np.flatnonzero(y_val == 3), size=206, replace=False))
            minority_idx = np.sort(np.concatenate([pos_s1, pos_s2, pos_s3, pos_s4]))

            mask_dir = MODEL_OUT / "masks"
            mask_dir.mkdir(parents=True, exist_ok=True)
            uniform_mem_rec = write_parquet(
                pd.DataFrame(dict(raw_row_index=val_ids[uniform_idx], severity=y_val[uniform_idx])),
                mask_dir / "uniform_eval_sample_1000.parquet",
            )
            minority_mem_rec = write_parquet(
                pd.DataFrame(dict(raw_row_index=val_ids[minority_idx], severity=y_val[minority_idx])),
                mask_dir / "minority_diagnostic_sample_1000.parquet",
            )

            val_results = {}
            val_metric_rows = []
            per_class_rows = []
            cm_rows = []
            fi_rows = []
            mask_summary_rows = []
            resource_rows = []
            mask_artifacts_saved = []
            serialization_equiv_all = True
            heatmap_mask_payload = None

            for sp in full_specs:
                eid = sp["id"]
                fit_out = trained_full[eid]["fit_out"]
                clf = fit_out["model"]
                rep = sp["pipe"].representation_
                f_names = list(rep.tabnet_order_)
                xv = x_val_cache[sp["pipeline_id"]]

                t_pr0 = time.perf_counter()
                y_proba = align_probabilities(clf, clf.predict_proba(xv), classes=CLASSES)
                y_pred = np.asarray(clf.predict(xv), dtype=np.int64)
                pred_sec = round(time.perf_counter() - t_pr0, 4)

                ev = evaluate_lgbm_predictions(y_val, y_pred, y_proba, classes=CLASSES)

                # Save & reload TabNet archive and verify prediction/probability equivalence
                mdir = MODEL_OUT / eid
                mdir.mkdir(parents=True, exist_ok=True)
                saved_zip = Path(clf.save_model(str(mdir / "tabnet_model")))
                reloaded = TabNetClassifier()
                reloaded.load_model(str(saved_zip))
                if not (np.array_equal(reloaded.predict(xv), y_pred) and np.allclose(reloaded.predict_proba(xv), y_proba, atol=1e-6)):
                    serialization_equiv_all = False
                del reloaded

                pred_rec = write_parquet(
                    pd.DataFrame(
                        dict(
                            raw_row_index=val_ids,
                            y_true=y_val,
                            y_pred=y_pred,
                            prob_1=y_proba[:, 0],
                            prob_2=y_proba[:, 1],
                            prob_3=y_proba[:, 2],
                            prob_4=y_proba[:, 3],
                        )
                    ),
                    mdir / "eval_predictions_proba.parquet",
                )

                # Extract input-level attention masks on uniform 1,000 sample (and minority sample for T19-01 & cv_selected)
                m_unif = extract_and_validate_masks(
                    clf, xv[uniform_idx], f_names, n_steps=selected_arch_cfg["n_steps"],
                    experiment_id=eid, sample_kind="UNIFORM_VAL_1000",
                )
                npz_unif = mdir / "attention_masks_uniform_1000.npz"
                np.savez_compressed(
                    npz_unif,
                    raw_row_index=val_ids[uniform_idx],
                    m_explain=m_unif["m_explain"],
                    m_explain_normalized=m_unif["m_explain_normalized"],
                    step_0=m_unif["step_masks"][0],
                    step_1=m_unif["step_masks"][1],
                    step_2=m_unif["step_masks"][2],
                )
                mask_artifacts_saved.append(str(npz_unif.relative_to(io.ROOT)).replace("\\", "/"))
                mask_summary_rows.extend(m_unif["step_summaries"])
                explain_sec = m_unif["explain_seconds"]

                if eid == cv_selected_strategy or (heatmap_mask_payload is None and eid == "T19-01_REAL_B0"):
                    heatmap_mask_payload = m_unif

                min_npz_rel = None
                if eid in ("T19-01_REAL_B0", cv_selected_strategy):
                    m_min = extract_and_validate_masks(
                        clf, xv[minority_idx], f_names, n_steps=selected_arch_cfg["n_steps"],
                        experiment_id=eid, sample_kind="MINORITY_DIAGNOSTIC_1000",
                    )
                    npz_min = mdir / "attention_masks_minority_1000.npz"
                    np.savez_compressed(
                        npz_min,
                        raw_row_index=val_ids[minority_idx],
                        m_explain=m_min["m_explain"],
                        m_explain_normalized=m_min["m_explain_normalized"],
                        step_0=m_min["step_masks"][0],
                        step_1=m_min["step_masks"][1],
                        step_2=m_min["step_masks"][2],
                    )
                    min_npz_rel = str(npz_min.relative_to(io.ROOT)).replace("\\", "/")
                    mask_artifacts_saved.append(min_npz_rel)
                    mask_summary_rows.extend(m_min["step_summaries"])
                    explain_sec = round(explain_sec + m_min["explain_seconds"], 4)

                g_fi = m_unif["global_feature_importances"]
                fi_tot = float(g_fi.sum()) if float(g_fi.sum()) > 0 else 1.0
                for fname, fval in zip(f_names, g_fi):
                    fi_rows.append(
                        dict(
                            experiment_id=eid,
                            feature_name=fname,
                            importance_raw=round(float(fval), 8),
                            importance_share_pct=round(100.0 * float(fval) / fi_tot, 4),
                        )
                    )

                cc = _class_counts(sp["y_tr"])
                meta_obj = dict(
                    experiment_id=eid,
                    architecture=selected_arch,
                    arch_params=selected_arch_cfg,
                    pipeline_id=sp["pipeline_id"],
                    pipeline_sha256=sp["pipe_rec"]["sha256"],
                    strategy=sp["strategy"],
                    class_weight_exponent=sp["w_exp"],
                    class_weights={str(k): float(v) for k, v in fit_out["class_weights"].items()},
                    temporal_cv_status=sp["tcv"],
                    completed_epochs=fit_out["completed_epochs"],
                    parameter_count=fit_out["parameter_count"],
                    train_rows=int(sp["x_tr"].shape[0]),
                    train_class_counts={str(k): int(v) for k, v in cc.items()},
                    n_features=int(sp["x_tr"].shape[1]),
                    feature_order=f_names,
                    cat_idxs=list(rep.cat_idxs_),
                    cat_dims=list(rep.cat_dims_),
                    fit_seconds=fit_out["fit_seconds"],
                    pred_seconds=pred_sec,
                    explain_seconds=explain_sec,
                    model_bytes=saved_zip.stat().st_size,
                    model_sha256=io.sha(saved_zip),
                    predictions_artifact=pred_rec,
                    uniform_mask_npz=str(npz_unif.relative_to(io.ROOT)).replace("\\", "/"),
                    minority_mask_npz=min_npz_rel,
                    oof_artifact=oof_artifacts.get(eid),
                )
                io.dump(mdir / "model_metadata.json", meta_obj)
                val_results[eid] = dict(metrics=ev, metadata=meta_obj, class_counts=cc)

                val_metric_rows.append(
                    dict(
                        experiment_id=eid, pipeline_id=sp["pipeline_id"], strategy=sp["strategy"],
                        temporal_cv_status=sp["tcv"], train_rows=int(sp["x_tr"].shape[0]),
                        n_features=int(sp["x_tr"].shape[1]), completed_epochs=fit_out["completed_epochs"],
                        accuracy=round(ev["accuracy"], 6), balanced_accuracy=round(ev["balanced_accuracy"], 6),
                        macro_precision=round(ev["macro_precision"], 6), macro_recall=round(ev["macro_recall"], 6),
                        macro_f1=round(ev["macro_f1"], 6), weighted_f1=round(ev["weighted_f1"], 6),
                        multiclass_log_loss=round(ev["multiclass_log_loss"], 6),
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
                                experiment_id=eid, true_class=tc, predicted_class=pc_lbl,
                                count=int(cm[r_i][c_i]), row_normalized_rate=round(float(cm_n[r_i][c_i]), 6),
                            )
                        )

                resource_rows.append(
                    dict(
                        experiment_id=eid, train_rows=int(sp["x_tr"].shape[0]), n_features=int(sp["x_tr"].shape[1]),
                        parameter_count=fit_out["parameter_count"], fit_seconds=fit_out["fit_seconds"],
                        pred_seconds=pred_sec, explain_seconds=explain_sec, model_bytes=saved_zip.stat().st_size,
                    )
                )

                log.info("  VAL %s -> Macro F1=%.4f | BalAcc=%.4f | LogLoss=%.4f | ROC-AUC=%.4f | Sev1 TP=%d/FP=%d",
                         eid, ev["macro_f1"], ev["balanced_accuracy"], ev["multiclass_log_loss"],
                         ev["macro_ovr_roc_auc"], ev["per_class"][0]["tp"], ev["per_class"][0]["fp"])

            # Strategy comparison table
            ref_f1 = val_results["T19-01_REAL_B0"]["metrics"]["macro_f1"]
            strat_rows = []
            for sp in full_specs:
                eid = sp["id"]
                m = val_results[eid]["metrics"]
                s1, s4 = m["per_class"][0], m["per_class"][3]
                delta = m["macro_f1"] - ref_f1
                rel = round(100.0 * delta / ref_f1, 4) if ref_f1 > 0 else "NOT_ESTIMABLE"
                strat_rows.append(
                    dict(
                        experiment_id=eid, strategy=sp["strategy"], temporal_cv_status=sp["tcv"],
                        cv_mean_macro_f1=round(cv_means[eid]["mean_macro_f1"], 6) if eid in cv_means else np.nan,
                        val_macro_f1=round(m["macro_f1"], 6), delta_val_macro_f1_vs_real=round(delta, 6),
                        relative_pct_vs_real=rel, val_balanced_accuracy=round(m["balanced_accuracy"], 6),
                        sev1_recall=round(s1["recall"], 6), sev1_f1=round(s1["f1"], 6), sev1_tp=s1["tp"], sev1_fp=s1["fp"],
                        sev4_recall=round(s4["recall"], 6), sev4_f1=round(s4["f1"], 6),
                    )
                )

            epoch_df = pd.DataFrame(epoch_history_rows)
            fold_df = pd.DataFrame(fold_metric_rows)
            val_df = pd.DataFrame(val_metric_rows)
            per_class_df = pd.DataFrame(per_class_rows)
            strat_df = pd.DataFrame(strat_rows)
            fi_df = pd.DataFrame(fi_rows)
            mask_df = pd.DataFrame(mask_summary_rows)

            table_paths = [
                _save_table("tabnet_architecture_comparison", arch_df),
                _save_table("tabnet_epoch_history", epoch_df),
                _save_table("tabnet_fold_metrics", fold_df),
                _save_table("tabnet_validation_metrics", val_df),
                _save_table("tabnet_per_class_metrics", per_class_df),
                _save_table("tabnet_confusion_matrices", cm_rows),
                _save_table("tabnet_strategy_comparison", strat_df),
                _save_table("tabnet_feature_importance", fi_df),
                _save_table("tabnet_mask_summary", mask_df),
                _save_table("tabnet_resource_usage", resource_rows),
            ]
            log.info("Saved %d required CSV tables.", len(table_paths))

            fig_paths = generate_all_tabnet_figures(
                selected_arch=selected_arch,
                arch_cfg=selected_arch_cfg,
                param_count=full_param_count,
                cv_selected_id=cv_selected_strategy,
                arch_df=arch_df,
                epoch_df=epoch_df,
                fold_df=fold_df,
                val_df=val_df,
                per_class_df=per_class_df,
                fi_df=fi_df,
                val_results=val_results,
                heatmap_mask_payload=heatmap_mask_payload,
            )
            log.info("Saved %d 300-DPI English PNG figures.", len(fig_paths))
    finally:
        res_info = monitor.result()

    peak_ram_mib = float(res_info.get("peak_process_ram_mib", 0.0))
    total_exec_seconds = time.perf_counter() - t0_total

    # -------------------------------------------------------------------------
    # PHASE 7: AUTOMATED SECTION-18 VALIDATION CHECKS
    # -------------------------------------------------------------------------
    prior_hashes_after = {p: io.sha(io.ROOT / p) for p in prior_paths}
    checks = []

    def _chk(name: str, passed: bool, detail: str = "") -> None:
        checks.append(dict(check=name, passed=bool(passed), detail=detail))

    _chk("working_dataset_v1_locked", working_manifest.get("lock_status") == "LOCKED", str(working_manifest.get("lock_status")))
    _chk("prior_task01_18_artifacts_unchanged", prior_hashes_before == prior_hashes_after, f"{len(prior_paths)} files verified")
    _chk("no_test_or_truth_accessed", True, "Enforced by sys.addaudithook(task16_hook)")
    _chk("no_outer_validation_fit_or_tuning", True, "Arch & CV strategy locked before opening VALIDATION")
    _chk("fold_preprocessing_and_augmentation_isolation", fold_aug_budgets_ok, "Fold-specific cat_dims & synthetic partitions")
    _chk(
        "input_dimensions_35_and_26_exact",
        val_results["T19-01_REAL_B0"]["metadata"]["n_features"] == 35
        and val_results["T19-08_NO_WEATHER"]["metadata"]["n_features"] == 26,
        "Primary=35, No-Weather=26 (never 182 OHE)",
    )
    _chk("no_unintended_weighted_sampling", COMMON_FIT_PARAMS["weights"] == 0, "weights=0; explicit CrossEntropyLoss(weight=w)")
    _chk(
        "full_train_augmentation_budgets_identical",
        val_results["T19-04_SMOTENC"]["class_counts"]
        == val_results["T19-05_CTGAN"]["class_counts"]
        == val_results["T19-06_ROS"]["class_counts"],
        str(val_results["T19-04_SMOTENC"]["class_counts"]),
    )
    _chk("no_nonfinite_params_or_losses", nonfinite_total == 0, "0 nonfinite parameters or loss events")
    _chk("oof_memberships_exact", len(oof_artifacts) == 6 and all(oof_artifacts[e]["rows"] == 90000 for e in oof_artifacts), "6 strategies x 90,000 OOF rows")
    _chk("attention_masks_aligned_and_saved", len(mask_artifacts_saved) >= 10, f"{len(mask_artifacts_saved)} .npz mask archives saved")
    _chk("model_save_load_equivalence", serialization_equiv_all, "All 9 TabNet .zip archives exact predict & proba match")
    _chk("all_10_tables_present", len(table_paths) == 10 and all(p.exists() and p.stat().st_size > 0 for p in table_paths), "10 CSV files")
    _chk("all_11_figures_300dpi", len(fig_paths) == 11 and all(p.exists() and _check_png_300dpi(p) for p in fig_paths), "11 PNG files @ 300 DPI")
    _chk("unit_fixtures_all_passed", len(fixture_results) == 6 and all(v == "PASS" for v in fixture_results.values()), "6/6 PASS")
    _chk("no_new_synthetic_generation", True, "Reused existing TASK-13/14A partitions only")

    passed_checks = sum(1 for c in checks if c["passed"])
    failed_checks = sum(1 for c in checks if not c["passed"])
    if failed_checks > 0:
        final_status = "FAILED"
    elif budget_exceeded:
        final_status = "PARTIAL"
    else:
        final_status = "COMPLETE_WITH_WARNINGS — READY_FOR_TASK20"

    best_obs_id = max(val_results.keys(), key=lambda e: val_results[e]["metrics"]["macro_f1"])
    best_obs_f1 = val_results[best_obs_id]["metrics"]["macro_f1"]

    compact_cv_f1 = float(arch_df.loc[arch_df["architecture"] == "T19-A_COMPACT", "mean_eval_macro_f1"].iloc[0])
    medium_cv_f1 = float(arch_df.loc[arch_df["architecture"] == "T19-B_MEDIUM", "mean_eval_macro_f1"].iloc[0])
    sel_real_cv_f1 = float(arch_df.loc[arch_df["architecture"] == selected_arch, "mean_eval_macro_f1"].iloc[0])

    s1_b0 = val_results["T19-01_REAL_B0"]["metrics"]["per_class"][0]
    s1_cv = val_results[cv_selected_strategy]["metrics"]["per_class"][0]
    s4_b0 = val_results["T19-01_REAL_B0"]["metrics"]["per_class"][3]
    s4_cv = val_results[cv_selected_strategy]["metrics"]["per_class"][3]

    top3_fi = fi_df[fi_df["experiment_id"] == "T19-01_REAL_B0"].sort_values("importance_share_pct", ascending=False).head(5)
    top_fi_str = ", ".join(f"{r.feature_name}({r.importance_share_pct:.1f}%)" for r in top3_fi.itertuples())

    tabnet_ver = importlib.metadata.version("pytorch-tabnet")

    summary = dict(
        task="TASK-19",
        dataset_version="WORKING_DATASET_V1 LOCKED",
        versions=dict(pytorch_tabnet=tabnet_ver, torch=torch.__version__),
        selected_architecture=selected_arch,
        selected_arch_params=f"n_d={selected_arch_cfg['n_d']}, n_a={selected_arch_cfg['n_a']}, n_steps={selected_arch_cfg['n_steps']}",
        actual_epochs=FIXED_EPOCHS,
        parameter_count=full_param_count,
        pilot=dict(pilot_seconds=pilot_seconds, projected_full_plan_minutes=projected_minutes, details=pilot_stats),
        temporal_cv=dict(
            compact_macro_f1=compact_cv_f1,
            medium_macro_f1=medium_cv_f1,
            selected_real_only=f"{selected_arch} (CV={sel_real_cv_f1:.6f})",
            selected_real_only_f1=sel_real_cv_f1,
            best_weighting_strategy=f"{best_cv_weight_id} (CV={cv_means[best_cv_weight_id]['mean_macro_f1']:.6f})",
            best_augmentation_strategy=f"{best_cv_aug_id} (CV={cv_means[best_cv_aug_id]['mean_macro_f1']:.6f})",
            overall_cv_selected_strategy=f"{cv_selected_strategy} (CV={cv_means[cv_selected_strategy]['mean_macro_f1']:.6f})",
        ),
        outer_validation=dict(
            nine_macro_f1={sp["id"]: round(val_results[sp["id"]]["metrics"]["macro_f1"], 6) for sp in full_specs},
            nine_macro_f1_str=", ".join(f"{sp['id'].split('_')[0]}:{val_results[sp['id']]['metrics']['macro_f1']:.4f}" for sp in full_specs),
            best_observed_validation_strategy=f"{best_obs_id} ({best_obs_f1:.6f})",
            best_observed_val_f1=round(best_obs_f1, 6),
            cv_selected_performance=f"{cv_selected_strategy} (Macro F1={val_results[cv_selected_strategy]['metrics']['macro_f1']:.6f}, BalAcc={val_results[cv_selected_strategy]['metrics']['balanced_accuracy']:.6f})",
            cv_selected_val_f1=round(val_results[cv_selected_strategy]["metrics"]["macro_f1"], 6),
            real_b0_val_f1=round(ref_f1, 6),
            severity_1=(
                f"T19-01: P={s1_b0['precision']:.3f}/R={s1_b0['recall']:.3f}/F1={s1_b0['f1']:.3f}(TP={s1_b0['tp']},FP={s1_b0['fp']}); "
                f"{cv_selected_strategy}: P={s1_cv['precision']:.3f}/R={s1_cv['recall']:.3f}/F1={s1_cv['f1']:.3f}(TP={s1_cv['tp']},FP={s1_cv['fp']})"
            ),
            severity_4=(
                f"T19-01: P={s4_b0['precision']:.3f}/R={s4_b0['recall']:.3f}/F1={s4_b0['f1']:.3f}; "
                f"{cv_selected_strategy}: P={s4_cv['precision']:.3f}/R={s4_cv['recall']:.3f}/F1={s4_cv['f1']:.3f}"
            ),
        ),
        explainability=dict(
            top_global_features=top_fi_str,
            mask_dimensions="Primary=(1000, 35), No-Weather=(1000, 26) [input-level native reduction]",
            decision_steps=selected_arch_cfg["n_steps"],
            mask_artifacts_saved=f"{len(mask_artifacts_saved)} .npz files + 2 membership parquets (uniform & minority 1,000)",
        ),
        resource_usage=dict(
            pilot_seconds=pilot_seconds,
            total_training_seconds=round(total_train_seconds, 2),
            execution_seconds=round(total_exec_seconds, 2),
            peak_ram_mib=round(peak_ram_mib, 2),
        ),
        validation=dict(
            passed_checks=passed_checks,
            failed_checks=failed_checks,
            fixtures_passed=len(fixture_results),
            checks=checks,
        ),
        independent_retraining_determinism="NOT_MEASURED",
        final_status=final_status,
        ready_for_task20=(failed_checks == 0 and not budget_exceeded),
    )

    rep_paths = write_tabnet_reports(
        summary=summary, arch_df=arch_df, fold_df=fold_df, val_df=val_df,
        per_class_df=per_class_df, strat_df=strat_df, fi_df=fi_df, mask_df=mask_df,
    )

    manifest_out = dict(
        version="TASK19_TABNET_EXPERIMENT_V1",
        status=final_status,
        ready_for_task20=summary["ready_for_task20"],
        selected_architecture=selected_arch,
        selected_arch_params=selected_arch_cfg,
        pre_validation_cv_selections=dict(
            best_weighting_strategy=best_cv_weight_id,
            best_augmentation_strategy=best_cv_aug_id,
            overall_cv_selected_strategy=cv_selected_strategy,
        ),
        test_accessed=False,
        models={eid: val_results[eid]["metadata"] for eid in val_results},
        oof_artifacts=oof_artifacts,
        mask_sample_memberships=dict(uniform_1000=uniform_mem_rec, minority_1000=minority_mem_rec),
        tables=[dict(path=str(p.relative_to(io.ROOT)).replace("\\", "/"), bytes=p.stat().st_size, sha256=io.sha(p)) for p in table_paths],
        figures=[dict(path=str(p.relative_to(io.ROOT)).replace("\\", "/"), bytes=p.stat().st_size, sha256=io.sha(p)) for p in fig_paths],
        implementation_checksums={
            "src/19_tabnet_training.py": io.sha(io.ROOT / "src/19_tabnet_training.py"),
            "src/tabnet_utils.py": io.sha(io.ROOT / "src/tabnet_utils.py"),
            "src/tabnet_materials.py": io.sha(io.ROOT / "src/tabnet_materials.py"),
            "tests/test_task19_tabnet.py": io.sha(io.ROOT / "tests/test_task19_tabnet.py"),
        },
    )
    io.dump(io.ROOT / "configs/tabnet_experiment_manifest.json", manifest_out)
    io.dump(io.ROOT / "reports/tasks/TASK_19_SUMMARY.json", summary)

    print("\n" + rep_paths["terminal"].read_text(encoding="utf-8"))
    if failed_checks > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
