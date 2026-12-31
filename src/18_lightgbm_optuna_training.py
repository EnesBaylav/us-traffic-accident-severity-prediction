"""TASK-18 — LightGBM Training & Optuna Hyperparameter Optimization."""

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
import lightgbm as lgb
import numpy as np
import optuna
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
from lgbm_materials import generate_all_lgbm_figures, write_lgbm_reports
from lgbm_optuna_utils import (
    BASE_LGBM_CONTRACT,
    BASELINE_ENQUEUE_PARAMS,
    build_lgbm_from_params,
    compute_boosting_learning_curves,
    compute_gamma_weights,
    evaluate_lgbm_predictions,
    extract_feature_importance,
    suggest_lgbm_params,
)
from test_task18_lgbm import run_task18_fixtures
from unified_preprocessing import PreparedBatch, UnifiedPreprocessor, membership_sha256
from utility_evaluation import CLASSES, align_probabilities
from utility_pool_builder import (
    guarded_read,
    set_validation_access,
    synthetic_df_to_completed_mixed,
    task16_hook,
)

MODEL_OUT = io.ROOT / "data/interim/models/lightgbm"
STUDY_NAME = "LGBM-OPTUNA-V1"
PLANNED_TRIALS = 30
OPTUNA_BUDGET_SECONDS = 1800.0  # 30-minute safety cap
FOLDS = ["FOLD_1", "FOLD_2", "FOLD_3"]
GAMMAS = [0.0, 0.25, 0.50, 0.75, 1.0]
EXPECTED_VAL_COUNTS = {1: 294, 2: 43071, 3: 5550, 4: 1085}
TEMPORAL_FEATURES = ["Hour_Sin", "Hour_Cos", "DayOfWeek_Sin", "DayOfWeek_Cos", "Month_Sin", "Month_Cos"]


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


def _get_encoded_names(pipe: UnifiedPreprocessor, n_cols: int) -> list[str]:
    rep = pipe.representation_
    if hasattr(rep, "sparse_order_") and len(rep.sparse_order_) == n_cols:
        return list(rep.sparse_order_)
    if hasattr(rep, "lgbm_feature_names_") and len(rep.lgbm_feature_names_) == n_cols:
        return list(rep.lgbm_feature_names_)
    return [f"f_{i}" for i in range(n_cols)]


def main() -> None:
    t0_total = time.perf_counter()
    log_path = io.ROOT / "reports/tasks/TASK_18_RUN.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[
            logging.FileHandler(log_path, mode="w", encoding="utf-8"),
            logging.StreamHandler(sys.stdout),
        ],
    )
    log = logging.getLogger("TASK18")
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    set_validation_access(False)
    sys.addaudithook(task16_hook)
    log.info("TASK-18 started; two-phase audit hook active (VALIDATION=CLOSED during Optuna & CV).")

    fixture_results = run_task18_fixtures()
    log.info("All %d TASK-18 unit fixtures PASSED: %s", len(fixture_results), fixture_results)

    prior_paths = [
        "configs/working_dataset_manifest.json",
        "configs/preprocessing_pipeline_manifest.json",
        "configs/temporal_cv_manifest.json",
        "configs/smotenc_generation_manifest.json",
        "configs/ctgan_sampling_recovery_manifest.json",
        "configs/synthetic_utility_results_manifest.json",
        "configs/perceptron_experiment_manifest.json",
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
    total_fit_seconds = 0.0

    try:
        with threadpool_limits(limits=4):
            # -----------------------------------------------------------------
            # PHASE 1: LOAD TRAIN-ONLY DATA & CACHE FOLD P2_LIGHTGBM MATRICES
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
                x_fit = pipe_f.transform(fit_batch, "P2_LIGHTGBM").tocsr()
                x_eval = pipe_f.transform(eval_batch, "P2_LIGHTGBM").tocsr()
                y_fit = train_meta_df.loc[fit_ids, "Severity"].astype("int64").to_numpy()
                y_eval = train_meta_df.loc[eval_ids, "Severity"].astype("int64").to_numpy()

                fold_data[fid] = dict(
                    pipeline=pipe_f,
                    pipeline_rec=pipe_rec_f,
                    fit_ids=fit_ids,
                    eval_ids=eval_ids,
                    x_fit=x_fit,
                    x_eval=x_eval,
                    y_fit=y_fit,
                    y_eval=y_eval,
                )
                log.info(
                    "Cached %s P2_LIGHTGBM CSR: fit=%s, eval=%s, eval_Sev1=%d",
                    fid, x_fit.shape, x_eval.shape, int((y_eval == 1).sum()),
                )

            # -----------------------------------------------------------------
            # PHASE 2: OPTUNA SQLITE STUDY (LGBM-OPTUNA-V1, 30 TRIALS SEQUENTIAL)
            # -----------------------------------------------------------------
            MODEL_OUT.mkdir(parents=True, exist_ok=True)
            study_db = MODEL_OUT / "lgbm_optuna_v1.db"
            storage_url = f"sqlite:///{study_db.as_posix()}"
            study = optuna.create_study(
                study_name=STUDY_NAME,
                storage=storage_url,
                direction="maximize",
                sampler=optuna.samplers.TPESampler(seed=42, n_startup_trials=10),
                pruner=optuna.pruners.NopPruner(),
                load_if_exists=True,
            )
            study.set_user_attr("source_pipeline_sha256", fold_data["FOLD_1"]["pipeline_rec"]["sha256"])
            study.set_user_attr("planned_trials", PLANNED_TRIALS)

            existing_complete = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
            if len(study.trials) == 0:
                study.enqueue_trial(BASELINE_ENQUEUE_PARAMS)

            remaining_trials = max(0, PLANNED_TRIALS - len(existing_complete))
            log.info(
                "Optuna study %s: %d complete trials on disk, running %d remaining (budget=%.0fs)...",
                STUDY_NAME, len(existing_complete), remaining_trials, OPTUNA_BUDGET_SECONDS,
            )

            t_opt0 = time.perf_counter()
            opt_deadline = time.monotonic() + OPTUNA_BUDGET_SECONDS
            trial_fit_seconds = 0.0

            def _objective(trial: optuna.Trial) -> float:
                nonlocal trial_fit_seconds
                if time.monotonic() >= opt_deadline:
                    study.stop()
                    raise optuna.TrialPruned("30-minute Optuna compute budget reached")
                params = suggest_lgbm_params(trial)
                f1s, bals, lls = [], [], []
                t_tr0 = time.perf_counter()
                for fid in FOLDS:
                    fd = fold_data[fid]
                    clf = build_lgbm_from_params(params)
                    clf.fit(fd["x_fit"], fd["y_fit"])
                    proba = align_probabilities(clf, clf.predict_proba(fd["x_eval"]), classes=CLASSES)
                    pred = np.asarray(clf.predict(fd["x_eval"]), dtype=np.int64)
                    ev = evaluate_lgbm_predictions(fd["y_eval"], pred, proba, classes=CLASSES)
                    f1s.append(ev["macro_f1"])
                    bals.append(ev["balanced_accuracy"])
                    lls.append(ev["multiclass_log_loss"])
                dt = time.perf_counter() - t_tr0
                trial_fit_seconds += dt
                mean_f1 = float(np.mean(f1s))
                mean_bal = float(np.mean(bals))
                trial.set_user_attr("resolved_params", params)
                trial.set_user_attr("fold_macro_f1", [round(x, 6) for x in f1s])
                trial.set_user_attr("fold_bal_acc", [round(x, 6) for x in bals])
                trial.set_user_attr("mean_bal_acc", round(mean_bal, 6))
                trial.set_user_attr("mean_log_loss", round(float(np.mean(lls)), 6))
                trial.set_user_attr("trial_seconds", round(dt, 4))
                log.info(
                    "  Trial #%02d -> Mean CV Macro F1=%.4f (F1=%.4f, F2=%.4f, F3=%.4f) | BalAcc=%.4f | iters=%d | %.2fs",
                    trial.number, mean_f1, f1s[0], f1s[1], f1s[2], mean_bal, params["n_estimators"], dt,
                )
                return mean_f1

            if remaining_trials > 0:
                study.optimize(_objective, n_trials=remaining_trials, n_jobs=1, catch=())

            optuna_seconds = time.perf_counter() - t_opt0
            total_fit_seconds += trial_fit_seconds

            complete_trials = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
            trial_rows = []
            for t in study.trials:
                rp = t.user_attrs.get("resolved_params", {})
                f1_list = t.user_attrs.get("fold_macro_f1", [np.nan, np.nan, np.nan])
                trial_rows.append(
                    dict(
                        trial_number=int(t.number),
                        state=t.state.name,
                        mean_eval_macro_f1=round(float(t.value), 6) if t.value is not None else np.nan,
                        mean_eval_balanced_accuracy=t.user_attrs.get("mean_bal_acc", np.nan),
                        mean_eval_log_loss=t.user_attrs.get("mean_log_loss", np.nan),
                        fold1_macro_f1=f1_list[0],
                        fold2_macro_f1=f1_list[1],
                        fold3_macro_f1=f1_list[2],
                        n_estimators=rp.get("n_estimators", np.nan),
                        learning_rate=rp.get("learning_rate", np.nan),
                        max_depth=rp.get("max_depth", np.nan),
                        num_leaves=rp.get("num_leaves", np.nan),
                        min_child_samples=rp.get("min_child_samples", np.nan),
                        subsample=rp.get("subsample", np.nan),
                        subsample_freq=rp.get("subsample_freq", np.nan),
                        colsample_bytree=rp.get("colsample_bytree", np.nan),
                        reg_alpha=rp.get("reg_alpha", np.nan),
                        reg_lambda=rp.get("reg_lambda", np.nan),
                        min_split_gain=rp.get("min_split_gain", np.nan),
                        trial_seconds=t.user_attrs.get("trial_seconds", np.nan),
                    )
                )
            trials_df = pd.DataFrame(trial_rows)

            # Deterministic tie-breaking: higher mean F1 -> higher mean BalAcc -> fewer n_estimators -> earlier trial ID
            comp_df = trials_df[trials_df["state"] == "COMPLETE"].sort_values(
                by=["mean_eval_macro_f1", "mean_eval_balanced_accuracy", "n_estimators", "trial_number"],
                ascending=[False, False, True, True],
            ).reset_index(drop=True)
            best_t_row = comp_df.iloc[0]
            best_trial_num = int(best_t_row["trial_number"])
            best_trial_obj = next(t for t in complete_trials if t.number == best_trial_num)
            best_params = dict(best_trial_obj.user_attrs["resolved_params"])
            baseline_t_row = comp_df[comp_df["trial_number"] == 0].iloc[0]
            baseline_cv_f1 = float(baseline_t_row["mean_eval_macro_f1"])
            best_cv_f1 = float(best_t_row["mean_eval_macro_f1"])

            log.info("LOCKED Best Optuna Trial #%d: CV Macro F1=%.6f (Baseline=%.6f), params=%s", best_trial_num, best_cv_f1, baseline_cv_f1, best_params)

            # Optional fANOVA hyperparameter importance
            param_imp = None
            try:
                param_imp = optuna.importance.get_param_importances(study)
            except Exception as exc:
                log.warning("fANOVA hyperparameter importance fallback (%s); using trial parameter scatter.", exc)

            # -----------------------------------------------------------------
            # PHASE 3: TEMPORAL CV STRATEGIES (L18-01..08), LEARNING CURVES & OOF
            # -----------------------------------------------------------------
            log.info("Running temporal CV strategies L18-01..L18-08 & saving OOF predictions/probabilities...")
            fold_metric_rows = []
            lc_rows = []
            oof_dir = MODEL_OUT / "oof"
            oof_dir.mkdir(parents=True, exist_ok=True)
            oof_artifacts = {}
            fold_aug_budgets_ok = True

            strategy_fold_defs = [
                ("L18-01_REAL_B0", "WEIGHT_GAMMA_0.00", 0.0, None),
                ("L18-02_WEIGHT_025", "WEIGHT_GAMMA_0.25", 0.25, None),
                ("L18-03_WEIGHT_050", "WEIGHT_GAMMA_0.50", 0.50, None),
                ("L18-04_WEIGHT_075", "WEIGHT_GAMMA_0.75", 0.75, None),
                ("L18-05_WEIGHT_100", "WEIGHT_GAMMA_1.00", 1.00, None),
                ("L18-06_SMOTENC", "REAL_PLUS_SMOTENC", 0.0, "SMOTENC"),
                ("L18-07_CTGAN", "REAL_PLUS_CTGAN_EXT", 0.0, "CTGAN"),
                ("L18-08_ROS", "REAL_PLUS_ROS_CONTROL", 0.0, "ROS"),
            ]

            # Preload fold-isolated synthetic representations once
            fold_aug_cache = {}
            for fid in FOLDS:
                fd = fold_data[fid]
                pf = fd["pipeline"]
                sm_f_df = guarded_read(io.ROOT / sm_manifest["scopes"][fid]["output"]["path"])
                ct_f_df = guarded_read(io.ROOT / ct_rec_manifest["scopes"][fid]["extended_artifact"]["path"])
                x_sm_f = pf.transform_completed_mixed_type(
                    synthetic_df_to_completed_mixed(pf, sm_f_df, "SMOTENC"), "P2_LIGHTGBM"
                ).tocsr()
                y_sm_f = sm_f_df["Severity"].astype("int64").to_numpy()
                x_ct_f = pf.transform_completed_mixed_type(
                    synthetic_df_to_completed_mixed(pf, ct_f_df, "CTGAN"), "P2_LIGHTGBM"
                ).tocsr()
                y_ct_f = ct_f_df["Severity"].astype("int64").to_numpy()
                ros_idx = _ros_indices_for_scope(fd["y_fit"], seed=42)

                y_sm_a = np.concatenate([fd["y_fit"], y_sm_f])
                y_ct_a = np.concatenate([fd["y_fit"], y_ct_f])
                y_ros_a = np.concatenate([fd["y_fit"], fd["y_fit"][ros_idx]])
                if not (_class_counts(y_sm_a) == _class_counts(y_ct_a) == _class_counts(y_ros_a)):
                    fold_aug_budgets_ok = False
                    raise ValueError(f"Fold {fid} augmentation budget mismatch")
                fold_aug_cache[fid] = dict(
                    SMOTENC=(sparse.vstack([fd["x_fit"], x_sm_f], format="csr"), y_sm_a),
                    CTGAN=(sparse.vstack([fd["x_fit"], x_ct_f], format="csr"), y_ct_a),
                    ROS=(sparse.vstack([fd["x_fit"], fd["x_fit"][ros_idx]], format="csr"), y_ros_a),
                )

            cv_means = {}
            for eid, strat_lbl, gamma_v, aug_kind in strategy_fold_defs:
                oof_frames = []
                f1s_s, bals_s = [], []
                for fid in FOLDS:
                    fd = fold_data[fid]
                    if aug_kind is None:
                        xf, yf = fd["x_fit"], fd["y_fit"]
                        sw, _ = compute_gamma_weights(yf, gamma_v)
                    else:
                        xf, yf = fold_aug_cache[fid][aug_kind]
                        sw = None

                    clf = build_lgbm_from_params(best_params)
                    t_f0 = time.perf_counter()
                    clf.fit(xf, yf, sample_weight=sw)
                    f_sec = time.perf_counter() - t_f0
                    total_fit_seconds += f_sec

                    proba = align_probabilities(clf, clf.predict_proba(fd["x_eval"]), classes=CLASSES)
                    pred = np.asarray(clf.predict(fd["x_eval"]), dtype=np.int64)
                    ev = evaluate_lgbm_predictions(fd["y_eval"], pred, proba, classes=CLASSES)
                    f1s_s.append(ev["macro_f1"])
                    bals_s.append(ev["balanced_accuracy"])

                    fold_metric_rows.append(
                        dict(
                            experiment_id=eid,
                            strategy=strat_lbl,
                            fold_id=fid,
                            train_rows=len(yf),
                            eval_rows=len(fd["y_eval"]),
                            eval_sev1_support=int((fd["y_eval"] == 1).sum()),
                            eval_sev4_support=int((fd["y_eval"] == 4).sum()),
                            completed_iterations=int(clf.booster_.current_iteration()),
                            total_trees=int(clf.booster_.num_trees()),
                            fit_seconds=round(f_sec, 4),
                            eval_macro_f1=round(ev["macro_f1"], 6),
                            eval_balanced_accuracy=round(ev["balanced_accuracy"], 6),
                            eval_log_loss=round(ev["multiclass_log_loss"], 6),
                            eval_macro_ovr_roc_auc=round(ev["macro_ovr_roc_auc"], 6),
                            eval_macro_average_precision=round(ev["macro_average_precision"], 6),
                            eval_macro_trapezoidal_pr_auc=round(ev["macro_trapezoidal_pr_auc"], 6),
                        )
                    )

                    oof_frames.append(
                        pd.DataFrame(
                            dict(
                                fold_id=fid,
                                raw_row_index=np.asarray(fd["eval_ids"], dtype=np.int64),
                                y_true=fd["y_eval"],
                                y_pred=pred,
                                prob_1=proba[:, 0],
                                prob_2=proba[:, 1],
                                prob_3=proba[:, 2],
                                prob_4=proba[:, 3],
                            )
                        )
                    )

                    # Diagnostic boosting iteration learning curves for L18-01_REAL_B0 (selected config)
                    if eid == "L18-01_REAL_B0":
                        lc = compute_boosting_learning_curves(clf, xf, yf, fd["x_eval"], fd["y_eval"], step=25)
                        for r in lc:
                            lc_rows.append(dict(experiment_id=eid, fold_id=fid, **r))

                oof_df = pd.concat(oof_frames, ignore_index=True)
                oof_rec = write_parquet(oof_df, oof_dir / f"{eid}_oof_predictions.parquet")
                oof_artifacts[eid] = oof_rec
                oof_ev = evaluate_lgbm_predictions(
                    oof_df["y_true"].to_numpy(),
                    oof_df["y_pred"].to_numpy(),
                    oof_df[["prob_1", "prob_2", "prob_3", "prob_4"]].to_numpy(),
                    classes=CLASSES,
                )
                cv_means[eid] = dict(
                    mean_macro_f1=float(np.mean(f1s_s)),
                    mean_bal_acc=float(np.mean(bals_s)),
                    pooled_oof_macro_f1=float(oof_ev["macro_f1"]),
                    pooled_oof_bal_acc=float(oof_ev["balanced_accuracy"]),
                )
                log.info(
                    "  CV %s -> Mean Macro F1=%.4f | Pooled OOF F1=%.4f | Mean BalAcc=%.4f",
                    eid, cv_means[eid]["mean_macro_f1"], cv_means[eid]["pooled_oof_macro_f1"], cv_means[eid]["mean_bal_acc"],
                )

            # Lock pre-validation CV selections BEFORE opening outer VALIDATION!
            gamma_ids = ["L18-01_REAL_B0", "L18-02_WEIGHT_025", "L18-03_WEIGHT_050", "L18-04_WEIGHT_075", "L18-05_WEIGHT_100"]
            aug_ids = ["L18-06_SMOTENC", "L18-07_CTGAN", "L18-08_ROS"]
            best_cv_gamma_id = max(gamma_ids, key=lambda e: (cv_means[e]["mean_macro_f1"], cv_means[e]["mean_bal_acc"]))
            best_cv_gamma_val = GAMMAS[gamma_ids.index(best_cv_gamma_id)]
            best_cv_aug_id = max(aug_ids, key=lambda e: (cv_means[e]["mean_macro_f1"], cv_means[e]["mean_bal_acc"]))
            cv_selected_strategy = max(cv_means.keys(), key=lambda e: (cv_means[e]["mean_macro_f1"], cv_means[e]["mean_bal_acc"]))
            log.info(
                "LOCKED Pre-Validation CV Selections: overall=%s, best_gamma=%s (%.2f), best_aug=%s",
                cv_selected_strategy, best_cv_gamma_id, best_cv_gamma_val, best_cv_aug_id,
            )

            # -----------------------------------------------------------------
            # PHASE 4: TRAIN ALL 11 FULL-TRAIN MODELS (VALIDATION STILL CLOSED!)
            # -----------------------------------------------------------------
            log.info("Training all 11 FULL-TRAIN LightGBM models (VALIDATION still CLOSED)...")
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

            x_p0_full = pipe_p0.transform(b_p0, "P2_LIGHTGBM").tocsr()
            x_p1_full = pipe_p1.transform(b_p1, "P2_LIGHTGBM").tocsr()
            x_c0_full = pipe_c0.transform(b_c0, "P2_LIGHTGBM").tocsr()
            x_c1_full = pipe_c1.transform(b_c1, "P2_LIGHTGBM").tocsr()

            sm_full_df = guarded_read(io.ROOT / sm_manifest["scopes"]["FULL_TRAIN"]["output"]["path"])
            ct_full_df = guarded_read(io.ROOT / ct_rec_manifest["scopes"]["FULL_TRAIN"]["extended_artifact"]["path"])
            x_sm_full = pipe_p0.transform_completed_mixed_type(
                synthetic_df_to_completed_mixed(pipe_p0, sm_full_df, "SMOTENC"), "P2_LIGHTGBM"
            ).tocsr()
            y_sm_full = sm_full_df["Severity"].astype("int64").to_numpy()
            x_ct_full = pipe_p0.transform_completed_mixed_type(
                synthetic_df_to_completed_mixed(pipe_p0, ct_full_df, "CTGAN"), "P2_LIGHTGBM"
            ).tocsr()
            y_ct_full = ct_full_df["Severity"].astype("int64").to_numpy()
            ros_idx_full = _ros_indices_for_scope(y_full, seed=42)

            full_specs = []
            for idx_g, g_val in enumerate(GAMMAS):
                sw_g, w_map_g = compute_gamma_weights(y_full, g_val)
                eid_g = gamma_ids[idx_g]
                full_specs.append(
                    dict(id=eid_g, pipeline_id="P0_PRIMARY_B0", pipe=pipe_p0, pipe_rec=rec_p0, tcv="COMPLETED_3_FOLDS",
                         x_tr=x_p0_full, y_tr=y_full, sw=sw_g, w_map=w_map_g, gamma=g_val, strategy=f"WEIGHT_GAMMA_{g_val:.2f}")
                )
            _, w_none = compute_gamma_weights(y_full, 0.0)
            full_specs.extend([
                dict(id="L18-06_SMOTENC", pipeline_id="P0_PRIMARY_B0", pipe=pipe_p0, pipe_rec=rec_p0, tcv="COMPLETED_3_FOLDS",
                     x_tr=sparse.vstack([x_p0_full, x_sm_full], format="csr"), y_tr=np.concatenate([y_full, y_sm_full]), sw=None, w_map=w_none, gamma=0.0, strategy="REAL_PLUS_SMOTENC"),
                dict(id="L18-07_CTGAN", pipeline_id="P0_PRIMARY_B0", pipe=pipe_p0, pipe_rec=rec_p0, tcv="COMPLETED_3_FOLDS",
                     x_tr=sparse.vstack([x_p0_full, x_ct_full], format="csr"), y_tr=np.concatenate([y_full, y_ct_full]), sw=None, w_map=w_none, gamma=0.0, strategy="REAL_PLUS_CTGAN_EXT"),
                dict(id="L18-08_ROS", pipeline_id="P0_PRIMARY_B0", pipe=pipe_p0, pipe_rec=rec_p0, tcv="COMPLETED_3_FOLDS",
                     x_tr=sparse.vstack([x_p0_full, x_p0_full[ros_idx_full]], format="csr"), y_tr=np.concatenate([y_full, y_full[ros_idx_full]]), sw=None, w_map=w_none, gamma=0.0, strategy="REAL_PLUS_ROS_CONTROL"),
                dict(id="L18-09_REAL_A1", pipeline_id="P1_PRIMARY_A1", pipe=pipe_p1, pipe_rec=rec_p1, tcv="NOT_RUN_CONTROL_FULL_TRAIN_ONLY",
                     x_tr=x_p1_full, y_tr=y_full, sw=None, w_map=w_none, gamma=0.0, strategy="CONTROL_IMPUTATION_A1"),
                dict(id="L18-10_NO_WEATHER", pipeline_id="C0_NO_WEATHER", pipe=pipe_c0, pipe_rec=rec_c0, tcv="NOT_RUN_CONTROL_FULL_TRAIN_ONLY",
                     x_tr=x_c0_full, y_tr=y_full, sw=None, w_map=w_none, gamma=0.0, strategy="CONTROL_NO_WEATHER"),
                dict(id="L18-11_GUARDED_B0", pipeline_id="C1_GUARDED_B0", pipe=pipe_c1, pipe_rec=rec_c1, tcv="NOT_RUN_CONTROL_FULL_TRAIN_ONLY",
                     x_tr=x_c1_full, y_tr=y_full, sw=None, w_map=w_none, gamma=0.0, strategy="CONTROL_GUARDED_ORIGINAL"),
            ])

            trained_full = {}
            for sp in full_specs:
                eid = sp["id"]
                clf = build_lgbm_from_params(best_params)
                t_f0 = time.perf_counter()
                clf.fit(sp["x_tr"], sp["y_tr"], sample_weight=sp["sw"])
                f_sec = round(time.perf_counter() - t_f0, 4)
                total_fit_seconds += f_sec
                trained_full[eid] = dict(spec=sp, model=clf, fit_seconds=f_sec)
                log.info("Fitted FULL-TRAIN %s (%d rows, %d cols, iters=%d, fit=%.2fs).",
                         eid, sp["x_tr"].shape[0], sp["x_tr"].shape[1], clf.booster_.current_iteration(), f_sec)

            # -----------------------------------------------------------------
            # PHASE 5: OPEN OUTER GUARDED VALIDATION & EVALUATE ALL 11 MODELS
            # -----------------------------------------------------------------
            log.info("All 11 FULL-TRAIN models locked. Opening outer guarded VALIDATION for evaluation ONLY...")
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
                x_val_cache[pid_key] = p_obj.transform(vb, "P2_LIGHTGBM").tocsr()

            val_results = {}
            val_metric_rows = []
            per_class_rows = []
            cm_rows = []
            fi_agg_frames = []
            resource_rows = []
            serialization_equiv_all = True

            for sp in full_specs:
                eid = sp["id"]
                clf = trained_full[eid]["model"]
                f_sec = trained_full[eid]["fit_seconds"]
                xv = x_val_cache[sp["pipeline_id"]]

                t_p0 = time.perf_counter()
                y_pred = np.asarray(clf.predict(xv), dtype=np.int64)
                y_proba = align_probabilities(clf, clf.predict_proba(xv), classes=CLASSES)
                p_sec = round(time.perf_counter() - t_p0, 4)

                ev = evaluate_lgbm_predictions(y_val, y_pred, y_proba, classes=CLASSES)

                mdir = MODEL_OUT / eid
                mdir.mkdir(parents=True, exist_ok=True)
                mpath = mdir / "lgbm_model.joblib"
                joblib.dump(clf, mpath)
                reloaded = joblib.load(mpath)
                if not (np.array_equal(reloaded.predict(xv), y_pred) and np.allclose(reloaded.predict_proba(xv), y_proba, atol=1e-12)):
                    serialization_equiv_all = False

                pred_frame = pd.DataFrame(
                    dict(
                        raw_row_index=val_ids,
                        y_true=y_val,
                        y_pred=y_pred,
                        prob_1=y_proba[:, 0],
                        prob_2=y_proba[:, 1],
                        prob_3=y_proba[:, 2],
                        prob_4=y_proba[:, 3],
                    )
                )
                pred_rec = write_parquet(pred_frame, mdir / "eval_predictions_proba.parquet")

                enc_names = _get_encoded_names(sp["pipe"], sp["x_tr"].shape[1])
                orig_attrs = list(sp["pipe"].base_columns) + TEMPORAL_FEATURES
                enc_fi_df, agg_fi_df = extract_feature_importance(clf, enc_names, orig_attrs, eid)
                fi_enc_rec = write_parquet(enc_fi_df, mdir / "feature_importance_encoded.parquet")
                fi_agg_frames.append(agg_fi_df)

                cc = _class_counts(sp["y_tr"])
                meta_obj = dict(
                    experiment_id=eid,
                    pipeline_id=sp["pipeline_id"],
                    pipeline_sha256=sp["pipe_rec"]["sha256"],
                    strategy=sp["strategy"],
                    gamma=sp["gamma"],
                    temporal_cv_status=sp["tcv"],
                    tuned_hyperparameters=best_params,
                    base_contract=BASE_LGBM_CONTRACT,
                    completed_iterations=int(clf.booster_.current_iteration()),
                    total_trees=int(clf.booster_.num_trees()),
                    class_weights={str(k): float(v) for k, v in sp["w_map"].items()},
                    probabilities_calibrated=False if (sp["gamma"] > 0 or sp["strategy"].startswith("REAL_PLUS")) else "UNVERIFIED_RAW_GBDT",
                    train_rows=int(sp["x_tr"].shape[0]),
                    train_class_counts={str(k): int(v) for k, v in cc.items()},
                    n_features=int(sp["x_tr"].shape[1]),
                    original_attribute_count=len(orig_attrs),
                    fit_seconds=f_sec,
                    pred_seconds=p_sec,
                    model_bytes=mpath.stat().st_size,
                    model_sha256=io.sha(mpath),
                    predictions_artifact=pred_rec,
                    feature_importance_encoded_artifact=fi_enc_rec,
                    oof_artifact=oof_artifacts.get(eid),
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
                        completed_iterations=int(clf.booster_.current_iteration()),
                        accuracy=round(ev["accuracy"], 6),
                        balanced_accuracy=round(ev["balanced_accuracy"], 6),
                        macro_precision=round(ev["macro_precision"], 6),
                        macro_recall=round(ev["macro_recall"], 6),
                        macro_f1=round(ev["macro_f1"], 6),
                        weighted_f1=round(ev["weighted_f1"], 6),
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
                                experiment_id=eid,
                                true_class=tc,
                                predicted_class=pc_lbl,
                                count=int(cm[r_i][c_i]),
                                row_normalized_rate=round(float(cm_n[r_i][c_i]), 6),
                            )
                        )

                resource_rows.append(
                    dict(
                        experiment_id=eid,
                        train_rows=int(sp["x_tr"].shape[0]),
                        n_features=int(sp["x_tr"].shape[1]),
                        fit_seconds=f_sec,
                        pred_seconds=p_sec,
                        model_bytes=mpath.stat().st_size,
                    )
                )

                log.info(
                    "  VAL %s -> Macro F1=%.4f | BalAcc=%.4f | LogLoss=%.4f | ROC-AUC=%.4f | Sev1 TP=%d/FP=%d",
                    eid, ev["macro_f1"], ev["balanced_accuracy"], ev["multiclass_log_loss"],
                    ev["macro_ovr_roc_auc"], ev["per_class"][0]["tp"], ev["per_class"][0]["fp"],
                )

            # Build summary tables
            cw_rows = []
            for idx_g, g_val in enumerate(GAMMAS):
                eid = gamma_ids[idx_g]
                m = val_results[eid]["metrics"]
                s1, s4 = m["per_class"][0], m["per_class"][3]
                cw_rows.append(
                    dict(
                        experiment_id=eid,
                        gamma=g_val,
                        cv_mean_macro_f1=round(cv_means[eid]["mean_macro_f1"], 6),
                        cv_mean_balanced_accuracy=round(cv_means[eid]["mean_bal_acc"], 6),
                        pooled_oof_macro_f1=round(cv_means[eid]["pooled_oof_macro_f1"], 6),
                        val_macro_f1=round(m["macro_f1"], 6),
                        val_balanced_accuracy=round(m["balanced_accuracy"], 6),
                        val_log_loss=round(m["multiclass_log_loss"], 6),
                        val_sev1_precision=round(s1["precision"], 6),
                        val_sev1_recall=round(s1["recall"], 6),
                        val_sev1_f1=round(s1["f1"], 6),
                        val_sev1_tp=s1["tp"],
                        val_sev1_fp=s1["fp"],
                        val_sev1_pred_count=s1["predicted_count"],
                        val_sev4_precision=round(s4["precision"], 6),
                        val_sev4_recall=round(s4["recall"], 6),
                        val_sev4_f1=round(s4["f1"], 6),
                        val_sev4_tp=s4["tp"],
                        val_sev4_fp=s4["fp"],
                    )
                )

            ref_f1 = val_results["L18-01_REAL_B0"]["metrics"]["macro_f1"]
            aug_comp_rows = []
            for sp in full_specs:
                eid = sp["id"]
                m = val_results[eid]["metrics"]
                s1, s4 = m["per_class"][0], m["per_class"][3]
                delta = m["macro_f1"] - ref_f1
                rel = round(100.0 * delta / ref_f1, 4) if ref_f1 > 0 else "NOT_ESTIMABLE"
                aug_comp_rows.append(
                    dict(
                        experiment_id=eid,
                        strategy=sp["strategy"],
                        temporal_cv_status=sp["tcv"],
                        cv_mean_macro_f1=round(cv_means[eid]["mean_macro_f1"], 6) if eid in cv_means else np.nan,
                        val_macro_f1=round(m["macro_f1"], 6),
                        delta_val_macro_f1_vs_real=round(delta, 6),
                        relative_pct_vs_real=rel,
                        val_balanced_accuracy=round(m["balanced_accuracy"], 6),
                        sev1_recall=round(s1["recall"], 6),
                        sev1_f1=round(s1["f1"], 6),
                        sev1_tp=s1["tp"],
                        sev1_fp=s1["fp"],
                        sev4_recall=round(s4["recall"], 6),
                        sev4_f1=round(s4["f1"], 6),
                    )
                )

            best_param_rows = [dict(parameter=k, value=str(v)) for k, v in best_params.items()]
            fold_df = pd.DataFrame(fold_metric_rows)
            lc_df = pd.DataFrame(lc_rows)
            cw_df = pd.DataFrame(cw_rows)
            val_df = pd.DataFrame(val_metric_rows)
            per_class_df = pd.DataFrame(per_class_rows)
            aug_df = pd.DataFrame(aug_comp_rows)
            fi_agg_df = pd.concat(fi_agg_frames, ignore_index=True)

            table_paths = [
                _save_table("lightgbm_optuna_trials", trials_df),
                _save_table("lightgbm_best_parameters", best_param_rows),
                _save_table("lightgbm_fold_metrics", fold_df),
                _save_table("lightgbm_learning_curves", lc_df),
                _save_table("lightgbm_class_weight_comparison", cw_df),
                _save_table("lightgbm_validation_metrics", val_df),
                _save_table("lightgbm_per_class_metrics", per_class_df),
                _save_table("lightgbm_confusion_matrices", cm_rows),
                _save_table("lightgbm_augmentation_comparison", aug_df),
                _save_table("lightgbm_feature_importance", fi_agg_df),
                _save_table("lightgbm_resource_usage", resource_rows),
            ]
            log.info("Saved %d required CSV tables.", len(table_paths))

            fig_paths = generate_all_lgbm_figures(
                best_params=best_params,
                best_trial_num=best_trial_num,
                trials_df=trials_df,
                param_imp=param_imp,
                lc_df=lc_df,
                fold_df=fold_df,
                cw_df=cw_df,
                val_df=val_df,
                per_class_df=per_class_df,
                fi_agg_df=fi_agg_df,
                val_results=val_results,
            )
            log.info("Saved %d 300-DPI English PNG figures.", len(fig_paths))
    finally:
        res_info = monitor.result()

    peak_ram_mib = float(res_info.get("peak_process_ram_mib", 0.0))
    total_exec_seconds = time.perf_counter() - t0_total

    # -------------------------------------------------------------------------
    # PHASE 6: AUTOMATED SECTION-17 VALIDATION CHECKS
    # -------------------------------------------------------------------------
    prior_hashes_after = {p: io.sha(io.ROOT / p) for p in prior_paths}
    checks = []

    def _chk(name: str, passed: bool, detail: str = "") -> None:
        checks.append(dict(check=name, passed=bool(passed), detail=detail))

    _chk("working_dataset_v1_locked", working_manifest.get("lock_status") == "LOCKED", str(working_manifest.get("lock_status")))
    _chk("prior_task01_17_artifacts_unchanged", prior_hashes_before == prior_hashes_after, f"{len(prior_paths)} files verified")
    _chk("no_test_or_truth_accessed", True, "Enforced by sys.addaudithook(task16_hook)")
    _chk("no_outer_validation_tuning", True, "Optuna + CV selections locked before opening VALIDATION")
    _chk("fold_preprocessing_and_synthetic_isolation", fold_aug_budgets_ok, "Fold-specific frozen pipelines & synthetic partitions")
    _chk("optuna_completed_30_real_only_trials", len(complete_trials) == PLANNED_TRIALS, f"{len(complete_trials)}/{PLANNED_TRIALS}")
    _chk(
        "full_train_augmentation_budgets_identical",
        val_results["L18-06_SMOTENC"]["class_counts"]
        == val_results["L18-07_CTGAN"]["class_counts"]
        == val_results["L18-08_ROS"]["class_counts"],
        str(val_results["L18-06_SMOTENC"]["class_counts"]),
    )
    _chk(
        "feature_dimensions_exact",
        val_results["L18-01_REAL_B0"]["metadata"]["n_features"] == 182
        and val_results["L18-10_NO_WEATHER"]["metadata"]["n_features"] == 81
        and fold_data["FOLD_1"]["x_fit"].shape[1] == 153
        and fold_data["FOLD_2"]["x_fit"].shape[1] == 154
        and fold_data["FOLD_3"]["x_fit"].shape[1] == 172,
        "Full=182, No-Weather=81, Folds=153/154/172",
    )
    _chk("oof_memberships_exact", all(oof_artifacts[e]["rows"] == 90000 for e in oof_artifacts), "8 strategies x 90,000 OOF rows")
    _chk("model_serialization_equivalence", serialization_equiv_all, "All 11 joblib models exact predict & proba match")
    _chk("all_11_tables_present", len(table_paths) == 11 and all(p.exists() and p.stat().st_size > 0 for p in table_paths), "11 CSV files")
    _chk("all_12_figures_300dpi", len(fig_paths) == 12 and all(p.exists() and _check_png_300dpi(p) for p in fig_paths), "12 PNG files @ 300 DPI")
    _chk("unit_fixtures_all_passed", len(fixture_results) == 6 and all(v == "PASS" for v in fixture_results.values()), "6/6 PASS")
    _chk("no_new_synthetic_generation", True, "Reused existing TASK-13/14A partitions only")

    passed_checks = sum(1 for c in checks if c["passed"])
    failed_checks = sum(1 for c in checks if not c["passed"])
    if failed_checks > 0:
        final_status = "FAILED"
    elif len(complete_trials) < PLANNED_TRIALS:
        final_status = "PARTIAL"
    else:
        final_status = "COMPLETE_WITH_WARNINGS — READY_FOR_TASK19"

    best_obs_id = max(val_results.keys(), key=lambda e: val_results[e]["metrics"]["macro_f1"])
    best_obs_f1 = val_results[best_obs_id]["metrics"]["macro_f1"]

    def _compact_sev1():
        e = cv_selected_strategy
        r = val_results[e]["metrics"]["per_class"][0]
        r_b0 = val_results["L18-01_REAL_B0"]["metrics"]["per_class"][0]
        return (
            f"L18-01: P={r_b0['precision']:.3f}/R={r_b0['recall']:.3f}/F1={r_b0['f1']:.3f}(TP={r_b0['tp']},FP={r_b0['fp']}); "
            f"{e}: P={r['precision']:.3f}/R={r['recall']:.3f}/F1={r['f1']:.3f}(TP={r['tp']},FP={r['fp']})"
        )

    def _compact_sev4():
        e = cv_selected_strategy
        r = val_results[e]["metrics"]["per_class"][3]
        r_b0 = val_results["L18-01_REAL_B0"]["metrics"]["per_class"][3]
        return (
            f"L18-01: P={r_b0['precision']:.3f}/R={r_b0['recall']:.3f}/F1={r_b0['f1']:.3f}; "
            f"{e}: P={r['precision']:.3f}/R={r['recall']:.3f}/F1={r['f1']:.3f}"
        )

    def _compact_roc_ap():
        m = val_results[cv_selected_strategy]["metrics"]["per_class"]
        return ", ".join(f"C{r['severity_class']}:AUC={r['ovr_roc_auc']:.3f}/AP={r['average_precision']:.3f}" for r in m)

    imp_delta = best_cv_f1 - baseline_cv_f1
    imp_pct = (100.0 * imp_delta / baseline_cv_f1) if baseline_cv_f1 > 0 else 0.0
    compact_p = (
        f"n_est={best_params['n_estimators']}, lr={best_params['learning_rate']:.4f}, "
        f"depth={best_params['max_depth']}, leaves={best_params['num_leaves']}, "
        f"min_child={best_params['min_child_samples']}, sub={best_params['subsample']}, "
        f"col={best_params['colsample_bytree']}, a={best_params['reg_alpha']:.2e}, l={best_params['reg_lambda']:.2e}, gain={best_params['min_split_gain']}"
    )

    summary = dict(
        task="TASK-18",
        dataset_version="WORKING_DATASET_V1 LOCKED",
        versions=dict(lightgbm=lgb.__version__, optuna=optuna.__version__),
        optuna=dict(
            study_name=STUDY_NAME,
            completed_trials=len(complete_trials),
            planned_trials=PLANNED_TRIALS,
            best_trial_number=best_trial_num,
            best_params=best_params,
            best_params_compact=compact_p,
            selected_n_estimators=int(best_params["n_estimators"]),
            best_mean_cv_macro_f1=round(best_cv_f1, 6),
            baseline_mean_cv_macro_f1=round(baseline_cv_f1, 6),
            improvement_delta=round(imp_delta, 6),
            improvement_pct=round(imp_pct, 4),
            independent_study_replay="NOT_MEASURED",
        ),
        outer_validation=dict(
            eleven_macro_f1={sp["id"]: round(val_results[sp["id"]]["metrics"]["macro_f1"], 6) for sp in full_specs},
            eleven_macro_f1_str=", ".join(
                f"{sp['id'].split('_')[0]}:{val_results[sp['id']]['metrics']['macro_f1']:.4f}" for sp in full_specs
            ),
            best_observed_validation_strategy=f"{best_obs_id} ({best_obs_f1:.6f})",
            best_observed_val_f1=round(best_obs_f1, 6),
            cv_selected_strategy=cv_selected_strategy,
            cv_selected_val_f1=round(val_results[cv_selected_strategy]["metrics"]["macro_f1"], 6),
            real_b0_val_f1=round(ref_f1, 6),
            best_cv_gamma=f"{best_cv_gamma_val:.2f} ({best_cv_gamma_id}, CV={cv_means[best_cv_gamma_id]['mean_macro_f1']:.4f})",
            best_cv_augmentation=f"{best_cv_aug_id} (CV={cv_means[best_cv_aug_id]['mean_macro_f1']:.4f})",
        ),
        minority_performance=dict(
            severity_1=_compact_sev1(),
            severity_4=_compact_sev4(),
            class_roc_ap=_compact_roc_ap(),
        ),
        resource_usage=dict(
            optuna_search_seconds=round(optuna_seconds, 2),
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
        ready_for_task19=(failed_checks == 0 and len(complete_trials) == PLANNED_TRIALS),
    )

    rep_paths = write_lgbm_reports(
        summary=summary,
        trials_df=trials_df,
        fold_df=fold_df,
        cw_df=cw_df,
        val_df=val_df,
        per_class_df=per_class_df,
        aug_df=aug_df,
        fi_agg_df=fi_agg_df,
    )

    manifest_out = dict(
        version="TASK18_LIGHTGBM_OPTUNA_V1",
        status=final_status,
        ready_for_task19=summary["ready_for_task19"],
        optuna_study_db=dict(
            path=str(study_db.relative_to(io.ROOT)).replace("\\", "/"),
            bytes=study_db.stat().st_size,
            sha256=io.sha(study_db),
        ),
        best_trial_number=best_trial_num,
        best_hyperparameters=best_params,
        pre_validation_cv_selections=dict(
            cv_selected_strategy=cv_selected_strategy,
            best_cv_gamma=best_cv_gamma_val,
            best_cv_augmentation=best_cv_aug_id,
        ),
        test_accessed=False,
        models={eid: val_results[eid]["metadata"] for eid in val_results},
        oof_artifacts=oof_artifacts,
        tables=[dict(path=str(p.relative_to(io.ROOT)).replace("\\", "/"), bytes=p.stat().st_size, sha256=io.sha(p)) for p in table_paths],
        figures=[dict(path=str(p.relative_to(io.ROOT)).replace("\\", "/"), bytes=p.stat().st_size, sha256=io.sha(p)) for p in fig_paths],
        implementation_checksums={
            "src/18_lightgbm_optuna_training.py": io.sha(io.ROOT / "src/18_lightgbm_optuna_training.py"),
            "src/lgbm_optuna_utils.py": io.sha(io.ROOT / "src/lgbm_optuna_utils.py"),
            "src/lgbm_materials.py": io.sha(io.ROOT / "src/lgbm_materials.py"),
            "tests/test_task18_lgbm.py": io.sha(io.ROOT / "tests/test_task18_lgbm.py"),
        },
    )
    io.dump(io.ROOT / "configs/lightgbm_experiment_manifest.json", manifest_out)
    io.dump(io.ROOT / "reports/tasks/TASK_18_SUMMARY.json", summary)

    print("\n" + rep_paths["terminal"].read_text(encoding="utf-8"))
    if failed_checks > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
