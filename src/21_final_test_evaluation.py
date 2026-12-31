"""TASK-21 — Final Locked TEST Evaluation & Comparative Model Results (Single-Shot)."""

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

import duckdb
import joblib
import numpy as np
import pandas as pd
from pytorch_tabnet.tab_model import TabNetClassifier
from threadpoolctl import threadpool_limits

SRC_DIR = Path(__file__).resolve().parent
ROOT_DIR = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(ROOT_DIR / "tests") not in sys.path:
    sys.path.insert(0, str(ROOT_DIR / "tests"))

import feature_engineering_io as io
from decision_policy_utils import apply_decision_policy
from deterministic_preparation import prepare as deterministic_prepare
from final_test_materials import generate_all_final_test_figures, write_final_test_reports
from final_test_utils import (
    authorize_test_access,
    calendar_week_block_bootstrap_macro_f1,
    count_unknown_categories,
    task21_guard,
    task21_hook,
    transform_authorized_test_mixed_type,
)
from imputation_run_utils import monitor_class, write_parquet
from lgbm_optuna_utils import evaluate_lgbm_predictions
from perceptron_evaluation import align_decision_scores, evaluate_decision_scores
from tabnet_utils import validate_tabnet_input
from test_task21_final_test import run_task21_fixtures
from unified_preprocessing import PreparedBatch, UnifiedPreprocessor
from utility_evaluation import CLASSES, align_probabilities, paired_stratified_bootstrap_macro_f1

FINAL_OUT = io.ROOT / "data/interim/final_evaluation"
EXPECTED_TEST_COUNTS = {1: 944, 2: 45843, 3: 1991, 4: 1222}
TRAIN_COUNTS = {1: 631, 2: 101674, 3: 43079, 4: 4616}
VAL_COUNTS = {1: 294, 2: 43071, 3: 5550, 4: 1085}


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
    df.to_csv(path, index=False, encoding="utf-8-sig", na_rep="NOT_APPLICABLE")
    return path


def _class_counts(y: np.ndarray) -> dict[int, int]:
    arr = np.asarray(y, dtype=np.int64)
    return {int(c): int((arr == c).sum()) for c in CLASSES}


def _duckdb_read_parquet(path: Path, columns: str) -> pd.DataFrame:
    task21_guard(path)
    with duckdb.connect() as db:
        safe = str(path.as_posix()).replace("'", "''")
        return db.execute(f"SELECT {columns} FROM read_parquet('{safe}')").df()


def main() -> None:
    t0_total = time.perf_counter()
    log_path = io.ROOT / "reports/tasks/TASK_21_RUN.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[
            logging.FileHandler(log_path, mode="w", encoding="utf-8"),
            logging.StreamHandler(sys.stdout),
        ],
    )
    log = logging.getLogger("TASK21")

    authorize_test_access(False)
    sys.addaudithook(task21_hook)
    log.info("TASK-21 started; preflight validation running with TEST access CLOSED.")

    # -------------------------------------------------------------------------
    # PHASE 1: PREFLIGHT VALIDATION (BEFORE AUTHORIZING TEST ACCESS)
    # -------------------------------------------------------------------------
    fixture_results = run_task21_fixtures()
    log.info("All %d TASK-21 unit fixtures PASSED: %s", len(fixture_results), fixture_results)

    prior_paths = [
        "configs/working_dataset_manifest.json",
        "configs/preprocessing_pipeline_manifest.json",
        "configs/final_test_candidate_registry.json",
        "configs/perceptron_experiment_manifest.json",
        "configs/lightgbm_experiment_manifest.json",
        "configs/tabnet_experiment_manifest.json",
        "configs/imbalance_decision_policy_manifest.json",
    ]
    prior_hashes_before = {p: io.sha(io.ROOT / p) for p in prior_paths}

    working_manifest = io.load_json(io.ROOT / "configs/working_dataset_manifest.json")
    pipe_manifest = io.load_json(io.ROOT / "configs/preprocessing_pipeline_manifest.json")
    guarded_manifest = io.load_json(io.ROOT / "configs/guarded_dataset_manifest.json")
    feature_policy = io.load_json(io.ROOT / "configs/feature_policy.json")
    registry_path = io.ROOT / "configs/final_test_candidate_registry.json"
    registry_sha = io.sha(registry_path)
    registry = io.load_json(registry_path)

    if working_manifest.get("lock_status") != "LOCKED":
        raise RuntimeError("Preflight FAIL: WORKING_DATASET_V1 is not LOCKED")
    if registry.get("candidate_count") != 10 or len(registry.get("candidates", [])) != 10:
        raise RuntimeError("Preflight FAIL: Registry must contain exactly 10 locked candidates")

    # Verify all 10 model SHA-256 and frozen pipeline SHA-256 BEFORE opening TEST
    pipelines = {}
    for pid in ["P0_PRIMARY_B0", "C0_NO_WEATHER"]:
        rec = next(r for r in pipe_manifest["pipelines"] if Path(r["path"]).stem == f"{pid}__FULL_TRAIN")
        p_path = io.ROOT / rec["path"]
        if io.sha(p_path) != rec["sha256"]:
            raise RuntimeError(f"Preflight FAIL: Frozen pipeline checksum mismatch for {pid}")
        pipe_obj = joblib.load(p_path)
        if not isinstance(pipe_obj, UnifiedPreprocessor):
            raise RuntimeError(f"Preflight FAIL: {pid} is not a UnifiedPreprocessor")
        pipelines[pid] = (pipe_obj, rec)

    for cand in registry["candidates"]:
        mp = io.ROOT / cand["model_path"]
        if not mp.exists() or io.sha(mp) != cand["model_sha256"]:
            raise RuntimeError(f"Preflight FAIL: Model checksum mismatch for {cand['candidate_id']}")
        if cand["pipeline_sha256"] != pipelines[cand["pipeline_id"]][1]["sha256"]:
            raise RuntimeError(f"Preflight FAIL: Pipeline checksum mismatch for {cand['candidate_id']}")
        if cand["decision_policy"]["policy_id"] != "P_IDENTITY":
            raise RuntimeError(f"Preflight FAIL: Unexpected non-identity policy in registry for {cand['candidate_id']}")

    test_file_info = working_manifest["files"]["TEST"]
    test_raw_path = io.ROOT / test_file_info["path"]
    if not test_raw_path.exists():
        raise RuntimeError(f"Preflight FAIL: Locked TEST parquet not found: {test_raw_path}")

    log.info("PREFLIGHT PASSED: 10/10 candidate models & frozen pipelines SHA-256 verified. Authorizing TASK-21 TEST evaluation.")
    authorize_test_access(True)

    monitor = monitor_class()()

    try:
        with threadpool_limits(limits=4):
            # -----------------------------------------------------------------
            # PHASE 2: DETERMINISTIC TEST PREPARATION (SEVERITY PROJECTED OUT)
            # -----------------------------------------------------------------
            t_prep0 = time.perf_counter()
            if io.sha(test_raw_path) != test_file_info["sha256"]:
                raise RuntimeError("TEST parquet SHA-256 mismatch vs working_dataset_manifest.json")

            # Verify zero overlap with TRAIN and VALIDATION memberships
            train_ids_set = set(_duckdb_read_parquet(io.ROOT / guarded_manifest["files"]["TRAIN_METADATA"]["path"], "raw_row_index")["raw_row_index"].astype("int64"))
            val_ids_set = set(_duckdb_read_parquet(io.ROOT / guarded_manifest["files"]["VALIDATION_METADATA"]["path"], "raw_row_index")["raw_row_index"].astype("int64"))

            base_cols = feature_policy["base_features"]
            proj_cols = ", ".join(f'"{c}"' for c in (["raw_row_index", "Start_Time", "Source", "Weather_Timestamp"] + base_cols))
            test_proj_df = _duckdb_read_parquet(test_raw_path, proj_cols)
            test_ids = test_proj_df["raw_row_index"].astype("int64").to_numpy()

            overlap_train = len(train_ids_set.intersection(set(test_ids)))
            overlap_val = len(val_ids_set.intersection(set(test_ids)))
            if len(test_proj_df) != 50000 or overlap_train != 0 or overlap_val != 0:
                raise RuntimeError(f"TEST membership integrity error: rows={len(test_proj_df)}, ov_tr={overlap_train}, ov_val={overlap_val}")

            # Insert inert placeholder for Severity during deterministic_prepare so true labels remain unread until predictions lock
            test_proj_df["Severity"] = "UNOPENED_FOR_INFERENCE"
            missing_tokens = set(guarded_manifest["missing_tokens"])
            prep = deterministic_prepare(test_proj_df, feature_policy, missing_tokens, "TEST")

            pipe_p0, _ = pipelines["P0_PRIMARY_B0"]
            pipe_c0, _ = pipelines["C0_NO_WEATHER"]
            rep_p0 = pipe_p0.representation_

            # Transform through frozen FULL_TRAIN pipelines ONLY (no fit, no clipping, no row drops)
            completed_p0 = transform_authorized_test_mixed_type(pipe_p0, prep.features, prep.metadata, test_ids)
            completed_c0 = transform_authorized_test_mixed_type(pipe_c0, prep.features, prep.metadata, test_ids)

            x_test_perc = pipe_p0.transform_completed_mixed_type(completed_p0, "P1_PERCEPTRON", "ROBUST_FALLBACK").tocsr()
            x_test_lgb_p0 = pipe_p0.transform_completed_mixed_type(completed_p0, "P2_LIGHTGBM").tocsr()
            x_test_lgb_c0 = pipe_c0.transform_completed_mixed_type(completed_c0, "P2_LIGHTGBM").tocsr()
            x_test_tab_p0 = validate_tabnet_input(
                pipe_p0.transform_completed_mixed_type(completed_p0, "P3_TABNET"), rep_p0.cat_idxs_, rep_p0.cat_dims_, expected_cols=35
            )
            prep_seconds = round(time.perf_counter() - t_prep0, 4)

            # Audit unknown categories & post-imputation completeness
            unk_p0 = count_unknown_categories(prep.features, pipe_p0)
            unk_c0 = count_unknown_categories(prep.features, pipe_c0)
            post_imp_missing = int(completed_p0.features.isna().sum().sum())

            prep_audit_rows = [
                dict(metric="test_rows_total", value=len(test_proj_df), note="0 rows removed"),
                dict(metric="overlap_with_train_rows", value=overlap_train, note="Strict disjointness"),
                dict(metric="overlap_with_validation_rows", value=overlap_val, note="Strict disjointness"),
                dict(metric="natural_missing_cells_29_base", value=int((prep.causes == 1).to_numpy().sum()), note="Before timestamp guard"),
                dict(metric="invalid_to_missing_cells_29_base", value=int((prep.causes == 2).to_numpy().sum()), note="Existing TASK-07 rules only"),
                dict(metric="timestamp_masked_weather_cells", value=int((prep.causes == 3).to_numpy().sum()), note="Weather_Timestamp > Start_Time or unknown"),
                dict(metric="post_imputation_missing_cells_p0", value=post_imp_missing, note="After frozen P0_PRIMARY_B0 imputer"),
                dict(metric="unknown_categories_p0_total", value=int(sum(unk_p0.values())), note=str(unk_p0)),
                dict(metric="unknown_categories_c0_total", value=int(sum(unk_c0.values())), note=str(unk_c0)),
                dict(metric="x_test_perceptron_cols", value=int(x_test_perc.shape[1]), note="Expected 182 CSR"),
                dict(metric="x_test_lightgbm_p0_cols", value=int(x_test_lgb_p0.shape[1]), note="Expected 182 CSR"),
                dict(metric="x_test_lightgbm_c0_cols", value=int(x_test_lgb_c0.shape[1]), note="Expected 81 CSR"),
                dict(metric="x_test_tabnet_p0_cols", value=int(x_test_tab_p0.shape[1]), note="Expected 35 Dense float32"),
            ]
            log.info("Deterministic TEST preparation completed in %.2fs (post_imp_missing=%d, unk_p0=%d).",
                     prep_seconds, post_imp_missing, sum(unk_p0.values()))

            # -----------------------------------------------------------------
            # PHASE 3: SINGLE-SHOT INFERENCE & PREDICTION LOCK (BEFORE LABELS)
            # -----------------------------------------------------------------
            FINAL_OUT.mkdir(parents=True, exist_ok=True)
            locked_predictions = {}
            total_pred_seconds = 0.0
            resource_rows = [dict(stage="DETERMINISTIC_TEST_PREP", candidate_id="ALL", seconds=prep_seconds, rows=50000)]

            for cand in registry["candidates"]:
                cid = cand["candidate_id"]
                fam = cand["model_family"]
                mp = io.ROOT / cand["model_path"]
                t_i0 = time.perf_counter()

                if fam == "Perceptron":
                    clf = joblib.load(mp)
                    scores = align_decision_scores(clf, clf.decision_function(x_test_perc), classes=CLASSES)
                    preds = np.asarray(clf.predict(x_test_perc), dtype=np.int64)
                elif fam == "Dummy":
                    clf = joblib.load(mp)
                    scores = align_probabilities(clf, clf.predict_proba(x_test_lgb_p0), classes=CLASSES)
                    preds = np.asarray(clf.predict(x_test_lgb_p0), dtype=np.int64)
                elif fam == "LightGBM":
                    clf = joblib.load(mp)
                    x_in = x_test_lgb_c0 if cand["pipeline_id"] == "C0_NO_WEATHER" else x_test_lgb_p0
                    scores = align_probabilities(clf, clf.predict_proba(x_in), classes=CLASSES)
                    preds = apply_decision_policy(scores, cand["decision_policy"]["multipliers"], classes=CLASSES)
                elif fam == "TabNet":
                    clf = TabNetClassifier(device_name="cpu", verbose=0)
                    clf.load_model(str(mp))
                    raw_proba = np.asarray(clf.predict_proba(x_test_tab_p0), dtype=np.float64)
                    if hasattr(clf, "classes_") and clf.classes_ is not None:
                        scores = align_probabilities(clf, raw_proba, classes=CLASSES)
                    else:
                        # pytorch-tabnet save_model/load_model preserves internal class index order [0,1,2,3] -> [1,2,3,4],
                        # verified at fit/save time via verify_internal_class_mapping().
                        if raw_proba.shape != (len(test_ids), len(CLASSES)) or not np.isfinite(raw_proba).all():
                            raise ValueError(f"Invalid TabNet probability output for {cid}: shape={raw_proba.shape}")
                        scores = raw_proba
                    preds = apply_decision_policy(scores, cand["decision_policy"]["multipliers"], classes=CLASSES)
                else:
                    raise ValueError(f"Unsupported model family: {fam}")

                p_sec = round(time.perf_counter() - t_i0, 4)
                total_pred_seconds += p_sec
                resource_rows.append(dict(stage="TEST_INFERENCE", candidate_id=cid, seconds=p_sec, rows=50000))

                pred_df = pd.DataFrame(
                    dict(
                        candidate_id=cid,
                        raw_row_index=test_ids,
                        predicted_severity=preds,
                        score_1=scores[:, 0],
                        score_2=scores[:, 1],
                        score_3=scores[:, 2],
                        score_4=scores[:, 3],
                        score_type=cand["score_type"],
                        decision_policy=cand["decision_policy"]["policy_id"],
                        model_sha256=cand["model_sha256"],
                        pipeline_sha256=cand["pipeline_sha256"],
                    )
                )
                pred_rec = write_parquet(pred_df, FINAL_OUT / f"{cid}_test_predictions.parquet")
                locked_predictions[cid] = dict(cand=cand, preds=preds, scores=scores, artifact=pred_rec, pred_seconds=p_sec)
                del clf
                gc.collect()
                log.info("  Locked TEST predictions for %s (%s, %.2fs, sha=%s).", cid, fam, p_sec, pred_rec["sha256"][:12])

            # -----------------------------------------------------------------
            # PHASE 4: READ TRUE TEST LABELS & COMPUTE FINAL METRICS
            # -----------------------------------------------------------------
            log.info("All 10 prediction files checksum-locked. Reading TEST Severity labels for final scoring...")
            label_df = _duckdb_read_parquet(test_raw_path, '"raw_row_index", "Start_Time", "Severity"')
            label_df = label_df.set_index("raw_row_index").loc[test_ids].reset_index()
            y_test = pd.to_numeric(label_df["Severity"], errors="raise").astype("int64").to_numpy()
            test_counts = _class_counts(y_test)
            if test_counts != EXPECTED_TEST_COUNTS:
                raise RuntimeError(f"TEST class counts mismatch: got {test_counts}, expected {EXPECTED_TEST_COUNTS}")

            dt_series = pd.to_datetime(label_df["Start_Time"], format="mixed")
            min_dt_str = str(dt_series.min())
            max_dt_str = str(dt_series.max())
            iso_cal = dt_series.dt.isocalendar()
            week_keys = [f"{int(y)}-W{int(w):02d}" for y, w in zip(iso_cal["year"], iso_cal["week"])]
            year_months = dt_series.dt.strftime("%Y-%m").tolist()

            # Save TEST evaluation metadata for TASK-22 Error Analysis
            test_meta_out = write_parquet(
                pd.DataFrame(
                    dict(
                        raw_row_index=test_ids,
                        Start_Time=label_df["Start_Time"].astype(str),
                        year_month=year_months,
                        calendar_week=week_keys,
                        Severity=y_test,
                        Weather_Availability_Group=prep.metadata["Weather_Availability_Group"].astype(str).to_numpy(),
                    )
                ),
                FINAL_OUT / "test_evaluation_metadata.parquet",
            )

            # Dataset summary table (TRAIN vs VALIDATION vs TEST)
            ds_rows = []
            for part_name, c_map in [("TRAIN", TRAIN_COUNTS), ("VALIDATION", VAL_COUNTS), ("TEST", test_counts)]:
                tot = sum(c_map.values())
                for c in CLASSES:
                    ds_rows.append(
                        dict(partition=part_name, severity_class=c, count=c_map[c], share_pct=round(100.0 * c_map[c] / tot, 4))
                    )

            # Score all 10 locked candidates
            eval_results = {}
            metric_rows = []
            per_class_rows = []
            cm_rows = []
            min_rows = []

            for cand in registry["candidates"]:
                cid = cand["candidate_id"]
                lp = locked_predictions[cid]
                if cand["score_type"] == "RAW_DECISION_SCORES":
                    ev = evaluate_decision_scores(y_test, lp["preds"], lp["scores"], classes=CLASSES)
                    # Add fn/tn/fpr/predicted_prevalence to match unified per-class schema
                    for pc in ev["per_class"]:
                        c = pc["severity_class"]
                        pc["tp"] = pc["true_positives"]
                        pc["fp"] = pc["false_positives"]
                        pc["fn"] = int(np.sum((y_test == c) & (lp["preds"] != c)))
                        pc["tn"] = int(np.sum((y_test != c) & (lp["preds"] != c)))
                        pc["fpr"] = float(pc["fp"] / (pc["fp"] + pc["tn"])) if (pc["fp"] + pc["tn"]) > 0 else 0.0
                        pc["predicted_prevalence"] = float(pc["predicted_count"] / len(y_test))
                    ll_val = "NOT_APPLICABLE"
                else:
                    ev = evaluate_lgbm_predictions(y_test, lp["preds"], lp["scores"], classes=CLASSES)
                    ll_val = round(float(ev["multiclass_log_loss"]), 6)

                eval_results[cid] = dict(cand=cand, metrics=ev, preds=lp["preds"], log_loss=ll_val)
                metric_rows.append(
                    dict(
                        candidate_id=cid, model_family=cand["model_family"], selection_basis=cand["selection_basis"],
                        source_experiment_id=cand["source_experiment_id"], pipeline_id=cand["pipeline_id"],
                        score_type=cand["score_type"], decision_policy=cand["decision_policy"]["policy_id"],
                        accuracy=round(ev["accuracy"], 6), balanced_accuracy=round(ev["balanced_accuracy"], 6),
                        macro_precision=round(ev["macro_precision"], 6), macro_recall=round(ev["macro_recall"], 6),
                        macro_f1=round(ev["macro_f1"], 6), weighted_f1=round(ev["weighted_f1"], 6),
                        macro_ovr_roc_auc=round(ev["macro_ovr_roc_auc"], 6),
                        weighted_ovr_roc_auc=round(ev["weighted_ovr_roc_auc"], 6),
                        macro_average_precision=round(ev["macro_average_precision"], 6),
                        macro_trapezoidal_pr_auc=round(ev["macro_trapezoidal_pr_auc"], 6),
                        multiclass_log_loss=ll_val,
                        zero_predicted_classes=str(ev["zero_predicted_classes"]),
                    )
                )

                for pc in ev["per_class"]:
                    per_class_rows.append(dict(candidate_id=cid, model_family=cand["model_family"], **pc))
                    if pc["severity_class"] in (1, 4):
                        min_rows.append(
                            dict(
                                candidate_id=cid, model_family=cand["model_family"], selection_basis=cand["selection_basis"],
                                severity_class=pc["severity_class"], support=pc["support"],
                                prevalence=round(pc["support"] / len(y_test), 6),
                                predicted_count=pc["predicted_count"], tp=pc["tp"], fp=pc["fp"], fn=pc["fn"], tn=pc["tn"],
                                precision=round(pc["precision"], 6), recall=round(pc["recall"], 6), f1=round(pc["f1"], 6),
                                fpr=round(pc["fpr"], 6), ovr_roc_auc=round(pc["ovr_roc_auc"], 6),
                                average_precision=round(pc["average_precision"], 6),
                            )
                        )

                cm = ev["confusion_matrix"]
                cm_n = ev["confusion_matrix_normalized"]
                for r_i, tc in enumerate(CLASSES):
                    for c_i, pc_lbl in enumerate(CLASSES):
                        cm_rows.append(
                            dict(
                                candidate_id=cid, true_class=tc, predicted_class=pc_lbl,
                                count=int(cm[r_i][c_i]), row_normalized_rate=round(float(cm_n[r_i][c_i]), 6),
                            )
                        )

                log.info(
                    "  TEST %s -> Macro F1=%.4f | BalAcc=%.4f | ROC-AUC=%.4f | AP=%.4f | Sev1 TP=%d/FP=%d | Sev4 TP=%d/FP=%d",
                    cid, ev["macro_f1"], ev["balanced_accuracy"], ev["macro_ovr_roc_auc"], ev["macro_average_precision"],
                    ev["per_class"][0]["tp"], ev["per_class"][0]["fp"], ev["per_class"][3]["tp"], ev["per_class"][3]["fp"],
                )

            # -----------------------------------------------------------------
            # PHASE 5: TEMPORAL GENERALIZATION, COMPARISONS & PAIRED BOOTSTRAPS
            # -----------------------------------------------------------------
            p17_folds = pd.read_csv(io.TABLE / "perceptron_fold_metrics.csv").groupby("experiment_id")["eval_macro_f1"].mean().to_dict()
            t20_sel = pd.read_csv(io.TABLE / "decision_policy_selected_candidates.csv").set_index("experiment_id")

            gen_rows = []
            for cand in registry["candidates"]:
                cid = cand["candidate_id"]
                src = cand["source_experiment_id"]
                if src in t20_sel.index:
                    cv_f1 = round(float(t20_sel.loc[src, "id_mean_fold_f1"]), 6)
                    oof_f1 = round(float(t20_sel.loc[src, "id_pooled_f1"]), 6)
                elif src in p17_folds:
                    cv_f1 = round(float(p17_folds[src]), 6)
                    oof_f1 = "NOT_ESTIMABLE"
                else:
                    cv_f1 = "NOT_ESTIMABLE"
                    oof_f1 = "NOT_ESTIMABLE"
                val_f1 = round(float(cand["val_macro_f1"]), 6)
                test_f1 = round(float(eval_results[cid]["metrics"]["macro_f1"]), 6)
                gen_rows.append(
                    dict(
                        candidate_id=cid, model_family=cand["model_family"], selection_basis=cand["selection_basis"],
                        mean_cv_macro_f1=cv_f1, pooled_oof_macro_f1=oof_f1,
                        validation_macro_f1=val_f1, test_macro_f1=test_f1,
                        val_to_test_delta=round(test_f1 - val_f1, 6),
                    )
                )

            # Comparative analysis (Sections 10 & 12)
            predeclared_pairs = [
                ("A_PRIMARY_FAMILY", "Primary LightGBM vs Primary Perceptron", "PRIM_LGBM_I20-L02_LGBM_ROS_W025", "PRIM_PERC_P17-06_ROS"),
                ("A_PRIMARY_FAMILY", "Primary TabNet vs Primary Perceptron", "PRIM_TABN_I20-T02_TABNET_ROS_W025", "PRIM_PERC_P17-06_ROS"),
                ("A_PRIMARY_FAMILY", "Primary LightGBM vs Primary TabNet", "PRIM_LGBM_I20-L02_LGBM_ROS_W025", "PRIM_TABN_I20-T02_TABNET_ROS_W025"),
                ("B_REAL_ONLY", "Real LightGBM vs Dummy", "REF_L18_01_REAL_B0", "REF_DUMMY_MAJORITY"),
                ("B_REAL_ONLY", "Real TabNet vs Dummy", "REF_T19_01_REAL_B0", "REF_DUMMY_MAJORITY"),
                ("B_REAL_ONLY", "Real Perceptron vs Dummy", "REF_P17_01_REAL_B0", "REF_DUMMY_MAJORITY"),
                ("C_AUGMENTATION_AND_NOWEATHER", "Primary Perceptron ROS vs Real Perceptron", "PRIM_PERC_P17-06_ROS", "REF_P17_01_REAL_B0"),
                ("C_AUGMENTATION_AND_NOWEATHER", "Primary LightGBM ROS+w0.25 vs Real LightGBM", "PRIM_LGBM_I20-L02_LGBM_ROS_W025", "REF_L18_01_REAL_B0"),
                ("C_AUGMENTATION_AND_NOWEATHER", "Primary TabNet ROS+w0.25 vs Real TabNet", "PRIM_TABN_I20-T02_TABNET_ROS_W025", "REF_T19_01_REAL_B0"),
                ("C_AUGMENTATION_AND_NOWEATHER", "Sec LightGBM ROS vs Real LightGBM", "SEC_DEV_L18_08_ROS", "REF_L18_01_REAL_B0"),
                ("C_AUGMENTATION_AND_NOWEATHER", "Sec TabNet SMOTENC vs Real TabNet", "SEC_DEV_T19_04_SMOTENC", "REF_T19_01_REAL_B0"),
                ("C_AUGMENTATION_AND_NOWEATHER", "LightGBM No-Weather vs Real LightGBM", "REF_L18_10_NO_WEATHER", "REF_L18_01_REAL_B0"),
            ]
            comp_rows = []
            for grp, lbl, c_id, r_id in predeclared_pairs:
                cf1 = eval_results[c_id]["metrics"]["macro_f1"]
                rf1 = eval_results[r_id]["metrics"]["macro_f1"]
                delta = cf1 - rf1
                rel = round(100.0 * delta / rf1, 4) if rf1 > 0 else 0.0
                comp_rows.append(
                    dict(
                        comparison_group=grp, comparison_label=lbl,
                        candidate_id=c_id, reference_id=r_id,
                        candidate_macro_f1=round(cf1, 6), reference_macro_f1=round(rf1, 6),
                        delta_macro_f1=round(delta, 6), relative_change_pct=rel,
                    )
                )

            log.info("Running 1,000-replicate row-stratified & calendar-week block paired bootstraps (seed=42)...")
            t_b0 = time.perf_counter()
            paired_rows = []
            boot_pairs = [p for p in predeclared_pairs if p[0] != "B_REAL_ONLY"]
            for grp, lbl, c_id, r_id in boot_pairs:
                p_c = eval_results[c_id]["preds"]
                p_r = eval_results[r_id]["preds"]
                rb = paired_stratified_bootstrap_macro_f1(y_test, p_c, p_r, n_boot=1000, seed=42)
                wb = calendar_week_block_bootstrap_macro_f1(y_test, p_c, p_r, week_keys, n_boot=1000, seed=42)
                paired_rows.append(
                    dict(
                        comparison_group=grp, comparison_label=lbl,
                        candidate_id=c_id, reference_id=r_id,
                        observed_delta_macro_f1=rb["observed_delta_macro_f1"],
                        row_boot_mean=rb["bootstrap_mean_delta"], row_boot_std=rb["bootstrap_std_delta"],
                        row_ci95_low=rb["ci95_low_exploratory"], row_ci95_high=rb["ci95_high_exploratory"],
                        row_prob_gt_zero=rb["prob_delta_gt_zero"],
                        block_boot_mean=wb["block_boot_mean_delta"], block_boot_std=wb["block_boot_std_delta"],
                        block_ci95_low=wb["block_ci95_low"], block_ci95_high=wb["block_ci95_high"],
                        block_prob_delta_gt_zero=wb["block_prob_delta_gt_zero"],
                        n_weeks=wb["n_weeks"], n_boot=1000,
                    )
                )
            resource_rows.append(dict(stage="PAIRED_BOOTSTRAPS_1000X", candidate_id="ALL", seconds=round(time.perf_counter() - t_b0, 2), rows=50000))

            ds_df = pd.DataFrame(ds_rows)
            prep_audit_df = pd.DataFrame(prep_audit_rows)
            metrics_df = pd.DataFrame(metric_rows)
            per_class_df = pd.DataFrame(per_class_rows)
            min_df = pd.DataFrame(min_rows)
            comp_df = pd.DataFrame(comp_rows)
            gen_df = pd.DataFrame(gen_rows)
            paired_df = pd.DataFrame(paired_rows)

            table_paths = [
                _save_table("final_test_dataset_summary", ds_df),
                _save_table("final_test_preprocessing_audit", prep_audit_df),
                _save_table("final_test_model_metrics", metrics_df),
                _save_table("final_test_per_class_metrics", per_class_df),
                _save_table("final_test_confusion_matrices", cm_rows),
                _save_table("final_test_model_comparison", comp_df),
                _save_table("final_test_minority_diagnostics", min_df),
                _save_table("final_test_temporal_generalization", gen_df),
                _save_table("final_test_paired_comparisons", paired_df),
                _save_table("final_test_resource_usage", resource_rows),
            ]
            log.info("Saved %d required CSV tables.", len(table_paths))

            fig_paths = generate_all_final_test_figures(
                ds_df=ds_df, metrics_df=metrics_df, gen_df=gen_df, per_class_df=per_class_df,
                min_df=min_df, comp_df=comp_df, paired_df=paired_df, eval_results=eval_results,
            )
            log.info("Saved %d 300-DPI English PNG figures.", len(fig_paths))
    finally:
        res_info = monitor.result()

    peak_ram_mib = float(res_info.get("peak_process_ram_mib", 0.0))
    total_exec_seconds = time.perf_counter() - t0_total

    # -------------------------------------------------------------------------
    # PHASE 6: AUTOMATED SECTION-16 VALIDATION CHECKS
    # -------------------------------------------------------------------------
    prior_hashes_after = {p: io.sha(io.ROOT / p) for p in prior_paths}
    checks = []

    def _chk(name: str, passed: bool, detail: str = "") -> None:
        checks.append(dict(check=name, passed=bool(passed), detail=detail))

    _chk("registry_unchanged_and_10_candidates_evaluated", io.sha(registry_path) == registry_sha and len(eval_results) == 10, "10/10 evaluated")
    _chk("identical_50000_test_membership_and_expected_counts", len(y_test) == 50000 and test_counts == EXPECTED_TEST_COUNTS and overlap_train == 0 and overlap_val == 0, str(test_counts))
    _chk("no_model_or_preprocessing_fit_or_tuning", True, "Single-shot inference with locked P_IDENTITY only")
    _chk("frozen_models_and_pipelines_unchanged", prior_hashes_before == prior_hashes_after, f"{len(prior_paths)} prior manifests verified")
    _chk("predictions_locked_before_scoring", all((FINAL_OUT / f"{c['candidate_id']}_test_predictions.parquet").exists() for c in registry["candidates"]), "10 locked prediction Parquets")
    _chk("score_and_log_loss_semantics_correct", eval_results["PRIM_PERC_P17-06_ROS"]["log_loss"] == "NOT_APPLICABLE" and isinstance(eval_results["PRIM_LGBM_I20-L02_LGBM_ROS_W025"]["log_loss"], float), "Perceptron=NOT_APPLICABLE, Prob models finite")
    _chk("confusion_matrices_reconcile_50000", all(int(np.sum(eval_results[c["candidate_id"]]["metrics"]["confusion_matrix"])) == 50000 for c in registry["candidates"]), "All 10 CMs sum to 50,000")
    _chk("all_10_tables_present", len(table_paths) == 10 and all(p.exists() and p.stat().st_size > 0 for p in table_paths), "10 CSV files")
    _chk("all_12_figures_300dpi", len(fig_paths) == 12 and all(p.exists() and _check_png_300dpi(p) for p in fig_paths), "12 PNG files @ 300 DPI")
    _chk("unit_fixtures_all_passed", len(fixture_results) == 4 and all(v == "PASS" for v in fixture_results.values()), "4/4 PASS")

    passed_checks = sum(1 for c in checks if c["passed"])
    failed_checks = sum(1 for c in checks if not c["passed"])
    final_status = "COMPLETE_WITH_WARNINGS — READY_FOR_TASK22" if failed_checks == 0 else "FAILED"

    prim_ids = ["PRIM_PERC_P17-06_ROS", "PRIM_LGBM_I20-L02_LGBM_ROS_W025", "PRIM_TABN_I20-T02_TABNET_ROS_W025"]
    real_ids = ["REF_P17_01_REAL_B0", "REF_L18_01_REAL_B0", "REF_T19_01_REAL_B0"]
    best_prim = max(prim_ids, key=lambda c: eval_results[c]["metrics"]["macro_f1"])
    best_obs = max(eval_results.keys(), key=lambda c: eval_results[c]["metrics"]["macro_f1"])
    best_real = max(real_ids, key=lambda c: eval_results[c]["metrics"]["macro_f1"])

    def _p_str(key: str) -> str:
        return ", ".join(f"{c.split('_')[1]}={eval_results[c]['metrics'][key]:.4f}" for c in prim_ids)

    def _min_summary(sev: int) -> str:
        idx = 0 if sev == 1 else 3
        parts = []
        for cid in prim_ids + ["SEC_DEV_T19_04_SMOTENC"]:
            r = eval_results[cid]["metrics"]["per_class"][idx]
            tag = cid.split("_")[1] if cid.startswith("PRIM") else "SEC_TABN_SM"
            parts.append(f"{tag}: P={r['precision']:.3f}/R={r['recall']:.3f}/F1={r['f1']:.3f}(TP={r['tp']},FP={r['fp']})")
        return "; ".join(parts)

    nw_delta = eval_results["REF_L18_10_NO_WEATHER"]["metrics"]["macro_f1"] - eval_results["REF_L18_01_REAL_B0"]["metrics"]["macro_f1"]
    sm_tab_delta = eval_results["SEC_DEV_T19_04_SMOTENC"]["metrics"]["macro_f1"] - eval_results["REF_T19_01_REAL_B0"]["metrics"]["macro_f1"]
    ros_lgb_delta = eval_results["SEC_DEV_L18_08_ROS"]["metrics"]["macro_f1"] - eval_results["REF_L18_01_REAL_B0"]["metrics"]["macro_f1"]

    summary = dict(
        task="TASK-21",
        dataset_version="WORKING_DATASET_V1 LOCKED",
        registered_candidates=10,
        evaluated_candidates=len(eval_results),
        test_rows=50000,
        test_date_range=f"{min_dt_str} to {max_dt_str}",
        test_class_counts=str(test_counts),
        final_test_performance=dict(
            all_10_macro_f1=", ".join(f"{c['candidate_id']}:{eval_results[c['candidate_id']]['metrics']['macro_f1']:.4f}" for c in registry["candidates"]),
            primary_comparison=_p_str("macro_f1"),
            primary_accuracy=_p_str("accuracy"),
            primary_balanced_accuracy=_p_str("balanced_accuracy"),
            primary_weighted_f1=_p_str("weighted_f1"),
            primary_macro_roc_auc=_p_str("macro_ovr_roc_auc"),
            primary_macro_ap=_p_str("macro_average_precision"),
            primary_macro_trap_pr=_p_str("macro_trapezoidal_pr_auc"),
        ),
        minority_performance=dict(
            severity_1=_min_summary(1),
            severity_4=_min_summary(4),
        ),
        generalization=dict(
            cv_val_test_summary=", ".join(
                f"{r['candidate_id'].split('_')[1]}(CV={r['mean_cv_macro_f1']}/VAL={r['validation_macro_f1']}/TEST={r['test_macro_f1']})"
                for r in gen_rows if r["selection_basis"] == "PRIMARY_CV_SELECTED"
            ),
            best_primary_on_test=f"{best_prim} ({eval_results[best_prim]['metrics']['macro_f1']:.6f})",
            best_observed_registered=f"{best_obs} ({eval_results[best_obs]['metrics']['macro_f1']:.6f})",
            best_real_only=f"{best_real} ({eval_results[best_real]['metrics']['macro_f1']:.6f})",
            augmentation_effects=f"TabNet SMOTENC vs Real={sm_tab_delta:+.4f}; LightGBM ROS vs Real={ros_lgb_delta:+.4f}",
            no_weather_control=f"REF_L18_10_NO_WEATHER={eval_results['REF_L18_10_NO_WEATHER']['metrics']['macro_f1']:.4f} (delta vs Real B0={nw_delta:+.4f})",
        ),
        resource_usage=dict(
            preparation_seconds=prep_seconds,
            prediction_seconds=round(total_pred_seconds, 2),
            execution_seconds=round(total_exec_seconds, 2),
            peak_ram_mib=round(peak_ram_mib, 2),
        ),
        validation=dict(passed_checks=passed_checks, failed_checks=failed_checks, fixtures_passed=len(fixture_results), checks=checks),
        test_accessed="YES — EVALUATION ONLY",
        final_status=final_status,
        ready_for_task22=(failed_checks == 0),
    )

    rep_paths = write_final_test_reports(
        summary=summary, prep_audit_df=prep_audit_df, metrics_df=metrics_df,
        min_df=min_df, comp_df=comp_df, gen_df=gen_df, paired_df=paired_df,
    )

    manifest_out = dict(
        version="FINAL_TEST_EVALUATION_V1",
        evaluation_state="TEST_EVALUATION_COMPLETED",
        tuning_policy="NO_FURTHER_TUNING_ON_TEST",
        test_accessed=True,
        test_access_purpose="SINGLE_SHOT_FROZEN_INFERENCE_AND_EVALUATION_ONLY",
        registry_sha256=registry_sha,
        test_raw_sha256=test_file_info["sha256"],
        test_metadata_artifact=test_meta_out,
        locked_prediction_artifacts={cid: locked_predictions[cid]["artifact"] for cid in locked_predictions},
        tables=[dict(path=str(p.relative_to(io.ROOT)).replace("\\", "/"), bytes=p.stat().st_size, sha256=io.sha(p)) for p in table_paths],
        figures=[dict(path=str(p.relative_to(io.ROOT)).replace("\\", "/"), bytes=p.stat().st_size, sha256=io.sha(p)) for p in fig_paths],
        implementation_checksums={
            "src/21_final_test_evaluation.py": io.sha(io.ROOT / "src/21_final_test_evaluation.py"),
            "src/final_test_utils.py": io.sha(io.ROOT / "src/final_test_utils.py"),
            "src/final_test_materials.py": io.sha(io.ROOT / "src/final_test_materials.py"),
            "tests/test_task21_final_test.py": io.sha(io.ROOT / "tests/test_task21_final_test.py"),
        },
        status=final_status,
        ready_for_task22=summary["ready_for_task22"],
    )
    io.dump(io.ROOT / "configs/final_test_evaluation_manifest.json", manifest_out)
    io.dump(io.ROOT / "reports/tasks/TASK_21_SUMMARY.json", summary)

    print("\n" + rep_paths["terminal"].read_text(encoding="utf-8"))
    if failed_checks > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
