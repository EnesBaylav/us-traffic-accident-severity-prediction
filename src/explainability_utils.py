"""Reusable frozen-lineage explainability, grouped permutation, TreeSHAP, TabNet mask, and audit utilities for TASK-23."""

from __future__ import annotations

import contextlib
import hashlib
import os
import sys
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import pandas as pd
from scipy.sparse import csc_matrix, csr_matrix, hstack as sp_hstack
from scipy.stats import kendalltau, spearmanr
from sklearn.metrics import balanced_accuracy_score, f1_score

CLASSES = [1, 2, 3, 4]
CYCLICAL_TO_SEMANTIC = {
    "Hour_Sin": "Hour",
    "Hour_Cos": "Hour",
    "DayOfWeek_Sin": "DayOfWeek",
    "DayOfWeek_Cos": "DayOfWeek",
    "Month_Sin": "Month",
    "Month_Cos": "Month",
}
GEO_FEATURES = {"Start_Lat", "Start_Lng", "State", "Timezone"}
WEATHER_FEATURES = {
    "Temperature(F)",
    "Wind_Chill(F)",
    "Humidity(%)",
    "Pressure(in)",
    "Visibility(mi)",
    "Wind_Direction",
    "Wind_Speed(mph)",
    "Precipitation(in)",
    "Weather_Condition",
}
ROAD_FEATURES = {
    "Amenity",
    "Bump",
    "Crossing",
    "Give_Way",
    "Junction",
    "No_Exit",
    "Railway",
    "Roundabout",
    "Station",
    "Stop",
    "Traffic_Calming",
    "Traffic_Signal",
}
TEMPORAL_FEATURES = {"Hour_Sin", "Hour_Cos", "DayOfWeek_Sin", "DayOfWeek_Cos", "Month_Sin", "Month_Cos"}
DAYLIGHT_FEATURES = {"Sunrise_Sunset", "Civil_Twilight", "Nautical_Twilight", "Astronomical_Twilight"}

_TASK23_BLOCKED_TOKENS = (
    "us_accidents_march23.csv",
    "audit_v1.duckdb",
    "academic_truth",
    "reconstruction_truth",
    "injection_truth",
    "missingness_truth",
    "test_raw.parquet",
)


def task23_hook(event: str, args) -> None:
    """Strict TASK-23 guard: blocks raw CSV, full DuckDB, truth, TEST raw partition, and writes to locked prior artifacts."""
    if event not in ("open", "os.remove", "os.rename", "shutil.rmtree"):
        return
    raw_path = args[0] if args else ""
    if not isinstance(raw_path, (str, bytes, os.PathLike)):
        return
    p_str = os.fsdecode(raw_path).replace("\\", "/").lower()
    for tok in _TASK23_BLOCKED_TOKENS:
        if tok in p_str:
            raise PermissionError(f"TASK-23 audit guard blocked forbidden file access: {raw_path}")
    if event == "open" and len(args) >= 2:
        mode = str(args[1])
        if any(m in mode for m in ("w", "a", "x", "+")):
            protected = (
                "data/interim/working_dataset/",
                "data/interim/prepared/",
                "data/interim/final_evaluation/",
                "data/interim/models/",
                "configs/final_test_candidate_registry.json",
                "configs/final_test_evaluation_manifest.json",
                "configs/error_analysis_manifest.json",
                "configs/working_dataset_manifest.json",
                "reports/tasks/task_21_",
                "reports/tasks/task_22_",
            )
            for prot in protected:
                if prot in p_str:
                    raise PermissionError(f"TASK-23 audit guard blocked write to locked artifact: {raw_path}")


@contextlib.contextmanager
def task23_guard():
    if not getattr(sys, "_task23_hook_installed", False):
        sys.addaudithook(task23_hook)
        sys._task23_hook_installed = True
    yield


def build_frozen_feature_lineage(rep) -> dict:
    """Derive exact encoded->original (35 or 26) and encoded->semantic (32 or 23) column indices directly from frozen representation_."""
    sparse_cols = list(rep.sparse_order_)
    tabnet_cols = list(rep.tabnet_order_)
    orig_to_sparse_idx: dict[str, list[int]] = {}
    cursor = 0
    for c in rep.categorical_:
        k = len(rep.maps_[c])
        orig_to_sparse_idx[c] = list(range(cursor, cursor + k))
        cursor += k
    for c in rep.boolean_:
        orig_to_sparse_idx[c] = [cursor]
        cursor += 1
    for c in rep.numeric_:
        orig_to_sparse_idx[c] = [cursor]
        cursor += 1
    for c in ["Hour_Sin", "Hour_Cos", "DayOfWeek_Sin", "DayOfWeek_Cos", "Month_Sin", "Month_Cos"]:
        if cursor < len(sparse_cols) and sparse_cols[cursor] == c:
            orig_to_sparse_idx[c] = [cursor]
            cursor += 1
    if cursor != len(sparse_cols):
        raise ValueError(f"Frozen lineage mismatch: mapped {cursor} vs sparse_order_ {len(sparse_cols)}")
    if set(orig_to_sparse_idx.keys()) != set(tabnet_cols):
        raise ValueError("Frozen lineage original feature set does not match tabnet_order_")

    orig_to_tabnet_idx = {c: [i] for i, c in enumerate(tabnet_cols)}

    # Semantic groups (32 for primary, 23 for no-weather): merge Sin/Cos pairs
    sem_order: list[str] = []
    sem_to_sparse_idx: dict[str, list[int]] = {}
    sem_to_tabnet_idx: dict[str, list[int]] = {}
    for c in tabnet_cols:
        sg = CYCLICAL_TO_SEMANTIC.get(c, c)
        if sg not in sem_to_sparse_idx:
            sem_order.append(sg)
            sem_to_sparse_idx[sg] = []
            sem_to_tabnet_idx[sg] = []
        sem_to_sparse_idx[sg].extend(orig_to_sparse_idx[c])
        sem_to_tabnet_idx[sg].extend(orig_to_tabnet_idx[c])

    # Bundles (Geography, Weather, Road, Temporal, Daylight)
    bundle_defs = [
        ("Geography", GEO_FEATURES),
        ("Weather", WEATHER_FEATURES),
        ("Road_Attributes", ROAD_FEATURES),
        ("Temporal", TEMPORAL_FEATURES),
        ("Daylight", DAYLIGHT_FEATURES),
    ]
    bundle_to_sparse_idx: dict[str, list[int]] = {}
    bundle_to_tabnet_idx: dict[str, list[int]] = {}
    for bname, fset in bundle_defs:
        sp_idx = []
        tb_idx = []
        for c in tabnet_cols:
            if c in fset:
                sp_idx.extend(orig_to_sparse_idx[c])
                tb_idx.extend(orig_to_tabnet_idx[c])
        if sp_idx:
            bundle_to_sparse_idx[bname] = sp_idx
            bundle_to_tabnet_idx[bname] = tb_idx

    return dict(
        sparse_order=sparse_cols,
        tabnet_order=tabnet_cols,
        semantic_order=sem_order,
        orig_to_sparse_idx=orig_to_sparse_idx,
        orig_to_tabnet_idx=orig_to_tabnet_idx,
        sem_to_sparse_idx=sem_to_sparse_idx,
        sem_to_tabnet_idx=sem_to_tabnet_idx,
        bundle_to_sparse_idx=bundle_to_sparse_idx,
        bundle_to_tabnet_idx=bundle_to_tabnet_idx,
    )


def aggregate_encoded_vector(vec: np.ndarray, group_to_idx: dict[str, list[int]], mode: str = "sum") -> dict[str, float]:
    """Aggregate an encoded feature-level importance vector to original/semantic features."""
    v = np.asarray(vec, dtype=np.float64)
    out = {}
    for g, idxs in group_to_idx.items():
        vals = v[idxs]
        if mode == "sum":
            out[g] = float(np.sum(vals))
        elif mode == "mean":
            out[g] = float(np.mean(vals))
        elif mode == "max":
            out[g] = float(np.max(vals))
        elif mode == "l2":
            out[g] = float(np.linalg.norm(vals))
        else:
            raise ValueError(f"Unknown aggregation mode: {mode}")
    return out


def compute_tabnet_mask_diagnostics(m_explain: np.ndarray, masks_dict: dict[int, np.ndarray], feature_names: Sequence[str]) -> dict:
    """Validate and summarize TabNet M_explain and per-step sparsemax masks."""
    n_rows, n_feats = m_explain.shape
    if n_feats != len(feature_names):
        raise ValueError(f"TabNet mask column count {n_feats} != {len(feature_names)}")
    step_summaries = []
    for step_idx in sorted(masks_dict.keys()):
        mk = np.asarray(masks_dict[step_idx], dtype=np.float64)
        if mk.shape != (n_rows, n_feats):
            raise ValueError(f"Step {step_idx} mask shape {mk.shape} != {(n_rows, n_feats)}")
        nonfinite = int(np.sum(~np.isfinite(mk)))
        neg = int(np.sum(mk < -1e-9))
        sparsity = float(np.mean(mk <= 1e-12))
        active_per_row = np.sum(mk > 1e-12, axis=1)
        row_sums = np.sum(mk, axis=1)
        zero_sum_rows = int(np.sum(row_sums <= 1e-12))
        feat_means = np.mean(mk, axis=0)
        top_idx = np.argsort(-feat_means)[:5]
        step_summaries.append(
            dict(
                step=int(step_idx),
                n_rows=int(n_rows),
                n_features=int(n_feats),
                nonfinite_count=nonfinite,
                negative_count=neg,
                sparsity_fraction=round(sparsity, 6),
                mean_active_features=round(float(np.mean(active_per_row)), 4),
                std_active_features=round(float(np.std(active_per_row, ddof=1)), 4),
                row_sum_mean=round(float(np.mean(row_sums)), 6),
                row_sum_min=round(float(np.min(row_sums)), 6),
                row_sum_max=round(float(np.max(row_sums)), 6),
                zero_sum_rows=zero_sum_rows,
                top5_features=[f"{feature_names[i]}({feat_means[i]:.3f})" for i in top_idx],
                feature_means=feat_means,
            )
        )
    row_sums_m = np.sum(m_explain, axis=1)
    m_norm = np.divide(m_explain, row_sums_m[:, None], out=np.zeros_like(m_explain), where=row_sums_m[:, None] > 1e-12)
    return dict(
        n_rows=int(n_rows),
        n_features=int(n_feats),
        n_steps=len(step_summaries),
        m_explain_nonfinite=int(np.sum(~np.isfinite(m_explain))),
        m_explain_negative=int(np.sum(m_explain < -1e-9)),
        m_explain_sparsity=round(float(np.mean(m_explain <= 1e-12)), 6),
        m_explain_zero_sum_rows=int(np.sum(row_sums_m <= 1e-12)),
        m_explain_norm_feature_means=np.mean(m_norm, axis=0),
        steps=step_summaries,
    )


def compute_grouped_permutation_importance(
    x_data,
    y_true: np.ndarray,
    predict_fn: Callable,
    group_to_idx: dict[str, list[int]],
    shared_perms: list[np.ndarray],
) -> tuple[dict, list[dict]]:
    """Compute grouped permutation importance (Macro F1 & Balanced Accuracy drop) using shared row permutations.

    Works efficiently on both sparse CSR matrices (via CSC column swaps) and dense TabNet arrays.
    Negative drops are preserved as-is (never clipped to zero).
    """
    yt = np.asarray(y_true, dtype=np.int64)
    base_pred = np.asarray(predict_fn(x_data), dtype=np.int64)
    base_mf1 = float(f1_score(yt, base_pred, labels=CLASSES, average="macro", zero_division=0))
    base_bal = float(balanced_accuracy_score(yt, base_pred))
    baseline = dict(macro_f1=round(base_mf1, 6), balanced_accuracy=round(base_bal, 6))

    is_sparse = hasattr(x_data, "tocsc")
    x_csc = x_data.tocsc() if is_sparse else None
    n_cols = x_data.shape[1]
    rows = []

    for gname, idxs in group_to_idx.items():
        idxs_set = set(idxs)
        keep_idxs = [j for j in range(n_cols) if j not in idxs_set]
        # Build inverse column permutation so original column order is restored in O(nnz) via hstack
        stacked_order = keep_idxs + list(idxs)
        inv_col_perm = np.argsort(stacked_order)
        x_keep = x_csc[:, keep_idxs] if is_sparse else None
        x_blk = x_csc[:, idxs].tocsr() if is_sparse else None

        mf1_drops = []
        bal_drops = []
        for rep_i, perm in enumerate(shared_perms):
            if is_sparse:
                sub = x_blk[perm, :].tocsc()
                x_p = sp_hstack([x_keep, sub], format="csc")[:, inv_col_perm].tocsr()
                yp = np.asarray(predict_fn(x_p), dtype=np.int64)
            else:
                x_p = x_data.copy()
                x_p[:, idxs] = x_data[perm][:, idxs]
                yp = np.asarray(predict_fn(x_p), dtype=np.int64)
            mf1_p = float(f1_score(yt, yp, labels=CLASSES, average="macro", zero_division=0))
            bal_p = float(balanced_accuracy_score(yt, yp))
            mf1_drops.append(base_mf1 - mf1_p)
            bal_drops.append(base_bal - bal_p)

        rows.append(
            dict(
                group=gname,
                n_columns=len(idxs),
                baseline_macro_f1=round(base_mf1, 6),
                macro_f1_drop_mean=round(float(np.mean(mf1_drops)), 6),
                macro_f1_drop_std=round(float(np.std(mf1_drops, ddof=1)), 6) if len(mf1_drops) > 1 else 0.0,
                macro_f1_drop_min=round(float(np.min(mf1_drops)), 6),
                macro_f1_drop_max=round(float(np.max(mf1_drops)), 6),
                bal_acc_drop_mean=round(float(np.mean(bal_drops)), 6),
                bal_acc_drop_std=round(float(np.std(bal_drops, ddof=1)), 6) if len(bal_drops) > 1 else 0.0,
                repeat_drops=[round(float(v), 6) for v in mf1_drops],
            )
        )
    return baseline, rows


def compute_lightgbm_treeshap(
    clf,
    x_csr: csr_matrix,
    orig_to_sparse_idx: dict[str, list[int]],
    sem_to_sparse_idx: dict[str, list[int]],
) -> dict:
    """Compute native LightGBM TreeSHAP (pred_contrib=True) with exact additivity check and signed-first grouping."""
    raw_scores = np.asarray(clf.predict(x_csr, raw_score=True), dtype=np.float64)  # (N, 4)
    contrib_raw = clf.predict(x_csr, pred_contrib=True)
    if isinstance(contrib_raw, list):
        contrib = np.stack([c.toarray() if hasattr(c, "toarray") else np.asarray(c) for c in contrib_raw], axis=1)
    else:
        arr = np.asarray(contrib_raw, dtype=np.float64)
        n_f = x_csr.shape[1]
        contrib = arr.reshape(x_csr.shape[0], len(CLASSES), n_f + 1)

    feat_contrib = contrib[:, :, :-1]  # (N, 4, 182)
    base_values = contrib[:, :, -1]    # (N, 4)
    reconstructed = base_values + np.sum(feat_contrib, axis=2)
    max_dev = float(np.max(np.abs(reconstructed - raw_scores)))
    mean_dev = float(np.mean(np.abs(reconstructed - raw_scores)))

    # Signed-first grouping: sum signed contributions within each original/semantic feature per record & class, THEN mean(|.|)
    def _group_shap(gmap: dict[str, list[int]]) -> dict[str, dict]:
        res = {}
        for g, idxs in gmap.items():
            signed_g = np.sum(feat_contrib[:, :, idxs], axis=2)  # (N, 4)
            mean_abs_by_cls = np.mean(np.abs(signed_g), axis=0)  # (4,)
            mean_signed_by_cls = np.mean(signed_g, axis=0)       # (4,)
            res[g] = dict(
                macro_mean_abs_shap=round(float(np.mean(mean_abs_by_cls)), 6),
                per_class_mean_abs={CLASSES[k]: round(float(mean_abs_by_cls[k]), 6) for k in range(4)},
                per_class_mean_signed={CLASSES[k]: round(float(mean_signed_by_cls[k]), 6) for k in range(4)},
            )
        return res

    return dict(
        n_rows=int(x_csr.shape[0]),
        n_encoded_features=int(x_csr.shape[1]),
        additivity_max_abs_dev=max_dev,
        additivity_mean_abs_dev=mean_dev,
        additivity_passed=(max_dev < 1e-4),
        base_values_mean={CLASSES[k]: round(float(np.mean(base_values[:, k])), 6) for k in range(4)},
        orig_grouped=_group_shap(orig_to_sparse_idx),
        semantic_grouped=_group_shap(sem_to_sparse_idx),
        raw_feat_contrib=feat_contrib,
        raw_base_values=base_values,
    )


def compare_feature_rankings(scores_a: dict[str, float], scores_b: dict[str, float]) -> dict:
    """Compare two importance dicts over common features via Top-5/10 overlap, Spearman rho, and Kendall tau."""
    common = sorted(set(scores_a.keys()).intersection(set(scores_b.keys())))
    if len(common) < 2:
        return dict(n_common=len(common), top5_overlap=0, top10_overlap=0, spearman_rho="NOT_ESTIMABLE", kendall_tau="NOT_ESTIMABLE")
    va = np.array([scores_a[k] for k in common], dtype=np.float64)
    vb = np.array([scores_b[k] for k in common], dtype=np.float64)
    top5_a = set(sorted(common, key=lambda k: (-scores_a[k], k))[:5])
    top5_b = set(sorted(common, key=lambda k: (-scores_b[k], k))[:5])
    top10_a = set(sorted(common, key=lambda k: (-scores_a[k], k))[:10])
    top10_b = set(sorted(common, key=lambda k: (-scores_b[k], k))[:10])

    if np.std(va) == 0.0 or np.std(vb) == 0.0:
        rho, tau = "NOT_ESTIMABLE_CONSTANT", "NOT_ESTIMABLE_CONSTANT"
    else:
        rho_val = float(spearmanr(va, vb).statistic)
        tau_val = float(kendalltau(va, vb).statistic)
        rho = round(rho_val, 6) if np.isfinite(rho_val) else "NOT_ESTIMABLE"
        tau = round(tau_val, 6) if np.isfinite(tau_val) else "NOT_ESTIMABLE"

    return dict(
        n_common=len(common),
        top5_overlap=len(top5_a & top5_b),
        top10_overlap=len(top10_a & top10_b),
        shared_top10=sorted(top10_a & top10_b),
        spearman_rho=rho,
        kendall_tau=tau,
    )
