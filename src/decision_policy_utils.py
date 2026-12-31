"""TASK-20 decision-policy search, minority protection criteria, and registry helpers."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, f1_score, precision_recall_fscore_support

from utility_evaluation import CLASSES

M1_GRID = [1.0, 2.0, 4.0, 8.0, 16.0, 32.0]
M4_GRID = [0.5, 1.0, 1.5, 2.0, 3.0]
FOLDS = ["FOLD_1", "FOLD_2", "FOLD_3"]


def build_policy_grid() -> list[dict]:
    """Fixed 30-policy grid: Severity 1 in [1,2,4,8,16,32], Severity 4 in [0.5,1,1.5,2,3]."""
    grid = []
    idx = 0
    for m1 in M1_GRID:
        for m4 in M4_GRID:
            idx += 1
            is_id = (m1 == 1.0 and m4 == 1.0)
            grid.append(
                dict(
                    policy_order=idx,
                    policy_id="P_IDENTITY" if is_id else f"P{idx:02d}_m1_{int(m1)}_m4_{m4:g}",
                    m1=float(m1),
                    m2=1.0,
                    m3=1.0,
                    m4=float(m4),
                    multipliers=(float(m1), 1.0, 1.0, float(m4)),
                    is_identity=is_id,
                )
            )
    return grid


POLICY_GRID = build_policy_grid()


def apply_decision_policy(
    proba: np.ndarray,
    multipliers: Sequence[float],
    classes: Sequence[int] = CLASSES,
) -> np.ndarray:
    """Apply class-specific score multipliers without mutating original probabilities.

    Deterministic tie-breaking: np.argmax selects earliest class in [1, 2, 3, 4].
    """
    p = np.asarray(proba, dtype=np.float64)
    m = np.asarray(multipliers, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] != len(classes) or m.shape != (len(classes),):
        raise ValueError("Invalid probability or multiplier dimensions")
    adjusted = p * m[None, :]
    cls_arr = np.asarray(classes, dtype=np.int64)
    return cls_arr[np.argmax(adjusted, axis=1)]


def _binary_stats(y_true: np.ndarray, y_pred: np.ndarray, target_class: int) -> dict:
    yt = y_true == target_class
    yp = y_pred == target_class
    tp = int(np.sum(yt & yp))
    fp = int(np.sum((~yt) & yp))
    fn = int(np.sum(yt & (~yp)))
    tn = int(np.sum((~yt) & (~yp)))
    prec = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    rec = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    f1 = float(2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    return dict(tp=tp, fp=fp, fn=fn, tn=tn, precision=prec, recall=rec, f1=f1, fpr=fpr, pred_count=int(np.sum(yp)))


def evaluate_policy_on_oof(
    y_true: np.ndarray,
    proba: np.ndarray,
    fold_ids: np.ndarray,
    policy: dict,
    identity_ref: dict | None = None,
    folds: Sequence[str] = FOLDS,
) -> dict:
    """Evaluate one policy on OOF predictions and check all 7 Section-7 protection criteria."""
    y_t = np.asarray(y_true, dtype=np.int64)
    f_arr = np.asarray(fold_ids)
    y_p = apply_decision_policy(proba, policy["multipliers"], classes=CLASSES)

    fold_f1 = {}
    fold_bal = {}
    fold_s1_fpr = {}
    fold_s1_tp = {}
    fold_s1_fp = {}
    for fid in folds:
        m = f_arr == fid
        yt_f, yp_f = y_t[m], y_p[m]
        fold_f1[fid] = float(f1_score(yt_f, yp_f, labels=CLASSES, average="macro", zero_division=0))
        fold_bal[fid] = float(balanced_accuracy_score(yt_f, yp_f))
        s1_f = _binary_stats(yt_f, yp_f, 1)
        fold_s1_fpr[fid] = s1_f["fpr"]
        fold_s1_tp[fid] = s1_f["tp"]
        fold_s1_fp[fid] = s1_f["fp"]

    mean_fold_f1 = float(np.mean(list(fold_f1.values())))
    mean_fold_bal = float(np.mean(list(fold_bal.values())))
    pooled_f1 = float(f1_score(y_t, y_p, labels=CLASSES, average="macro", zero_division=0))
    pooled_bal = float(balanced_accuracy_score(y_t, y_p))

    s1 = _binary_stats(y_t, y_p, 1)
    s4 = _binary_stats(y_t, y_p, 4)
    pooled_sev1_prev = float(np.mean(y_t == 1))
    pred_counts = {c: int(np.sum(y_p == c)) for c in CLASSES}

    # Check 7 minority protection rules for non-identity policies
    reasons = []
    admissible = False
    if policy["is_identity"]:
        reasons = ["IDENTITY_BASELINE"]
        admissible = False
    elif identity_ref is not None:
        if not (mean_fold_f1 > identity_ref["mean_fold_macro_f1"]):
            reasons.append("R1_MEAN_FOLD_F1_NOT_IMPROVED")
        if pooled_f1 < identity_ref["pooled_oof_macro_f1"]:
            reasons.append("R2_POOLED_F1_BELOW_IDENTITY")
        if not (s1["f1"] > identity_ref["pooled_sev1_f1"]):
            reasons.append("R3_SEV1_F1_NOT_IMPROVED")
        if not (s1["tp"] > 0):
            reasons.append("R4_SEV1_TP_ZERO")
        if any(fold_s1_fpr[fid] > 0.01 for fid in folds):
            reasons.append("R5_FOLD_SEV1_FPR_EXCEEDS_0.01")
        if s1["precision"] < 2.0 * pooled_sev1_prev:
            reasons.append("R6_SEV1_PRECISION_BELOW_2X_PREVALENCE")
        if any((fold_f1[fid] - identity_ref["fold_macro_f1"][fid]) < -0.02 for fid in folds):
            reasons.append("R7_FOLD_F1_DROP_EXCEEDS_0.02")
        admissible = len(reasons) == 0

    return dict(
        policy_order=policy["policy_order"],
        policy_id=policy["policy_id"],
        m1=policy["m1"],
        m2=policy["m2"],
        m3=policy["m3"],
        m4=policy["m4"],
        is_identity=policy["is_identity"],
        fold_macro_f1=fold_f1,
        fold_sev1_fpr=fold_s1_fpr,
        fold_sev1_tp=fold_s1_tp,
        fold_sev1_fp=fold_s1_fp,
        mean_fold_macro_f1=round(mean_fold_f1, 6),
        mean_fold_balanced_accuracy=round(mean_fold_bal, 6),
        pooled_oof_macro_f1=round(pooled_f1, 6),
        pooled_oof_balanced_accuracy=round(pooled_bal, 6),
        pooled_sev1_precision=round(s1["precision"], 6),
        pooled_sev1_recall=round(s1["recall"], 6),
        pooled_sev1_f1=round(s1["f1"], 6),
        pooled_sev1_tp=s1["tp"],
        pooled_sev1_fp=s1["fp"],
        pooled_sev1_fn=s1["fn"],
        pooled_sev1_tn=s1["tn"],
        pooled_sev1_fpr=round(s1["fpr"], 6),
        max_fold_sev1_fpr=round(max(fold_s1_fpr.values()), 6),
        pooled_sev4_precision=round(s4["precision"], 6),
        pooled_sev4_recall=round(s4["recall"], 6),
        pooled_sev4_f1=round(s4["f1"], 6),
        pooled_sev4_tp=s4["tp"],
        pooled_sev4_fp=s4["fp"],
        pred_count_1=pred_counts[1],
        pred_count_2=pred_counts[2],
        pred_count_3=pred_counts[3],
        pred_count_4=pred_counts[4],
        admissible_non_identity=bool(admissible),
        rejection_reasons="NONE" if admissible else ";".join(reasons),
    )


def search_policies_for_model(
    y_true: np.ndarray,
    proba: np.ndarray,
    fold_ids: np.ndarray,
    folds: Sequence[str] = FOLDS,
) -> tuple[list[dict], dict, dict]:
    """Evaluate all 30 fixed policies and select the best admissible one (or identity fallback)."""
    id_policy = next(p for p in POLICY_GRID if p["is_identity"])
    id_res = evaluate_policy_on_oof(y_true, proba, fold_ids, id_policy, identity_ref=None, folds=folds)

    all_rows = []
    for p in POLICY_GRID:
        if p["is_identity"]:
            all_rows.append(id_res)
        else:
            all_rows.append(evaluate_policy_on_oof(y_true, proba, fold_ids, p, identity_ref=id_res, folds=folds))

    admissible_list = [r for r in all_rows if r["admissible_non_identity"]]
    if admissible_list:
        admissible_list.sort(
            key=lambda r: (
                -r["mean_fold_macro_f1"],
                -r["pooled_oof_macro_f1"],
                -r["pooled_sev1_f1"],
                r["pooled_sev1_fp"],
                r["policy_order"],
            )
        )
        selected = dict(admissible_list[0])
        selected["selection_status"] = "ADMISSIBLE_POLICY_SELECTED"
    else:
        selected = dict(id_res)
        selected["selection_status"] = "NO_ACCEPTABLE_POLICY_GAIN"

    return all_rows, id_res, selected


def chronological_transfer_sensitivity(
    y_true: np.ndarray,
    proba: np.ndarray,
    fold_ids: np.ndarray,
) -> dict:
    """Exploratory sensitivity: select policy on FOLD_1+2 ONLY (Sev1 support=7), evaluate on FOLD_3."""
    f_arr = np.asarray(fold_ids)
    m_12 = np.isin(f_arr, ["FOLD_1", "FOLD_2"])
    m_3 = f_arr == "FOLD_3"

    _, id_12, sel_12 = search_policies_for_model(
        y_true[m_12], proba[m_12], f_arr[m_12], folds=["FOLD_1", "FOLD_2"]
    )
    mult = (sel_12["m1"], sel_12["m2"], sel_12["m3"], sel_12["m4"])

    # Evaluate identity vs transferred policy on FOLD_3
    y3 = np.asarray(y_true[m_3], dtype=np.int64)
    p3 = proba[m_3]
    pred_id3 = apply_decision_policy(p3, (1.0, 1.0, 1.0, 1.0))
    pred_tr3 = apply_decision_policy(p3, mult)
    f1_id3 = float(f1_score(y3, pred_id3, labels=CLASSES, average="macro", zero_division=0))
    f1_tr3 = float(f1_score(y3, pred_tr3, labels=CLASSES, average="macro", zero_division=0))
    s1_id3 = _binary_stats(y3, pred_id3, 1)
    s1_tr3 = _binary_stats(y3, pred_tr3, 1)

    return dict(
        f12_sev1_support=int(np.sum(y_true[m_12] == 1)),
        f3_sev1_support=int(np.sum(y3 == 1)),
        f12_selection_status=sel_12["selection_status"],
        f12_selected_policy=sel_12["policy_id"],
        f12_selected_multipliers=str(mult),
        f3_identity_macro_f1=round(f1_id3, 6),
        f3_transferred_macro_f1=round(f1_tr3, 6),
        f3_delta_macro_f1=round(f1_tr3 - f1_id3, 6),
        f3_identity_sev1_f1=round(s1_id3["f1"], 6),
        f3_transferred_sev1_f1=round(s1_tr3["f1"], 6),
        f3_transferred_sev1_tp=s1_tr3["tp"],
        f3_transferred_sev1_fp=s1_tr3["fp"],
        f3_transferred_sev1_fpr=round(s1_tr3["fpr"], 6),
        support_flag="LOW_SUPPORT_F12_SEV1_7",
    )


def compute_label_transitions(y_before: np.ndarray, y_after: np.ndarray) -> dict[str, int]:
    yb = np.asarray(y_before, dtype=np.int64)
    ya = np.asarray(y_after, dtype=np.int64)
    out = {}
    for c1 in CLASSES:
        for c2 in CLASSES:
            cnt = int(np.sum((yb == c1) & (ya == c2)))
            if cnt > 0 and c1 != c2:
                out[f"{c1}->{c2}"] = cnt
    out["total_changed"] = int(np.sum(yb != ya))
    return out
