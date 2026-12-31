"""Reusable post-evaluation error analysis, drift, calibration, agreement, and guard utilities for TASK-22."""

from __future__ import annotations

import contextlib
import hashlib
import os
import sys
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon
from scipy.stats import ks_2samp, wasserstein_distance
from sklearn.metrics import (
    average_precision_score,
    cohen_kappa_score,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
)

CLASSES = [1, 2, 3, 4]
FIXED_CONFIDENCE_BINS = [0.25, 0.40, 0.60, 0.80, 0.90, 1.00]
WEATHER_COLS = [
    "Temperature(F)",
    "Wind_Chill(F)",
    "Humidity(%)",
    "Pressure(in)",
    "Visibility(mi)",
    "Wind_Direction",
    "Wind_Speed(mph)",
    "Precipitation(in)",
    "Weather_Condition",
]
NUMERIC_DRIFT_COLS = [
    "Start_Lat",
    "Start_Lng",
    "Temperature(F)",
    "Wind_Chill(F)",
    "Humidity(%)",
    "Pressure(in)",
    "Visibility(mi)",
    "Wind_Speed(mph)",
    "Precipitation(in)",
]
CATEGORICAL_DRIFT_COLS = [
    "State",
    "Timezone",
    "Hour",
    "Month",
    "Traffic_Signal",
    "Crossing",
    "Junction",
    "Sunrise_Sunset",
    "Wind_Direction",
    "Weather_Condition",
]

_TASK22_BLOCKED_TOKENS = (
    "us_accidents_march23.csv",
    "audit_v1.duckdb",
    "academic_truth",
    "reconstruction_truth",
    "injection_truth",
    "missingness_truth",
)


def task22_hook(event: str, args) -> None:
    """Strict read-only post-evaluation audit hook for TASK-22."""
    if event not in ("open", "os.remove", "os.rename", "shutil.rmtree"):
        return
    raw_path = args[0] if args else ""
    if not isinstance(raw_path, (str, bytes, os.PathLike)):
        return
    p_str = os.fsdecode(raw_path).replace("\\", "/").lower()
    for tok in _TASK22_BLOCKED_TOKENS:
        if tok in p_str:
            raise PermissionError(f"TASK-22 audit guard blocked forbidden file access: {raw_path}")
    # Prevent any modification to locked prior artifacts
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
                "configs/working_dataset_manifest.json",
                "reports/tasks/task_21_",
            )
            for prot in protected:
                if prot in p_str:
                    raise PermissionError(f"TASK-22 audit guard blocked write to locked artifact: {raw_path}")


@contextlib.contextmanager
def task22_guard():
    """Install the TASK-22 audit hook (idempotent if already installed)."""
    if not getattr(sys, "_task22_hook_installed", False):
        sys.addaudithook(task22_hook)
        sys._task22_hook_installed = True
    yield


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def label_tvd_jsd(counts_a: Sequence[float], counts_b: Sequence[float]) -> tuple[float, float]:
    """Compute Total Variation Distance and base-2 Jensen-Shannon Distance between two count vectors."""
    a = np.asarray(counts_a, dtype=np.float64)
    b = np.asarray(counts_b, dtype=np.float64)
    sa, sb = float(a.sum()), float(b.sum())
    if sa <= 0.0 or sb <= 0.0:
        return float("nan"), float("nan")
    pa = a / sa
    pb = b / sb
    tvd = float(0.5 * np.sum(np.abs(pa - pb)))
    jsd = float(jensenshannon(pa, pb, base=2.0))
    return round(tvd, 6), round(jsd, 6)


def compute_group_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    classes: Sequence[int] = CLASSES,
) -> dict:
    """Compute group-level error & F1 metrics explicitly separating fixed-4-class vs present-class Macro F1 and absent classes."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    n = int(len(yt))
    if n == 0:
        return dict(
            support=0,
            correct_count=0,
            error_count=0,
            accuracy="NOT_ESTIMABLE",
            error_rate="NOT_ESTIMABLE",
            fixed_4class_macro_f1="NOT_ESTIMABLE",
            present_class_macro_f1="NOT_ESTIMABLE",
            balanced_accuracy_present="NOT_ESTIMABLE",
            present_classes=[],
            absent_classes=list(classes),
            support_flag="EMPTY",
        )

    correct = int(np.sum(yt == yp))
    acc = correct / n
    err = 1.0 - acc
    present = [int(c) for c in classes if int(np.sum(yt == c)) > 0]
    absent = [int(c) for c in classes if c not in present]

    f1_4 = float(f1_score(yt, yp, labels=list(classes), average="macro", zero_division=0))
    f1_present = float(f1_score(yt, yp, labels=present, average="macro", zero_division=0)) if present else float("nan")

    per_class = {}
    recalls_present = []
    min_present_support = n
    for c in classes:
        sup = int(np.sum(yt == c))
        pred_c = int(np.sum(yp == c))
        tp = int(np.sum((yt == c) & (yp == c)))
        fp = int(np.sum((yt != c) & (yp == c)))
        fn = int(np.sum((yt == c) & (yp != c)))
        if sup > 0:
            rec = tp / sup
            recalls_present.append(rec)
            min_present_support = min(min_present_support, sup)
            prec = (tp / pred_c) if pred_c > 0 else 0.0
            f1_c = (2.0 * tp / (2.0 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0
            per_class[c] = dict(
                support=sup,
                predicted=pred_c,
                tp=tp,
                fp=fp,
                fn=fn,
                precision=round(prec, 6),
                recall=round(rec, 6),
                f1=round(f1_c, 6),
            )
        else:
            per_class[c] = dict(
                support=0,
                predicted=pred_c,
                tp=0,
                fp=fp,
                fn=0,
                precision="NOT_ESTIMABLE" if pred_c == 0 else 0.0,
                recall="NOT_ESTIMABLE",
                f1="NOT_ESTIMABLE",
            )

    bal_acc = float(np.mean(recalls_present)) if recalls_present else float("nan")
    flags = []
    if n < 100:
        flags.append("LOW_SUPPORT")
    if absent or min_present_support < 20:
        flags.append("LOW_CLASS_SUPPORT")
    if absent:
        flags.append("ABSENT_CLASS_" + "_".join(str(c) for c in absent))

    return dict(
        support=n,
        correct_count=correct,
        error_count=n - correct,
        accuracy=round(acc, 6),
        error_rate=round(err, 6),
        fixed_4class_macro_f1=round(f1_4, 6),
        present_class_macro_f1=round(f1_present, 6) if np.isfinite(f1_present) else "NOT_ESTIMABLE",
        balanced_accuracy_present=round(bal_acc, 6) if np.isfinite(bal_acc) else "NOT_ESTIMABLE",
        present_classes=present,
        absent_classes=absent,
        support_flag=";".join(flags) if flags else "OK",
        per_class=per_class,
    )


def compute_covariate_drift_numeric(
    train_vals: np.ndarray,
    other_vals: np.ndarray,
    train_std: float | None = None,
) -> dict:
    """Compute KS, raw Wasserstein, and TRAIN-std normalized Wasserstein on observed finite values."""
    a = np.asarray(train_vals, dtype=np.float64)
    b = np.asarray(other_vals, dtype=np.float64)
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    if len(a) == 0 or len(b) == 0:
        return dict(
            n_train=int(len(a)),
            n_other=int(len(b)),
            ks_stat="NOT_ESTIMABLE",
            wasserstein="NOT_ESTIMABLE",
            norm_wasserstein="NOT_ESTIMABLE",
            train_mean="NOT_ESTIMABLE",
            other_mean="NOT_ESTIMABLE",
            train_median="NOT_ESTIMABLE",
            other_median="NOT_ESTIMABLE",
        )
    ks = float(ks_2samp(a, b).statistic)
    wd = float(wasserstein_distance(a, b))
    denom = float(np.std(a, ddof=1)) if train_std is None else float(train_std)
    nwd = round(wd / denom, 6) if (np.isfinite(denom) and denom > 0.0) else "NOT_ESTIMABLE"
    return dict(
        n_train=int(len(a)),
        n_other=int(len(b)),
        ks_stat=round(ks, 6),
        wasserstein=round(wd, 6),
        norm_wasserstein=nwd,
        train_mean=round(float(np.mean(a)), 6),
        other_mean=round(float(np.mean(b)), 6),
        train_median=round(float(np.median(a)), 6),
        other_median=round(float(np.median(b)), 6),
    )


def compute_covariate_drift_categorical(train_series: pd.Series, other_series: pd.Series) -> dict:
    """Compute TVD, JSD (base-2), unique counts, and unseen categories in other relative to train."""
    a = train_series.dropna().astype(str)
    b = other_series.dropna().astype(str)
    if len(a) == 0 or len(b) == 0:
        return dict(
            n_train=int(len(a)),
            n_other=int(len(b)),
            tvd="NOT_ESTIMABLE",
            jsd="NOT_ESTIMABLE",
            train_unique=int(a.nunique()),
            other_unique=int(b.nunique()),
            unseen_category_count=0,
            unseen_row_count=0,
            top_shift_category="NONE",
            top_shift_pp=0.0,
        )
    vc_a = a.value_counts()
    vc_b = b.value_counts()
    cats = sorted(set(vc_a.index).union(set(vc_b.index)))
    pa = np.array([vc_a.get(c, 0) / len(a) for c in cats], dtype=np.float64)
    pb = np.array([vc_b.get(c, 0) / len(b) for c in cats], dtype=np.float64)
    tvd = float(0.5 * np.sum(np.abs(pa - pb)))
    jsd = float(jensenshannon(pa, pb, base=2.0))
    unseen_cats = set(vc_b.index) - set(vc_a.index)
    unseen_rows = int(sum(vc_b.get(c, 0) for c in unseen_cats))
    diffs = pb - pa
    idx_max = int(np.argmax(np.abs(diffs)))
    return dict(
        n_train=int(len(a)),
        n_other=int(len(b)),
        tvd=round(tvd, 6),
        jsd=round(jsd, 6),
        train_unique=int(len(vc_a)),
        other_unique=int(len(vc_b)),
        unseen_category_count=int(len(unseen_cats)),
        unseen_row_count=unseen_rows,
        top_shift_category=str(cats[idx_max]),
        top_shift_pp=round(float(diffs[idx_max] * 100.0), 4),
    )


def compute_confidence_and_calibration(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    probs: np.ndarray,
    bins: Sequence[float] = FIXED_CONFIDENCE_BINS,
) -> dict:
    """Compute confidence diagnostics and fixed-bin reliability / ECE (uncalibrated diagnostic only)."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    p = np.asarray(probs, dtype=np.float64)
    # Normalize tiny float32 drift (e.g. TabNet sum=1.0000001) for clean entropy/confidence without altering argmax
    row_sums = p.sum(axis=1, keepdims=True)
    p_norm = np.divide(p, row_sums, out=np.full_like(p, 0.25), where=row_sums > 0)

    n = len(yt)
    correct = yt == yp
    sorted_p = np.sort(p_norm, axis=1)
    max_p = sorted_p[:, -1]
    margin = sorted_p[:, -1] - sorted_p[:, -2]
    p_clip = np.clip(p_norm, 1e-12, 1.0)
    entropy = -np.sum(p_clip * np.log(p_clip), axis=1)
    true_p = p_norm[np.arange(n), yt - 1]
    pred_p = p_norm[np.arange(n), yp - 1]

    def _stats(mask: np.ndarray) -> dict:
        cnt = int(mask.sum())
        if cnt == 0:
            return dict(count=0, mean_max_prob=np.nan, median_max_prob=np.nan, mean_margin=np.nan, mean_entropy=np.nan, mean_true_prob=np.nan, mean_pred_prob=np.nan)
        return dict(
            count=cnt,
            mean_max_prob=round(float(np.mean(max_p[mask])), 6),
            median_max_prob=round(float(np.median(max_p[mask])), 6),
            mean_margin=round(float(np.mean(margin[mask])), 6),
            mean_entropy=round(float(np.mean(entropy[mask])), 6),
            mean_true_prob=round(float(np.mean(true_p[mask])), 6),
            mean_pred_prob=round(float(np.mean(pred_p[mask])), 6),
        )

    edges = list(bins)
    bin_rows = []
    ece = 0.0
    for i in range(len(edges) - 1):
        lo, hi = edges[i], edges[i + 1]
        if i == 0:
            m = (max_p >= lo - 1e-9) & (max_p <= hi)
        else:
            m = (max_p > lo) & (max_p <= hi + (1e-9 if i == len(edges) - 2 else 0.0))
        cnt = int(m.sum())
        if cnt > 0:
            mc = float(np.mean(max_p[m]))
            ea = float(np.mean(correct[m]))
            gap = abs(mc - ea)
            ece += (cnt / n) * gap
            bin_rows.append(
                dict(
                    bin_label=f"[{lo:.2f}, {hi:.2f}]" if i == 0 else f"({lo:.2f}, {hi:.2f}]",
                    bin_low=lo,
                    bin_high=hi,
                    support=cnt,
                    mean_confidence=round(mc, 6),
                    empirical_accuracy=round(ea, 6),
                    error_rate=round(1.0 - ea, 6),
                    abs_gap=round(gap, 6),
                )
            )
        else:
            bin_rows.append(
                dict(
                    bin_label=f"[{lo:.2f}, {hi:.2f}]" if i == 0 else f"({lo:.2f}, {hi:.2f}]",
                    bin_low=lo,
                    bin_high=hi,
                    support=0,
                    mean_confidence="NOT_ESTIMABLE",
                    empirical_accuracy="NOT_ESTIMABLE",
                    error_rate="NOT_ESTIMABLE",
                    abs_gap="NOT_ESTIMABLE",
                )
            )

    high_conf_mask = max_p >= 0.80
    high_conf_err_rate = round(float(np.mean(~correct[high_conf_mask])), 6) if int(high_conf_mask.sum()) > 0 else "NOT_ESTIMABLE"

    return dict(
        correct_stats=_stats(correct),
        incorrect_stats=_stats(~correct),
        ece_fixed_bins=round(float(ece), 6),
        bin_definition=str(edges),
        high_conf_080_support=int(high_conf_mask.sum()),
        high_conf_080_error_rate=high_conf_err_rate,
        bins=bin_rows,
        per_row=dict(max_prob=max_p, margin=margin, entropy=entropy, true_prob=true_p, pred_prob=pred_p),
    )


def compute_perceptron_margin_summary(y_true: np.ndarray, y_pred: np.ndarray, scores: np.ndarray) -> dict:
    """Separate raw decision-score margin diagnostics for Perceptron (never treated as probabilities)."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    correct = yt == yp
    sorted_s = np.sort(s, axis=1)
    top1 = sorted_s[:, -1]
    margin = sorted_s[:, -1] - sorted_s[:, -2]

    def _s(m):
        if int(m.sum()) == 0:
            return dict(count=0, mean_top1_score=np.nan, median_margin=np.nan, mean_margin=np.nan)
        return dict(
            count=int(m.sum()),
            mean_top1_score=round(float(np.mean(top1[m])), 6),
            median_margin=round(float(np.median(margin[m])), 6),
            mean_margin=round(float(np.mean(margin[m])), 6),
        )

    return dict(
        score_semantics="RAW_DECISION_SCORES_NOT_PROBABILITIES",
        correct_stats=_s(correct),
        incorrect_stats=_s(~correct),
    )


def compute_model_agreement(y_true: np.ndarray, preds_by_model: dict[str, np.ndarray]) -> dict:
    """Compute 3-model agreement partitions and pairwise overlap / Cohen's kappa."""
    names = list(preds_by_model.keys())
    if len(names) != 3:
        raise ValueError("compute_model_agreement expects exactly 3 primary models.")
    yt = np.asarray(y_true, dtype=np.int64)
    n = len(yt)
    corr = np.column_stack([np.asarray(preds_by_model[k], dtype=np.int64) == yt for k in names])
    n_corr = corr.sum(axis=1)

    summary = dict(
        n_records=int(n),
        all_3_correct=int(np.sum(n_corr == 3)),
        exactly_2_correct=int(np.sum(n_corr == 2)),
        exactly_1_correct=int(np.sum(n_corr == 1)),
        all_3_incorrect=int(np.sum(n_corr == 0)),
        all_3_correct_pct=round(float(np.mean(n_corr == 3) * 100.0), 4),
        all_3_incorrect_pct=round(float(np.mean(n_corr == 0) * 100.0), 4),
    )
    pairwise = []
    for i in range(3):
        for j in range(i + 1, 3):
            a, b = names[i], names[j]
            pa = np.asarray(preds_by_model[a], dtype=np.int64)
            pb = np.asarray(preds_by_model[b], dtype=np.int64)
            ca, cb = (pa == yt), (pb == yt)
            both_err = int(np.sum((~ca) & (~cb)))
            union_err = int(np.sum((~ca) | (~cb)))
            pairwise.append(
                dict(
                    model_a=a,
                    model_b=b,
                    pred_agreement_rate=round(float(np.mean(pa == pb)), 6),
                    both_correct=int(np.sum(ca & cb)),
                    both_incorrect=both_err,
                    a_only_correct=int(np.sum(ca & (~cb))),
                    b_only_correct=int(np.sum((~ca) & cb)),
                    error_jaccard_overlap=round(both_err / union_err, 6) if union_err > 0 else 0.0,
                    cohens_kappa=round(float(cohen_kappa_score(pa, pb)), 6),
                )
            )
    return dict(summary=summary, pairwise=pairwise, n_correct_per_row=n_corr)


def verify_dummy_pr_endpoint_behavior(class_counts: dict[int, int] | None = None) -> dict:
    """Verify sklearn precision_recall_curve endpoint behavior for constant-score Dummy (TASK-21 Erratum #4)."""
    counts = class_counts or {1: 944, 2: 45843, 3: 1991, 4: 1222}
    y_true = np.concatenate([np.full(cnt, cls, dtype=np.int64) for cls, cnt in counts.items()])
    n = len(y_true)
    per_cls = {}
    trap_vals = []
    ap_vals = []
    for cls in CLASSES:
        yb = (y_true == cls).astype(np.int64)
        # Constant score (0.0 for classes 1,3,4; 1.0 for class 2)
        s = np.ones(n, dtype=np.float64) if cls == 2 else np.zeros(n, dtype=np.float64)
        prec, rec, _ = precision_recall_curve(yb, s)
        trap = float(np.trapezoid(prec[::-1], rec[::-1]))
        ap = float(average_precision_score(yb, s))
        prev = float(yb.mean())
        expected_trap = 0.5 * (1.0 + prev)
        per_cls[cls] = dict(
            prevalence=round(prev, 6),
            trapezoidal_pr_auc=round(trap, 6),
            analytic_half_one_plus_prev=round(expected_trap, 6),
            average_precision=round(ap, 6),
            endpoints_recall=[float(rec[-1]), float(rec[0])],
            endpoints_precision=[round(float(prec[-1]), 6), round(float(prec[0]), 6)],
        )
        trap_vals.append(trap)
        ap_vals.append(ap)
    return dict(
        macro_trapezoidal_pr_auc=round(float(np.mean(trap_vals)), 6),
        macro_average_precision=round(float(np.mean(ap_vals)), 6),
        analytic_macro_expected=round(0.5 * (1.0 + 1.0 / len(CLASSES)), 6),
        per_class=per_cls,
        explanation="Constant-score binary PR curve connects (recall=0, precision=1) to (recall=1, precision=prevalence); linear trapezoid gives (1+prevalence)/2 per class and macro mean (1+0.25)/2 = 0.625, which is a geometric endpoint artifact, NOT ranking skill.",
    )
