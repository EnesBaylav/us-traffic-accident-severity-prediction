"""TASK-16 fixed LightGBM classifier, metrics, paired bootstrap, and synth-only prep."""

from __future__ import annotations

import time
from typing import Sequence

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from scipy import sparse
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    accuracy_score,
    auc,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import OneHotEncoder

from deterministic_preparation import NUMERICAL
from feature_transformers import BOOLEAN, CATEGORICAL, temporal_features
from unified_preprocessing import HELPERS, components_to_cyclical

CLASSES = [1, 2, 3, 4]

FIXED_LGBM_PARAMS = dict(
    objective="multiclass",
    num_class=4,
    n_estimators=100,
    learning_rate=0.1,
    num_leaves=31,
    random_state=42,
    n_jobs=4,
    class_weight=None,
    zero_as_missing=False,
    use_missing=True,
    verbose=-1,
)


def build_fixed_lgbm() -> LGBMClassifier:
    """Return the exact fixed TASK-10/16 LightGBM classifier (no tuning, no early stopping)."""
    return LGBMClassifier(**FIXED_LGBM_PARAMS)


def build_dummy_majority() -> DummyClassifier:
    return DummyClassifier(strategy="most_frequent")


def align_probabilities(model, proba: np.ndarray, classes: Sequence[int] = CLASSES) -> np.ndarray:
    """Verify model.classes_ aligns strictly with [1, 2, 3, 4] and return float64 array."""
    model_classes = [int(c) for c in model.classes_]
    expected = [int(c) for c in classes]
    if model_classes != expected:
        raise ValueError(
            f"Probability class ordering mismatch: got {model_classes}, expected {expected}"
        )
    arr = np.asarray(proba, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != len(expected):
        raise ValueError(f"Invalid probability shape: {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Non-finite predicted probabilities detected")
    return arr


def fit_and_predict(model, x_train, y_train, x_val, classes: Sequence[int] = CLASSES) -> dict:
    """Fit classifier on x_train/y_train and predict classes + aligned probabilities on x_val."""
    t_fit0 = time.perf_counter()
    model.fit(x_train, np.asarray(y_train, dtype=np.int64))
    fit_seconds = time.perf_counter() - t_fit0

    t_pred0 = time.perf_counter()
    y_pred = np.asarray(model.predict(x_val), dtype=np.int64)
    y_proba = align_probabilities(model, model.predict_proba(x_val), classes=classes)
    pred_seconds = time.perf_counter() - t_pred0

    return dict(
        model=model,
        y_pred=y_pred,
        y_proba=y_proba,
        classes=[int(c) for c in model.classes_],
        fit_seconds=round(fit_seconds, 4),
        pred_seconds=round(pred_seconds, 4),
    )


def evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray,
    classes: Sequence[int] = CLASSES,
) -> dict:
    """Compute full TASK-16 classification metrics with distinct AP vs trapezoidal PR-AUC."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    y_proba = np.asarray(y_proba, dtype=np.float64)
    cls_list = [int(c) for c in classes]

    acc = float(accuracy_score(y_true, y_pred))
    bal_acc = float(balanced_accuracy_score(y_true, y_pred))

    prec, rec, f1, supp = precision_recall_fscore_support(
        y_true, y_pred, labels=cls_list, zero_division=0
    )
    pred_counts = [int((y_pred == c).sum()) for c in cls_list]
    zero_pred_classes = [c for c, cnt in zip(cls_list, pred_counts) if cnt == 0]

    macro_prec = float(np.mean(prec))
    macro_rec = float(np.mean(rec))
    macro_f1 = float(np.mean(f1))
    weighted_f1 = float(f1_score(y_true, y_pred, labels=cls_list, average="weighted", zero_division=0))

    # Multiclass OvR ROC-AUC (macro & weighted)
    macro_ovr_roc_auc = float(
        roc_auc_score(y_true, y_proba, multi_class="ovr", average="macro", labels=cls_list)
    )
    weighted_ovr_roc_auc = float(
        roc_auc_score(y_true, y_proba, multi_class="ovr", average="weighted", labels=cls_list)
    )

    per_class = []
    roc_curves = {}
    pr_curves = {}
    ap_list = []
    trap_pr_auc_list = []

    for idx, c in enumerate(cls_list):
        y_bin = (y_true == c).astype(np.int64)
        scores = y_proba[:, idx]
        ap_c = float(average_precision_score(y_bin, scores))
        pr_prec, pr_rec, _ = precision_recall_curve(y_bin, scores)
        # precision_recall_curve returns recall in descending order; auc handles monotonic order
        # Sort by recall ascending for clean trapezoidal AUC
        order = np.argsort(pr_rec)
        trap_auc_c = float(auc(pr_rec[order], pr_prec[order]))
        roc_c = float(roc_auc_score(y_bin, scores))
        fpr, tpr, _ = roc_curve(y_bin, scores)

        ap_list.append(ap_c)
        trap_pr_auc_list.append(trap_auc_c)

        # Downsample curves to <= 250 points for fast, clean plotting
        def _downsample(a, b, max_pts=250):
            if len(a) <= max_pts:
                return a.tolist(), b.tolist()
            sel = np.linspace(0, len(a) - 1, max_pts, dtype=int)
            return a[sel].tolist(), b[sel].tolist()

        roc_curves[c] = dict(
            auc=roc_c,
            fpr=_downsample(fpr, tpr)[0],
            tpr=_downsample(fpr, tpr)[1],
        )
        pr_curves[c] = dict(
            ap=ap_c,
            trap_pr_auc=trap_auc_c,
            recall=_downsample(pr_rec[order], pr_prec[order])[0],
            precision=_downsample(pr_rec[order], pr_prec[order])[1],
        )

        per_class.append(
            dict(
                severity_class=c,
                support=int(supp[idx]),
                predicted_count=int(pred_counts[idx]),
                precision=float(prec[idx]),
                recall=float(rec[idx]),
                f1=float(f1[idx]),
                precision_defined=bool(pred_counts[idx] > 0),
                ovr_roc_auc=roc_c,
                average_precision=ap_c,
                trapezoidal_pr_auc=trap_auc_c,
            )
        )

    cm = confusion_matrix(y_true, y_pred, labels=cls_list)
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm.astype(np.float64), row_sums, where=row_sums > 0)

    return dict(
        accuracy=acc,
        balanced_accuracy=bal_acc,
        macro_precision=macro_prec,
        macro_recall=macro_rec,
        macro_f1=macro_f1,
        weighted_f1=weighted_f1,
        macro_ovr_roc_auc=macro_ovr_roc_auc,
        weighted_ovr_roc_auc=weighted_ovr_roc_auc,
        macro_average_precision=float(np.mean(ap_list)),
        macro_trapezoidal_pr_auc=float(np.mean(trap_pr_auc_list)),
        zero_predicted_classes=zero_pred_classes,
        zero_division_policy="Precision/F1 set to 0.0 when predicted_count==0; zero_predicted_classes explicitly logged",
        per_class=per_class,
        confusion_matrix=cm.tolist(),
        confusion_matrix_normalized=cm_norm.tolist(),
        roc_curves=roc_curves,
        pr_curves=pr_curves,
    )


def paired_stratified_bootstrap_macro_f1(
    y_true: np.ndarray,
    pred_cand: np.ndarray,
    pred_ref: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
    classes: Sequence[int] = CLASSES,
) -> dict:
    """Exploratory stratified paired bootstrap on Macro F1 difference (cand - ref).

    Preserves exact class supports per replicate. Temporal/event dependence limits
    independent resampling assumptions — reported strictly as exploratory uncertainty.
    """
    y_true = np.asarray(y_true, dtype=np.int64)
    pred_cand = np.asarray(pred_cand, dtype=np.int64)
    pred_ref = np.asarray(pred_ref, dtype=np.int64)
    cls_list = [int(c) for c in classes]
    n_cls = len(cls_list)

    obs_cand = float(f1_score(y_true, pred_cand, labels=cls_list, average="macro", zero_division=0))
    obs_ref = float(f1_score(y_true, pred_ref, labels=cls_list, average="macro", zero_division=0))
    obs_delta = obs_cand - obs_ref

    # Map classes to 0..3 for fast vectorized confusion-count bootstrap
    c_to_i = {c: i for i, c in enumerate(cls_list)}
    yt = np.array([c_to_i[v] for v in y_true], dtype=np.int64)
    pc = np.array([c_to_i[v] for v in pred_cand], dtype=np.int64)
    pr = np.array([c_to_i[v] for v in pred_ref], dtype=np.int64)

    strata = [np.flatnonzero(yt == i) for i in range(n_cls)]
    rng = np.random.default_rng(seed)
    deltas = np.empty(n_boot, dtype=np.float64)

    for b in range(n_boot):
        idx = np.concatenate([rng.choice(s, size=len(s), replace=True) for s in strata])
        y_b = yt[idx]
        c_b = pc[idx]
        r_b = pr[idx]

        # Fast macro F1 from bincount
        f1_c = 0.0
        f1_r = 0.0
        for k in range(n_cls):
            yk = y_b == k
            ck = c_b == k
            rk = r_b == k
            tp_c = int(np.sum(yk & ck))
            denom_c = int(np.sum(yk)) + int(np.sum(ck))
            f1_c += (2.0 * tp_c / denom_c) if denom_c > 0 else 0.0

            tp_r = int(np.sum(yk & rk))
            denom_r = int(np.sum(yk)) + int(np.sum(rk))
            f1_r += (2.0 * tp_r / denom_r) if denom_r > 0 else 0.0

        deltas[b] = (f1_c - f1_r) / n_cls

    return dict(
        observed_delta_macro_f1=round(obs_delta, 6),
        bootstrap_mean_delta=round(float(np.mean(deltas)), 6),
        bootstrap_std_delta=round(float(np.std(deltas, ddof=1)), 6),
        ci95_low_exploratory=round(float(np.percentile(deltas, 2.5)), 6),
        ci95_high_exploratory=round(float(np.percentile(deltas, 97.5)), 6),
        prob_delta_gt_zero=round(float(np.mean(deltas > 0.0)), 4),
        n_boot=int(n_boot),
        seed=int(seed),
        caveat="Exploratory stratified paired bootstrap; temporal/event dependence limits i.i.d. inference",
    )


def fit_synthetic_only_preprocessor_and_transform(
    synth_df: pd.DataFrame,
    val_features_df: pd.DataFrame,
    val_metadata_df: pd.DataFrame,
) -> dict:
    """Strict sensitivity: fit Median/Mode + OHE ONLY on synthetic pool; transform VALIDATION.

    Never uses real TRAIN statistics. Does not force vocabulary to 182 columns.
    """
    # 1. Learn Median/Mode strictly from synthetic pool
    medians = {c: float(pd.to_numeric(synth_df[c], errors="coerce").median()) for c in NUMERICAL}
    modes = {}
    for c in CATEGORICAL:
        vc = synth_df[c].astype(str).value_counts()
        modes[c] = str(vc.index[0])
    for c in BOOLEAN:
        vc = pd.to_numeric(synth_df[c], errors="coerce").astype("int64").value_counts()
        modes[c] = int(vc.index[0])

    # 2. Fit OneHotEncoder strictly on synthetic nominal categories
    ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=True, dtype=np.float64)
    synth_cat_str = pd.DataFrame({c: synth_df[c].astype(str) for c in CATEGORICAL})
    x_synth_cat = ohe.fit_transform(synth_cat_str)

    # Build synthetic matrix: [9 numerical (original units) | 12 boolean (0/1) | 6 cyclical | OHE nominal]
    x_synth_num = synth_df[NUMERICAL].to_numpy(dtype=np.float64)
    x_synth_bool = synth_df[BOOLEAN].to_numpy(dtype=np.float64)
    x_synth_temp = components_to_cyclical(synth_df[HELPERS]).to_numpy(dtype=np.float64)
    x_synth = sparse.hstack(
        [
            sparse.csr_matrix(x_synth_num),
            sparse.csr_matrix(x_synth_bool),
            sparse.csr_matrix(x_synth_temp),
            x_synth_cat.tocsr(),
        ],
        format="csr",
    )

    # 3. Transform guarded VALIDATION using ONLY synthetic-learned Median/Mode + OHE + deterministic temporal
    val_num = np.column_stack(
        [
            pd.to_numeric(val_features_df[c], errors="coerce").fillna(medians[c]).to_numpy(dtype=np.float64)
            for c in NUMERICAL
        ]
    )
    val_bool = np.column_stack(
        [
            val_features_df[c].astype("boolean").fillna(bool(modes[c])).astype("int64").to_numpy(dtype=np.float64)
            for c in BOOLEAN
        ]
    )
    val_cat_str = pd.DataFrame(
        {
            c: val_features_df[c].astype("string").fillna(modes[c]).astype(str)
            for c in CATEGORICAL
        }
    )
    x_val_cat = ohe.transform(val_cat_str)
    val_temp_out = temporal_features(val_metadata_df["Start_Time"])
    val_temp_df = val_temp_out[0] if isinstance(val_temp_out, tuple) else val_temp_out
    x_val_temp = val_temp_df[
        ["Hour_Sin", "Hour_Cos", "DayOfWeek_Sin", "DayOfWeek_Cos", "Month_Sin", "Month_Cos"]
    ].to_numpy(dtype=np.float64)

    x_val = sparse.hstack(
        [
            sparse.csr_matrix(val_num),
            sparse.csr_matrix(val_bool),
            sparse.csr_matrix(x_val_temp),
            x_val_cat.tocsr(),
        ],
        format="csr",
    )

    ohe_names = list(ohe.get_feature_names_out(CATEGORICAL))
    feature_names = (
        list(NUMERICAL)
        + list(BOOLEAN)
        + ["Hour_Sin", "Hour_Cos", "DayOfWeek_Sin", "DayOfWeek_Cos", "Month_Sin", "Month_Cos"]
        + ohe_names
    )

    return dict(
        x_train=x_synth,
        x_val=x_val,
        feature_names=feature_names,
        n_features=int(x_synth.shape[1]),
        ohe_categories_count={c: len(cats) for c, cats in zip(CATEGORICAL, ohe.categories_)},
    )
