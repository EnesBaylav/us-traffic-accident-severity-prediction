"""TASK-17 incremental Perceptron training, class weighting, and decision-score metrics."""

from __future__ import annotations

import time
from typing import Sequence

import numpy as np
from sklearn.linear_model import Perceptron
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

CLASSES = [1, 2, 3, 4]


def compute_class_weights(
    y_train: np.ndarray,
    strategy: str = "NONE",
    classes: Sequence[int] = CLASSES,
) -> tuple[np.ndarray | None, dict[int, float]]:
    """Compute per-sample weights for incremental Perceptron without double weighting.

    - NONE: uniform weights (returns sample_weight=None)
    - BALANCED: w_c = N / (4 * N_c)
    - SQRT_BALANCED: w_c = sqrt(N / (4 * N_c)), normalized so training-record-weighted mean == 1.0
    """
    y_arr = np.asarray(y_train, dtype=np.int64)
    cls_list = [int(c) for c in classes]
    n_total = len(y_arr)
    n_cls = len(cls_list)

    if strategy == "NONE":
        return None, {c: 1.0 for c in cls_list}

    counts = {c: int((y_arr == c).sum()) for c in cls_list}
    if any(cnt <= 0 for cnt in counts.values()):
        raise ValueError(f"Zero class count in training set for weighting: {counts}")

    if strategy == "BALANCED":
        w_map = {c: float(n_total / (n_cls * counts[c])) for c in cls_list}
    elif strategy == "SQRT_BALANCED":
        raw = {c: float(np.sqrt(n_total / (n_cls * counts[c]))) for c in cls_list}
        weighted_mean = sum(counts[c] * raw[c] for c in cls_list) / float(n_total)
        w_map = {c: float(raw[c] / weighted_mean) for c in cls_list}
    else:
        raise ValueError(f"Unknown weighting strategy: {strategy}")

    sw = np.array([w_map[int(v)] for v in y_arr], dtype=np.float64)
    return sw, w_map


def align_decision_scores(
    model: Perceptron,
    scores: np.ndarray,
    classes: Sequence[int] = CLASSES,
) -> np.ndarray:
    """Verify model.classes_ == [1, 2, 3, 4] and return raw finite decision_function scores.

    Raw decision scores are NEVER probabilities and are NEVER softmax-transformed.
    """
    model_classes = [int(c) for c in model.classes_]
    expected = [int(c) for c in classes]
    if model_classes != expected:
        raise ValueError(f"Perceptron class ordering mismatch: got {model_classes}, expected {expected}")
    arr = np.asarray(scores, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != len(expected):
        raise ValueError(f"Unexpected decision_function shape: {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Non-finite decision_function scores detected")
    return arr


def compute_ovr_perceptron_loss(
    y_true: np.ndarray,
    decision_scores: np.ndarray,
    classes: Sequence[int] = CLASSES,
) -> float:
    """Mean multiclass OvR perceptron loss diagnostic: mean(max(0, -y_binary * score)).

    Note: Diagnostic metric only; does NOT include L2 regularization penalty.
    """
    y_arr = np.asarray(y_true, dtype=np.int64)
    scores = np.asarray(decision_scores, dtype=np.float64)
    losses = []
    for idx, c in enumerate(classes):
        y_bin = np.where(y_arr == int(c), 1.0, -1.0)
        losses.append(np.maximum(0.0, -y_bin * scores[:, idx]))
    return float(np.mean(np.column_stack(losses)))


def evaluate_decision_scores(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    decision_scores: np.ndarray,
    classes: Sequence[int] = CLASSES,
) -> dict:
    """Evaluate multiclass Perceptron predictions and raw OvR decision scores.

    Computes binary OvR ROC-AUC, Average Precision, and trapezoidal PR-AUC separately
    for each class using raw decision_function columns (never treating scores as probabilities).
    """
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    scores = np.asarray(decision_scores, dtype=np.float64)
    cls_list = [int(c) for c in classes]

    acc = float(accuracy_score(y_true, y_pred))
    err_rate = float(1.0 - acc)
    bal_acc = float(balanced_accuracy_score(y_true, y_pred))
    ovr_loss = compute_ovr_perceptron_loss(y_true, scores, classes=cls_list)

    prec, rec, f1, supp = precision_recall_fscore_support(
        y_true, y_pred, labels=cls_list, zero_division=0
    )
    pred_counts = [int((y_pred == c).sum()) for c in cls_list]
    zero_pred_classes = [c for c, cnt in zip(cls_list, pred_counts) if cnt == 0]

    macro_prec = float(np.mean(prec))
    macro_rec = float(np.mean(rec))
    macro_f1 = float(np.mean(f1))
    weighted_f1 = float(f1_score(y_true, y_pred, labels=cls_list, average="weighted", zero_division=0))

    per_class = []
    roc_aucs = []
    roc_weights = []
    ap_list = []
    trap_list = []
    roc_curves = {}
    pr_curves = {}

    def _downsample(a, b, max_pts=250):
        if len(a) <= max_pts:
            return a.tolist(), b.tolist()
        sel = np.linspace(0, len(a) - 1, max_pts, dtype=int)
        return a[sel].tolist(), b[sel].tolist()

    for idx, c in enumerate(cls_list):
        y_bin = (y_true == c).astype(np.int64)
        s_c = scores[:, idx]
        tp_c = int(np.sum((y_true == c) & (y_pred == c)))
        fp_c = int(np.sum((y_true != c) & (y_pred == c)))

        roc_c = float(roc_auc_score(y_bin, s_c))
        ap_c = float(average_precision_score(y_bin, s_c))
        pr_prec, pr_rec, _ = precision_recall_curve(y_bin, s_c)
        order = np.argsort(pr_rec)
        trap_c = float(auc(pr_rec[order], pr_prec[order]))
        fpr, tpr, _ = roc_curve(y_bin, s_c)

        roc_aucs.append(roc_c)
        roc_weights.append(int(supp[idx]))
        ap_list.append(ap_c)
        trap_list.append(trap_c)

        roc_curves[c] = dict(auc=roc_c, fpr=_downsample(fpr, tpr)[0], tpr=_downsample(fpr, tpr)[1])
        pr_curves[c] = dict(
            ap=ap_c,
            trap_pr_auc=trap_c,
            recall=_downsample(pr_rec[order], pr_prec[order])[0],
            precision=_downsample(pr_rec[order], pr_prec[order])[1],
        )

        per_class.append(
            dict(
                severity_class=c,
                support=int(supp[idx]),
                predicted_count=int(pred_counts[idx]),
                true_positives=tp_c,
                false_positives=fp_c,
                precision=float(prec[idx]),
                recall=float(rec[idx]),
                f1=float(f1[idx]),
                precision_defined=bool(pred_counts[idx] > 0),
                ovr_roc_auc=roc_c,
                average_precision=ap_c,
                trapezoidal_pr_auc=trap_c,
            )
        )

    macro_ovr_roc_auc = float(np.mean(roc_aucs))
    weighted_ovr_roc_auc = float(np.average(roc_aucs, weights=roc_weights))

    cm = confusion_matrix(y_true, y_pred, labels=cls_list)
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm.astype(np.float64), row_sums, where=row_sums > 0)

    return dict(
        accuracy=acc,
        classification_error=err_rate,
        balanced_accuracy=bal_acc,
        macro_precision=macro_prec,
        macro_recall=macro_rec,
        macro_f1=macro_f1,
        weighted_f1=weighted_f1,
        ovr_perceptron_loss_diagnostic=ovr_loss,
        macro_ovr_roc_auc=macro_ovr_roc_auc,
        weighted_ovr_roc_auc=weighted_ovr_roc_auc,
        macro_average_precision=float(np.mean(ap_list)),
        macro_trapezoidal_pr_auc=float(np.mean(trap_list)),
        zero_predicted_classes=zero_pred_classes,
        score_semantics="RAW_DECISION_FUNCTION_SCORES_NOT_PROBABILITIES",
        per_class=per_class,
        confusion_matrix=cm.tolist(),
        confusion_matrix_normalized=cm_norm.tolist(),
        roc_curves=roc_curves,
        pr_curves=pr_curves,
    )


def build_perceptron(eta0: float, penalty: str | None, alpha: float = 0.0001, seed: int = 42) -> Perceptron:
    """Instantiate fixed-contract sklearn Perceptron for manual deterministic epoch partial_fit."""
    return Perceptron(
        penalty=penalty,
        alpha=float(alpha),
        fit_intercept=True,
        tol=None,
        shuffle=False,
        eta0=float(eta0),
        n_jobs=1,
        random_state=int(seed),
        early_stopping=False,
        class_weight=None,
    )


def train_incremental_perceptron(
    x_train,
    y_train: np.ndarray,
    eta0: float,
    penalty: str | None,
    alpha: float = 0.0001,
    max_epochs: int = 30,
    checkpoints: Sequence[int] = (1, 5, 10, 20, 30),
    sample_weight: np.ndarray | None = None,
    seed: int = 42,
    x_eval=None,
    y_eval: np.ndarray | None = None,
    record_train_metrics_on_checkpoints: bool = True,
) -> dict:
    """Train Perceptron incrementally via partial_fit with deterministic epoch-specific shuffling.

    - Never resets weights between epochs.
    - Uses shuffle=False internally + deterministic permutation per epoch (rng = default_rng(seed + epoch)).
    - When x_eval is None (e.g., FULL_TRAIN), outer VALIDATION is never touched during training.
    """
    y_tr = np.asarray(y_train, dtype=np.int64)
    n_train = len(y_tr)
    sw = np.asarray(sample_weight, dtype=np.float64) if sample_weight is not None else None
    if sw is not None and len(sw) != n_train:
        raise ValueError("sample_weight length mismatch")

    model = build_perceptron(eta0=eta0, penalty=penalty, alpha=alpha, seed=seed)
    ckpt_set = set(int(e) for e in checkpoints)
    history = []
    checkpoint_preds = {}
    cum_fit_seconds = 0.0

    for epoch in range(1, int(max_epochs) + 1):
        rng = np.random.default_rng(int(seed) + epoch)
        perm = rng.permutation(n_train)
        x_ep = x_train[perm]
        y_ep = y_tr[perm]
        sw_ep = sw[perm] if sw is not None else None

        t0 = time.perf_counter()
        if epoch == 1:
            model.partial_fit(x_ep, y_ep, classes=np.asarray(CLASSES, dtype=np.int64), sample_weight=sw_ep)
        else:
            model.partial_fit(x_ep, y_ep, sample_weight=sw_ep)
        cum_fit_seconds += time.perf_counter() - t0

        if epoch in ckpt_set:
            coef = np.asarray(model.coef_, dtype=np.float64)
            intercept = np.asarray(model.intercept_, dtype=np.float64)
            nonfinite_coef = int((~np.isfinite(coef)).sum() + (~np.isfinite(intercept)).sum())
            coef_l2 = float(np.linalg.norm(coef))

            rec = dict(
                epoch=epoch,
                cumulative_fit_seconds=round(cum_fit_seconds, 4),
                coef_l2_norm=round(coef_l2, 6),
                nonfinite_coefficients=nonfinite_coef,
            )

            if record_train_metrics_on_checkpoints:
                tr_scores = align_decision_scores(model, model.decision_function(x_train), classes=CLASSES)
                tr_pred = np.asarray(model.predict(x_train), dtype=np.int64)
                rec["train_macro_f1"] = round(
                    float(f1_score(y_tr, tr_pred, labels=CLASSES, average="macro", zero_division=0)), 6
                )
                rec["train_balanced_accuracy"] = round(float(balanced_accuracy_score(y_tr, tr_pred)), 6)
                rec["train_accuracy"] = round(float(accuracy_score(y_tr, tr_pred)), 6)
                rec["train_classification_error"] = round(float(1.0 - rec["train_accuracy"]), 6)
                rec["train_ovr_loss_diagnostic"] = round(compute_ovr_perceptron_loss(y_tr, tr_scores, classes=CLASSES), 6)

            if x_eval is not None and y_eval is not None:
                ev_scores = align_decision_scores(model, model.decision_function(x_eval), classes=CLASSES)
                ev_pred = np.asarray(model.predict(x_eval), dtype=np.int64)
                ev_m = evaluate_decision_scores(y_eval, ev_pred, ev_scores, classes=CLASSES)
                rec["eval_macro_f1"] = round(ev_m["macro_f1"], 6)
                rec["eval_balanced_accuracy"] = round(ev_m["balanced_accuracy"], 6)
                rec["eval_accuracy"] = round(ev_m["accuracy"], 6)
                rec["eval_classification_error"] = round(ev_m["classification_error"], 6)
                rec["eval_ovr_loss_diagnostic"] = round(ev_m["ovr_perceptron_loss_diagnostic"], 6)
                rec["eval_macro_ovr_roc_auc"] = round(ev_m["macro_ovr_roc_auc"], 6)
                rec["eval_macro_average_precision"] = round(ev_m["macro_average_precision"], 6)
                checkpoint_preds[epoch] = dict(y_pred=ev_pred, decision_scores=ev_scores, metrics=ev_m)

            history.append(rec)

    return dict(
        model=model,
        fit_seconds=round(cum_fit_seconds, 4),
        history=history,
        checkpoint_preds=checkpoint_preds,
    )
