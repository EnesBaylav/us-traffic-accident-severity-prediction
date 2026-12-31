"""TASK-18 LightGBM + Optuna helpers: search space, gamma weighting, metrics, learning curves, lineage."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import balanced_accuracy_score, f1_score, log_loss

from utility_evaluation import CLASSES, align_probabilities, evaluate_predictions

BASE_LGBM_CONTRACT = dict(
    boosting_type="gbdt",
    objective="multiclass",
    num_class=4,
    random_state=42,
    n_jobs=4,
    device_type="cpu",
    class_weight=None,
    zero_as_missing=False,
    use_missing=True,
    verbosity=-1,
    deterministic=True,
    force_col_wise=True,
)

BASELINE_ENQUEUE_PARAMS = dict(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=-1,
    num_leaves_unlimited=31,
    min_child_samples=20,
    subsample=1.0,
    colsample_bytree=1.0,
    use_reg_alpha=False,
    use_reg_lambda=False,
    min_split_gain=0.0,
)


def suggest_lgbm_params(trial) -> dict:
    """Sample valid conditional LightGBM hyperparameters for LGBM-OPTUNA-V1."""
    n_estimators = int(trial.suggest_int("n_estimators", 100, 600, step=50))
    learning_rate = float(trial.suggest_float("learning_rate", 0.01, 0.20, log=True))
    max_depth = int(trial.suggest_categorical("max_depth", [-1, 4, 6, 8, 10, 12]))
    if max_depth == -1:
        num_leaves = int(trial.suggest_int("num_leaves_unlimited", 15, 127))
    else:
        max_allowed = min(127, 2**max_depth)
        num_leaves = int(trial.suggest_int(f"num_leaves_d{max_depth}", 15, max_allowed))

    min_child_samples = int(trial.suggest_int("min_child_samples", 10, 200, step=10))
    subsample = float(trial.suggest_categorical("subsample", [0.7, 0.8, 0.9, 1.0]))
    subsample_freq = 1 if subsample < 1.0 else 0
    colsample_bytree = float(trial.suggest_categorical("colsample_bytree", [0.6, 0.7, 0.8, 0.9, 1.0]))

    use_reg_alpha = bool(trial.suggest_categorical("use_reg_alpha", [False, True]))
    reg_alpha = float(trial.suggest_float("reg_alpha_pos", 1e-5, 10.0, log=True)) if use_reg_alpha else 0.0

    use_reg_lambda = bool(trial.suggest_categorical("use_reg_lambda", [False, True]))
    reg_lambda = float(trial.suggest_float("reg_lambda_pos", 1e-5, 10.0, log=True)) if use_reg_lambda else 0.0

    min_split_gain = float(trial.suggest_categorical("min_split_gain", [0.0, 0.01, 0.05, 0.1, 0.2]))

    return dict(
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        max_depth=max_depth,
        num_leaves=num_leaves,
        min_child_samples=min_child_samples,
        subsample=subsample,
        subsample_freq=subsample_freq,
        colsample_bytree=colsample_bytree,
        reg_alpha=reg_alpha,
        reg_lambda=reg_lambda,
        min_split_gain=min_split_gain,
    )


def build_lgbm_from_params(params: dict) -> LGBMClassifier:
    """Instantiate LGBMClassifier combining fixed BASE_LGBM_CONTRACT and tuned params."""
    full = dict(BASE_LGBM_CONTRACT)
    full.update(params)
    full["class_weight"] = None  # Never combine class_weight with sample_weight
    return LGBMClassifier(**full)


def compute_gamma_weights(
    y_train: np.ndarray,
    gamma: float,
    classes: Sequence[int] = CLASSES,
) -> tuple[np.ndarray | None, dict[int, float]]:
    """Compute w_c = (N / (4 * N_c))^gamma normalized so training-record-weighted mean == 1.0."""
    y_arr = np.asarray(y_train, dtype=np.int64)
    cls_list = [int(c) for c in classes]
    n_total = len(y_arr)
    g = float(gamma)
    if g == 0.0:
        return None, {c: 1.0 for c in cls_list}

    counts = {c: int((y_arr == c).sum()) for c in cls_list}
    if any(cnt <= 0 for cnt in counts.values()):
        raise ValueError(f"Zero class count in training set: {counts}")

    raw = {c: float((n_total / (len(cls_list) * counts[c])) ** g) for c in cls_list}
    w_mean = sum(counts[c] * raw[c] for c in cls_list) / float(n_total)
    w_map = {c: float(raw[c] / w_mean) for c in cls_list}
    sw = np.array([w_map[int(v)] for v in y_arr], dtype=np.float64)
    return sw, w_map


def verify_probabilities(y_proba: np.ndarray) -> None:
    arr = np.asarray(y_proba, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError("Non-finite probabilities detected")
    if np.any(arr < -1e-9) or np.any(arr > 1.0 + 1e-9):
        raise ValueError("Probabilities outside [0, 1]")
    row_sums = arr.sum(axis=1)
    if not np.allclose(row_sums, 1.0, atol=1e-4):
        raise ValueError(f"Probability row sums deviate from 1.0: min={row_sums.min()}, max={row_sums.max()}")


def evaluate_lgbm_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray,
    classes: Sequence[int] = CLASSES,
) -> dict:
    """Reuse TASK-16 evaluate_predictions and extend with log_loss and TP/FP/FN/TN/FPR/prevalence."""
    verify_probabilities(y_proba)
    base = evaluate_predictions(y_true, y_pred, y_proba, classes=classes)
    y_t = np.asarray(y_true, dtype=np.int64)
    y_p = np.asarray(y_pred, dtype=np.int64)
    n = len(y_t)
    ll = float(log_loss(y_t, np.clip(y_proba, 1e-15, 1.0), labels=list(classes)))
    base["multiclass_log_loss"] = ll

    for pc in base["per_class"]:
        c = pc["severity_class"]
        tp = int(np.sum((y_t == c) & (y_p == c)))
        fp = int(np.sum((y_t != c) & (y_p == c)))
        fn = int(np.sum((y_t == c) & (y_p != c)))
        tn = int(np.sum((y_t != c) & (y_p != c)))
        fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
        pc["tp"] = tp
        pc["fp"] = fp
        pc["fn"] = fn
        pc["tn"] = tn
        pc["fpr"] = fpr
        pc["predicted_prevalence"] = float(pc["predicted_count"] / n) if n > 0 else 0.0
    return base


def compute_boosting_learning_curves(
    model: LGBMClassifier,
    x_train,
    y_train: np.ndarray,
    x_eval,
    y_eval: np.ndarray,
    step: int = 25,
    classes: Sequence[int] = CLASSES,
) -> list[dict]:
    """Compute diagnostic boosting iteration learning curves from a fitted model without refitting."""
    n_iter = int(model.booster_.current_iteration())
    ckpts = sorted(set([1] + list(range(step, n_iter + 1, step)) + [n_iter]))
    y_tr = np.asarray(y_train, dtype=np.int64)
    y_ev = np.asarray(y_eval, dtype=np.int64)
    cls_arr = np.asarray(classes, dtype=np.int64)

    rows = []
    for it in ckpts:
        p_tr = align_probabilities(model, model.predict_proba(x_train, num_iteration=it), classes=classes)
        p_ev = align_probabilities(model, model.predict_proba(x_eval, num_iteration=it), classes=classes)
        pred_tr = cls_arr[np.argmax(p_tr, axis=1)]
        pred_ev = cls_arr[np.argmax(p_ev, axis=1)]

        rows.append(
            dict(
                iteration=int(it),
                total_trees=int(it * len(classes)),
                train_log_loss=round(float(log_loss(y_tr, np.clip(p_tr, 1e-15, 1.0), labels=list(classes))), 6),
                eval_log_loss=round(float(log_loss(y_ev, np.clip(p_ev, 1e-15, 1.0), labels=list(classes))), 6),
                train_macro_f1=round(float(f1_score(y_tr, pred_tr, labels=list(classes), average="macro", zero_division=0)), 6),
                eval_macro_f1=round(float(f1_score(y_ev, pred_ev, labels=list(classes), average="macro", zero_division=0)), 6),
                eval_balanced_accuracy=round(float(balanced_accuracy_score(y_ev, pred_ev)), 6),
            )
        )
    return rows


def map_encoded_to_original_feature(encoded_name: str, known_originals: Sequence[str]) -> str:
    """Map an encoded OHE feature name back to its original attribute lineage."""
    if encoded_name in known_originals:
        return encoded_name
    # Longest prefix match for OHE names like Weather_Condition_Clear or State_CA
    matches = [orig for orig in known_originals if encoded_name.startswith(orig + "_") or encoded_name.startswith(orig + "=")]
    if matches:
        return max(matches, key=len)
    return encoded_name


def extract_feature_importance(
    model: LGBMClassifier,
    encoded_names: Sequence[str],
    original_attributes: Sequence[str],
    experiment_id: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Extract encoded-level and original-attribute-aggregated gain & split feature importances."""
    gain = np.asarray(model.booster_.feature_importance(importance_type="gain"), dtype=np.float64)
    split = np.asarray(model.booster_.feature_importance(importance_type="split"), dtype=np.float64)
    if len(encoded_names) != len(gain):
        raise ValueError(f"Feature name count mismatch: {len(encoded_names)} vs {len(gain)}")

    orig_mapped = [map_encoded_to_original_feature(n, original_attributes) for n in encoded_names]
    enc_df = pd.DataFrame(
        dict(
            experiment_id=experiment_id,
            encoded_feature=list(encoded_names),
            original_attribute=orig_mapped,
            gain_importance=gain,
            split_importance=split,
            gain_share_pct=np.where(gain.sum() > 0, 100.0 * gain / gain.sum(), 0.0),
            split_share_pct=np.where(split.sum() > 0, 100.0 * split / split.sum(), 0.0),
        )
    )

    agg_df = (
        enc_df.groupby(["experiment_id", "original_attribute"], as_index=False)[["gain_importance", "split_importance"]]
        .sum()
        .sort_values("gain_importance", ascending=False)
        .reset_index(drop=True)
    )
    tot_g = agg_df["gain_importance"].sum()
    tot_s = agg_df["split_importance"].sum()
    agg_df["gain_share_pct"] = np.where(tot_g > 0, 100.0 * agg_df["gain_importance"] / tot_g, 0.0)
    agg_df["split_share_pct"] = np.where(tot_s > 0, 100.0 * agg_df["split_importance"] / tot_s, 0.0)
    return enc_df, agg_df
