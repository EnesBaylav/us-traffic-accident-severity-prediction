"""TASK-19 TabNet training, explicit loss weighting, custom metrics, and attention mask utilities."""

from __future__ import annotations

import random
import time
from typing import Sequence

import numpy as np
import torch
from pytorch_tabnet.callbacks import Callback
from pytorch_tabnet.metrics import Metric
from pytorch_tabnet.tab_model import TabNetClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

from lgbm_optuna_utils import compute_gamma_weights
from utility_evaluation import CLASSES

ARCH_CONFIGS = {
    "T19-A_COMPACT": dict(n_d=8, n_a=8, n_steps=3),
    "T19-B_MEDIUM": dict(n_d=16, n_a=16, n_steps=3),
}

COMMON_INIT_PARAMS = dict(
    gamma=1.3,
    lambda_sparse=0.001,
    cat_emb_dim=2,
    n_shared=2,
    n_independent=2,
    momentum=0.02,
    mask_type="sparsemax",
    optimizer_fn=torch.optim.Adam,
    optimizer_params=dict(lr=0.02),
    scheduler_fn=None,
    seed=42,
    device_name="cpu",
    verbose=0,
)

COMMON_FIT_PARAMS = dict(
    max_epochs=15,
    patience=0,
    batch_size=2048,
    virtual_batch_size=256,
    num_workers=0,
    pin_memory=False,
    weights=0,
    drop_last=False,
    warm_start=False,
)


def set_tabnet_determinism(seed: int = 42, cpu_threads: int = 4) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(cpu_threads)


def validate_tabnet_input(
    x: np.ndarray,
    cat_idxs: Sequence[int],
    cat_dims: Sequence[int],
    expected_cols: int,
) -> np.ndarray:
    """Cast dense TabNet array to float32 while verifying exact integer cat IDs and zero nonfinite."""
    arr = np.asarray(x)
    if arr.ndim != 2 or arr.shape[1] != expected_cols:
        raise ValueError(f"Expected 2D array with {expected_cols} cols, got {arr.shape}")
    arr_f32 = arr.astype(np.float32, copy=False)
    if not np.all(np.isfinite(arr_f32)):
        raise ValueError("Non-finite values detected in TabNet input array")
    for idx, dim in zip(cat_idxs, cat_dims):
        col_orig = arr[:, idx]
        col_f32 = arr_f32[:, idx]
        if not np.array_equal(col_orig.astype(np.int64), col_f32.astype(np.int64)):
            raise ValueError(f"Float32 conversion altered categorical IDs at col {idx}")
        if np.any(col_f32 != np.floor(col_f32)):
            raise ValueError(f"Non-integer categorical IDs at col {idx}")
        if np.any(col_f32 < 0) or np.any(col_f32 >= int(dim)):
            raise ValueError(f"Categorical ID out of [0, {dim - 1}] at col {idx}")
    return arr_f32


class MacroF1Metric(Metric):
    def __init__(self):
        self._name = "macro_f1"
        self._maximize = True

    def __call__(self, y_true, y_score):
        y_pred = np.argmax(y_score, axis=1)
        return float(f1_score(y_true, y_pred, labels=[0, 1, 2, 3], average="macro", zero_division=0))


class BalAccMetric(Metric):
    def __init__(self):
        self._name = "bal_acc"
        self._maximize = True

    def __call__(self, y_true, y_score):
        y_pred = np.argmax(y_score, axis=1)
        return float(balanced_accuracy_score(y_true, y_pred))


class AccMetric(Metric):
    def __init__(self):
        self._name = "acc"
        self._maximize = True

    def __call__(self, y_true, y_score):
        y_pred = np.argmax(y_score, axis=1)
        return float(accuracy_score(y_true, y_pred))


class EpochStatsCallback(Callback):
    """Records exact per-epoch wall duration and nonfinite parameter/loss checks."""

    def __init__(self):
        super().__init__()
        self.epoch_durations: list[float] = []
        self.nonfinite_events: int = 0
        self._t0: float = 0.0

    def on_epoch_begin(self, epoch, logs=None):
        self._t0 = time.perf_counter()

    def on_epoch_end(self, epoch, logs=None):
        self.epoch_durations.append(round(time.perf_counter() - self._t0, 4))
        if logs:
            for v in logs.values():
                if isinstance(v, (int, float, np.floating)) and not np.isfinite(v):
                    self.nonfinite_events += 1


def build_tabnet_classifier(arch_id: str, cat_idxs: Sequence[int], cat_dims: Sequence[int], seed: int = 42) -> TabNetClassifier:
    if arch_id not in ARCH_CONFIGS:
        raise ValueError(f"Unknown TabNet architecture: {arch_id}")
    set_tabnet_determinism(seed=seed, cpu_threads=4)
    params = dict(COMMON_INIT_PARAMS)
    params.update(ARCH_CONFIGS[arch_id])
    params["cat_idxs"] = [int(i) for i in cat_idxs]
    params["cat_dims"] = [int(d) for d in cat_dims]
    params["seed"] = int(seed)
    return TabNetClassifier(**params)


def build_weighted_ce_loss(y_train: np.ndarray, exponent: float) -> tuple[torch.nn.Module, dict[int, float]]:
    """Build explicit class-weighted CrossEntropyLoss aligned with internal order [1->0, 2->1, 3->2, 4->3]."""
    _, w_map = compute_gamma_weights(y_train, float(exponent), classes=CLASSES)
    if float(exponent) == 0.0:
        return torch.nn.CrossEntropyLoss(), w_map
    w_tensor = torch.tensor([w_map[1], w_map[2], w_map[3], w_map[4]], dtype=torch.float32)
    return torch.nn.CrossEntropyLoss(weight=w_tensor), w_map


def count_model_parameters(clf: TabNetClassifier) -> tuple[int, int]:
    """Return (total_trainable_params, nonfinite_param_count)."""
    total = 0
    nonfinite = 0
    for p in clf.network.parameters():
        total += int(p.numel())
        nonfinite += int((~torch.isfinite(p.detach())).sum().item())
    return total, nonfinite


def verify_internal_class_mapping(clf: TabNetClassifier) -> None:
    cls_list = [int(c) for c in clf.classes_]
    if cls_list != [1, 2, 3, 4]:
        raise ValueError(f"TabNet classes_ mismatch: {cls_list}")
    expected_map = {1: 0, 2: 1, 3: 2, 4: 3}
    actual_map = {int(k): int(v) for k, v in clf.target_mapper.items()}
    if actual_map != expected_map:
        raise ValueError(f"TabNet target_mapper mismatch: {actual_map} vs {expected_map}")


def fit_tabnet_model(
    arch_id: str,
    cat_idxs: Sequence[int],
    cat_dims: Sequence[int],
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_eval: np.ndarray | None = None,
    y_eval: np.ndarray | None = None,
    class_weight_exponent: float = 0.0,
    max_epochs: int = 15,
    seed: int = 42,
) -> dict:
    """Train TabNetClassifier with fixed contract, explicit weighted CrossEntropyLoss, and no early stopping."""
    clf = build_tabnet_classifier(arch_id, cat_idxs, cat_dims, seed=seed)
    loss_fn, w_map = build_weighted_ce_loss(y_train, class_weight_exponent)
    cb = EpochStatsCallback()

    fit_kw = dict(COMMON_FIT_PARAMS)
    fit_kw["max_epochs"] = int(max_epochs)
    fit_kw["loss_fn"] = loss_fn
    fit_kw["callbacks"] = [cb]

    if x_eval is not None and y_eval is not None:
        fit_kw["eval_set"] = [(x_eval, y_eval)]
        fit_kw["eval_name"] = ["eval"]
        fit_kw["eval_metric"] = ["logloss", MacroF1Metric, BalAccMetric, AccMetric]

    t0 = time.perf_counter()
    clf.fit(x_train, y_train, **fit_kw)
    fit_seconds = round(time.perf_counter() - t0, 4)

    verify_internal_class_mapping(clf)
    param_count, nonfinite_params = count_model_parameters(clf)

    hist = clf.history.history
    n_ep = len(hist.get("loss", []))
    epoch_rows = []
    for ep_i in range(n_ep):
        row = dict(
            epoch=ep_i + 1,
            train_objective_loss=round(float(hist["loss"][ep_i]), 6),
            epoch_seconds=cb.epoch_durations[ep_i] if ep_i < len(cb.epoch_durations) else np.nan,
            nonfinite_events=int(cb.nonfinite_events),
            parameter_count=param_count,
            nonfinite_parameters=nonfinite_params,
        )
        if x_eval is not None:
            row["eval_logloss"] = round(float(hist["eval_logloss"][ep_i]), 6)
            row["eval_macro_f1"] = round(float(hist["eval_macro_f1"][ep_i]), 6)
            row["eval_balanced_accuracy"] = round(float(hist["eval_bal_acc"][ep_i]), 6)
            row["eval_accuracy"] = round(float(hist["eval_acc"][ep_i]), 6)
        epoch_rows.append(row)

    return dict(
        model=clf,
        fit_seconds=fit_seconds,
        completed_epochs=n_ep,
        class_weights=w_map,
        parameter_count=param_count,
        nonfinite_parameters=nonfinite_params,
        nonfinite_loss_events=int(cb.nonfinite_events),
        epoch_history=epoch_rows,
        drop_last_used=False,
        actual_train_rows_used=int(len(x_train)),
    )


def extract_and_validate_masks(
    clf: TabNetClassifier,
    x_sample: np.ndarray,
    feature_names: Sequence[str],
    n_steps: int,
    experiment_id: str,
    sample_kind: str,
) -> dict:
    """Extract input-level TabNet explain() masks (already reduced by pytorch-tabnet) and validate."""
    t0 = time.perf_counter()
    m_explain, masks_dict = clf.explain(x_sample, normalize=False)
    explain_seconds = round(time.perf_counter() - t0, 4)

    n_rows, n_feats = x_sample.shape
    if m_explain.shape != (n_rows, n_feats):
        raise ValueError(f"M_explain shape mismatch: {m_explain.shape} vs {(n_rows, n_feats)}")
    if len(masks_dict) != n_steps:
        raise ValueError(f"Expected {n_steps} decision steps, got {len(masks_dict)}")
    if not np.all(np.isfinite(m_explain)) or float(m_explain.min()) < -1e-6:
        raise ValueError("Invalid M_explain values (nonfinite or negative)")

    row_sums_m = m_explain.sum(axis=1)
    zero_sum_rows = int(np.sum(row_sums_m <= 1e-12))
    # Safe normalized M_explain (zero-sum rows kept at 0 without division by zero)
    m_norm = np.zeros_like(m_explain, dtype=np.float64)
    pos_mask = row_sums_m > 1e-12
    m_norm[pos_mask] = m_explain[pos_mask] / row_sums_m[pos_mask, None]

    step_summaries = []
    step_arrays = {}
    for step_idx in range(n_steps):
        sm = np.asarray(masks_dict[step_idx], dtype=np.float64)
        if sm.shape != (n_rows, n_feats):
            raise ValueError(f"Step {step_idx} mask shape mismatch: {sm.shape}")
        if not np.all(np.isfinite(sm)) or float(sm.min()) < -1e-6:
            raise ValueError(f"Step {step_idx} mask has nonfinite or negative values")
        sparsity = float(np.mean(sm <= 1e-6))
        rsums = sm.sum(axis=1)
        step_arrays[step_idx] = sm
        step_summaries.append(
            dict(
                experiment_id=experiment_id,
                sample_kind=sample_kind,
                step=step_idx + 1,
                sample_rows=n_rows,
                n_features=n_feats,
                sparsity_fraction=round(sparsity, 6),
                mean_active_features=round(float(np.mean(np.sum(sm > 1e-6, axis=1))), 4),
                mean_row_sum=round(float(np.mean(rsums)), 6),
                min_row_sum=round(float(np.min(rsums)), 6),
                max_row_sum=round(float(np.max(rsums)), 6),
                zero_sum_rows=int(np.sum(rsums <= 1e-12)),
            )
        )

    global_fi = np.asarray(clf.feature_importances_, dtype=np.float64)
    if global_fi.shape != (n_feats,) or not np.all(np.isfinite(global_fi)):
        raise ValueError("Invalid TabNet global feature_importances_")

    return dict(
        m_explain=m_explain.astype(np.float32),
        m_explain_normalized=m_norm.astype(np.float32),
        step_masks={k: v.astype(np.float32) for k, v in step_arrays.items()},
        step_summaries=step_summaries,
        global_feature_importances=global_fi,
        zero_sum_explain_rows=zero_sum_rows,
        explain_seconds=explain_seconds,
        feature_names=list(feature_names),
        reduction_policy="PYTORCH_TABNET_NATIVE_REDUCING_MATRIX_NO_DOUBLE_AGGREGATION",
    )
