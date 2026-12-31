"""TASK-21 authorized single-shot TEST guard, unknown-category audit, and block bootstrap."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

import feature_engineering_io as io
from utility_evaluation import CLASSES

_TEST_ACCESS_AUTHORIZED = False
ALLOWED_TEST_RAW = "data/interim/working_dataset/test_raw.parquet"


def authorize_test_access(allowed: bool) -> None:
    global _TEST_ACCESS_AUTHORIZED
    _TEST_ACCESS_AUTHORIZED = bool(allowed)


def task21_guard(path) -> None:
    """Strict TASK-21 guard: blocks raw CSV, DuckDB, truth, and raw train/val; allows test_raw ONLY when authorized."""
    p = str(path).replace("\\", "/").lower()
    if ".duckdb" in p or (p.endswith(".csv") and "us_accidents" in p):
        raise PermissionError(f"TASK21 raw CSV / full DuckDB forbidden: {path}")
    if "/reconstruction_benchmark/" in p or "/validation_outputs/" in p or "truth" in p:
        raise PermissionError(f"TASK21 truth/benchmark path forbidden: {path}")
    if p.endswith("_raw.parquet"):
        try:
            rel = str(Path(path).resolve().relative_to(io.ROOT.resolve())).replace("\\", "/").lower()
        except Exception:
            rel = p
        if rel == ALLOWED_TEST_RAW:
            if not _TEST_ACCESS_AUTHORIZED:
                raise PermissionError("TASK21 TEST access attempted before preflight authorization")
            return
        raise PermissionError(f"TASK21 raw non-TEST partition forbidden: {path}")


def task21_hook(event, args) -> None:
    if event == "open" and args and isinstance(args[0], (str, bytes)):
        task21_guard(args[0])


def count_unknown_categories(features_df: pd.DataFrame, pipeline) -> dict[str, int]:
    """Count non-missing TEST categorical values absent from the frozen pipeline vocabulary."""
    maps = pipeline.representation_.maps_
    out = {}
    for col, vocab in maps.items():
        if col in features_df.columns:
            s = features_df[col].dropna().astype(str)
            out[col] = int((~s.isin(vocab)).sum())
    return out


def calendar_week_block_bootstrap_macro_f1(
    y_true: np.ndarray,
    pred_cand: np.ndarray,
    pred_ref: np.ndarray,
    week_keys: Sequence[str],
    n_boot: int = 1000,
    seed: int = 42,
    classes: Sequence[int] = CLASSES,
) -> dict:
    """Calendar-week block paired bootstrap on Macro F1 difference (cand - ref)."""
    y_t = np.asarray(y_true, dtype=np.int64)
    p_c = np.asarray(pred_cand, dtype=np.int64)
    p_r = np.asarray(pred_ref, dtype=np.int64)
    cls_list = [int(c) for c in classes]
    n_cls = len(cls_list)

    obs_c = float(f1_score(y_t, p_c, labels=cls_list, average="macro", zero_division=0))
    obs_r = float(f1_score(y_t, p_r, labels=cls_list, average="macro", zero_division=0))
    obs_delta = obs_c - obs_r

    # Pre-aggregate per-week confusion counts (TP, true_cnt, pred_cnt) for ultra-fast block bootstrap!
    w_series = pd.Series(week_keys)
    unique_weeks = sorted(w_series.unique().tolist())
    n_weeks = len(unique_weeks)
    c_to_i = {c: i for i, c in enumerate(cls_list)}
    yt_i = np.array([c_to_i[v] for v in y_t], dtype=np.int64)
    pc_i = np.array([c_to_i[v] for v in p_c], dtype=np.int64)
    pr_i = np.array([c_to_i[v] for v in p_r], dtype=np.int64)

    w_true = np.zeros((n_weeks, n_cls), dtype=np.int64)
    w_tp_c = np.zeros((n_weeks, n_cls), dtype=np.int64)
    w_pr_c = np.zeros((n_weeks, n_cls), dtype=np.int64)
    w_tp_r = np.zeros((n_weeks, n_cls), dtype=np.int64)
    w_pr_r = np.zeros((n_weeks, n_cls), dtype=np.int64)

    for wi, wk in enumerate(unique_weeks):
        m = (w_series == wk).to_numpy()
        y_w, c_w, r_w = yt_i[m], pc_i[m], pr_i[m]
        for k in range(n_cls):
            yk = y_w == k
            ck = c_w == k
            rk = r_w == k
            w_true[wi, k] = int(np.sum(yk))
            w_tp_c[wi, k] = int(np.sum(yk & ck))
            w_pr_c[wi, k] = int(np.sum(ck))
            w_tp_r[wi, k] = int(np.sum(yk & rk))
            w_pr_r[wi, k] = int(np.sum(rk))

    rng = np.random.default_rng(seed)
    deltas = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        sel = rng.integers(0, n_weeks, size=n_weeks)
        t_sum = w_true[sel].sum(axis=0)
        tpc = w_tp_c[sel].sum(axis=0)
        prc = w_pr_c[sel].sum(axis=0)
        tpr = w_tp_r[sel].sum(axis=0)
        prr = w_pr_r[sel].sum(axis=0)

        denom_c = t_sum + prc
        denom_r = t_sum + prr
        f1_c = np.mean(np.divide(2.0 * tpc, denom_c, out=np.zeros_like(denom_c, dtype=float), where=denom_c > 0))
        f1_r = np.mean(np.divide(2.0 * tpr, denom_r, out=np.zeros_like(denom_r, dtype=float), where=denom_r > 0))
        deltas[b] = float(f1_c - f1_r)

    return dict(
        observed_delta_macro_f1=round(obs_delta, 6),
        block_boot_mean_delta=round(float(np.mean(deltas)), 6),
        block_boot_std_delta=round(float(np.std(deltas, ddof=1)), 6),
        block_ci95_low=round(float(np.percentile(deltas, 2.5)), 6),
        block_ci95_high=round(float(np.percentile(deltas, 97.5)), 6),
        block_prob_delta_gt_zero=round(float(np.mean(deltas > 0.0)), 4),
        n_weeks=n_weeks,
        n_boot=int(n_boot),
        seed=int(seed),
    )


def transform_authorized_test_mixed_type(pipe, features_df: pd.DataFrame, metadata_df: pd.DataFrame, test_ids: np.ndarray):
    """Apply a frozen FULL_TRAIN UnifiedPreprocessor imputer & temporal derivation to authorized TEST rows without modifying frozen TASK-12 guards."""
    from unified_preprocessing import CompletedMixed, membership_sha256, temporal_features

    pipe._ready()
    if pipe.config.fit_scope != "FULL_TRAIN":
        raise PermissionError("Final TEST transform requires a FULL_TRAIN frozen pipeline.")
    selected = features_df[pipe.base_columns].copy()
    if not selected.index.is_unique or len(selected) != len(test_ids) or not np.array_equal(selected.index.to_numpy(dtype="int64"), test_ids):
        raise PermissionError("Authorized TEST index/order mismatch.")
    num_cols = set(pipe.representation_.numeric_)
    bool_cols = set(pipe.representation_.boolean_)
    for c in pipe.base_columns:
        v = selected[c].dropna()
        if c in num_cols:
            if pd.api.types.is_bool_dtype(v) or not pd.api.types.is_numeric_dtype(v) or not np.isfinite(v.to_numpy(dtype=float)).all():
                raise ValueError("Prepared TEST numeric dtype/nonfinite violation: " + c)
        elif c in bool_cols:
            if not v.isin([False, True, 0, 1]).all():
                raise ValueError("Prepared TEST Boolean domain violation: " + c)
        elif not v.map(lambda z: isinstance(z, str)).all():
            raise ValueError("Prepared TEST categorical type violation: " + c)
    completed = pipe._complete(selected)
    _, components = temporal_features(metadata_df["Start_Time"])
    result = CompletedMixed(
        completed,
        components,
        pipe.config.feature_set,
        "REAL_IMPUTED",
        dict(
            origin="REAL_IMPUTED_NOT_ALL_OBSERVED",
            real_membership_sha256=membership_sha256(completed.index),
            real_row_count=len(completed),
            row_linkage="TEST raw_row_index retained only in index/sidecars; not a model feature",
            source_view="GUARDED_ORIGINAL",
            role="TEST",
            source_reference="TASK21_AUTHORIZED_FINAL_TEST",
            imputation_method=pipe.config.imputation,
            fit_membership_sha256=pipe.provenance_["fit_membership_sha256"],
        ),
    )
    pipe._validate_completed(result)
    return result
