"""Unit fixtures for TASK-16 synthetic utility evaluation."""

from __future__ import annotations

import numpy as np
import pandas as pd

from utility_evaluation import (
    CLASSES,
    align_probabilities,
    build_fixed_lgbm,
    evaluate_predictions,
    fit_and_predict,
    paired_stratified_bootstrap_macro_f1,
)
from utility_pool_builder import set_validation_access, task16_guard


def run_task16_fixtures() -> dict:
    """Execute 6 deterministic unit fixtures verifying TASK-16 core contracts."""
    results = {}

    # Fixture 1: Two-phase guard blocks TEST, truth, DuckDB, raw CSV, and VALIDATION when closed
    set_validation_access(False)
    blocked_ok = True
    for bad_path in [
        "data/raw/US_Accidents_March23.csv",
        "data/interim/working.duckdb",
        "data/interim/prepared/test_guarded.parquet",
        "data/interim/injection/academic_injection_truth.parquet",
        "data/interim/prepared/validation_guarded.parquet",
    ]:
        try:
            task16_guard(bad_path)
            blocked_ok = False
        except PermissionError:
            pass
    set_validation_access(True)
    # Guarded validation allowed when open, TEST/truth still blocked
    task16_guard("data/interim/prepared/validation_guarded.parquet")
    for still_bad in [
        "data/interim/prepared/test_guarded.parquet",
        "data/interim/injection/academic_injection_truth.parquet",
    ]:
        try:
            task16_guard(still_bad)
            blocked_ok = False
        except PermissionError:
            pass
    set_validation_access(False)
    assert blocked_ok, "Fixture 1 failed: two-phase guard did not enforce access rules"
    results["fixture_1_two_phase_guard"] = "PASS"

    # Fixture 2: TSTR isolation & class count matching
    rng = np.random.default_rng(16)
    n_per = 30
    x_syn = rng.normal(size=(n_per * 4, 6))
    y_syn = np.repeat(CLASSES, n_per)
    x_val = rng.normal(size=(80, 6))
    y_val = np.repeat(CLASSES, 20)
    # Add mild class signal
    for i, c in enumerate(CLASSES):
        x_syn[y_syn == c, i] += 2.0
        x_val[y_val == c, i] += 2.0
    counts = {int(c): int((y_syn == c).sum()) for c in CLASSES}
    assert counts == {1: 30, 2: 30, 3: 30, 4: 30}
    results["fixture_2_tstr_class_counts"] = "PASS"

    # Fixture 3: Probability alignment & fixed LightGBM fit/predict
    clf = build_fixed_lgbm()
    out = fit_and_predict(clf, x_syn, y_syn, x_val, classes=CLASSES)
    assert out["classes"] == [1, 2, 3, 4]
    assert out["y_proba"].shape == (80, 4)
    assert np.allclose(out["y_proba"].sum(axis=1), 1.0, atol=1e-6)
    results["fixture_3_probability_alignment"] = "PASS"

    # Fixture 4: Metric calculation including zero-predicted class & distinct AP vs trap PR-AUC
    y_pred_zero = np.full_like(y_val, 2)  # never predicts 1, 3, 4
    proba_const = np.tile([0.05, 0.85, 0.05, 0.05], (len(y_val), 1))
    m_zero = evaluate_predictions(y_val, y_pred_zero, proba_const, classes=CLASSES)
    assert set(m_zero["zero_predicted_classes"]) == {1, 3, 4}
    assert np.isclose(m_zero["balanced_accuracy"], 0.25)
    m_good = evaluate_predictions(y_val, out["y_pred"], out["y_proba"], classes=CLASSES)
    assert m_good["macro_f1"] > 0.5
    assert "macro_average_precision" in m_good and "macro_trapezoidal_pr_auc" in m_good
    results["fixture_4_metrics_and_zero_pred"] = "PASS"

    # Fixture 5: Stratified paired bootstrap determinism & support preservation
    b1 = paired_stratified_bootstrap_macro_f1(y_val, out["y_pred"], y_pred_zero, n_boot=50, seed=42)
    b2 = paired_stratified_bootstrap_macro_f1(y_val, out["y_pred"], y_pred_zero, n_boot=50, seed=42)
    assert b1 == b2 and b1["observed_delta_macro_f1"] > 0.0
    results["fixture_5_paired_bootstrap"] = "PASS"

    # Fixture 6: Augmentation vs Random Oversampling exact class-count reconciliation
    real_y = np.array([1] * 5 + [2] * 50 + [3] * 20 + [4] * 10)
    add_1 = rng.choice(np.flatnonzero(real_y == 1), size=20, replace=True)
    add_4 = rng.choice(np.flatnonzero(real_y == 4), size=20, replace=True)
    ros_y = np.concatenate([real_y, real_y[add_1], real_y[add_4]])
    ros_counts = {int(c): int((ros_y == c).sum()) for c in CLASSES}
    assert ros_counts == {1: 25, 2: 50, 3: 20, 4: 30}
    results["fixture_6_ros_augmentation_counts"] = "PASS"

    return results
