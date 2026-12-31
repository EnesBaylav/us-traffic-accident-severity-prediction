"""Unit fixtures for TASK-21 final locked TEST evaluation."""

from __future__ import annotations

import numpy as np

from final_test_utils import (
    authorize_test_access,
    calendar_week_block_bootstrap_macro_f1,
    task21_guard,
)
from lgbm_optuna_utils import evaluate_lgbm_predictions
from perceptron_evaluation import evaluate_decision_scores
from utility_evaluation import CLASSES


def run_task21_fixtures() -> dict:
    results = {}

    # Fixture 1: TASK-21 guard enforces preflight TEST gate and always blocks raw CSV/DuckDB/truth/train_raw
    authorize_test_access(False)
    for bad in [
        "data/raw/US_Accidents_March23.csv",
        "data/interim/working.duckdb",
        "data/interim/injection/academic_injection_truth.parquet",
        "data/interim/working_dataset/train_raw.parquet",
        "data/interim/working_dataset/test_raw.parquet",
    ]:
        try:
            task21_guard(bad)
            raise AssertionError(f"Should have blocked {bad}")
        except PermissionError:
            pass
    authorize_test_access(True)
    task21_guard("data/interim/working_dataset/test_raw.parquet")
    for still_bad in [
        "data/interim/working_dataset/train_raw.parquet",
        "data/interim/injection/academic_injection_truth.parquet",
    ]:
        try:
            task21_guard(still_bad)
            raise AssertionError(f"Should remain blocked: {still_bad}")
        except PermissionError:
            pass
    authorize_test_access(False)
    results["fixture_1_task21_guard"] = "PASS"

    # Fixture 2: Probability vs raw decision-score semantics
    rng = np.random.default_rng(21)
    y_t = np.repeat(CLASSES, 25)
    raw_scores = rng.normal(size=(100, 4))
    for i, c in enumerate(CLASSES):
        raw_scores[y_t == c, i] += 2.0
    y_pred = np.array(CLASSES)[np.argmax(raw_scores, axis=1)]
    ev_perc = evaluate_decision_scores(y_t, y_pred, raw_scores, classes=CLASSES)
    assert ev_perc["score_semantics"] == "RAW_DECISION_FUNCTION_SCORES_NOT_PROBABILITIES"
    assert "multiclass_log_loss" not in ev_perc

    exp_s = np.exp(raw_scores - raw_scores.max(axis=1, keepdims=True))
    proba = exp_s / exp_s.sum(axis=1, keepdims=True)
    ev_prob = evaluate_lgbm_predictions(y_t, y_pred, proba, classes=CLASSES)
    assert np.isfinite(ev_prob["multiclass_log_loss"])
    results["fixture_2_score_and_probability_semantics"] = "PASS"

    # Fixture 3: Calendar-week block paired bootstrap determinism
    weeks = [f"2022-W{(i // 10) + 1:02d}" for i in range(100)]
    y_dummy = np.full(100, 2, dtype=np.int64)
    b1 = calendar_week_block_bootstrap_macro_f1(y_t, y_pred, y_dummy, weeks, n_boot=100, seed=42)
    b2 = calendar_week_block_bootstrap_macro_f1(y_t, y_pred, y_dummy, weeks, n_boot=100, seed=42)
    assert b1 == b2 and b1["observed_delta_macro_f1"] > 0.0 and b1["n_weeks"] == 10
    results["fixture_3_calendar_week_block_bootstrap"] = "PASS"

    # Fixture 4: Constant-score Dummy metrics reconcile cleanly
    dummy_proba = np.tile([0.0, 1.0, 0.0, 0.0], (100, 1))
    ev_dum = evaluate_lgbm_predictions(y_t, y_dummy, dummy_proba, classes=CLASSES)
    assert np.isclose(ev_dum["balanced_accuracy"], 0.25)
    assert set(ev_dum["zero_predicted_classes"]) == {1, 3, 4}
    results["fixture_4_dummy_constant_score_handling"] = "PASS"

    return results
