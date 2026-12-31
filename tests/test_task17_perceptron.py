"""Unit fixtures for TASK-17 Perceptron training and decision-score evaluation."""

from __future__ import annotations

import tempfile
from pathlib import Path

import joblib
import numpy as np
from scipy import sparse

from perceptron_evaluation import (
    CLASSES,
    align_decision_scores,
    compute_class_weights,
    compute_ovr_perceptron_loss,
    evaluate_decision_scores,
    train_incremental_perceptron,
)
from utility_pool_builder import set_validation_access, task16_guard


def run_task17_fixtures() -> dict:
    results = {}
    rng = np.random.default_rng(17)
    n_per = 40
    x_tr = sparse.csr_matrix(rng.normal(size=(n_per * 4, 8)))
    y_tr = np.repeat(CLASSES, n_per)
    x_ev = sparse.csr_matrix(rng.normal(size=(80, 8)))
    y_ev = np.repeat(CLASSES, 20)
    # Inject linear signal
    x_tr_d = x_tr.toarray()
    x_ev_d = x_ev.toarray()
    for idx, c in enumerate(CLASSES):
        x_tr_d[y_tr == c, idx] += 2.5
        x_ev_d[y_ev == c, idx] += 2.5
    x_tr = sparse.csr_matrix(x_tr_d)
    x_ev = sparse.csr_matrix(x_ev_d)

    # Fixture 1: Epoch continuation & deterministic replay
    run1 = train_incremental_perceptron(
        x_tr, y_tr, eta0=0.01, penalty="l2", alpha=0.0001, max_epochs=5,
        checkpoints=(1, 5), seed=42, x_eval=x_ev, y_eval=y_ev,
    )
    run2 = train_incremental_perceptron(
        x_tr, y_tr, eta0=0.01, penalty="l2", alpha=0.0001, max_epochs=5,
        checkpoints=(1, 5), seed=42, x_eval=x_ev, y_eval=y_ev,
    )
    assert np.array_equal(run1["model"].coef_, run2["model"].coef_)
    assert len(run1["history"]) == 2 and run1["history"][-1]["epoch"] == 5
    assert run1["history"][-1]["nonfinite_coefficients"] == 0
    results["fixture_1_epoch_continuation_determinism"] = "PASS"

    # Fixture 2: Class weighting formulas (BALANCED & normalized SQRT_BALANCED)
    y_imb = np.array([1] * 5 + [2] * 50 + [3] * 30 + [4] * 15)
    sw_bal, w_bal = compute_class_weights(y_imb, "BALANCED")
    assert np.isclose(w_bal[1], 100.0 / (4 * 5))
    assert np.isclose(w_bal[2], 100.0 / (4 * 50))
    sw_sqrt, w_sqrt = compute_class_weights(y_imb, "SQRT_BALANCED")
    assert np.isclose(np.mean(sw_sqrt), 1.0, atol=1e-12)
    assert w_sqrt[1] > w_sqrt[4] > w_sqrt[3] > w_sqrt[2]
    results["fixture_2_class_weighting_formulas"] = "PASS"

    # Fixture 3: Decision score alignment & OvR loss diagnostic
    raw_scores = align_decision_scores(run1["model"], run1["model"].decision_function(x_ev), classes=CLASSES)
    loss_val = compute_ovr_perceptron_loss(y_ev, raw_scores, classes=CLASSES)
    assert np.isfinite(loss_val) and loss_val >= 0.0
    results["fixture_3_score_alignment_and_loss"] = "PASS"

    # Fixture 4: Decision-score metrics (OvR ROC-AUC, distinct AP & trap PR-AUC, TP/FP)
    y_pred = run1["model"].predict(x_ev)
    m = evaluate_decision_scores(y_ev, y_pred, raw_scores, classes=CLASSES)
    assert m["score_semantics"] == "RAW_DECISION_FUNCTION_SCORES_NOT_PROBABILITIES"
    assert m["macro_f1"] > 0.5 and m["macro_ovr_roc_auc"] > 0.7
    assert "macro_average_precision" in m and "macro_trapezoidal_pr_auc" in m
    assert all("true_positives" in r and "false_positives" in r for r in m["per_class"])
    results["fixture_4_decision_score_metrics"] = "PASS"

    # Fixture 5: Serialization save/load exact equivalence
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "perceptron.joblib"
        joblib.dump(run1["model"], p)
        loaded = joblib.load(p)
        assert np.array_equal(loaded.predict(x_ev), y_pred)
        assert np.array_equal(loaded.decision_function(x_ev), raw_scores)
    results["fixture_5_serialization_equivalence"] = "PASS"

    # Fixture 6: Two-phase guard blocks VALIDATION during grid search & always blocks TEST
    set_validation_access(False)
    for blocked in [
        "data/interim/prepared/validation_guarded.parquet",
        "data/interim/prepared/test_guarded.parquet",
        "data/interim/injection/academic_injection_truth.parquet",
    ]:
        try:
            task16_guard(blocked)
            raise AssertionError(f"Should have blocked {blocked}")
        except PermissionError:
            pass
    results["fixture_6_two_phase_guard"] = "PASS"

    return results
