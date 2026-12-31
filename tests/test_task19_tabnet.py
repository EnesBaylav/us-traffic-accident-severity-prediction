"""Unit fixtures for TASK-19 TabNet training, class-weighted loss, and attention masks."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
from pytorch_tabnet.tab_model import TabNetClassifier

from lgbm_optuna_utils import evaluate_lgbm_predictions
from tabnet_utils import (
    extract_and_validate_masks,
    fit_tabnet_model,
    validate_tabnet_input,
)
from utility_evaluation import CLASSES, align_probabilities
from utility_pool_builder import set_validation_access, task16_guard


def run_task19_fixtures() -> dict:
    results = {}
    rng = np.random.default_rng(19)
    n_tr, n_ev = 160, 80
    x_tr = rng.normal(size=(n_tr, 6)).astype(np.float64)
    x_ev = rng.normal(size=(n_ev, 6)).astype(np.float64)
    x_tr[:, 0] = rng.integers(0, 4, size=n_tr)
    x_ev[:, 0] = rng.integers(0, 4, size=n_ev)
    y_tr = np.repeat(CLASSES, n_tr // 4)
    y_ev = np.repeat(CLASSES, n_ev // 4)
    for i, c in enumerate(CLASSES):
        x_tr[y_tr == c, 1 + (i % 4)] += 2.0
        x_ev[y_ev == c, 1 + (i % 4)] += 2.0

    # Fixture 1: Input validation preserves integer cat IDs and catches out-of-range
    x_tr_f32 = validate_tabnet_input(x_tr, cat_idxs=[0], cat_dims=[4], expected_cols=6)
    x_ev_f32 = validate_tabnet_input(x_ev, cat_idxs=[0], cat_dims=[4], expected_cols=6)
    bad_x = x_tr.copy()
    bad_x[0, 0] = 5
    try:
        validate_tabnet_input(bad_x, cat_idxs=[0], cat_dims=[4], expected_cols=6)
        raise AssertionError("Should reject out-of-range categorical index")
    except ValueError:
        pass
    results["fixture_1_categorical_validation"] = "PASS"

    # Fixture 2: Explicit weighted CrossEntropyLoss + internal mapping + weights=0 (no weighted sampling)
    fit_out = fit_tabnet_model(
        arch_id="T19-A_COMPACT",
        cat_idxs=[0],
        cat_dims=[4],
        x_train=x_tr_f32,
        y_train=y_tr,
        x_eval=x_ev_f32,
        y_eval=y_ev,
        class_weight_exponent=0.50,
        max_epochs=2,
        seed=42,
    )
    clf = fit_out["model"]
    assert fit_out["completed_epochs"] == 2
    assert fit_out["nonfinite_parameters"] == 0 and fit_out["nonfinite_loss_events"] == 0
    assert [int(c) for c in clf.classes_] == [1, 2, 3, 4]
    results["fixture_2_weighted_loss_and_label_order"] = "PASS"

    # Fixture 3: Probability alignment & metrics
    proba = align_probabilities(clf, clf.predict_proba(x_ev_f32), classes=CLASSES)
    pred = np.asarray(clf.predict(x_ev_f32), dtype=np.int64)
    ev = evaluate_lgbm_predictions(y_ev, pred, proba, classes=CLASSES)
    assert np.isfinite(ev["multiclass_log_loss"]) and 0.0 <= ev["macro_f1"] <= 1.0
    results["fixture_3_probability_alignment_metrics"] = "PASS"

    # Fixture 4: Input-level attention mask reduction (shape (N, 6), NOT embedding-expanded (N, 7))
    f_names = ["Cat0", "Num1", "Num2", "Num3", "Num4", "Num5"]
    mask_res = extract_and_validate_masks(
        clf, x_ev_f32[:16], f_names, n_steps=3, experiment_id="FIXTURE", sample_kind="UNIFORM"
    )
    assert mask_res["m_explain"].shape == (16, 6)
    assert all(mask_res["step_masks"][s].shape == (16, 6) for s in range(3))
    assert mask_res["global_feature_importances"].shape == (6,)
    results["fixture_4_mask_input_level_reduction"] = "PASS"

    # Fixture 5: save_model / load_model prediction & probability equivalence
    with tempfile.TemporaryDirectory() as td:
        base = Path(td) / "tabnet_fix"
        saved_zip = clf.save_model(str(base))
        reloaded = TabNetClassifier()
        reloaded.load_model(saved_zip)
        assert np.array_equal(reloaded.predict(x_ev_f32), pred)
        assert np.allclose(reloaded.predict_proba(x_ev_f32), proba, atol=1e-6)
    results["fixture_5_save_load_equivalence"] = "PASS"

    # Fixture 6: Two-phase audit guard blocks VALIDATION during CV and always blocks TEST
    set_validation_access(False)
    for bad in [
        "data/interim/prepared/validation_guarded.parquet",
        "data/interim/prepared/test_guarded.parquet",
        "data/interim/injection/academic_injection_truth.parquet",
    ]:
        try:
            task16_guard(bad)
            raise AssertionError(f"Should have blocked {bad}")
        except PermissionError:
            pass
    results["fixture_6_two_phase_guard"] = "PASS"

    return results
