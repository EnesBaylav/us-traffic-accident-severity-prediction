"""Unit fixtures for TASK-18 LightGBM + Optuna training & evaluation."""

from __future__ import annotations

import tempfile
from pathlib import Path

import joblib
import numpy as np
import optuna
from scipy import sparse

from lgbm_optuna_utils import (
    BASELINE_ENQUEUE_PARAMS,
    build_lgbm_from_params,
    compute_boosting_learning_curves,
    compute_gamma_weights,
    evaluate_lgbm_predictions,
    extract_feature_importance,
    suggest_lgbm_params,
)
from utility_evaluation import CLASSES, align_probabilities


def run_task18_fixtures() -> dict:
    results = {}
    rng = np.random.default_rng(18)
    x_tr = sparse.csr_matrix(rng.normal(size=(160, 6)))
    y_tr = np.repeat(CLASSES, 40)
    x_ev = sparse.csr_matrix(rng.normal(size=(80, 6)))
    y_ev = np.repeat(CLASSES, 20)
    xd_tr, xd_ev = x_tr.toarray(), x_ev.toarray()
    for i, c in enumerate(CLASSES):
        xd_tr[y_tr == c, i] += 2.0
        xd_ev[y_ev == c, i] += 2.0
    x_tr, x_ev = sparse.csr_matrix(xd_tr), sparse.csr_matrix(xd_ev)

    # Fixture 1: Gamma weight normalization (all 5 gammas)
    y_imb = np.array([1] * 5 + [2] * 50 + [3] * 30 + [4] * 15)
    for g in [0.0, 0.25, 0.50, 0.75, 1.0]:
        sw, wm = compute_gamma_weights(y_imb, g)
        if g == 0.0:
            assert sw is None and all(v == 1.0 for v in wm.values())
        else:
            assert np.isclose(np.mean(sw), 1.0, atol=1e-12)
            assert wm[1] > wm[4] > wm[3] > wm[2]
    results["fixture_1_gamma_weight_normalization"] = "PASS"

    # Fixture 2: Probability alignment, log_loss, TP/FP/FN/TN/FPR, and learning curves
    clf = build_lgbm_from_params(dict(n_estimators=20, learning_rate=0.1, num_leaves=15, max_depth=4))
    clf.fit(x_tr, y_tr)
    proba = align_probabilities(clf, clf.predict_proba(x_ev), classes=CLASSES)
    pred = clf.predict(x_ev)
    ev = evaluate_lgbm_predictions(y_ev, pred, proba, classes=CLASSES)
    assert ev["macro_f1"] > 0.5 and np.isfinite(ev["multiclass_log_loss"])
    assert all("tp" in r and "fpr" in r for r in ev["per_class"])
    lc = compute_boosting_learning_curves(clf, x_tr, y_tr, x_ev, y_ev, step=10)
    assert len(lc) == 3 and lc[-1]["iteration"] == 20 and lc[-1]["total_trees"] == 80
    results["fixture_2_probability_metrics_and_curves"] = "PASS"

    # Fixture 3: Feature importance lineage aggregation preserves exact totals
    enc_names = ["Start_Lat", "Start_Lng", "State_CA", "State_TX", "Weather_Condition_Clear", "Hour_Sin"]
    orig_attrs = ["Start_Lat", "Start_Lng", "State", "Weather_Condition", "Hour_Sin"]
    enc_df, agg_df = extract_feature_importance(clf, enc_names, orig_attrs, "FIXTURE")
    assert np.isclose(enc_df["gain_importance"].sum(), agg_df["gain_importance"].sum())
    assert np.isclose(enc_df["split_importance"].sum(), agg_df["split_importance"].sum())
    assert len(agg_df) == 5
    results["fixture_3_feature_importance_lineage"] = "PASS"

    # Fixture 4: Model serialization save/load exact equivalence
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "lgbm.joblib"
        joblib.dump(clf, p)
        loaded = joblib.load(p)
        assert np.array_equal(loaded.predict(x_ev), pred)
        assert np.allclose(loaded.predict_proba(x_ev), proba, atol=1e-12)
    results["fixture_4_serialization_equivalence"] = "PASS"

    # Fixture 5: SQLite Optuna study enqueue + resume respects total trial budget without re-running completed trials
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        db = Path(td) / "study.db"
        storage_obj = optuna.storages.RDBStorage(url=f"sqlite:///{db.as_posix()}")
        st1 = optuna.create_study(
            study_name="TEST_RESUME",
            storage=storage_obj,
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=42, n_startup_trials=2),
            pruner=optuna.pruners.NopPruner(),
            load_if_exists=True,
        )
        st1.enqueue_trial(BASELINE_ENQUEUE_PARAMS)
        st1.optimize(lambda t: float(suggest_lgbm_params(t)["learning_rate"]), n_trials=2)
        assert len([t for t in st1.trials if t.state == optuna.trial.TrialState.COMPLETE]) == 2

        st2 = optuna.create_study(
            study_name="TEST_RESUME",
            storage=storage_obj,
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=42, n_startup_trials=2),
            pruner=optuna.pruners.NopPruner(),
            load_if_exists=True,
        )
        done = len([t for t in st2.trials if t.state == optuna.trial.TrialState.COMPLETE])
        remaining = max(0, 4 - done)
        assert remaining == 2
        st2.optimize(lambda t: float(suggest_lgbm_params(t)["learning_rate"]), n_trials=remaining)
        assert len([t for t in st2.trials if t.state == optuna.trial.TrialState.COMPLETE]) == 4
        storage_obj.engine.dispose()
    results["fixture_5_optuna_sqlite_resume"] = "PASS"

    # Fixture 6: Deterministic tie-breaking
    candidates = [
        dict(trial=2, f1=0.320, bal=0.350, iters=300),
        dict(trial=1, f1=0.320, bal=0.350, iters=200),
        dict(trial=0, f1=0.320, bal=0.340, iters=100),
    ]
    winner = sorted(candidates, key=lambda r: (-r["f1"], -r["bal"], r["iters"], r["trial"]))[0]
    assert winner["trial"] == 1
    results["fixture_6_objective_tie_breaking"] = "PASS"

    return results
