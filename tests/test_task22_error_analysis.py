"""Deterministic unit fixtures for TASK-22 Error Analysis & Temporal Distribution Shift."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from error_analysis_utils import (
    compute_confidence_and_calibration,
    compute_covariate_drift_categorical,
    compute_covariate_drift_numeric,
    compute_group_metrics,
    compute_model_agreement,
    compute_perceptron_margin_summary,
    label_tvd_jsd,
    task22_hook,
    verify_dummy_pr_endpoint_behavior,
)


def run_task22_fixtures() -> dict[str, str]:
    results = {}

    # Fixture 1: TASK-22 audit guard blocks raw CSV, full DuckDB, truth, and writes to locked artifacts
    for blocked in [
        "external-data/US_Accidents_March23.csv",
        "data/interim/quality/audit_v1.duckdb",
        "data/interim/missingness/academic_truth.parquet",
    ]:
        try:
            task22_hook("open", (blocked, "r"))
            raise AssertionError(f"Guard failed to block {blocked}")
        except PermissionError:
            pass
    try:
        task22_hook("open", ("configs/final_test_candidate_registry.json", "w"))
        raise AssertionError("Guard failed to block write to locked registry")
    except PermissionError:
        pass
    results["fixture_1_task22_guard"] = "PASS"

    # Fixture 2: Grouped metrics with absent classes and support flags
    yt = np.array([2, 2, 2, 2, 4, 4])
    yp = np.array([2, 2, 2, 4, 4, 2])
    gm = compute_group_metrics(yt, yp)
    assert gm["support"] == 6
    assert gm["absent_classes"] == [1, 3]
    assert gm["per_class"][1]["recall"] == "NOT_ESTIMABLE"
    assert gm["per_class"][3]["f1"] == "NOT_ESTIMABLE"
    assert "LOW_SUPPORT" in gm["support_flag"] and "LOW_CLASS_SUPPORT" in gm["support_flag"]
    assert gm["fixed_4class_macro_f1"] < gm["present_class_macro_f1"]
    results["fixture_2_grouped_metrics_and_absent_classes"] = "PASS"

    # Fixture 3: Drift calculations (KS, Wasserstein, TRAIN-norm Wasserstein, TVD, JSD, unseen)
    tr_num = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
    te_num = np.array([2.0, 3.0, 4.0, 5.0, 6.0])
    nd = compute_covariate_drift_numeric(tr_num, te_num)
    assert abs(nd["wasserstein"] - 2.0) < 1e-6
    assert abs(nd["norm_wasserstein"] - (2.0 / np.std(tr_num, ddof=1))) < 1e-5
    cd = compute_covariate_drift_categorical(pd.Series(["A", "A", "B"]), pd.Series(["A", "C", "C"]))
    assert cd["unseen_category_count"] == 1 and cd["unseen_row_count"] == 2
    tvd, jsd = label_tvd_jsd([50, 50, 0, 0], [0, 50, 50, 0])
    assert abs(tvd - 0.5) < 1e-6 and 0.0 < jsd <= 1.0
    results["fixture_3_drift_calculations"] = "PASS"

    # Fixture 4: Confidence bins, ECE, and Perceptron raw score separation
    y_t = np.array([1, 2, 2, 4])
    y_p = np.array([2, 2, 2, 4])
    probs = np.array([
        [0.10, 0.85, 0.03, 0.02],
        [0.05, 0.85, 0.05, 0.05],
        [0.10, 0.65, 0.15, 0.10],
        [0.05, 0.05, 0.05, 0.85],
    ])
    conf = compute_confidence_and_calibration(y_t, y_p, probs)
    assert sum(b["support"] for b in conf["bins"]) == 4
    assert conf["high_conf_080_support"] == 3
    assert abs(conf["high_conf_080_error_rate"] - (1.0 / 3.0)) < 1e-5
    pm = compute_perceptron_margin_summary(y_t, y_p, probs * 10.0 - 5.0)
    assert pm["score_semantics"] == "RAW_DECISION_SCORES_NOT_PROBABILITIES"
    results["fixture_4_confidence_bins_and_ece"] = "PASS"

    # Fixture 5: 3-model agreement & pairwise overlap
    agr = compute_model_agreement(
        np.array([2, 2, 4, 1]),
        {
            "M1": np.array([2, 2, 4, 2]),
            "M2": np.array([2, 3, 4, 2]),
            "M3": np.array([2, 3, 2, 2]),
        },
    )
    s = agr["summary"]
    assert s["all_3_correct"] + s["exactly_2_correct"] + s["exactly_1_correct"] + s["all_3_incorrect"] == 4
    assert s["all_3_correct"] == 1 and s["all_3_incorrect"] == 1
    assert len(agr["pairwise"]) == 3
    results["fixture_5_model_agreement_and_overlap"] = "PASS"

    # Fixture 6: Dummy constant-score PR endpoint verification (TASK-21 Erratum #4)
    err4 = verify_dummy_pr_endpoint_behavior()
    assert abs(err4["macro_trapezoidal_pr_auc"] - 0.625) < 1e-6
    assert abs(err4["macro_average_precision"] - 0.25) < 1e-6
    results["fixture_6_dummy_constant_score_pr_erratum"] = "PASS"

    return results


if __name__ == "__main__":
    print(run_task22_fixtures())
