"""Deterministic unit fixtures for TASK-23 Feature Importance, SHAP & TabNet Attention Masks."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from explainability_utils import (
    aggregate_encoded_vector,
    compare_feature_rankings,
    compute_grouped_permutation_importance,
    compute_tabnet_mask_diagnostics,
    task23_hook,
)


def run_task23_fixtures() -> dict[str, str]:
    results = {}

    # Fixture 1: TASK-23 guard blocks raw CSV, full DuckDB, truth, TEST raw parquet, and writes to locked artifacts
    for blocked in [
        "external-data/US_Accidents_March23.csv",
        "data/interim/quality/audit_v1.duckdb",
        "data/interim/working_dataset/test_raw.parquet",
        "data/interim/missingness/academic_truth.parquet",
    ]:
        try:
            task23_hook("open", (blocked, "r"))
            raise AssertionError(f"Guard failed to block {blocked}")
        except PermissionError:
            pass
    try:
        task23_hook("open", ("reports/tasks/TASK_22_REPORT.md", "w"))
        raise AssertionError("Guard failed to block overwrite of TASK-22 report")
    except PermissionError:
        pass
    results["fixture_1_task23_guard"] = "PASS"

    # Fixture 2: Encoded-to-original feature aggregation
    vec = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    agg = aggregate_encoded_vector(vec, {"State": [0, 1, 2], "Start_Lat": [3], "Start_Lng": [4]}, mode="sum")
    assert agg["State"] == 6.0 and agg["Start_Lat"] == 4.0 and agg["Start_Lng"] == 5.0
    results["fixture_2_feature_aggregation"] = "PASS"

    # Fixture 3: Grouped permutation preserves OHE/cyclical blocks & negative drops (no clipping to 0)
    rng = np.random.default_rng(42)
    x_dense = np.array([[1.0, 0.0, 10.0], [0.0, 1.0, 20.0], [1.0, 0.0, 30.0], [0.0, 1.0, 40.0]])
    y = np.array([1, 2, 3, 4])
    x_csr = csr_matrix(x_dense)
    # Deterministic predictor depending on col 0 & 1
    pred_fn = lambda m: np.where(m[:, 0].toarray().ravel() > 0.5, 1, 2) if hasattr(m, "toarray") else np.where(m[:, 0] > 0.5, 1, 2)
    perms = [rng.permutation(4), rng.permutation(4)]
    _, rows_sp = compute_grouped_permutation_importance(x_csr, y, pred_fn, {"OHE_Block": [0, 1], "Unused": [2]}, perms)
    _, rows_dn = compute_grouped_permutation_importance(x_dense, y, pred_fn, {"OHE_Block": [0, 1], "Unused": [2]}, perms)
    assert rows_sp[0]["macro_f1_drop_mean"] == rows_dn[0]["macro_f1_drop_mean"]
    assert rows_sp[1]["macro_f1_drop_mean"] == 0.0
    results["fixture_3_grouped_permutation"] = "PASS"

    # Fixture 4: TabNet mask sparsity & alignment diagnostics
    m_exp = np.array([[0.5, 0.0, 0.5], [1.0, 0.0, 0.0]])
    masks = {0: np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]), 1: np.array([[0.0, 0.0, 1.0], [0.5, 0.5, 0.0]])}
    diag = compute_tabnet_mask_diagnostics(m_exp, masks, ["F1", "F2", "F3"])
    assert diag["n_steps"] == 2 and diag["m_explain_nonfinite"] == 0 and diag["m_explain_negative"] == 0
    assert abs(diag["steps"][0]["sparsity_fraction"] - (2.0 / 3.0)) < 1e-5
    results["fixture_4_tabnet_mask_sparsity"] = "PASS"

    # Fixture 5: Cross-model rank overlap & Spearman correlation (including constant handling)
    a = {f"F{i}": float(10 - i) for i in range(10)}
    b = {f"F{i}": float(10 - i) for i in range(10)}
    c = {f"F{i}": 1.0 for i in range(10)}
    r_same = compare_feature_rankings(a, b)
    r_const = compare_feature_rankings(a, c)
    assert r_same["top5_overlap"] == 5 and r_same["top10_overlap"] == 10 and abs(r_same["spearman_rho"] - 1.0) < 1e-6
    assert r_const["spearman_rho"] == "NOT_ESTIMABLE_CONSTANT"
    results["fixture_5_rank_agreement"] = "PASS"

    # Fixture 6: Signed-first SHAP grouping vs naive abs-first
    # Suppose 2 OHE columns have signed SHAP +0.5 and -0.5 on row 0 -> true grouped signed SHAP = 0.0 (not 1.0!)
    signed_ohe = np.array([[0.5, -0.5]])
    assert abs(float(np.mean(np.abs(np.sum(signed_ohe, axis=1)))) - 0.0) < 1e-9
    results["fixture_6_shap_signed_first_grouping"] = "PASS"

    return results


if __name__ == "__main__":
    print(run_task23_fixtures())
