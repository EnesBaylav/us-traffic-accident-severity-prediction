"""Unit fixtures for TASK-20 imbalance weighting & decision-policy optimization."""

from __future__ import annotations

import numpy as np

from decision_policy_utils import (
    POLICY_GRID,
    apply_decision_policy,
    chronological_transfer_sensitivity,
    compute_label_transitions,
    search_policies_for_model,
)
from lgbm_optuna_utils import compute_gamma_weights
from utility_evaluation import CLASSES


def run_task20_fixtures() -> dict:
    results = {}
    rng = np.random.default_rng(20)

    # Fixture 1: Identity equivalence & immutability of original probabilities
    proba = np.array(
        [
            [0.20, 0.50, 0.20, 0.10],
            [0.10, 0.30, 0.40, 0.20],
            [0.25, 0.25, 0.25, 0.25],  # exact tie -> deterministic argmax picks class 1
        ],
        dtype=np.float64,
    )
    proba_copy = proba.copy()
    pred_id = apply_decision_policy(proba, (1.0, 1.0, 1.0, 1.0))
    assert np.array_equal(proba, proba_copy)
    assert pred_id.tolist() == [2, 3, 1]
    # Multiplier boosts class 1 on row 0 (0.80 > 0.50) and ties row 1 (0.40 == 0.40 -> deterministic tie-break picks class 1)
    pred_m = apply_decision_policy(proba, (4.0, 1.0, 1.0, 1.0))
    assert pred_m.tolist() == [1, 1, 1]
    results["fixture_1_identity_immutability_and_tiebreak"] = "PASS"

    # Fixture 2: Policy grid size == 30 with exact 1 identity
    assert len(POLICY_GRID) == 30
    assert sum(1 for p in POLICY_GRID if p["is_identity"]) == 1
    results["fixture_2_policy_grid_contract"] = "PASS"

    # Fixture 3: Protection rules accept a clean high-precision minority lift and reject FPR explosion
    n_fold = 1000
    y_list, p_list, f_list = [], [], []
    for fid in ["FOLD_1", "FOLD_2", "FOLD_3"]:
        y_f = np.array([1] * 10 + [2] * 700 + [3] * 240 + [4] * 50, dtype=np.int64)
        p_f = np.zeros((n_fold, 4), dtype=np.float64)
        # True Sev 1 has moderate prob 0.20 vs Sev 2 0.60 -> argmax misses it, m1=4 catches it cleanly!
        p_f[y_f == 1] = [0.22, 0.58, 0.12, 0.08]
        p_f[y_f == 2] = [0.01, 0.85, 0.10, 0.04]
        p_f[y_f == 3] = [0.01, 0.15, 0.80, 0.04]
        p_f[y_f == 4] = [0.01, 0.15, 0.14, 0.70]
        # Make 2 false positives on Sev 2 if m1 >= 16 (FPR stays <= 0.01)
        p_f[10:12] = [0.08, 0.80, 0.08, 0.04]
        y_list.append(y_f)
        p_list.append(p_f)
        f_list.append(np.array([fid] * n_fold))
    y_all = np.concatenate(y_list)
    p_all = np.vstack(p_list)
    f_all = np.concatenate(f_list)
    all_rows, id_res, sel_res = search_policies_for_model(y_all, p_all, f_all)
    assert id_res["pooled_sev1_tp"] == 0
    assert sel_res["selection_status"] == "ADMISSIBLE_POLICY_SELECTED"
    assert sel_res["pooled_sev1_tp"] == 30 and sel_res["max_fold_sev1_fpr"] <= 0.01
    results["fixture_3_protection_rules_accept_clean_lift"] = "PASS"

    # Fixture 4: NO_ACCEPTABLE_POLICY_GAIN fallback when non-identity policies cause FPR > 0.01
    p_bad = np.tile([0.15, 0.55, 0.20, 0.10], (len(y_all), 1))
    _, id_bad, sel_bad = search_policies_for_model(y_all, p_bad, f_all)
    assert sel_bad["selection_status"] == "NO_ACCEPTABLE_POLICY_GAIN"
    assert sel_bad["is_identity"] is True
    results["fixture_4_no_acceptable_policy_gain_fallback"] = "PASS"

    # Fixture 5: Post-augmentation gamma=0.25 weighting normalization
    y_aug = np.array([1] * 3155 + [2] * 101674 + [3] * 43079 + [4] * 13848, dtype=np.int64)
    sw, wm = compute_gamma_weights(y_aug, 0.25)
    assert np.isclose(np.mean(sw), 1.0, atol=1e-12)
    assert wm[1] > wm[4] > wm[3] > wm[2]
    results["fixture_5_post_aug_weight_normalization"] = "PASS"

    # Fixture 6: Chronological transfer sensitivity & transition counting
    tr = chronological_transfer_sensitivity(y_all, p_all, f_all)
    assert tr["f12_sev1_support"] == 20 and tr["f3_sev1_support"] == 10
    trans = compute_label_transitions(np.array([2, 2, 3, 4]), np.array([1, 2, 3, 4]))
    assert trans["2->1"] == 1 and trans["total_changed"] == 1
    results["fixture_6_chronological_transfer_and_transitions"] = "PASS"

    return results
