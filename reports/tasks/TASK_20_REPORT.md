# TASK-20 — Class Imbalance & Decision Policy Optimization

## 1. Executive Summary

- **Final Status:** `COMPLETE_WITH_WARNINGS — READY_FOR_TASK21`
- **New Weighted Augmentation Fits:** `16 / 16` (`I20-L01`, `I20-L02`, `I20-T01`, `I20-T02` across 3 folds + Full-TRAIN, post-augmentation `gamma=0.25`, normalized mean weight `= 1.0`, zero double weighting).
- **OOF Policy Search:** `18` models × `30` fixed multiplier policies = `540` evaluations; `15` passed all 7 minority protection rules.
- **Locked Primary CV-Selected Candidates:**
  - **LightGBM:** `I20-L02_LGBM_ROS_W025 / P_IDENTITY (NO_ACCEPTABLE_POLICY_GAIN)`
  - **TabNet:** `I20-T02_TABNET_ROS_W025 / P_IDENTITY (NO_ACCEPTABLE_POLICY_GAIN)`
  - **Perceptron (argmax reference):** `P17-06_ROS / P_IDENTITY (argmax, CV=0.2953)`
- **Final TEST Candidate Registry:** Locked in `configs/final_test_candidate_registry.json` (`10` deduplicated candidates). `TEST` was **never** accessed.

## 2. Weighted Augmentation Combination vs. Isolated Controls

> Comparison is observational under matched budgets (161,756 Full-TRAIN rows) and is **not** presented as causal interaction proof.

| experiment_id | model_family | strategy | cv_mean_macro_f1 | val_macro_f1 | val_balanced_accuracy | val_sev1_f1 | val_sev4_f1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| L18-01_REAL_B0 | LightGBM | Real B0 | 0.3668 | 0.3140 | 0.3387 | 0.0059 | 0.0896 |
| L18-02_WEIGHT_025 | LightGBM | Weight 0.25 | 0.3743 | 0.3129 | 0.3597 | 0.0000 | 0.1083 |
| L18-06_SMOTENC | LightGBM | SMOTENC | 0.3728 | 0.3150 | 0.3480 | 0.0000 | 0.1050 |
| L18-08_ROS | LightGBM | ROS | 0.3744 | 0.3158 | 0.3537 | 0.0000 | 0.1117 |
| I20-L01_LGBM_SMOTENC_W025 | LightGBM | SMOTENC+W0.25 | 0.3789 | 0.3138 | 0.3687 | 0.0000 | 0.1161 |
| I20-L02_LGBM_ROS_W025 | LightGBM | ROS+W0.25 | 0.3800 | 0.3107 | 0.3674 | 0.0000 | 0.1074 |
| T19-01_REAL_B0 | TabNet | Real B0 | 0.2779 | 0.2664 | 0.2694 | 0.0000 | 0.0000 |
| T19-02_WEIGHT_025 | TabNet | Weight 0.25 | 0.3142 | 0.2849 | 0.2878 | 0.0000 | 0.0723 |
| T19-04_SMOTENC | TabNet | SMOTENC | 0.2937 | 0.3322 | 0.3436 | 0.1394 | 0.0826 |
| T19-06_ROS | TabNet | ROS | 0.3044 | 0.3189 | 0.3337 | 0.1389 | 0.0756 |
| I20-T01_TABNET_SMOTENC_W025 | TabNet | SMOTENC+W0.25 | 0.3165 | 0.2805 | 0.3231 | 0.0000 | 0.0797 |
| I20-T02_TABNET_ROS_W025 | TabNet | ROS+W0.25 | 0.3254 | 0.2864 | 0.3239 | 0.0025 | 0.0799 |

## 3. OOF-Selected Decision Policies (All 18 Probability Candidates)

> **Optimism Caveat:** Because the 90,000-row OOF set was also used for prior architecture/hyperparameter/strategy selection, these policy results are **not** unbiased nested-CV estimates. Protection rules (`FPR <= 0.01`, `Precision >= 2x prevalence`, `fold drop <= 0.02`) are predeclared research guardrails, not operational safety standards.

| experiment_id | model_family | selection_status | policy_id | m1 | m4 | id_mean_fold_f1 | sel_mean_fold_f1 | sel_pooled_f1 | sel_sev1_f1 | sel_sev1_tp | sel_sev1_fp | sel_max_fold_fpr |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| L18-01_REAL_B0 | LightGBM | NO_ACCEPTABLE_POLICY_GAIN | P_IDENTITY | 1.0000 | 1.0000 | 0.3668 | 0.3668 | 0.3687 | 0.0000 | 0 | 1 | 0.0000 |
| L18-02_WEIGHT_025 | LightGBM | NO_ACCEPTABLE_POLICY_GAIN | P_IDENTITY | 1.0000 | 1.0000 | 0.3743 | 0.3743 | 0.3761 | 0.0000 | 0 | 56 | 0.0007 |
| L18-03_WEIGHT_050 | LightGBM | ADMISSIBLE_POLICY_SELECTED | P07_m1_2_m4_1 | 2.0000 | 1.0000 | 0.3792 | 0.3794 | 0.3813 | 0.0032 | 1 | 15 | 0.0003 |
| L18-04_WEIGHT_075 | LightGBM | NO_ACCEPTABLE_POLICY_GAIN | P_IDENTITY | 1.0000 | 1.0000 | 0.3747 | 0.3747 | 0.3761 | 0.0000 | 0 | 4 | 0.0001 |
| L18-05_WEIGHT_100 | LightGBM | NO_ACCEPTABLE_POLICY_GAIN | P_IDENTITY | 1.0000 | 1.0000 | 0.3610 | 0.3610 | 0.3625 | 0.0000 | 0 | 6 | 0.0002 |
| L18-06_SMOTENC | LightGBM | ADMISSIBLE_POLICY_SELECTED | P13_m1_4_m4_1.5 | 4.0000 | 1.5000 | 0.3728 | 0.3734 | 0.3754 | 0.0032 | 1 | 25 | 0.0004 |
| L18-07_CTGAN | LightGBM | NO_ACCEPTABLE_POLICY_GAIN | P_IDENTITY | 1.0000 | 1.0000 | 0.3638 | 0.3638 | 0.3655 | 0.0000 | 0 | 0 | 0.0000 |
| L18-08_ROS | LightGBM | NO_ACCEPTABLE_POLICY_GAIN | P_IDENTITY | 1.0000 | 1.0000 | 0.3744 | 0.3744 | 0.3760 | 0.0000 | 0 | 26 | 0.0003 |
| T19-01_REAL_B0 | TabNet | NO_ACCEPTABLE_POLICY_GAIN | P_IDENTITY | 1.0000 | 1.0000 | 0.2779 | 0.2779 | 0.2784 | 0.0000 | 0 | 0 | 0.0000 |
| T19-02_WEIGHT_025 | TabNet | NO_ACCEPTABLE_POLICY_GAIN | P_IDENTITY | 1.0000 | 1.0000 | 0.3142 | 0.3142 | 0.3148 | 0.0000 | 0 | 0 | 0.0000 |
| T19-03_WEIGHT_050 | TabNet | NO_ACCEPTABLE_POLICY_GAIN | P_IDENTITY | 1.0000 | 1.0000 | 0.3227 | 0.3227 | 0.3235 | 0.0000 | 0 | 2 | 0.0001 |
| T19-04_SMOTENC | TabNet | ADMISSIBLE_POLICY_SELECTED | P27_m1_32_m4_1 | 32.0000 | 1.0000 | 0.2937 | 0.2939 | 0.2934 | 0.0032 | 1 | 27 | 0.0007 |
| T19-05_CTGAN | TabNet | NO_ACCEPTABLE_POLICY_GAIN | P_IDENTITY | 1.0000 | 1.0000 | 0.1897 | 0.1897 | 0.2230 | 0.0000 | 0 | 0 | 0.0000 |
| T19-06_ROS | TabNet | NO_ACCEPTABLE_POLICY_GAIN | P_IDENTITY | 1.0000 | 1.0000 | 0.3044 | 0.3044 | 0.3053 | 0.0000 | 0 | 24 | 0.0008 |
| I20-L01_LGBM_SMOTENC_W025 | LightGBM | NO_ACCEPTABLE_POLICY_GAIN | P_IDENTITY | 1.0000 | 1.0000 | 0.3789 | 0.3789 | 0.3804 | 0.0000 | 0 | 43 | 0.0010 |
| I20-L02_LGBM_ROS_W025 | LightGBM | NO_ACCEPTABLE_POLICY_GAIN | P_IDENTITY | 1.0000 | 1.0000 | 0.3800 | 0.3800 | 0.3817 | 0.0000 | 0 | 30 | 0.0004 |
| I20-T01_TABNET_SMOTENC_W025 | TabNet | ADMISSIBLE_POLICY_SELECTED | P12_m1_4_m4_1 | 4.0000 | 1.0000 | 0.3165 | 0.3169 | 0.3188 | 0.0073 | 3 | 213 | 0.0058 |
| I20-T02_TABNET_ROS_W025 | TabNet | NO_ACCEPTABLE_POLICY_GAIN | P_IDENTITY | 1.0000 | 1.0000 | 0.3254 | 0.3254 | 0.3265 | 0.0000 | 0 | 25 | 0.0008 |

## 4. Locked Outer VALIDATION Before vs. After Policy Comparison (`n=50,000`)

| experiment_id | policy_id | val_before_macro_f1 | val_after_macro_f1 | val_delta_macro_f1 | val_before_sev1_tp | val_after_sev1_tp | val_before_sev1_fp | val_after_sev1_fp | total_label_transitions |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| L18-01_REAL_B0 | P_IDENTITY | 0.3140 | 0.3140 | 0.0000 | 1 | 1 | 46 | 46 | 0 |
| L18-02_WEIGHT_025 | P_IDENTITY | 0.3129 | 0.3129 | 0.0000 | 0 | 0 | 53 | 53 | 0 |
| L18-03_WEIGHT_050 | P07_m1_2_m4_1 | 0.3057 | 0.3054 | -0.0003 | 0 | 0 | 115 | 189 | 74 |
| L18-04_WEIGHT_075 | P_IDENTITY | 0.2971 | 0.2971 | 0.0000 | 1 | 1 | 173 | 173 | 0 |
| L18-05_WEIGHT_100 | P_IDENTITY | 0.2758 | 0.2758 | 0.0000 | 0 | 0 | 326 | 326 | 0 |
| L18-06_SMOTENC | P13_m1_4_m4_1.5 | 0.3150 | 0.3162 | 0.0012 | 0 | 0 | 102 | 274 | 1258 |
| L18-07_CTGAN | P_IDENTITY | 0.3124 | 0.3124 | 0.0000 | 0 | 0 | 35 | 35 | 0 |
| L18-08_ROS | P_IDENTITY | 0.3158 | 0.3158 | 0.0000 | 0 | 0 | 66 | 66 | 0 |
| T19-01_REAL_B0 | P_IDENTITY | 0.2664 | 0.2664 | 0.0000 | 0 | 0 | 0 | 0 | 0 |
| T19-02_WEIGHT_025 | P_IDENTITY | 0.2849 | 0.2849 | 0.0000 | 0 | 0 | 10 | 10 | 0 |
| T19-03_WEIGHT_050 | P_IDENTITY | 0.2821 | 0.2821 | 0.0000 | 0 | 0 | 131 | 131 | 0 |
| T19-04_SMOTENC | P27_m1_32_m4_1 | 0.3322 | 0.3026 | -0.0296 | 37 | 94 | 200 | 3088 | 2945 |
| T19-05_CTGAN | P_IDENTITY | 0.1259 | 0.1259 | 0.0000 | 1 | 1 | 87 | 87 | 0 |
| T19-06_ROS | P_IDENTITY | 0.3189 | 0.3189 | 0.0000 | 35 | 35 | 175 | 175 | 0 |
| I20-L01_LGBM_SMOTENC_W025 | P_IDENTITY | 0.3138 | 0.3138 | 0.0000 | 0 | 0 | 165 | 165 | 0 |
| I20-L02_LGBM_ROS_W025 | P_IDENTITY | 0.3107 | 0.3107 | 0.0000 | 0 | 0 | 98 | 98 | 0 |
| I20-T01_TABNET_SMOTENC_W025 | P12_m1_4_m4_1 | 0.2805 | 0.2794 | -0.0011 | 0 | 4 | 593 | 1350 | 761 |
| I20-T02_TABNET_ROS_W025 | P_IDENTITY | 0.2864 | 0.2864 | 0.0000 | 1 | 1 | 517 | 517 | 0 |

## 5. Exploratory Chronological Transfer Sensitivity (`FOLD_1+2` -> `FOLD_3`)

> `FOLD_1+2` has only **7** Severity 1 records (`LOW_SUPPORT`). This sensitivity is purely exploratory and was never used to alter the policy grid.

| experiment_id | f12_selection_status | f12_selected_policy | f3_identity_macro_f1 | f3_transferred_macro_f1 | f3_delta_macro_f1 | f3_transferred_sev1_tp | f3_transferred_sev1_fp |
| --- | --- | --- | --- | --- | --- | --- | --- |
| L18-01_REAL_B0 | NO_ACCEPTABLE_POLICY_GAIN | P_IDENTITY | 0.3498 | 0.3498 | 0.0000 | 0 | 0 |
| L18-02_WEIGHT_025 | NO_ACCEPTABLE_POLICY_GAIN | P_IDENTITY | 0.3596 | 0.3596 | 0.0000 | 0 | 21 |
| L18-03_WEIGHT_050 | NO_ACCEPTABLE_POLICY_GAIN | P_IDENTITY | 0.3679 | 0.3679 | 0.0000 | 0 | 1 |
| L18-04_WEIGHT_075 | NO_ACCEPTABLE_POLICY_GAIN | P_IDENTITY | 0.3575 | 0.3575 | 0.0000 | 0 | 0 |
| L18-05_WEIGHT_100 | NO_ACCEPTABLE_POLICY_GAIN | P_IDENTITY | 0.3398 | 0.3398 | 0.0000 | 0 | 0 |
| L18-06_SMOTENC | NO_ACCEPTABLE_POLICY_GAIN | P_IDENTITY | 0.3622 | 0.3622 | 0.0000 | 0 | 4 |
| L18-07_CTGAN | NO_ACCEPTABLE_POLICY_GAIN | P_IDENTITY | 0.3487 | 0.3487 | 0.0000 | 0 | 0 |
| L18-08_ROS | NO_ACCEPTABLE_POLICY_GAIN | P_IDENTITY | 0.3624 | 0.3624 | 0.0000 | 0 | 10 |
| T19-01_REAL_B0 | NO_ACCEPTABLE_POLICY_GAIN | P_IDENTITY | 0.2962 | 0.2962 | 0.0000 | 0 | 0 |
| T19-02_WEIGHT_025 | NO_ACCEPTABLE_POLICY_GAIN | P_IDENTITY | 0.3087 | 0.3087 | 0.0000 | 0 | 0 |

## 6. Locked Final TEST Candidate Registry (`configs/final_test_candidate_registry.json`)

| candidate_id | model_family | selection_basis | source_experiment_id | decision_policy | score_type | val_macro_f1 |
| --- | --- | --- | --- | --- | --- | --- |
| PRIM_PERC_P17-06_ROS | Perceptron | PRIMARY_CV_SELECTED | P17-06_ROS | P_IDENTITY | RAW_DECISION_SCORES | 0.2419 |
| PRIM_LGBM_I20-L02_LGBM_ROS_W025 | LightGBM | PRIMARY_CV_SELECTED | I20-L02_LGBM_ROS_W025 | P_IDENTITY | PROBABILITIES | 0.3107 |
| PRIM_TABN_I20-T02_TABNET_ROS_W025 | TabNet | PRIMARY_CV_SELECTED | I20-T02_TABNET_ROS_W025 | P_IDENTITY | PROBABILITIES | 0.2864 |
| REF_DUMMY_MAJORITY | Dummy | CONTROLLED_REFERENCE | U0_DUMMY | P_IDENTITY | PROBABILITIES | 0.2314 |
| REF_P17_01_REAL_B0 | Perceptron | CONTROLLED_REFERENCE | P17-01_REAL_B0 | P_IDENTITY | RAW_DECISION_SCORES | 0.2630 |
| REF_L18_01_REAL_B0 | LightGBM | CONTROLLED_REFERENCE | L18-01_REAL_B0 | P_IDENTITY | PROBABILITIES | 0.3140 |
| REF_T19_01_REAL_B0 | TabNet | CONTROLLED_REFERENCE | T19-01_REAL_B0 | P_IDENTITY | PROBABILITIES | 0.2664 |
| REF_L18_10_NO_WEATHER | LightGBM | CONTROLLED_REFERENCE | L18-10_NO_WEATHER | P_IDENTITY | PROBABILITIES | 0.3140 |
| SEC_DEV_L18_08_ROS | LightGBM | SECONDARY_DEVELOPMENT_REFERENCE | L18-08_ROS | P_IDENTITY | PROBABILITIES | 0.3158 |
| SEC_DEV_T19_04_SMOTENC | TabNet | SECONDARY_DEVELOPMENT_REFERENCE | T19-04_SMOTENC | P_IDENTITY | PROBABILITIES | 0.3322 |

## 7. Verified TASK-19 Reporting Errata Note (Read-Only Audit)

TASK-19 files were **not** modified. Two reporting details were verified from frozen TASK-19 metadata:
1. **Training Projection vs. 60-Minute Budget:** `TASK_19_REPORT.md` Section 2 stated `"projected full-plan training time 71.2 min, well inside the 60-minute budget"`, which is mathematically inconsistent (`71.2 min > 60 min`). Actual measured training time was **`3470.14s` (`57.84 min`)** — inside the 60-minute training budget — whereas total end-to-end execution time (including pilot, validation, mask extraction, and plotting) was **`3655.99s` (`60.93 min`)**.
2. **`25,664` vs. `25,684` Medium Architecture Parameters:** Verified directly from `tabnet_architecture_comparison.csv` and `configs/tabnet_experiment_manifest.json`. The architecture table recorded `FOLD_3`'s parameter count (`25,664`, where `FOLD_3` `cat_dims = [50, 5, 25, 61, 3, 3, 3, 3]`, total `153` categories), whereas `FULL_TRAIN` `T19-01_REAL_B0` has `cat_dims = [50, 5, 25, 71, 3, 3, 3, 3]` (total `163` categories). The `+10` additional `Weather_Condition` categories × `cat_emb_dim = 2` equals exactly **`+20` embedding parameters** (`25,664 + 20 = 25,684`).
