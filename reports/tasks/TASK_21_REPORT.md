# TASK-21 — Final Locked TEST Evaluation & Comparative Model Results

## 1. Executive Summary

- **Final Status:** `COMPLETE_WITH_WARNINGS — READY_FOR_TASK22` (`TEST_EVALUATION_COMPLETED`, `NO_FURTHER_TUNING_ON_TEST`)
- **TEST Access Governance:** First authorized single-shot evaluation on locked `test_raw.parquet` (`50,000` rows, `2022-01-01 00:21:00 to 2023-03-31 22:29:30`, zero overlap with TRAIN/VALIDATION, zero training/tuning/refit). All 10 prediction files were checksum-locked prior to label-based scoring.
- **Primary CV-Selected Winner on TEST:** `PRIM_LGBM_I20-L02_LGBM_ROS_W025 (0.268774)`
- **Best Observed Candidate Across All 10 Registered Models:** `SEC_DEV_L18_08_ROS (0.278932)` *(post-hoc observed leader; does not override primary CV-selected status or prove deployment superiority without independent validation)*
- **Best Real-Only Controlled Reference:** `REF_L18_01_REAL_B0 (0.269112)`
- **Domain Scope Reminder:** Severity classes 1–4 represent **traffic-impact** levels in the US Accidents dataset, **not** crash occurrence, fatality risk, or personal injury severity.

## 2. Final Locked TEST Performance (All 10 Registered Candidates)

> **Metric Notes:** `multiclass_log_loss` is `NOT_APPLICABLE` for Perceptron (`RAW_DECISION_SCORES`). Average Precision and trapezoidal PR-AUC are reported separately; for constant-score `REF_DUMMY_MAJORITY`, trapezoidal PR-AUC reflects linear interpolation between `(0, prevalence)` and `(1, prevalence)` rather than ranking skill.

| candidate_id | model_family | selection_basis | macro_f1 | balanced_accuracy | accuracy | weighted_f1 | macro_ovr_roc_auc | macro_average_precision | macro_trapezoidal_pr_auc | multiclass_log_loss |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| PRIM_PERC_P17-06_ROS | Perceptron | PRIMARY_CV_SELECTED | 0.1764 | 0.2702 | 0.3992 | 0.5226 | 0.5035 | 0.2472 | 0.2471 | NOT_APPLICABLE |
| PRIM_LGBM_I20-L02_LGBM_ROS_W025 | LightGBM | PRIMARY_CV_SELECTED | 0.2688 | 0.3712 | 0.6517 | 0.7304 | 0.6189 | 0.2766 | 0.2764 | 0.8941 |
| PRIM_TABN_I20-T02_TABNET_ROS_W025 | TabNet | PRIMARY_CV_SELECTED | 0.2565 | 0.3209 | 0.6571 | 0.7356 | 0.5871 | 0.2643 | 0.2642 | 0.8855 |
| REF_DUMMY_MAJORITY | Dummy | CONTROLLED_REFERENCE | 0.2392 | 0.2500 | 0.9169 | 0.8771 | 0.5000 | 0.2500 | 0.6250 | 2.8716 |
| REF_P17_01_REAL_B0 | Perceptron | CONTROLLED_REFERENCE | 0.2096 | 0.2756 | 0.5252 | 0.6331 | 0.5278 | 0.2517 | 0.2516 | NOT_APPLICABLE |
| REF_L18_01_REAL_B0 | LightGBM | CONTROLLED_REFERENCE | 0.2691 | 0.3312 | 0.7152 | 0.7729 | 0.6183 | 0.2746 | 0.2745 | 0.8042 |
| REF_T19_01_REAL_B0 | TabNet | CONTROLLED_REFERENCE | 0.2505 | 0.2699 | 0.8178 | 0.8310 | 0.5590 | 0.2652 | 0.2650 | 0.6517 |
| REF_L18_10_NO_WEATHER | LightGBM | CONTROLLED_REFERENCE | 0.2732 | 0.3484 | 0.6942 | 0.7596 | 0.6400 | 0.2788 | 0.2786 | 0.8194 |
| SEC_DEV_L18_08_ROS | LightGBM | SECONDARY_DEVELOPMENT_REFERENCE | 0.2789 | 0.3562 | 0.7045 | 0.7662 | 0.6208 | 0.2774 | 0.2771 | 0.8212 |
| SEC_DEV_T19_04_SMOTENC | TabNet | SECONDARY_DEVELOPMENT_REFERENCE | 0.2720 | 0.3123 | 0.7414 | 0.7901 | 0.5726 | 0.2640 | 0.2638 | 0.8270 |

## 3. TEST Preprocessing & Unknown-Category Audit

| metric | value | note |
| --- | --- | --- |
| test_rows_total | 50000 | 0 rows removed |
| overlap_with_train_rows | 0 | Strict disjointness |
| overlap_with_validation_rows | 0 | Strict disjointness |
| natural_missing_cells_29_base | 13341 | Before timestamp guard |
| invalid_to_missing_cells_29_base | 0 | Existing TASK-07 rules only |
| timestamp_masked_weather_cells | 217499 | Weather_Timestamp > Start_Time or unknown |
| post_imputation_missing_cells_p0 | 0 | After frozen P0_PRIMARY_B0 imputer |
| unknown_categories_p0_total | 17 | {'State': 0, 'Timezone': 0, 'Wind_Direction': 0, 'Weather_Condition': 17, 'Sunrise_Sunset': 0, 'Civil_Twilight': 0, 'Nautical_Twilight': 0, 'Astronomical_Twilight': 0} |
| unknown_categories_c0_total | 0 | {'State': 0, 'Timezone': 0, 'Sunrise_Sunset': 0, 'Civil_Twilight': 0, 'Nautical_Twilight': 0, 'Astronomical_Twilight': 0} |
| x_test_perceptron_cols | 182 | Expected 182 CSR |
| x_test_lightgbm_p0_cols | 182 | Expected 182 CSR |
| x_test_lightgbm_c0_cols | 81 | Expected 81 CSR |
| x_test_tabnet_p0_cols | 35 | Expected 35 Dense float32 |

## 4. Minority Class Diagnostics (Severity 1 & Severity 4 Traffic-Impact Classes)

| candidate_id | severity_class | support | predicted_count | tp | fp | precision | recall | f1 | fpr | ovr_roc_auc | average_precision |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| PRIM_PERC_P17-06_ROS | 1 | 944 | 403 | 5 | 398 | 0.0124 | 0.0053 | 0.0074 | 0.0081 | 0.4871 | 0.0171 |
| PRIM_PERC_P17-06_ROS | 4 | 1222 | 11500 | 350 | 11150 | 0.0304 | 0.2864 | 0.0550 | 0.2286 | 0.5444 | 0.0276 |
| PRIM_LGBM_I20-L02_LGBM_ROS_W025 | 1 | 944 | 337 | 3 | 334 | 0.0089 | 0.0032 | 0.0047 | 0.0068 | 0.4332 | 0.0151 |
| PRIM_LGBM_I20-L02_LGBM_ROS_W025 | 4 | 1222 | 3647 | 344 | 3303 | 0.0943 | 0.2815 | 0.1413 | 0.0677 | 0.7380 | 0.0786 |
| PRIM_TABN_I20-T02_TABNET_ROS_W025 | 1 | 944 | 1617 | 8 | 1609 | 0.0049 | 0.0085 | 0.0062 | 0.0328 | 0.4947 | 0.0173 |
| PRIM_TABN_I20-T02_TABNET_ROS_W025 | 4 | 1222 | 3993 | 293 | 3700 | 0.0734 | 0.2398 | 0.1124 | 0.0759 | 0.6837 | 0.0587 |
| REF_DUMMY_MAJORITY | 1 | 944 | 0 | 0 | 0 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.0189 |
| REF_DUMMY_MAJORITY | 4 | 1222 | 0 | 0 | 0 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.0244 |
| REF_P17_01_REAL_B0 | 1 | 944 | 747 | 12 | 735 | 0.0161 | 0.0127 | 0.0142 | 0.0150 | 0.5449 | 0.0200 |
| REF_P17_01_REAL_B0 | 4 | 1222 | 1335 | 66 | 1269 | 0.0494 | 0.0540 | 0.0516 | 0.0260 | 0.5682 | 0.0349 |
| REF_L18_01_REAL_B0 | 1 | 944 | 159 | 0 | 159 | 0.0000 | 0.0000 | 0.0000 | 0.0032 | 0.4370 | 0.0152 |
| REF_L18_01_REAL_B0 | 4 | 1222 | 1089 | 118 | 971 | 0.1084 | 0.0966 | 0.1021 | 0.0199 | 0.7337 | 0.0699 |
| REF_T19_01_REAL_B0 | 1 | 944 | 0 | 0 | 0 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.3406 | 0.0132 |
| REF_T19_01_REAL_B0 | 4 | 1222 | 26 | 2 | 24 | 0.0769 | 0.0016 | 0.0032 | 0.0005 | 0.7056 | 0.0634 |
| REF_L18_10_NO_WEATHER | 1 | 944 | 80 | 0 | 80 | 0.0000 | 0.0000 | 0.0000 | 0.0016 | 0.4736 | 0.0163 |
| REF_L18_10_NO_WEATHER | 4 | 1222 | 1300 | 164 | 1136 | 0.1262 | 0.1342 | 0.1301 | 0.0233 | 0.7577 | 0.0802 |
| SEC_DEV_L18_08_ROS | 1 | 944 | 214 | 1 | 213 | 0.0047 | 0.0011 | 0.0017 | 0.0043 | 0.4352 | 0.0151 |
| SEC_DEV_L18_08_ROS | 4 | 1222 | 2681 | 282 | 2399 | 0.1052 | 0.2308 | 0.1445 | 0.0492 | 0.7421 | 0.0809 |
| SEC_DEV_T19_04_SMOTENC | 1 | 944 | 566 | 9 | 557 | 0.0159 | 0.0095 | 0.0119 | 0.0114 | 0.4480 | 0.0166 |
| SEC_DEV_T19_04_SMOTENC | 4 | 1222 | 2656 | 207 | 2449 | 0.0779 | 0.1694 | 0.1068 | 0.0502 | 0.6750 | 0.0552 |

## 5. Temporal Generalization (CV -> VALIDATION -> Final TEST)

| candidate_id | model_family | selection_basis | mean_cv_macro_f1 | pooled_oof_macro_f1 | validation_macro_f1 | test_macro_f1 | val_to_test_delta |
| --- | --- | --- | --- | --- | --- | --- | --- |
| PRIM_PERC_P17-06_ROS | Perceptron | PRIMARY_CV_SELECTED | 0.2953 | NOT_ESTIMABLE | 0.2419 | 0.1764 | -0.0655 |
| PRIM_LGBM_I20-L02_LGBM_ROS_W025 | LightGBM | PRIMARY_CV_SELECTED | 0.3800 | 0.3817 | 0.3107 | 0.2688 | -0.0419 |
| PRIM_TABN_I20-T02_TABNET_ROS_W025 | TabNet | PRIMARY_CV_SELECTED | 0.3254 | 0.3265 | 0.2864 | 0.2565 | -0.0298 |
| REF_DUMMY_MAJORITY | Dummy | CONTROLLED_REFERENCE | NOT_ESTIMABLE | NOT_ESTIMABLE | 0.2314 | 0.2392 | 0.0078 |
| REF_P17_01_REAL_B0 | Perceptron | CONTROLLED_REFERENCE | 0.2931 | NOT_ESTIMABLE | 0.2630 | 0.2096 | -0.0535 |
| REF_L18_01_REAL_B0 | LightGBM | CONTROLLED_REFERENCE | 0.3668 | 0.3687 | 0.3140 | 0.2691 | -0.0448 |
| REF_T19_01_REAL_B0 | TabNet | CONTROLLED_REFERENCE | 0.2779 | 0.2784 | 0.2664 | 0.2505 | -0.0159 |
| REF_L18_10_NO_WEATHER | LightGBM | CONTROLLED_REFERENCE | NOT_ESTIMABLE | NOT_ESTIMABLE | 0.3140 | 0.2732 | -0.0408 |
| SEC_DEV_L18_08_ROS | LightGBM | SECONDARY_DEVELOPMENT_REFERENCE | 0.3744 | 0.3760 | 0.3158 | 0.2789 | -0.0369 |
| SEC_DEV_T19_04_SMOTENC | TabNet | SECONDARY_DEVELOPMENT_REFERENCE | 0.2937 | 0.2926 | 0.3322 | 0.2720 | -0.0602 |

## 6. Comparative Analysis (Primary Families, Real-Only Controls, Augmentation & No-Weather)

| comparison_group | comparison_label | candidate_id | reference_id | candidate_macro_f1 | reference_macro_f1 | delta_macro_f1 | relative_change_pct |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A_PRIMARY_FAMILY | Primary LightGBM vs Primary Perceptron | PRIM_LGBM_I20-L02_LGBM_ROS_W025 | PRIM_PERC_P17-06_ROS | 0.2688 | 0.1764 | 0.0923 | 52.3248 |
| A_PRIMARY_FAMILY | Primary TabNet vs Primary Perceptron | PRIM_TABN_I20-T02_TABNET_ROS_W025 | PRIM_PERC_P17-06_ROS | 0.2565 | 0.1764 | 0.0801 | 45.3862 |
| A_PRIMARY_FAMILY | Primary LightGBM vs Primary TabNet | PRIM_LGBM_I20-L02_LGBM_ROS_W025 | PRIM_TABN_I20-T02_TABNET_ROS_W025 | 0.2688 | 0.2565 | 0.0122 | 4.7725 |
| B_REAL_ONLY | Real LightGBM vs Dummy | REF_L18_01_REAL_B0 | REF_DUMMY_MAJORITY | 0.2691 | 0.2392 | 0.0300 | 12.5255 |
| B_REAL_ONLY | Real TabNet vs Dummy | REF_T19_01_REAL_B0 | REF_DUMMY_MAJORITY | 0.2505 | 0.2392 | 0.0113 | 4.7350 |
| B_REAL_ONLY | Real Perceptron vs Dummy | REF_P17_01_REAL_B0 | REF_DUMMY_MAJORITY | 0.2096 | 0.2392 | -0.0296 | -12.3718 |
| C_AUGMENTATION_AND_NOWEATHER | Primary Perceptron ROS vs Real Perceptron | PRIM_PERC_P17-06_ROS | REF_P17_01_REAL_B0 | 0.1764 | 0.2096 | -0.0331 | -15.8041 |
| C_AUGMENTATION_AND_NOWEATHER | Primary LightGBM ROS+w0.25 vs Real LightGBM | PRIM_LGBM_I20-L02_LGBM_ROS_W025 | REF_L18_01_REAL_B0 | 0.2688 | 0.2691 | -0.0003 | -0.1255 |
| C_AUGMENTATION_AND_NOWEATHER | Primary TabNet ROS+w0.25 vs Real TabNet | PRIM_TABN_I20-T02_TABNET_ROS_W025 | REF_T19_01_REAL_B0 | 0.2565 | 0.2505 | 0.0061 | 2.4156 |
| C_AUGMENTATION_AND_NOWEATHER | Sec LightGBM ROS vs Real LightGBM | SEC_DEV_L18_08_ROS | REF_L18_01_REAL_B0 | 0.2789 | 0.2691 | 0.0098 | 3.6488 |
| C_AUGMENTATION_AND_NOWEATHER | Sec TabNet SMOTENC vs Real TabNet | SEC_DEV_T19_04_SMOTENC | REF_T19_01_REAL_B0 | 0.2720 | 0.2505 | 0.0216 | 8.6100 |
| C_AUGMENTATION_AND_NOWEATHER | LightGBM No-Weather vs Real LightGBM | REF_L18_10_NO_WEATHER | REF_L18_01_REAL_B0 | 0.2732 | 0.2691 | 0.0040 | 1.5045 |

## 7. Paired Uncertainty Analysis (1,000 Replicates, Row-Level Stratified & Calendar-Week Block)

> Row-level stratified bootstrap is exploratory under temporal dependence; calendar-week block bootstrap (`64` calendar weeks) explicitly accounts for within-week temporal correlation.

| comparison_label | observed_delta_macro_f1 | row_ci95_low | row_ci95_high | block_ci95_low | block_ci95_high | block_prob_delta_gt_zero |
| --- | --- | --- | --- | --- | --- | --- |
| Primary LightGBM vs Primary Perceptron | 0.0923 | 0.0878 | 0.0971 | 0.0835 | 0.1011 | 1.0000 |
| Primary TabNet vs Primary Perceptron | 0.0801 | 0.0759 | 0.0843 | 0.0711 | 0.0886 | 1.0000 |
| Primary LightGBM vs Primary TabNet | 0.0122 | 0.0086 | 0.0165 | 0.0068 | 0.0180 | 1.0000 |
| Primary Perceptron ROS vs Real Perceptron | -0.0331 | -0.0371 | -0.0289 | -0.0374 | -0.0285 | 0.0000 |
| Primary LightGBM ROS+w0.25 vs Real LightGBM | -0.0003 | -0.0049 | 0.0043 | -0.0053 | 0.0045 | 0.4130 |
| Primary TabNet ROS+w0.25 vs Real TabNet | 0.0061 | 0.0020 | 0.0102 | 0.0001 | 0.0115 | 0.9750 |
| Sec LightGBM ROS vs Real LightGBM | 0.0098 | 0.0057 | 0.0142 | 0.0050 | 0.0145 | 1.0000 |
| Sec TabNet SMOTENC vs Real TabNet | 0.0216 | 0.0171 | 0.0261 | 0.0161 | 0.0267 | 1.0000 |
| LightGBM No-Weather vs Real LightGBM | 0.0040 | -0.0003 | 0.0082 | -0.0009 | 0.0089 | 0.9400 |
