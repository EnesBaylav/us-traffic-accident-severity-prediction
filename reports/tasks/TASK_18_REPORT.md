# TASK-18 — LightGBM Training & Optuna Hyperparameter Optimization

## 1. Executive Summary

- **Final Status:** `COMPLETE_WITH_WARNINGS — READY_FOR_TASK19`
- **Optuna Study (`LGBM-OPTUNA-V1`):** `30 / 30` sequential TPE trials completed on real-only, unweighted 3-fold temporal CV (`SQLite` persisted; independent full-search replay: `NOT_MEASURED`).
- **Best Trial:** `#15` -> Mean 3-Fold CV Macro F1 = **0.3668** vs. Enqueued Baseline Trial `#0` (**0.3481**, improvement `+0.0186` / `+5.35%`).
- **Pre-Validation CV Selections (Locked Before Opening VALIDATION):**
  - Best class weighting `gamma`: `0.50 (L18-03_WEIGHT_050, CV=0.3792)`
  - Best augmentation method: `L18-08_ROS (CV=0.3744)`
  - Overall CV-selected strategy (`L18-01..08`): `L18-03_WEIGHT_050`
- **Outer Guarded VALIDATION (`n=50,000`):** Best observed strategy = `L18-08_ROS (0.315822)` (Macro F1 = **0.3158**); `L18-01_REAL_B0` = **0.3140**.
- **Governance:** `TEST` was never accessed; no outer VALIDATION tuning or threshold optimization was performed; `Model family winner: NOT_FINALIZED`.

## 2. Top 10 Optuna Trials (Real-Only Unweighted Temporal CV)

| trial_number | n_estimators | learning_rate | max_depth | num_leaves | min_child_samples | subsample | colsample_bytree | mean_eval_macro_f1 | mean_eval_balanced_accuracy |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 15.0000 | 400.0000 | 0.1606 | 6.0000 | 28.0000 | 10.0000 | 0.8000 | 0.8000 | 0.3668 | 0.3585 |
| 25.0000 | 450.0000 | 0.1561 | 6.0000 | 18.0000 | 60.0000 | 1.0000 | 0.8000 | 0.3654 | 0.3554 |
| 23.0000 | 500.0000 | 0.1526 | 6.0000 | 28.0000 | 50.0000 | 0.8000 | 0.8000 | 0.3646 | 0.3565 |
| 24.0000 | 450.0000 | 0.1995 | 6.0000 | 25.0000 | 10.0000 | 1.0000 | 0.8000 | 0.3640 | 0.3560 |
| 12.0000 | 550.0000 | 0.0928 | 6.0000 | 27.0000 | 70.0000 | 0.8000 | 0.8000 | 0.3631 | 0.3537 |
| 28.0000 | 400.0000 | 0.1196 | 6.0000 | 29.0000 | 20.0000 | 0.9000 | 0.8000 | 0.3628 | 0.3530 |
| 20.0000 | 450.0000 | 0.0976 | 6.0000 | 34.0000 | 40.0000 | 0.8000 | 0.7000 | 0.3611 | 0.3517 |
| 13.0000 | 600.0000 | 0.1009 | 6.0000 | 27.0000 | 140.0000 | 0.8000 | 1.0000 | 0.3611 | 0.3524 |
| 26.0000 | 400.0000 | 0.1400 | 6.0000 | 15.0000 | 80.0000 | 0.8000 | 0.8000 | 0.3610 | 0.3513 |
| 27.0000 | 350.0000 | 0.0927 | 6.0000 | 20.0000 | 110.0000 | 1.0000 | 0.8000 | 0.3608 | 0.3496 |

## 3. Class Weighting Sensitivity (`gamma in [0.0, 0.25, 0.50, 0.75, 1.0]`)

> **Calibration Caveat:** Predicted probabilities from class-weighted (`gamma > 0`) or oversampled models are **not** calibrated probabilities and must not be interpreted as true posterior event probabilities.

| experiment_id | gamma | cv_mean_macro_f1 | cv_mean_balanced_accuracy | pooled_oof_macro_f1 | val_macro_f1 | val_balanced_accuracy | val_log_loss | val_sev1_precision | val_sev1_recall | val_sev1_f1 | val_sev1_tp | val_sev1_fp | val_sev1_pred_count | val_sev4_precision | val_sev4_recall | val_sev4_f1 | val_sev4_tp | val_sev4_fp |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| L18-01_REAL_B0 | 0.0000 | 0.3668 | 0.3585 | 0.3687 | 0.3140 | 0.3387 | 0.6267 | 0.0213 | 0.0034 | 0.0059 | 1 | 46 | 47 | 0.0888 | 0.0903 | 0.0896 | 98 | 1005 |
| L18-02_WEIGHT_025 | 0.2500 | 0.3743 | 0.3717 | 0.3761 | 0.3129 | 0.3597 | 0.6791 | 0.0000 | 0.0000 | 0.0000 | 0 | 53 | 53 | 0.0823 | 0.1585 | 0.1083 | 172 | 1918 |
| L18-03_WEIGHT_050 | 0.5000 | 0.3792 | 0.3891 | 0.3805 | 0.3057 | 0.3765 | 0.7579 | 0.0000 | 0.0000 | 0.0000 | 0 | 115 | 115 | 0.0719 | 0.2313 | 0.1097 | 251 | 3242 |
| L18-04_WEIGHT_075 | 0.7500 | 0.3747 | 0.4045 | 0.3761 | 0.2971 | 0.3960 | 0.8621 | 0.0057 | 0.0034 | 0.0043 | 1 | 173 | 174 | 0.0665 | 0.3410 | 0.1113 | 370 | 5192 |
| L18-05_WEIGHT_100 | 1.0000 | 0.3610 | 0.4124 | 0.3625 | 0.2758 | 0.4038 | 1.0250 | 0.0000 | 0.0000 | 0.0000 | 0 | 326 | 326 | 0.0577 | 0.4636 | 0.1026 | 503 | 8221 |

## 4. Outer Guarded VALIDATION Results (All 11 Full-TRAIN Models)

> `L18-09_REAL_A1`, `L18-10_NO_WEATHER`, and `L18-11_GUARDED_B0` are full-TRAIN control experiments (`temporal CV = NOT_RUN_CONTROL_FULL_TRAIN_ONLY`) and are never reported as temporal CV winners.

| experiment_id | pipeline_id | temporal_cv_status | train_rows | n_features | macro_f1 | balanced_accuracy | multiclass_log_loss | macro_ovr_roc_auc | macro_average_precision | macro_trapezoidal_pr_auc |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| L18-01_REAL_B0 | P0_PRIMARY_B0 | COMPLETED_3_FOLDS | 150000 | 182 | 0.3140 | 0.3387 | 0.6267 | 0.6975 | 0.3126 | 0.3124 |
| L18-02_WEIGHT_025 | P0_PRIMARY_B0 | COMPLETED_3_FOLDS | 150000 | 182 | 0.3129 | 0.3597 | 0.6791 | 0.7144 | 0.3138 | 0.3137 |
| L18-03_WEIGHT_050 | P0_PRIMARY_B0 | COMPLETED_3_FOLDS | 150000 | 182 | 0.3057 | 0.3765 | 0.7579 | 0.7091 | 0.3139 | 0.3137 |
| L18-04_WEIGHT_075 | P0_PRIMARY_B0 | COMPLETED_3_FOLDS | 150000 | 182 | 0.2971 | 0.3960 | 0.8621 | 0.7198 | 0.3126 | 0.3123 |
| L18-05_WEIGHT_100 | P0_PRIMARY_B0 | COMPLETED_3_FOLDS | 150000 | 182 | 0.2758 | 0.4038 | 1.0250 | 0.7037 | 0.3086 | 0.3084 |
| L18-06_SMOTENC | P0_PRIMARY_B0 | COMPLETED_3_FOLDS | 161756 | 182 | 0.3150 | 0.3480 | 0.6481 | 0.7122 | 0.3127 | 0.3125 |
| L18-07_CTGAN | P0_PRIMARY_B0 | COMPLETED_3_FOLDS | 161756 | 182 | 0.3124 | 0.3357 | 0.6064 | 0.7129 | 0.3122 | 0.3125 |
| L18-08_ROS | P0_PRIMARY_B0 | COMPLETED_3_FOLDS | 161756 | 182 | 0.3158 | 0.3537 | 0.6596 | 0.7075 | 0.3131 | 0.3130 |
| L18-09_REAL_A1 | P1_PRIMARY_A1 | NOT_RUN_CONTROL_FULL_TRAIN_ONLY | 150000 | 182 | 0.3130 | 0.3371 | 0.6189 | 0.6955 | 0.3127 | 0.3126 |
| L18-10_NO_WEATHER | C0_NO_WEATHER | NOT_RUN_CONTROL_FULL_TRAIN_ONLY | 150000 | 81 | 0.3140 | 0.3483 | 0.6399 | 0.7212 | 0.3167 | 0.3165 |
| L18-11_GUARDED_B0 | C1_GUARDED_B0 | NOT_RUN_CONTROL_FULL_TRAIN_ONLY | 150000 | 182 | 0.3137 | 0.3389 | 0.6196 | 0.7075 | 0.3151 | 0.3149 |

## 5. Severity 1 Minority Diagnostics (Ranking vs. Argmax Failure & FP Cost)

| experiment_id | support | predicted_count | tp | fp | fn | fpr | precision | recall | f1 | ovr_roc_auc | average_precision |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| L18-01_REAL_B0 | 294 | 47 | 1 | 46 | 293 | 0.0009 | 0.0213 | 0.0034 | 0.0059 | 0.6097 | 0.0107 |
| L18-02_WEIGHT_025 | 294 | 53 | 0 | 53 | 294 | 0.0011 | 0.0000 | 0.0000 | 0.0000 | 0.6756 | 0.0098 |
| L18-03_WEIGHT_050 | 294 | 115 | 0 | 115 | 294 | 0.0023 | 0.0000 | 0.0000 | 0.0000 | 0.6544 | 0.0102 |
| L18-04_WEIGHT_075 | 294 | 174 | 1 | 173 | 293 | 0.0035 | 0.0057 | 0.0034 | 0.0043 | 0.7144 | 0.0141 |
| L18-05_WEIGHT_100 | 294 | 326 | 0 | 326 | 294 | 0.0066 | 0.0000 | 0.0000 | 0.0000 | 0.6797 | 0.0113 |
| L18-06_SMOTENC | 294 | 102 | 0 | 102 | 294 | 0.0021 | 0.0000 | 0.0000 | 0.0000 | 0.6746 | 0.0096 |
| L18-07_CTGAN | 294 | 35 | 0 | 35 | 294 | 0.0007 | 0.0000 | 0.0000 | 0.0000 | 0.6663 | 0.0092 |
| L18-08_ROS | 294 | 66 | 0 | 66 | 294 | 0.0013 | 0.0000 | 0.0000 | 0.0000 | 0.6468 | 0.0085 |
| L18-09_REAL_A1 | 294 | 47 | 0 | 47 | 294 | 0.0009 | 0.0000 | 0.0000 | 0.0000 | 0.5872 | 0.0075 |
| L18-10_NO_WEATHER | 294 | 36 | 0 | 36 | 294 | 0.0007 | 0.0000 | 0.0000 | 0.0000 | 0.6605 | 0.0110 |
| L18-11_GUARDED_B0 | 294 | 46 | 0 | 46 | 294 | 0.0009 | 0.0000 | 0.0000 | 0.0000 | 0.6340 | 0.0097 |

## 6. Strategy & Augmentation Comparison vs. `L18-01_REAL_B0`

| experiment_id | strategy | temporal_cv_status | cv_mean_macro_f1 | val_macro_f1 | delta_val_macro_f1_vs_real | relative_pct_vs_real | val_balanced_accuracy | sev1_recall | sev1_f1 | sev1_tp | sev1_fp | sev4_recall | sev4_f1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| L18-01_REAL_B0 | WEIGHT_GAMMA_0.00 | COMPLETED_3_FOLDS | 0.366768 | 0.3140 | 0.0000 | 0.0000 | 0.3387 | 0.0034 | 0.0059 | 1 | 46 | 0.0903 | 0.0896 |
| L18-02_WEIGHT_025 | WEIGHT_GAMMA_0.25 | COMPLETED_3_FOLDS | 0.374349 | 0.3129 | -0.0011 | -0.3500 | 0.3597 | 0.0000 | 0.0000 | 0 | 53 | 0.1585 | 0.1083 |
| L18-03_WEIGHT_050 | WEIGHT_GAMMA_0.50 | COMPLETED_3_FOLDS | 0.379166 | 0.3057 | -0.0083 | -2.6380 | 0.3765 | 0.0000 | 0.0000 | 0 | 115 | 0.2313 | 0.1097 |
| L18-04_WEIGHT_075 | WEIGHT_GAMMA_0.75 | COMPLETED_3_FOLDS | 0.374745 | 0.2971 | -0.0169 | -5.3823 | 0.3960 | 0.0034 | 0.0043 | 1 | 173 | 0.3410 | 0.1113 |
| L18-05_WEIGHT_100 | WEIGHT_GAMMA_1.00 | COMPLETED_3_FOLDS | 0.360981 | 0.2758 | -0.0382 | -12.1623 | 0.4038 | 0.0000 | 0.0000 | 0 | 326 | 0.4636 | 0.1026 |
| L18-06_SMOTENC | REAL_PLUS_SMOTENC | COMPLETED_3_FOLDS | 0.372826 | 0.3150 | 0.0010 | 0.3296 | 0.3480 | 0.0000 | 0.0000 | 0 | 102 | 0.1604 | 0.1050 |
| L18-07_CTGAN | REAL_PLUS_CTGAN_EXT | COMPLETED_3_FOLDS | 0.36381 | 0.3124 | -0.0016 | -0.5089 | 0.3357 | 0.0000 | 0.0000 | 0 | 35 | 0.0876 | 0.0926 |
| L18-08_ROS | REAL_PLUS_ROS_CONTROL | COMPLETED_3_FOLDS | 0.374361 | 0.3158 | 0.0019 | 0.5940 | 0.3537 | 0.0000 | 0.0000 | 0 | 66 | 0.1954 | 0.1117 |
| L18-09_REAL_A1 | CONTROL_IMPUTATION_A1 | NOT_RUN_CONTROL_FULL_TRAIN_ONLY | NOT_ESTIMABLE | 0.3130 | -0.0010 | -0.3143 | 0.3371 | 0.0000 | 0.0000 | 0 | 47 | 0.0839 | 0.0858 |
| L18-10_NO_WEATHER | CONTROL_NO_WEATHER | NOT_RUN_CONTROL_FULL_TRAIN_ONLY | NOT_ESTIMABLE | 0.3140 | 0.0000 | 0.0034 | 0.3483 | 0.0000 | 0.0000 | 0 | 36 | 0.1097 | 0.0999 |
| L18-11_GUARDED_B0 | CONTROL_GUARDED_ORIGINAL | NOT_RUN_CONTROL_FULL_TRAIN_ONLY | NOT_ESTIMABLE | 0.3137 | -0.0003 | -0.0813 | 0.3389 | 0.0000 | 0.0000 | 0 | 46 | 0.0912 | 0.0893 |

## 7. Preliminary Aggregated Feature Importance (`L18-01_REAL_B0`, Top 15 Original Attributes)

> Gain and split importances are descriptive tree-split diagnostics, **not** causal effects. Full permutation importance, SHAP, and TabNet mask comparisons are reserved for TASK-23.

| original_attribute | gain_importance | gain_share_pct | split_importance | split_share_pct |
| --- | --- | --- | --- | --- |
| Start_Lng | 51473.3475 | 18.1384 | 5987.0000 | 14.1620 |
| Start_Lat | 51333.4298 | 18.0891 | 6397.0000 | 15.1319 |
| State | 35409.7169 | 12.4778 | 3338.0000 | 7.8959 |
| Traffic_Signal | 24317.3373 | 8.5690 | 491.0000 | 1.1614 |
| Hour_Sin | 10903.7451 | 3.8423 | 2265.0000 | 5.3578 |
| DayOfWeek_Sin | 10878.8582 | 3.8335 | 1616.0000 | 3.8226 |
| Hour_Cos | 9430.6557 | 3.3232 | 2038.0000 | 4.8208 |
| Pressure(in) | 8548.8796 | 3.0125 | 2335.0000 | 5.5234 |
| Month_Sin | 8339.5673 | 2.9387 | 1368.0000 | 3.2360 |
| Crossing | 8055.4040 | 2.8386 | 325.0000 | 0.7688 |
| Wind_Direction | 7209.5620 | 2.5405 | 2242.0000 | 5.3034 |
| Humidity(%) | 6943.9970 | 2.4470 | 2107.0000 | 4.9840 |
| Temperature(F) | 6927.6349 | 2.4412 | 2092.0000 | 4.9486 |
| Weather_Condition | 6240.0726 | 2.1989 | 1639.0000 | 3.8770 |
| Month_Cos | 5815.4792 | 2.0493 | 1218.0000 | 2.8811 |

## 8. OOF Predictions & Methodological Caveats

1. **OOF Reusability & Optimism Risk:** Out-of-fold predictions and probabilities for `L18-01..08` are saved for TASK-20 imbalance/decision-policy research. Because temporal CV was already used for hyperparameter and strategy selection, reusing the same OOF predictions introduces optimism risk; unbiased nested-CV was not run.
2. **Low Fold Support:** Severity 1 evaluation support is `5 / 2 / 599` across `FOLD_1 / FOLD_2 / FOLD_3` (`LOW_SUPPORT` warning retained).
3. **Model Family Winner:** Not finalized in TASK-18; TabNet (TASK-19) and decision-policy/threshold tuning (TASK-20) remain to be evaluated.
