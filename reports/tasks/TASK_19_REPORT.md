# TASK-19 — TabNet Training & Attention Mask Preparation

## 1. Executive Summary

- **Final Status:** `COMPLETE_WITH_WARNINGS — READY_FOR_TASK20`
- **Selected Architecture (Controlled 2-Config Real-Only Temporal CV):** `T19-B_MEDIUM` (`n_d=16, n_a=16, n_steps=3`, `25,684` parameters, `15` fixed epochs, `drop_last=False`, `weights=0`, explicit `CrossEntropyLoss`).
- **Pre-Validation CV Selections:**
  - Best weighting strategy: `T19-03_WEIGHT_050 (CV=0.322691)`
  - Best augmentation strategy: `T19-06_ROS (CV=0.304402)`
  - Overall CV-selected strategy (`T19-01..06`): `T19-03_WEIGHT_050 (CV=0.322691)`
- **Outer Guarded VALIDATION (`n=50,000`):** Best observed strategy = `T19-04_SMOTENC (0.332220)`; `T19-01_REAL_B0` = **0.2664**.
- **Governance:** `TEST` never accessed; no outer VALIDATION tuning or early stopping; independent full retraining determinism: `NOT_MEASURED`; `Model family winner: NOT_FINALIZED`.

## 2. CPU Feasibility Pilot & Loss / Weighting Semantics

- **Pilot:** 2-epoch CPU feasibility runs on `FOLD_1` (`60,000` rows) for both `T19-A_COMPACT` and `T19-B_MEDIUM` completed in `21.57s` (projected full-plan training time `71.2` min, well inside the 60-minute budget). Pilot models were discarded.
- **Weighting Semantics Verified in Source:** `pytorch-tabnet 4.1.0` uses `weights` for `WeightedRandomSampler` subsampling. We set `weights=0` and applied explicit normalized `torch.nn.CrossEntropyLoss(weight=w)` aligned with `classes_=[1,2,3,4]` (`target_mapper={1:0, 2:1, 3:2, 4:3}`).
- **Training Objective Loss Semantics:** TabNet's reported training `loss` combines CrossEntropyLoss with `-lambda_sparse * M_loss` (`lambda_sparse=0.001`), whereas fold evaluation `eval_logloss` is unweighted multiclass log loss.

## 3. Controlled Architecture Comparison (Real-Only 3-Fold CV — Not Comprehensive HPO)

| arch_order | architecture | n_d | n_a | n_steps | parameter_count | fold1_macro_f1 | fold2_macro_f1 | fold3_macro_f1 | mean_eval_macro_f1 | std_eval_macro_f1 | mean_eval_balanced_accuracy | pooled_oof_macro_f1 | total_3fold_fit_seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | T19-B_MEDIUM | 16 | 16 | 3 | 25664 | 0.2694 | 0.2682 | 0.2962 | 0.2779 | 0.0158 | 0.2877 | 0.2784 | 297.8500 |
| 0 | T19-A_COMPACT | 8 | 8 | 3 | 8568 | 0.2613 | 0.2812 | 0.2832 | 0.2752 | 0.0121 | 0.2829 | 0.2752 | 254.0900 |

## 4. Outer Guarded VALIDATION Results (All 9 Full-TRAIN Models)

> `T19-07_REAL_A1`, `T19-08_NO_WEATHER` (`26` features), and `T19-09_GUARDED_B0` are full-TRAIN control experiments (`temporal CV = NOT_RUN_CONTROL_FULL_TRAIN_ONLY`).

| experiment_id | pipeline_id | temporal_cv_status | train_rows | n_features | macro_f1 | balanced_accuracy | multiclass_log_loss | macro_ovr_roc_auc | macro_average_precision | macro_trapezoidal_pr_auc |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| T19-01_REAL_B0 | P0_PRIMARY_B0 | COMPLETED_3_FOLDS | 150000 | 35 | 0.2664 | 0.2694 | 0.5604 | 0.6654 | 0.2893 | 0.2892 |
| T19-02_WEIGHT_025 | P0_PRIMARY_B0 | COMPLETED_3_FOLDS | 150000 | 35 | 0.2849 | 0.2878 | 0.6145 | 0.7095 | 0.3110 | 0.3069 |
| T19-03_WEIGHT_050 | P0_PRIMARY_B0 | COMPLETED_3_FOLDS | 150000 | 35 | 0.2821 | 0.3225 | 0.7616 | 0.6661 | 0.2921 | 0.2918 |
| T19-04_SMOTENC | P0_PRIMARY_B0 | COMPLETED_3_FOLDS | 161756 | 35 | 0.3322 | 0.3436 | 0.6859 | 0.7022 | 0.3037 | 0.3033 |
| T19-05_CTGAN | P0_PRIMARY_B0 | COMPLETED_3_FOLDS | 161756 | 35 | 0.1259 | 0.2916 | 4.4800 | 0.5828 | 0.2619 | 0.2618 |
| T19-06_ROS | P0_PRIMARY_B0 | COMPLETED_3_FOLDS | 161756 | 35 | 0.3189 | 0.3337 | 0.6966 | 0.6989 | 0.2975 | 0.2971 |
| T19-07_REAL_A1 | P1_PRIMARY_A1 | NOT_RUN_CONTROL_FULL_TRAIN_ONLY | 150000 | 35 | 0.2640 | 0.2679 | 0.5732 | 0.6846 | 0.3238 | 0.3231 |
| T19-08_NO_WEATHER | C0_NO_WEATHER | NOT_RUN_CONTROL_FULL_TRAIN_ONLY | 150000 | 26 | 0.2756 | 0.2935 | 0.6550 | 0.6937 | 0.3119 | 0.3115 |
| T19-09_GUARDED_B0 | C1_GUARDED_B0 | NOT_RUN_CONTROL_FULL_TRAIN_ONLY | 150000 | 35 | 0.2626 | 0.2645 | 0.5621 | 0.6718 | 0.2897 | 0.2893 |

## 5. Severity 1 Minority Diagnostics

| experiment_id | support | predicted_count | tp | fp | fn | fpr | precision | recall | f1 | ovr_roc_auc | average_precision |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| T19-01_REAL_B0 | 294 | 0 | 0 | 0 | 294 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.6203 | 0.0102 |
| T19-02_WEIGHT_025 | 294 | 10 | 0 | 10 | 294 | 0.0002 | 0.0000 | 0.0000 | 0.0000 | 0.8005 | 0.0925 |
| T19-03_WEIGHT_050 | 294 | 131 | 0 | 131 | 294 | 0.0026 | 0.0000 | 0.0000 | 0.0000 | 0.6799 | 0.0130 |
| T19-04_SMOTENC | 294 | 237 | 37 | 200 | 257 | 0.0040 | 0.1561 | 0.1259 | 0.1394 | 0.8120 | 0.0594 |
| T19-05_CTGAN | 294 | 88 | 1 | 87 | 293 | 0.0018 | 0.0114 | 0.0034 | 0.0052 | 0.6708 | 0.0172 |
| T19-06_ROS | 294 | 210 | 35 | 175 | 259 | 0.0035 | 0.1667 | 0.1190 | 0.1389 | 0.8084 | 0.0552 |
| T19-07_REAL_A1 | 294 | 0 | 0 | 0 | 294 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.7494 | 0.1547 |
| T19-08_NO_WEATHER | 294 | 1 | 1 | 0 | 293 | 0.0000 | 1.0000 | 0.0034 | 0.0068 | 0.7549 | 0.1006 |
| T19-09_GUARDED_B0 | 294 | 0 | 0 | 0 | 294 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.7430 | 0.0424 |

## 6. Strategy Comparison vs. `T19-01_REAL_B0`

| experiment_id | strategy | temporal_cv_status | cv_mean_macro_f1 | val_macro_f1 | delta_val_macro_f1_vs_real | relative_pct_vs_real | val_balanced_accuracy | sev1_recall | sev1_f1 | sev1_tp | sev1_fp | sev4_recall | sev4_f1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| T19-01_REAL_B0 | REAL_ONLY_UNWEIGHTED | COMPLETED_3_FOLDS | 0.2779 | 0.2664 | 0.0000 | 0.0000 | 0.2694 | 0.0000 | 0.0000 | 0 | 0 | 0.0000 | 0.0000 |
| T19-02_WEIGHT_025 | LOSS_WEIGHT_0.25 | COMPLETED_3_FOLDS | 0.3142 | 0.2849 | 0.0185 | 6.9438 | 0.2878 | 0.0000 | 0.0000 | 0 | 10 | 0.0728 | 0.0723 |
| T19-03_WEIGHT_050 | LOSS_WEIGHT_0.50 | COMPLETED_3_FOLDS | 0.3227 | 0.2821 | 0.0157 | 5.8895 | 0.3225 | 0.0000 | 0.0000 | 0 | 131 | 0.2009 | 0.0906 |
| T19-04_SMOTENC | REAL_PLUS_SMOTENC | COMPLETED_3_FOLDS | 0.2937 | 0.3322 | 0.0658 | 24.7128 | 0.3436 | 0.1258 | 0.1394 | 37 | 200 | 0.1429 | 0.0826 |
| T19-05_CTGAN | REAL_PLUS_CTGAN_EXT | COMPLETED_3_FOLDS | 0.1897 | 0.1259 | -0.1405 | -52.7344 | 0.2916 | 0.0034 | 0.0052 | 1 | 87 | 0.8756 | 0.0506 |
| T19-06_ROS | REAL_PLUS_ROS_CONTROL | COMPLETED_3_FOLDS | 0.3044 | 0.3189 | 0.0526 | 19.7280 | 0.3337 | 0.1190 | 0.1389 | 35 | 175 | 0.1502 | 0.0756 |
| T19-07_REAL_A1 | CONTROL_IMPUTATION_A1 | NOT_RUN_CONTROL_FULL_TRAIN_ONLY | nan | 0.2640 | -0.0024 | -0.8847 | 0.2679 | 0.0000 | 0.0000 | 0 | 0 | 0.0000 | 0.0000 |
| T19-08_NO_WEATHER | CONTROL_NO_WEATHER | NOT_RUN_CONTROL_FULL_TRAIN_ONLY | nan | 0.2756 | 0.0093 | 3.4729 | 0.2935 | 0.0034 | 0.0068 | 1 | 0 | 0.0074 | 0.0134 |
| T19-09_GUARDED_B0 | CONTROL_GUARDED_ORIGINAL | NOT_RUN_CONTROL_FULL_TRAIN_ONLY | nan | 0.2626 | -0.0038 | -1.4326 | 0.2645 | 0.0000 | 0.0000 | 0 | 0 | 0.0037 | 0.0070 |

## 7. Global Feature Importance & Attention Mask Summary

> `pytorch-tabnet 4.1.0`'s `explain()` already performs input-level reduction via `reducing_matrix` (`35` Primary / `26` No-Weather); no second aggregation was applied. Attention masks are **not** causal importance or Shapley attributions. Minority-focused diagnostic masks are strictly separate from uniform population masks.

### Top 15 Global Features (`T19-01_REAL_B0`)
| feature_name | importance_raw | importance_share_pct |
| --- | --- | --- |
| State | 0.2870 | 28.7011 |
| Traffic_Signal | 0.1699 | 16.9927 |
| Month_Cos | 0.1209 | 12.0942 |
| Timezone | 0.0863 | 8.6340 |
| Start_Lng | 0.0834 | 8.3360 |
| Crossing | 0.0739 | 7.3925 |
| Hour_Sin | 0.0545 | 5.4464 |
| Stop | 0.0494 | 4.9365 |
| Visibility(mi) | 0.0149 | 1.4924 |
| Traffic_Calming | 0.0128 | 1.2819 |
| Railway | 0.0108 | 1.0845 |
| Bump | 0.0087 | 0.8715 |
| Roundabout | 0.0074 | 0.7408 |
| Civil_Twilight | 0.0073 | 0.7272 |
| Wind_Direction | 0.0071 | 0.7122 |

### Attention Mask Sparsity & Row-Sum Diagnostics (Excerpt)
| experiment_id | sample_kind | step | sample_rows | n_features | sparsity_fraction | mean_active_features | mean_row_sum | min_row_sum | max_row_sum | zero_sum_rows |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| T19-01_REAL_B0 | UNIFORM_VAL_1000 | 1 | 1000 | 35 | 0.9254 | 2.6110 | 1.0000 | 1.0000 | 1.0000 | 0 |
| T19-01_REAL_B0 | UNIFORM_VAL_1000 | 2 | 1000 | 35 | 0.9460 | 1.8910 | 1.0000 | 1.0000 | 1.0000 | 0 |
| T19-01_REAL_B0 | UNIFORM_VAL_1000 | 3 | 1000 | 35 | 0.9281 | 2.5160 | 1.0000 | 1.0000 | 1.0000 | 0 |
| T19-01_REAL_B0 | MINORITY_DIAGNOSTIC_1000 | 1 | 1000 | 35 | 0.9283 | 2.5110 | 1.0000 | 1.0000 | 1.0000 | 0 |
| T19-01_REAL_B0 | MINORITY_DIAGNOSTIC_1000 | 2 | 1000 | 35 | 0.9465 | 1.8720 | 1.0000 | 1.0000 | 1.0000 | 0 |
| T19-01_REAL_B0 | MINORITY_DIAGNOSTIC_1000 | 3 | 1000 | 35 | 0.9192 | 2.8280 | 1.0000 | 1.0000 | 1.0000 | 0 |
| T19-02_WEIGHT_025 | UNIFORM_VAL_1000 | 1 | 1000 | 35 | 0.9277 | 2.5310 | 1.0000 | 1.0000 | 1.0000 | 0 |
| T19-02_WEIGHT_025 | UNIFORM_VAL_1000 | 2 | 1000 | 35 | 0.9566 | 1.5190 | 1.0000 | 1.0000 | 1.0000 | 0 |
| T19-02_WEIGHT_025 | UNIFORM_VAL_1000 | 3 | 1000 | 35 | 0.9275 | 2.5360 | 1.0000 | 1.0000 | 1.0000 | 0 |
| T19-03_WEIGHT_050 | UNIFORM_VAL_1000 | 1 | 1000 | 35 | 0.9390 | 2.1360 | 1.0000 | 1.0000 | 1.0000 | 0 |
| T19-03_WEIGHT_050 | UNIFORM_VAL_1000 | 2 | 1000 | 35 | 0.9461 | 1.8860 | 1.0000 | 1.0000 | 1.0000 | 0 |
| T19-03_WEIGHT_050 | UNIFORM_VAL_1000 | 3 | 1000 | 35 | 0.9047 | 3.3370 | 1.0000 | 1.0000 | 1.0000 | 0 |
