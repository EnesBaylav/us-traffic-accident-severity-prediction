# TASK-17 — Perceptron Model Training & Temporal Evaluation

## 1. Executive Summary

- **Final Status:** `COMPLETE_WITH_WARNINGS — READY_FOR_TASK18`
- **Selected Real-Only Temporal CV Configuration:** `scaler=ROBUST_FALLBACK`, `eta0=0.01`, `penalty=l2`, `alpha=0.0001`, `epochs=20` (3-Fold Mean Macro F1 = **0.2931**, Mean Balanced Accuracy = **0.2953**).
- **Best Full-TRAIN Strategy on Outer Guarded VALIDATION (`n=50,000`):** `P17-01_REAL_B0` with Macro F1 = **0.2630** (delta vs. `P17-01_REAL_B0` = `+0.0000`).
- **Decision-Score Semantics:** All ROC-AUC, Average Precision, and trapezoidal PR-AUC metrics were computed per-class in binary OvR mode directly from raw `decision_function` scores. Scores were **never** labeled as probabilities and no artificial softmax calibration was applied.
- **Model Family Winner:** Not finalized in TASK-17; TASK-16 untuned LightGBM (`0.3048` real-only, `0.3128` Real+SMOTENC) is cited strictly as a historical untuned reference.

## 2. Hyperparameter Search (Real-Only Temporal CV — Top 10 of 60 Candidates)

| config_id | scaler | eta0 | penalty | epoch | mean_eval_macro_f1 | std_eval_macro_f1 | mean_eval_balanced_accuracy | pooled_oof_macro_f1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| G04_ROB_e0.01_pl2 | ROBUST_FALLBACK | 0.0100 | l2 | 20 | 0.2931 | 0.0032 | 0.2953 | 0.2987 |
| G01_ROB_e0.001_pnone | ROBUST_FALLBACK | 0.0010 | None | 5 | 0.2927 | 0.0199 | 0.2957 | 0.2997 |
| G03_ROB_e0.01_pnone | ROBUST_FALLBACK | 0.0100 | None | 5 | 0.2927 | 0.0199 | 0.2957 | 0.2997 |
| G05_ROB_e0.1_pnone | ROBUST_FALLBACK | 0.1000 | None | 5 | 0.2927 | 0.0199 | 0.2957 | 0.2997 |
| G01_ROB_e0.001_pnone | ROBUST_FALLBACK | 0.0010 | None | 20 | 0.2917 | 0.0102 | 0.2974 | 0.2953 |
| G03_ROB_e0.01_pnone | ROBUST_FALLBACK | 0.0100 | None | 20 | 0.2917 | 0.0102 | 0.2974 | 0.2953 |
| G05_ROB_e0.1_pnone | ROBUST_FALLBACK | 0.1000 | None | 20 | 0.2917 | 0.0102 | 0.2974 | 0.2953 |
| G02_ROB_e0.001_pl2 | ROBUST_FALLBACK | 0.0010 | l2 | 30 | 0.2908 | 0.0075 | 0.3006 | 0.3013 |
| G04_ROB_e0.01_pl2 | ROBUST_FALLBACK | 0.0100 | l2 | 30 | 0.2901 | 0.0077 | 0.3011 | 0.2979 |
| G06_ROB_e0.1_pl2 | ROBUST_FALLBACK | 0.1000 | l2 | 20 | 0.2901 | 0.0115 | 0.2993 | 0.2929 |

## 3. Temporal Fold Evaluation (`P17-01` to `P17-06`)

> **Low-Support & Temporal Shift Warning:** Evaluation Severity 1 support shifts sharply across folds: `FOLD_1 = 5`, `FOLD_2 = 2`, `FOLD_3 = 599` (out of 30,000 rows per fold). `P17-07_REAL_A1`, `P17-08_NO_WEATHER`, and `P17-09_GUARDED_B0` are full-TRAIN control experiments (`temporal CV = NOT_RUN_CONTROL_FULL_TRAIN_ONLY`).

| experiment_id | fold_id | train_rows | eval_sev1_support | eval_macro_f1 | eval_balanced_accuracy | eval_macro_ovr_roc_auc | eval_macro_average_precision |
| --- | --- | --- | --- | --- | --- | --- | --- |
| P17-01_REAL_B0 | FOLD_1 | 60000 | 5 | 0.2962 | 0.2978 | 0.6603 | 0.3100 |
| P17-02_SQRT_WEIGHT | FOLD_1 | 60000 | 5 | 0.3032 | 0.3167 | 0.6363 | 0.3025 |
| P17-03_BALANCED_WEIGHT | FOLD_1 | 60000 | 5 | 0.0907 | 0.3266 | 0.5761 | 0.2701 |
| P17-04_SMOTENC | FOLD_1 | 64160 | 5 | 0.3093 | 0.3218 | 0.6122 | 0.2993 |
| P17-05_CTGAN | FOLD_1 | 64160 | 5 | 0.2979 | 0.3144 | 0.5990 | 0.3062 |
| P17-06_ROS | FOLD_1 | 64160 | 5 | 0.3000 | 0.3327 | 0.6054 | 0.3070 |
| P17-01_REAL_B0 | FOLD_2 | 90000 | 2 | 0.2935 | 0.2947 | 0.4989 | 0.2867 |
| P17-02_SQRT_WEIGHT | FOLD_2 | 90000 | 2 | 0.2692 | 0.2889 | 0.5126 | 0.2819 |
| P17-03_BALANCED_WEIGHT | FOLD_2 | 90000 | 2 | 0.1107 | 0.2445 | 0.4959 | 0.2513 |
| P17-04_SMOTENC | FOLD_2 | 95806 | 2 | 0.2815 | 0.3216 | 0.5107 | 0.2847 |
| P17-05_CTGAN | FOLD_2 | 95806 | 2 | 0.3006 | 0.3070 | 0.5761 | 0.2852 |
| P17-06_ROS | FOLD_2 | 95806 | 2 | 0.2913 | 0.2895 | 0.5372 | 0.2853 |
| P17-01_REAL_B0 | FOLD_3 | 120000 | 599 | 0.2898 | 0.2935 | 0.6220 | 0.2909 |
| P17-02_SQRT_WEIGHT | FOLD_3 | 120000 | 599 | 0.2813 | 0.2979 | 0.5787 | 0.2802 |
| P17-03_BALANCED_WEIGHT | FOLD_3 | 120000 | 599 | 0.0985 | 0.3094 | 0.5682 | 0.2648 |
| P17-04_SMOTENC | FOLD_3 | 127716 | 599 | 0.2838 | 0.3107 | 0.5992 | 0.2860 |
| P17-05_CTGAN | FOLD_3 | 127716 | 599 | 0.2614 | 0.2959 | 0.5657 | 0.2798 |
| P17-06_ROS | FOLD_3 | 127716 | 599 | 0.2947 | 0.3130 | 0.5994 | 0.2903 |

## 4. Outer Guarded VALIDATION Results (All 9 Full-TRAIN Models, `n=50,000`)

| experiment_id | pipeline_id | temporal_cv_status | train_rows | n_features | macro_f1 | balanced_accuracy | accuracy | weighted_f1 | macro_ovr_roc_auc | macro_average_precision | macro_trapezoidal_pr_auc |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| P17-01_REAL_B0 | P0_PRIMARY_B0 | COMPLETED_3_FOLDS | 150000 | 182 | 0.2630 | 0.2934 | 0.6141 | 0.6732 | 0.6378 | 0.2737 | 0.2739 |
| P17-02_SQRT_WEIGHT | P0_PRIMARY_B0 | COMPLETED_3_FOLDS | 150000 | 182 | 0.2506 | 0.3322 | 0.5017 | 0.5872 | 0.6560 | 0.2722 | 0.2720 |
| P17-03_BALANCED_WEIGHT | P0_PRIMARY_B0 | COMPLETED_3_FOLDS | 150000 | 182 | 0.1874 | 0.4180 | 0.3286 | 0.4367 | 0.6374 | 0.2770 | 0.2762 |
| P17-04_SMOTENC | P0_PRIMARY_B0 | COMPLETED_3_FOLDS | 161756 | 182 | 0.2376 | 0.2875 | 0.5379 | 0.6171 | 0.6326 | 0.2646 | 0.2643 |
| P17-05_CTGAN | P0_PRIMARY_B0 | COMPLETED_3_FOLDS | 161756 | 182 | 0.2369 | 0.2610 | 0.5801 | 0.6483 | 0.5308 | 0.2562 | 0.2566 |
| P17-06_ROS | P0_PRIMARY_B0 | COMPLETED_3_FOLDS | 161756 | 182 | 0.2419 | 0.3132 | 0.5078 | 0.5993 | 0.6475 | 0.2714 | 0.2712 |
| P17-07_REAL_A1 | P1_PRIMARY_A1 | NOT_RUN_CONTROL_FULL_TRAIN_ONLY | 150000 | 182 | 0.2495 | 0.2882 | 0.6270 | 0.6801 | 0.6251 | 0.2675 | 0.2674 |
| P17-08_NO_WEATHER | C0_NO_WEATHER | NOT_RUN_CONTROL_FULL_TRAIN_ONLY | 150000 | 81 | 0.2428 | 0.2849 | 0.5598 | 0.6340 | 0.6542 | 0.2752 | 0.2753 |
| P17-09_GUARDED_B0 | C1_GUARDED_B0 | NOT_RUN_CONTROL_FULL_TRAIN_ONLY | 150000 | 182 | 0.2544 | 0.2654 | 0.7130 | 0.7342 | 0.6236 | 0.2673 | 0.2674 |

## 5. Severity 1 Deep-Dive (Recall vs. False Positive Explosion)

| experiment_id | support | predicted_count | true_positives | false_positives | precision | recall | f1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| P17-01_REAL_B0 | 294 | 335 | 12 | 323 | 0.0358 | 0.0408 | 0.0382 |
| P17-02_SQRT_WEIGHT | 294 | 1027 | 47 | 980 | 0.0458 | 0.1599 | 0.0712 |
| P17-03_BALANCED_WEIGHT | 294 | 10585 | 212 | 10373 | 0.0200 | 0.7211 | 0.0390 |
| P17-04_SMOTENC | 294 | 109 | 0 | 109 | 0.0000 | 0.0000 | 0.0000 |
| P17-05_CTGAN | 294 | 284 | 0 | 284 | 0.0000 | 0.0000 | 0.0000 |
| P17-06_ROS | 294 | 169 | 5 | 164 | 0.0296 | 0.0170 | 0.0216 |
| P17-07_REAL_A1 | 294 | 35 | 0 | 35 | 0.0000 | 0.0000 | 0.0000 |
| P17-08_NO_WEATHER | 294 | 0 | 0 | 0 | 0.0000 | 0.0000 | 0.0000 |
| P17-09_GUARDED_B0 | 294 | 40 | 1 | 39 | 0.0250 | 0.0034 | 0.0060 |

## 6. Strategy & Augmentation Comparison vs. `P17-01_REAL_B0`

| experiment_id | strategy | train_rows | macro_f1 | delta_macro_f1_vs_real | relative_pct_vs_real | balanced_accuracy | sev1_recall | sev1_precision | sev1_f1 | sev1_tp | sev1_fp | sev4_recall | sev4_f1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| P17-01_REAL_B0 | REAL_ONLY | 150000 | 0.2630 | 0.0000 | 0.0000 | 0.2934 | 0.0408 | 0.0358 | 0.0382 | 12 | 323 | 0.0571 | 0.0426 |
| P17-02_SQRT_WEIGHT | SQRT_BALANCED_WEIGHT | 150000 | 0.2506 | -0.0124 | -4.7304 | 0.3322 | 0.1599 | 0.0458 | 0.0712 | 47 | 980 | 0.1576 | 0.0587 |
| P17-03_BALANCED_WEIGHT | BALANCED_WEIGHT | 150000 | 0.1874 | -0.0757 | -28.7707 | 0.4180 | 0.7211 | 0.0200 | 0.0390 | 212 | 10373 | 0.3613 | 0.0653 |
| P17-04_SMOTENC | REAL_PLUS_SMOTENC | 161756 | 0.2376 | -0.0254 | -9.6593 | 0.2875 | 0.0000 | 0.0000 | 0.0000 | 0 | 109 | 0.1889 | 0.0587 |
| P17-05_CTGAN | REAL_PLUS_CTGAN_EXT | 161756 | 0.2369 | -0.0261 | -9.9299 | 0.2610 | 0.0000 | 0.0000 | 0.0000 | 0 | 284 | 0.0968 | 0.0393 |
| P17-06_ROS | REAL_PLUS_ROS_CONTROL | 161756 | 0.2419 | -0.0211 | -8.0251 | 0.3132 | 0.0170 | 0.0296 | 0.0216 | 5 | 164 | 0.3189 | 0.0620 |
| P17-07_REAL_A1 | CONTROL_IMPUTATION_A1 | 150000 | 0.2495 | -0.0135 | -5.1440 | 0.2882 | 0.0000 | 0.0000 | 0.0000 | 0 | 35 | 0.0028 | 0.0053 |
| P17-08_NO_WEATHER | CONTROL_NO_WEATHER | 150000 | 0.2428 | -0.0202 | -7.6925 | 0.2849 | 0.0000 | 0.0000 | 0.0000 | 0 | 0 | 0.1290 | 0.0430 |
| P17-09_GUARDED_B0 | CONTROL_GUARDED_ORIGINAL | 150000 | 0.2544 | -0.0087 | -3.2914 | 0.2654 | 0.0034 | 0.0250 | 0.0060 | 1 | 39 | 0.0000 | 0.0000 |

## 7. Historical Reference & Verified TASK-16 Reporting Errata Note

- **Historical Reference (TASK-16 Untuned LightGBM):** Dummy `0.2314`, Real-only `0.3048`, Real+SMOTENC `0.3128`, Real+CTGAN `0.3012`, Real+ROS `0.3103` (all had `0.000` Severity 1 recall). Because LightGBM was fixed/untuned in TASK-16, no final model-family winner is declared here.
- **Confirmed TASK-16 Errata Note (Read-Only Audit; TASK-16 Artifacts Preserved Unchanged):**
  1. In `reports/tables/utility_augmentation_comparison.csv`, the `U1_TRTR_FULL` self-reference row recorded `prob_delta_gt_zero = 0.5` as a placeholder; mathematically, a self-comparison has identically zero delta (`P(delta > 0) = 0.0` / `NOT_APPLICABLE`).
  2. In `reports/tables/utility_pool_generation_summary.csv`, SMOTENC's single joint 4-class `fit_resample()` duration (`558.58s`) was divided equally (`139.645s`) across the four class rows; in practice, compute was dominated by the 101,674-row Severity 2 k-NN pass rather than uniform per-class time.
  - Neither reporting detail affected any TASK-16 classification metrics, checksums, or conclusions; TASK-16 files were intentionally left untouched.
