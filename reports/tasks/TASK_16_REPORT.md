# TASK-16 — Synthetic Data Utility Evaluation: TRTR, TSTR & Augmented Training

## 1. Executive Summary

- **Final Status:** `COMPLETE_WITH_WARNINGS — READY_FOR_TASK17`
- **Dataset Version:** `WORKING_DATASET_V1 LOCKED` (TRAIN=150,000, Outer Guarded VALIDATION=50,000; TEST locked and unopened)
- **Utility Pools Generated (Pre-Evaluation):** SMOTENC `{1: 2000, 2: 2000, 3: 2000, 4: 2000}` (COMPLETE), CTGAN `{1: 2000, 2: 2000, 3: 2000, 4: 2000}` (COMPLETE), zero generator retraining.
- **Primary Metric (Macro F1 on Outer Guarded VALIDATION):**
  - `U1_TRTR_FULL`: **0.3048** (vs. `U0_DUMMY`: 0.2314)
  - `U2_TSTR_SMOTENC` (Frozen Real Prep): **0.2427** | `U3_TSTR_CTGAN`: **0.1710**
  - Controlled Balanced (`631/class (2524 total)`): `U4_TRTR_BALANCED` **0.2050** vs. `U5_TSTR_SMOTENC_BALANCED` **0.2228** vs. `U6_TSTR_CTGAN_BALANCED` **0.1918**
  - Augmentation (`161,756` rows, matched class distribution): `U7_REAL_PLUS_SMOTENC` **0.3128**, `U8_REAL_PLUS_CTGAN` **0.3012**, `U9_REAL_PLUS_RANDOM_OVERSAMPLING` **0.3103**
- **Best Augmentation Method:** `U7_REAL_PLUS_SMOTENC` (+0.008006 (+2.63%))
- **Fidelity vs. Utility Agreement:** AGREE (SMOTENC leads both TASK-15 fidelity and TASK-16 TSTR + augmentation utility)

## 2. Scope, Governance & Preprocessing Transparency

- All utility pools were generated exclusively from authorized `FULL_TRAIN` real data (`P0_PRIMARY_B0`, excluding `raw_row_index=2638812` from generator fit only) and checksum-locked **before** opening guarded `VALIDATION`.
- **TRTR / TSTR Terminology:** In TASK-16, "Test on Real" refers strictly to evaluation on the **50,000 outer guarded VALIDATION** records (`Sev 1: 294`, `Sev 2: 43,071`, `Sev 3: 5,550`, `Sev 4: 1,085`). The locked `TEST` partition was never accessed.
- **Frozen Real Preprocessing Disclosure:** Primary TSTR runs (`U2`, `U3`, `U5`, `U6`) are labeled `TSTR_WITH_FROZEN_REAL_PREPROCESSING` because the shared `P0_PRIMARY_B0` imputer and OHE encoder were fitted on real `TRAIN`. Strict synthetic-only learned preprocessing sensitivity runs (`S1_TSTR_SMOTENC_SYNTH_PREP`, `S2_TSTR_CTGAN_SYNTH_PREP`) are reported separately below.
- **Fixed Classifier:** All models used the identical TASK-10/16 `LGBMClassifier` (`objective=multiclass`, `n_estimators=100`, `learning_rate=0.1`, `num_leaves=31`, `random_state=42`, `class_weight=None`, `zero_as_missing=False`, `use_missing=True`), with zero hyperparameter optimization, no early stopping, and no threshold tuning. Note: TASK-10 (`29` features, temporary OHE) is a historical reference and not directly identical to TASK-16 (`35` features / `182` OHE columns).

## 3. Four-Class Utility Pool Generation Summary

| method | target_class | requested_rows | candidate_rows | rejected_wrong_class | rejected_invalid_domain | accepted_rows | acceptance_rate | budget_shortfall | sampling_seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SMOTENC | 1 | 2000 | 2000 | 0 | 0 | 2000 | 1.0000 | 0 | 139.6450 |
| SMOTENC | 2 | 2000 | 2000 | 0 | 0 | 2000 | 1.0000 | 0 | 139.6450 |
| SMOTENC | 3 | 2000 | 2000 | 0 | 0 | 2000 | 1.0000 | 0 | 139.6450 |
| SMOTENC | 4 | 2000 | 2000 | 0 | 0 | 2000 | 1.0000 | 0 | 139.6450 |
| CTGAN | 1 | 2000 | 135000 | 131495 | 1459 | 2000 | 0.0152 | 0 | 7.4796 |
| CTGAN | 2 | 2000 | 10000 | 3949 | 3017 | 2000 | 0.3034 | 0 | 0.5616 |
| CTGAN | 3 | 2000 | 20000 | 15429 | 1903 | 2000 | 0.1334 | 0 | 1.0752 |
| CTGAN | 4 | 2000 | 25000 | 21461 | 1335 | 2000 | 0.0882 | 0 | 1.3109 |

## 4. Classification Performance Across All Experiments (Outer VALIDATION)

| experiment_id | preprocessing_scope | train_rows | n_features | macro_f1 | balanced_accuracy | accuracy | weighted_f1 | macro_ovr_roc_auc | macro_average_precision | macro_trapezoidal_pr_auc |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| U0_DUMMY | FROZEN_REAL_P0_PRIMARY_B0 | 150000 | 182 | 0.2314 | 0.2500 | 0.8614 | 0.7973 | 0.5000 | 0.2500 | 0.6250 |
| U1_TRTR_FULL | FROZEN_REAL_P0_PRIMARY_B0 | 150000 | 182 | 0.3048 | 0.3182 | 0.7542 | 0.7712 | 0.6781 | 0.3092 | 0.3095 |
| U2_TSTR_SMOTENC | TSTR_WITH_FROZEN_REAL_PREPROCESSING | 8000 | 182 | 0.2427 | 0.3582 | 0.4749 | 0.5725 | 0.6894 | 0.2877 | 0.2876 |
| U3_TSTR_CTGAN | TSTR_WITH_FROZEN_REAL_PREPROCESSING | 8000 | 182 | 0.1710 | 0.2256 | 0.3489 | 0.4570 | 0.4937 | 0.2400 | 0.2404 |
| U4_TRTR_BALANCED | FROZEN_REAL_P0_PRIMARY_B0 | 2524 | 182 | 0.2050 | 0.3307 | 0.3756 | 0.4796 | 0.6141 | 0.2740 | 0.2739 |
| U5_TSTR_SMOTENC_BALANCED | TSTR_WITH_FROZEN_REAL_PREPROCESSING | 2524 | 182 | 0.2228 | 0.3337 | 0.4246 | 0.5260 | 0.6719 | 0.2801 | 0.2804 |
| U6_TSTR_CTGAN_BALANCED | TSTR_WITH_FROZEN_REAL_PREPROCESSING | 2524 | 182 | 0.1918 | 0.2511 | 0.4157 | 0.5237 | 0.5011 | 0.2437 | 0.2436 |
| U7_REAL_PLUS_SMOTENC | FROZEN_REAL_P0_PRIMARY_B0 | 161756 | 182 | 0.3128 | 0.3337 | 0.7474 | 0.7692 | 0.6707 | 0.3080 | 0.3078 |
| U8_REAL_PLUS_CTGAN | FROZEN_REAL_P0_PRIMARY_B0 | 161756 | 182 | 0.3012 | 0.3150 | 0.7533 | 0.7701 | 0.6973 | 0.3073 | 0.3072 |
| U9_REAL_PLUS_RANDOM_OVERSAMPLING | FROZEN_REAL_P0_PRIMARY_B0 | 161756 | 182 | 0.3103 | 0.3373 | 0.7383 | 0.7640 | 0.6422 | 0.3082 | 0.3081 |
| S1_TSTR_SMOTENC_SYNTH_PREP | STRICT_SYNTHETIC_ONLY_LEARNED_PREPROCESSING | 8000 | 132 | 0.2427 | 0.3582 | 0.4749 | 0.5725 | 0.6894 | 0.2877 | 0.2876 |
| S2_TSTR_CTGAN_SYNTH_PREP | STRICT_SYNTHETIC_ONLY_LEARNED_PREPROCESSING | 8000 | 163 | 0.1692 | 0.2465 | 0.3414 | 0.4555 | 0.5003 | 0.2408 | 0.2408 |

> **Metric Distinction:** `macro_average_precision` (step-wise average precision) and `macro_trapezoidal_pr_auc` (trapezoidal area under the precision-recall curve) are computed and reported separately and are never conflated.

## 5. Controlled Matched-Size Comparison (U4 vs. U5 vs. U6)

| experiment_id | source_type | rows_per_class | total_train_rows | macro_f1 | balanced_accuracy | macro_average_precision | macro_ovr_roc_auc | delta_macro_f1_vs_u4 | relative_pct_vs_u4 | tstr_to_trtr_balanced_ratio |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| U4_TRTR_BALANCED | REAL_ONLY_BALANCED | 631 | 2524 | 0.2050 | 0.3307 | 0.2740 | 0.6141 | 0.0000 | 0.0000 | 1.0000 |
| U5_TSTR_SMOTENC_BALANCED | SYNTHETIC_ONLY_SMOTENC_BALANCED | 631 | 2524 | 0.2228 | 0.3337 | 0.2801 | 0.6719 | 0.0177 | 8.6418 | 1.0864 |
| U6_TSTR_CTGAN_BALANCED | SYNTHETIC_ONLY_CTGAN_BALANCED | 631 | 2524 | 0.1918 | 0.2511 | 0.2437 | 0.5011 | -0.0132 | -6.4580 | 0.9354 |

## 6. Augmentation Comparison & Exploratory Paired Bootstrap (U1 vs. U7 / U8 / U9)

| experiment_id | source_type | train_rows | macro_f1 | balanced_accuracy | delta_macro_f1 | relative_improvement_pct | bootstrap_mean_delta | bootstrap_std_delta | ci95_low_exploratory | ci95_high_exploratory | prob_delta_gt_zero |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| U1_TRTR_FULL | REAL_ONLY_REFERENCE | 150000 | 0.3048 | 0.3182 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.5000 |
| U7_REAL_PLUS_SMOTENC | REAL_PLUS_SYNTHETIC_SMOTENC | 161756 | 0.3128 | 0.3337 | 0.0080 | 2.6269 | 0.0080 | 0.0021 | 0.0036 | 0.0121 | 0.9990 |
| U8_REAL_PLUS_CTGAN | REAL_PLUS_SYNTHETIC_CTGAN_EXTENDED | 161756 | 0.3012 | 0.3150 | -0.0036 | -1.1887 | -0.0036 | 0.0019 | -0.0073 | 0.0002 | 0.0300 |
| U9_REAL_PLUS_RANDOM_OVERSAMPLING | REAL_PLUS_RANDOM_OVERSAMPLING_CONTROL | 161756 | 0.3103 | 0.3373 | 0.0055 | 1.7944 | 0.0053 | 0.0021 | 0.0012 | 0.0094 | 0.9940 |

> **Uncertainty Caveat:** The 1,000-replicate stratified paired bootstrap preserves exact VALIDATION class supports (`294 / 43,071 / 5,550 / 1,085`), but temporal/event autocorrelation limits strict i.i.d. inference. These intervals are strictly exploratory and were never used for hyperparameter selection.

## 7. Fidelity (TASK-15) vs. Classification Utility (TASK-16)

| method | task15_macro_ks | task15_macro_nwd | task15_macro_tvd | task15_mean_corr_diff | tstr_full_macro_f1 | tstr_balanced_macro_f1 | tstr_synth_prep_macro_f1 | aug_macro_f1 | aug_balanced_accuracy | tstr_full_to_u1_ratio | tstr_bal_to_u4_ratio |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SMOTENC | 0.0289 | 0.0414 | 0.0421 | 0.0268 | 0.2427 | 0.2228 | 0.2427 | 0.3128 | 0.3337 | 0.7963 | 1.0864 |
| CTGAN | 0.5142 | 0.2598 | 0.1005 | 0.0931 | 0.1710 | 0.1918 | 0.1692 | 0.3012 | 0.3150 | 0.5610 | 0.9354 |

## 8. Limitations & Methodological Caveats

1. **Generator Training Dependence:** Both SMOTENC and CTGAN were originally learned from real `TRAIN`; even under `S1/S2` synthetic-only preprocessing, the synthetic records originate from real-fitted generators.
2. **Real-to-Synthetic Prior Shift:** Full-real `U1` reflects the natural imbalanced prior (`67.8%` Severity 2, `0.42%` Severity 1), whereas `U2/U3` train on uniform `25%` per-class synthetic pools (`8,000` rows). Therefore `U4/U5/U6` (`631/class`) is the fair source-quality control.
3. **CTGAN Fit Cap & Rejection Sampling:** CTGAN was fitted on `30,000` capped rows (retaining all Severity 1 & 4) and relies on heavy conditional rejection sampling for Severity 1 (`~1.4–1.5%` acceptance), which alters the effective sampled distribution.
4. **Outer VALIDATION Only:** No `TEST` data was opened; temporal fold augmentation partitions remain reserved for TASK-17–20.
