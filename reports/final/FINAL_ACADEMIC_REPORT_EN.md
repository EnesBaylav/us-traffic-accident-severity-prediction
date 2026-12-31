# US Traffic Accident Severity Prediction: A Comparative Study of Missing Value Imputation, Synthetic Data Generation, Machine Learning and Temporal Generalization

**Document Type:** Final Academic Project Report (English)  
**Dataset Version:** `WORKING_DATASET_V1` (LOCKED)  
**Evaluation Governance:** `TEST_EVALUATION_COMPLETED` · `NO_FURTHER_TUNING_ON_TEST`  
**Student 1 (Data Architect & Oral Presenter):** `[Student 1 Name / ID Placeholder]`  
**Student 2 (Classical & Tree-Based Model Specialist / Code Presenter 1):** `[Student 2 Name / ID Placeholder]`  
**Student 3 (TabNet & Comparative Analytics Specialist / Code Presenter 2):** `[Student 3 Name / ID Placeholder]`  
**Instructor / Institution / Term:** `[Instructor Name Placeholder]` · `[Department / University Placeholder]` · `[Academic Term Placeholder]`

---

## Abstract

This study presents a leakage-controlled, end-to-end tabular machine learning investigation of traffic-flow impact severity (`Severity` 1–4) using the US Accidents dataset (`7,728,394` raw records, `46` columns; deterministic chronological working sample of `250,000` records split into `150,000` TRAIN `2016–2020`, `50,000` VALIDATION `2020–2021`, and `50,000` locked TEST `2022–2023`). We systematically evaluate timestamp-guarded weather preprocessing, baseline (`B0` Median/Mode) versus advanced (`A1` IterativeImputer with BayesianRidge) missing value imputation, mixed-type synthetic data generation (`SMOTENC` versus `CTGAN` with bounded checkpoint sampling recovery), class-imbalance strategies, and three model families: an incremental One-vs-Rest `Perceptron`, an Optuna-tuned `LightGBM` gradient boosted decision tree (`30` trials, `400` iterations / `1,600` trees), and a deep tabular `TabNet` architecture (`n_d=16, n_a=16, n_steps=3`, sparsemax attention).

On the locked 2022–2023 TEST set (`n=50,000`), among the three pre-registered CV-selected primary models, `LightGBM (ROS+w0.25)` achieved the highest Macro F1 (`0.268774`, Balanced Accuracy `0.3712`, Macro OvR ROC-AUC `0.6189`), outperforming `TabNet (ROS+w0.25)` (`0.256532`, ROC-AUC `0.5871`) and `Perceptron (ROS)` (`0.176448`, ROC-AUC `0.5035`), with both row-stratified and calendar-week block bootstraps (`1,000` replicates) strictly positive. Across all 10 registered candidates, unweighted `LightGBM + ROS` achieved the highest observed Macro F1 (`0.278932`), while real-only `No-Weather LightGBM` (`0.273161`) edged 35-feature real-only `LightGBM` (`0.269112`). Post-evaluation error analysis revealed sharp temporal label shift (`TRAIN->TEST TVD = 0.2537`), a major Source feed mix shift (`Source1`: `27.46% -> 88.12%`), absence of Severity 1 and 3 records in `2023-01..03`, and Severity 1 ranking collapse (`VAL->TEST ROC-AUC`: LightGBM `0.708 -> 0.433`, TabNet `0.769 -> 0.495`). VALIDATION explainability confirmed that Geography accounts for `46.45%` of LightGBM gain (`Start_Lng 16.43%`, `Start_Lat 15.25%`, `State 13.39%`, `Timezone 1.38%`) and the largest grouped permutation drop (`+0.0610`), whereas TabNet selects only `2.6–3.7` active features per step (`89.5%–92.5%` sparsity). Due to low minority recall, uncalibrated probabilities, and severe temporal drift, the system is explicitly classified as **`NOT_READY_FOR_OPERATIONAL_DEPLOYMENT`** and suited strictly for retrospective transportation analytics and research.

**Keywords:** Imbalanced Tabular Classification, Traffic-Impact Severity, Missing Value Imputation, SMOTENC, CTGAN, LightGBM, TabNet Attention Masks, TreeSHAP, Temporal Distribution Shift.

---

## Abbreviations

- **AP:** Average Precision · **CV:** Cross-Validation · **ECE:** Expected Calibration Error · **GBDT:** Gradient Boosted Decision Trees · **IQR:** Interquartile Range · **JSD:** Jensen-Shannon Distance (base-2) · **KS:** Kolmogorov-Smirnov · **MICE:** Multivariate Imputation by Chained Equations · **MVI:** Missing Value Imputation · **OHE:** One-Hot Encoding · **OOF:** Out-of-Fold · **OvR:** One-vs-Rest · **PR-AUC:** Precision-Recall Area Under Curve · **ROS:** Random Oversampling · **SHAP:** SHapley Additive exPlanations · **SMOTENC:** Synthetic Minority Over-sampling Technique for Nominal and Continuous · **TSTR / TRTR:** Train on Synthetic / Real, Test on Real · **TVD:** Total Variation Distance.

---

## Table of Contents

1. Chapter 1 — Introduction
2. Chapter 2 — Dataset Description
3. Chapter 3 — Data Quality and Exploratory Data Analysis
4. Chapter 4 — Sampling, Temporal Split and Leakage Prevention
5. Chapter 5 — Missing Value Analysis and Imputation
6. Chapter 6 — Feature Engineering and Reproducible Pipeline
7. Chapter 7 — Synthetic Data Generation (SMOTENC & CTGAN)
8. Chapter 8 — Synthetic Fidelity, Structure and Utility
9. Chapter 9 — Model Engineering (Perceptron, LightGBM & TabNet)
10. Chapter 10 — Class Imbalance and Decision Policy Optimization
11. Chapter 11 — Final Experimental Results on Locked TEST
12. Chapter 12 — Error Analysis and Temporal Distribution Shift
13. Chapter 13 — Feature Importance, TreeSHAP & TabNet Attention Masks
14. Chapter 14 — Discussion, Business Implications and Limitations
15. Chapter 15 — Conclusion and Future Work
16. Verified References & Appendices (A–J)

---

## Chapter 1 — Introduction

Traffic incidents impose substantial congestion and economic disruption across highway networks. Predicting the **traffic-flow impact severity** (`Severity` 1 = lowest delay impact to `Severity` 4 = highest delay impact) of an already-occurred incident from pre-incident environmental, spatial, roadway, and temporal attributes is a challenging, severely imbalanced multiclass tabular learning problem. Crucially, `Severity` in the US Accidents dataset represents **traffic impact**, NOT medical injury, fatality, or crash occurrence probability.

**Research Questions:** (RQ1) Does advanced MICE imputation (`A1`) improve downstream classification over Median/Mode (`B0`)? (RQ2) How do mixed-type `SMOTENC` and deep `CTGAN` compare in statistical fidelity, structural preservation, and classification utility against simple `ROS`? (RQ3) How do linear `Perceptron`, Optuna-tuned `LightGBM`, and sparse-attention `TabNet` generalize across chronological 2016–2023 shifts? (RQ4) Which features drive predictions across architectures, and why do minority classes fail under temporal shift?

---

## Chapter 2 — Dataset Description

The source dataset is **US Accidents (March 2023 release)** authored by Sobhan Moosavi and collaborators (`https://www.kaggle.com/datasets/sobhanmoosavi/us-accidents`; original collection methodology documented in Moosavi et al., 2019, `arXiv:1906.05409`). Incidents are aggregated from streaming traffic APIs (transport agencies, law enforcement, cameras, and sensors) spanning `2016-01-14` to `2023-03-31`. The local raw CSV (`US_Accidents_March23.csv`) contains **`7,728,394` records × `46` columns** (`3,058,183,727` bytes / `2.85 GiB`, local SHA-256 verified; publisher checksum and primary Kaggle license text remain unauthenticated secondary metadata).

To support reproducible CPU-bounded multi-architecture experimentation, `WORKING_DATASET_V1` locks a deterministic `250,000`-row chronological working sample (`150,000` TRAIN, `50,000` VALIDATION, `50,000` TEST). After removing 17 IDs, post-incident leakage fields (`End_Time`, `End_Lat`, `End_Lng`, `Distance(mi)`), free-text strings, constant `Country`, and diagnostic-only `Source`, `29` leak-free base features remain (`9` numerical, `8` nominal, `12` Boolean), expanded by `6` deterministic cyclical temporal features to `35` primary predictors.

---

## Chapter 3 — Data Quality and Exploratory Data Analysis

Full structural audits (TASK-03, TASK-05, TASK-07) examined class imbalance (`TRAIN`: Severity 1 = `631` [0.42%], Severity 2 = `101,671` [67.78%], Severity 3 = `43,082` [28.72%], Severity 4 = `4,616` [3.08%]), exact/potential repeated incidents (flagged as *potential* rather than confirmed duplicates), zero-variance columns (`Country`), validity constraints, and IQR outlier fences (`IQR = Q3 - Q1`; fences `Q1 - 1.5*IQR`, `Q3 + 1.5*IQR`).

### Table 3.1 — TRAIN Numerical IQR Outlier Summary (`reports/tables/train_iqr_summary.csv`)

| feature | partition | unit | nonmissing_count | missing_count | Q1 | median | Q3 | IQR | lower_fence | upper_fence | fit_partition | fit_view | interpolation | lower_outlier_count | upper_outlier_count | total_outlier_count | outlier_percentage_among_observed | outlier_percentage_among_all_rows | iqr_zero | interpretation | decision |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Start_Lat | TRAIN | degrees | 150000 | 0 | 33.60634 | 35.870861 | 40.326504 | 6.720163999999997 | 23.526094000000008 | 50.40675 | TRAIN | GUARDED_TRAIN_VIEW | linear | 0 | 0 | 0 | 0.0 | 0.0 | False | Coordinate distribution tails do not establish physical invalidity | KEEP_STATISTICAL_OUTLIERS; NO_CLIPPING_OR_ROW_REMOVAL |
| Start_Lng | TRAIN | degrees | 150000 | 0 | -117.43369425 | -91.024429 | -80.90356775000001 | 36.5301265 | -172.228884 | -26.108378000000016 | TRAIN | GUARDED_TRAIN_VIEW | linear | 0 | 0 | 0 | 0.0 | 0.0 | False | Coordinate distribution tails do not establish physical invalidity | KEEP_STATISTICAL_OUTLIERS; NO_CLIPPING_OR_ROW_REMOVAL |
| Temperature(F) | TRAIN | Fahrenheit | 73925 | 76075 | 48.9 | 63.0 | 75.0 | 26.1 | 9.749999999999991 | 114.15 | TRAIN | GUARDED_TRAIN_VIEW | linear | 451 | 3 | 454 | 0.6141359485965505 | 0.3026666666666666 | False | Statistical tail under fixed training fences; validity and availability remain separate | KEEP_STATISTICAL_OUTLIERS; NO_CLIPPING_OR_ROW_REMOVAL |
| Wind_Chill(F) | TRAIN | Fahrenheit | 33395 | 116605 | 33.0 | 54.0 | 70.0 | 37.0 | -22.5 | 125.5 | TRAIN | GUARDED_TRAIN_VIEW | linear | 48 | 0 | 48 | 0.1437340919299296 | 0.032 | False | Statistical tail under fixed training fences; validity and availability remain separate | KEEP_STATISTICAL_OUTLIERS; NO_CLIPPING_OR_ROW_REMOVAL |
| Humidity(%) | TRAIN | percent | 73828 | 76172 | 49.0 | 68.0 | 85.0 | 36.0 | -5.0 | 139.0 | TRAIN | GUARDED_TRAIN_VIEW | linear | 0 | 0 | 0 | 0.0 | 0.0 | False | Statistical tail under fixed training fences; validity and availability remain separate | KEEP_STATISTICAL_OUTLIERS; NO_CLIPPING_OR_ROW_REMOVAL |
| Pressure(in) | TRAIN | inches | 74078 | 75922 | 29.77 | 29.96 | 30.1 | 0.3300000000000018 | 29.275 | 30.59500000000001 | TRAIN | GUARDED_TRAIN_VIEW | linear | 8648 | 360 | 9008 | 12.160155511757877 | 6.005333333333334 | False | Statistical tail under fixed training fences; validity and availability remain separate | KEEP_STATISTICAL_OUTLIERS; NO_CLIPPING_OR_ROW_REMOVAL |
| Visibility(mi) | TRAIN | miles | 73702 | 76298 | 10.0 | 10.0 | 10.0 | 0.0 | 10.0 | 10.0 | TRAIN | GUARDED_TRAIN_VIEW | linear | 15299 | 404 | 15703 | 21.30607039157689 | 10.468666666666666 | True | Zero IQR: every observed value different from central value can be flagged; not evidence of invalidity | KEEP_STATISTICAL_OUTLIERS; NO_CLIPPING_OR_ROW_REMOVAL |
| Wind_Speed(mph) | TRAIN | mph | 65345 | 84655 | 4.6 | 7.0 | 10.4 | 5.800000000000001 | -4.100000000000001 | 19.1 | TRAIN | GUARDED_TRAIN_VIEW | linear | 0 | 2089 | 2089 | 3.196878108501033 | 1.3926666666666667 | False | Statistical tail under fixed training fences; validity and availability remain separate | KEEP_STATISTICAL_OUTLIERS; NO_CLIPPING_OR_ROW_REMOVAL |
| Precipitation(in) | TRAIN | inches | 30052 | 119948 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | TRAIN | GUARDED_TRAIN_VIEW | linear | 0 | 5686 | 5686 | 18.92053773459337 | 3.790666666666666 | True | Zero IQR: every observed value different from central value can be flagged; not evidence of invalidity | KEEP_STATISTICAL_OUTLIERS; NO_CLIPPING_OR_ROW_REMOVAL |

**Outlier Preservation Rationale:** Extreme meteorological readings (storms, low visibility, high precipitation) represent legitimate real-world conditions associated with elevated traffic impact. Deleting IQR-flagged records would distort tail distributions and minority Severity 4 support. Both `Visibility(mi)` and `Precipitation(in)` exhibit `IQR = 0`, where `1.5*IQR` flags every non-median observation. The single unverified extreme observation (`raw_row_index=2638812`, `Wind_Speed = 703.1 mph`) was preserved in real TRAIN (leaving frozen preprocessing untouched) but excluded from synthetic generator donor pools.

---

## Chapter 4 — Sampling, Temporal Split and Leakage Prevention

Equal-probability simple random sampling without replacement (`NumPy PCG64`, seed `42`, ordered `raw_row_index` eligibility pools) constructed three strictly disjoint chronological partitions:
- **TRAIN:** `2016-01-01` to `2020-05-01` (`150,000` rows; Severity `{1: 631, 2: 101671, 3: 43082, 4: 4616}`)
- **VALIDATION:** `2020-05-01` to `2022-01-01` (`50,000` rows; Severity `{1: 294, 2: 43071, 3: 5550, 4: 1085}`)
- **TEST:** `2022-01-01` to `2023-04-01` (`50,000` rows; Severity `{1: 944, 2: 45843, 3: 1991, 4: 1222}`)

Within TRAIN, three expanding temporal CV folds (`60k->30k`, `90k->30k`, `120k->30k`) were locked with fold-local preprocessing and fold-local synthetic generation. A strict **timestamp-guarded weather policy** masked all 9 weather features whenever `Weather_Timestamp > Start_Time` or timestamp was unknown (`566,379` newly masked cells in TRAIN, `217,679` in VALIDATION, `217,499` in TEST), complemented by an independent `C0_NO_WEATHER` control pipeline. Even `Weather_Timestamp <= Start_Time` does not prove real-time publication availability at dispatch time.

---

## Chapter 5 — Missing Value Analysis and Imputation

Natural missingness, invalid-to-missing coercions (`0` in guarded splits), and timestamp masking were tracked separately from systematic academic missingness injection (`124,546` artificial cells injected into TRAIN in TASK-08).
- **29-Base-Feature View:** `237,954` natural + `124,546` injected = `362,500 / 7,250,000` = **`5.0000%`**.
- **35-Engineered-Feature View:** `362,500 / 8,750,000` = **`4.1429%`** (`75,000`-cell shortfall when 6 zero-missingness cyclical features enter the denominator).

Accordingly, the instructor's `>=5%` missingness constraint is honestly reported as **`CONDITIONAL`** (satisfied on the 29-feature pre-engineering schema; timestamp masking is excluded from the academic bound). Controlled reconstruction benchmarks (TASK-10) compared baseline **B0 (Median/Mode)** against **A1 (`IterativeImputer` with `BayesianRidge`)** across R1 MCAR-style, R2 MAR-style, and R3 Weather-block masks. While `A1` achieved lower numerical reconstruction error (`NMAE`/`NRMSE`), it emitted `max_iter=10` convergence warnings on full-TRAIN and did not consistently improve downstream classification over `B0`, demonstrating that imputation reconstruction accuracy does not automatically translate into downstream classification gain.

---

## Chapter 6 — Feature Engineering and Reproducible Pipeline

`UnifiedPreprocessor` (`src/unified_preprocessing.py`) enforces fit-on-TRAIN-only provenance and produces three deterministic model representations from the `35` primary features (`29 base + 6 cyclical Hour/DayOfWeek/Month Sin/Cos`):
- **`P1_PERCEPTRON` (`182` CSR columns):** `155` OHE nominal + `12` binary Boolean + `9` `ROBUST_FALLBACK`-scaled numerical + `6` unscaled cyclical.
- **`P2_LIGHTGBM` (`182` CSR primary / `81` CSR `C0_NO_WEATHER`):** Original-unit numerical values (no scaling) + OHE + Boolean + cyclical.
- **`P3_TABNET` (`35` dense float32 features):** `ROBUST_FALLBACK`-scaled numerical + integer nominal category IDs (`0` reserved for unknown) + binary Boolean + unscaled cyclical.

---

## Chapter 7 — Synthetic Data Generation (SMOTENC & CTGAN)

Two distinct mixed-type generators were trained strictly on eligible real TRAIN/fold-TRAIN donors (excluding `raw_row_index=2638812`) to generate matched minority-only augmentation budgets:
- **FULL_TRAIN:** `2,524` Severity 1 + `9,232` Severity 4 = **`11,756` synthetic** -> **`161,756` augmented TRAIN**.
- **Fold-local budgets:** `FOLD_1 = 4,160` (`100` Sev1, `4,060` Sev4), `FOLD_2 = 5,806` (`120` Sev1, `5,686` Sev4), `FOLD_3 = 7,716` (`128` Sev1, `7,588` Sev4).

**SMOTENC** (`k_neighbors=5`, seed `42`) fulfilled all budgets directly. **CTGAN** (`embedding_dim=128`, `128x128` G/D, `50` epochs, CPU `30,000`-row fit cap) completed training cleanly across all four scopes but encountered a `909`-row Severity 1 shortfall under the original `50x` candidate cap (`TASK-14 PARTIAL`). Without any GAN retraining, label overwriting, or SMOTENC fallback, **TASK-14A** (`SYN-CTGAN-V1-SAMPLING-EXTENSION`, seed `43`) loaded the exact SHA-256 verified checkpoints and completed all `909` valid Severity 1 records via bounded conditional rejection sampling.

---

## Chapter 8 — Synthetic Fidelity, Structure and Utility

In TASK-15 (Full-TRAIN class-macro fidelity on common eligible real references), **SMOTENC substantially outperformed CTGAN Extended** across all four statistical criteria:
- **KS Statistic:** SMOTENC `0.02893` vs. CTGAN Extended `0.51419`
- **Normalized Wasserstein:** SMOTENC `0.04136` vs. CTGAN Extended `0.25982`
- **Categorical TVD:** SMOTENC `0.04206` vs. CTGAN Extended `0.10048`
- **Mean |Correlation Difference|:** SMOTENC `0.02681` vs. CTGAN Extended `0.09315`

In TASK-16 fixed-LightGBM utility evaluation (`8,000`-row 4-class utility pools, `2,524`-row balanced comparison, and full augmented training on VALIDATION), `Real + SMOTENC` (`0.312788`) and `ROS` (`0.310250`) modestly improved over `Real-only` (`0.304781`), whereas `Real + CTGAN` (`0.301158`) slightly declined. Primary TSTR used frozen real-TRAIN preprocessing (`TSTR_WITH_FROZEN_REAL_PREPROCESSING`), with synthetic-only preprocessing reported separately.

---

## Chapter 9 — Model Engineering (Perceptron, LightGBM & TabNet)

1. **Perceptron (TASK-17):** Incremental OvR `partial_fit` over `12` configurations × `5` epoch checkpoints (`60` candidates) on 3 temporal folds selected `ROBUST_FALLBACK`, `eta0=0.01`, `penalty='l2'`, `alpha=0.0001`, `20` epochs. CV winner was `P17-06_ROS` (mean CV Macro F1 `0.295338`).
2. **LightGBM (TASK-18):** Sequential `30`-trial Optuna TPE search on 3 temporal folds selected **Trial #15** (`n_estimators=400` / `1600` trees, `learning_rate=0.1606`, `max_depth=6`, `num_leaves=28`, `min_child_samples=10`, `subsample=0.8`, `colsample_bytree=0.8`), improving real-only CV Macro F1 from `0.348129` (Trial #0 baseline) to `0.366768`.
3. **TabNet (TASK-19):** Controlled 2-architecture comparison (`T19-A_COMPACT` `8,568` params vs. `T19-B_MEDIUM` `n_d=16, n_a=16, n_steps=3`, `15` epochs, `25,664` fold / `25,684` full-TRAIN params, sparsemax, `weights=0` with explicit `CrossEntropyLoss` weighting) selected `T19-B_MEDIUM`. This controlled comparison is not claimed as exhaustive neural HPO.

---

## Chapter 10 — Class Imbalance and Decision Policy Optimization

TASK-20 trained four weighted-augmentation combinations (`I20-L01/L02/T01/T02`, post-augmentation `gamma=0.25`) and evaluated `540` OOF class-multiplier policies (`18` candidates × `30` policies) under strict minority false-positive guardrails (per-fold Severity 1 `FPR <= 0.01`, pooled precision `>= 2x` prevalence, no fold Macro F1 drop `> 0.02`). Only `15` non-identity policies passed; all CV-selected family winners fell back to `P_IDENTITY` (`NO_ACCEPTABLE_POLICY_GAIN`), locking exactly `10` candidates in `configs/final_test_candidate_registry.json`.

---

## Chapter 11 — Final Experimental Results on Locked TEST

All `10` locked candidates were evaluated once on `50,000` unseen 2022–2023 TEST records (`Severity {1: 944, 2: 45843, 3: 1991, 4: 1222}`) with all prediction Parquets SHA-256 locked *prior* to reading TEST labels.

### Table 11.1 — Authoritative Final Locked TEST Performance (`reports/tables/final_test_model_metrics.csv`)

| candidate_id | model_family | selection_basis | mean_cv_macro_f1 | val_macro_f1 | test_macro_f1 | test_balanced_accuracy | test_macro_roc_auc | test_macro_ap | test_sev1_recall | test_sev4_f1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| PRIM_PERC_P17-06_ROS | Perceptron | PRIMARY_CV_SELECTED | 0.295338 | 0.241933 | 0.176448 | 0.270171 | 0.503513 | 0.247186 | 0.005297 | 0.055023 |
| PRIM_LGBM_I20-L02_LGBM_ROS_W025 | LightGBM | PRIMARY_CV_SELECTED | 0.380021 | 0.310656 | 0.268774 | 0.371173 | 0.618854 | 0.276569 | 0.003178 | 0.141302 |
| PRIM_TABN_I20-T02_TABNET_ROS_W025 | TabNet | PRIMARY_CV_SELECTED | 0.325438 | 0.286371 | 0.256532 | 0.320907 | 0.587091 | 0.264261 | 0.008475 | 0.112368 |
| REF_DUMMY_MAJORITY | Dummy | CONTROLLED_REFERENCE | NOT_ESTIMABLE | 0.231388 | 0.239157 | 0.25 | 0.5 | 0.25 | 0.0 | 0.0 |
| REF_P17_01_REAL_B0 | Perceptron | CONTROLLED_REFERENCE | 0.29314 | 0.263042 | 0.209569 | 0.27562 | 0.527756 | 0.25169 | 0.012712 | 0.051623 |
| REF_L18_01_REAL_B0 | LightGBM | CONTROLLED_REFERENCE | 0.366768 | 0.313957 | 0.269112 | 0.331164 | 0.618332 | 0.274647 | 0.0 | 0.10212 |
| REF_T19_01_REAL_B0 | TabNet | CONTROLLED_REFERENCE | 0.277907 | 0.266388 | 0.250481 | 0.269882 | 0.558959 | 0.265233 | 0.0 | 0.003205 |
| REF_L18_10_NO_WEATHER | LightGBM | CONTROLLED_REFERENCE | NOT_ESTIMABLE | 0.313967 | 0.273161 | 0.348417 | 0.639995 | 0.278757 | 0.0 | 0.130056 |
| SEC_DEV_L18_08_ROS | LightGBM | SECONDARY_DEVELOPMENT_REFERENCE | 0.374361 | 0.315822 | 0.278932 | 0.356244 | 0.620798 | 0.277364 | 0.001059 | 0.144504 |
| SEC_DEV_T19_04_SMOTENC | TabNet | SECONDARY_DEVELOPMENT_REFERENCE | 0.293684 | 0.33222 | 0.272047 | 0.312259 | 0.572559 | 0.263974 | 0.009534 | 0.106756 |

- **Primary CV-Selected Winner:** `PRIM_LGBM_I20-L02_LGBM_ROS_W025` (`Macro F1 = 0.268774`, `Balanced Accuracy = 0.3712`, `Macro ROC-AUC = 0.6189`) significantly outperformed `PRIM_TABN` (`0.256532`) and `PRIM_PERC` (`0.176448`) under both row-stratified and calendar-week block bootstraps (`1,000` replicates, 95% CIs strictly `> 0`).
- **Best Observed Registered Candidate:** `SEC_DEV_L18_08_ROS` (`0.278932`, unweighted LightGBM + ROS, `+0.0098` over Real B0 LightGBM).
- **Best Real-Only Candidate:** `REF_L18_10_NO_WEATHER` (`0.273161`), edging 35-feature `REF_L18_01_REAL_B0` (`0.269112`) by `+0.0040` (block-bootstrap 95% CI straddles zero).
- **Dummy Baseline Clarification:** Majority Dummy achieved `91.69%` Accuracy solely because Severity 2 comprised `91.69%` of TEST; its Balanced Accuracy is `0.2500`, Macro AP is `0.2500`, and trapezoidal PR-AUC (`0.6250`) is a verified constant-score endpoint artifact (Erratum #8).

---

## Chapter 12 — Error Analysis and Temporal Distribution Shift

Post-evaluation diagnostics (TASK-22, read-only, zero new inference) revealed:
- **OBSERVED:** Sharp `TRAIN -> TEST` label shift (`TVD = 0.2537`, `JSD_base2 = 0.3050`; Severity 2 `67.8% -> 91.7%`, Severity 3 `28.7% -> 4.0%`, Severity 1 `0.42% -> 1.89%`); complete absence of Severity 1 and 3 in `2023-01`, `2023-02`, and `2023-03`; major Source mix shift (`Source1`: `27.46% -> 88.12%`, `Source2`: `70.92% -> 11.06%`); Severity 1 OvR ROC-AUC collapse from VALIDATION to TEST (LightGBM `0.708 -> 0.433`, TabNet `0.769 -> 0.495`); and `9,162` (`18.32%`) all-three-incorrect records (including `98.4%` of Severity 1 and `50.6%` of Severity 4).
- **PLAUSIBLE_EXPLANATION:** Non-stationary incident reporting across changing traffic API feeds (`Source1/2/3`) and regional/temporal traffic-impact shifts from 2016 to 2023.
- **NOT_ESTABLISHED:** Direct causal attribution to feed labeling policy changes (external provider specifications are unaudited) or causal harm from weather features.

---

## Chapter 13 — Feature Importance, TreeSHAP & TabNet Attention Masks

VALIDATION-only explainability (TASK-23, zero new TEST inference) reconciled frozen feature lineage (`182 -> 35 -> 32` semantic groups):
- **LightGBM Native Gain:** Geography accounts for **`46.45%`** (`Start_Lng 16.43%` + `Start_Lat 15.25%` + `State 13.39%` = `45.07%`, plus `Timezone 1.38%` = `46.45%`).
- **TabNet 3-Step Sparsemax Masks (Uniform `n=1,000`):** High sparsity across all steps — Step 0 `91.7%` (`2.9` active; `State`, `No_Exit`), Step 1 `92.5%` (`2.6` active; `Month_Sin`, `Junction`), Step 2 `89.5%` (`3.7` active; `Start_Lat`, `Timezone`).
- **Common Grouped & Bundle Permutation (`n=10,000`, 3 shared repeats):** Permuting **Geography** caused the largest Macro F1 drop across all three families (`LightGBM +0.0610`, `TabNet +0.0276`, `Perceptron +0.0280`), whereas permuting all 9 **Weather** features had negligible/mixed effect (`LightGBM +0.0027`, `TabNet -0.0049`, `Perceptron +0.0093`). Cross-model permutation agreement (`Perm_LGBM` vs `Perm_TabNet`) reached Spearman `rho = 0.5785` (`6/10` Top-10 overlap).
- **Native LightGBM TreeSHAP (`n=512`):** Exact raw-margin additivity verified (`max_dev <= 3.20e-14`); signed-first grouped contributions show `Month` and `Start_Lat` dominating Severity 1 margins and `State` and `Hour` dominating Severity 4 margins. Explainability diagnostics are non-causal.

---

## Chapter 14 — Discussion, Business Implications and Limitations

Synthesizing all four research questions: (1) advanced MVI improved weather reconstruction but not consistently downstream classification due to weather's modest incremental signal; (2) SMOTENC beat CTGAN in statistical fidelity, while simple ROS matched or exceeded synthetic augmentation for LightGBM and SMOTENC helped TabNet (`+0.0216`); (3) LightGBM consistently led on locked TEST, with TabNet in between and Perceptron weakest; and (4) severe temporal/source drift degraded Severity 1 ranking below chance on 2022–2023 TEST.

**Business Implications & Deployment Readiness:** Findings are valuable for **retrospective transportation analytics, traffic-impact research, and benchmark methodology**. Because of low Macro F1 (`0.2688–0.2789`), Severity 1 failure, uncalibrated probabilities, weather-timestamp publication uncertainty, and non-stationary temporal drift, the models are explicitly **`NOT_READY_FOR_OPERATIONAL_DEPLOYMENT`** and must never be used for emergency dispatch or injury/fatality prediction.

---

## Chapter 15 — Conclusion and Future Work

This study delivered a rigorously audited, leakage-free comparison of imputation, synthetic generation, linear/tree/deep tabular classifiers, error/drift diagnostics, and explainability on 250,000 US traffic accident records. Future work (not executed on locked TEST) should explore source-aware domain adaptation, dedicated chronological probability calibration, richer roadway/traffic-volume features (speed limits, lane counts, live congestion), and rolling temporal retraining schedules.

---

## Verified References

1. Moosavi, S., Samavatian, M. H., Parthasarathy, S., & Ramnath, R. (2019). *A Countrywide Traffic Accident Dataset*. arXiv:1906.05409. (Verified external primary source).
2. Moosavi, S. *US Accidents (2016–2023)*. Kaggle (`https://www.kaggle.com/datasets/sobhanmoosavi/us-accidents`). (User-designated source; local March 2023 CSV verified).
3. Chawla, N. V., Bowyer, K. W., Hall, L. O., & Kegelmeyer, W. P. (2002). *SMOTE: Synthetic Minority Over-sampling Technique*. Journal of Artificial Intelligence Research, 16, 321–357.
4. Xu, L., Skoularidou, M., Cuesta-Infante, A., & Veeramachaneni, K. (2019). *Modeling Tabular data using Conditional GAN (CTGAN)*. NeurIPS 2019.
5. Ke, G., Meng, Q., Finley, T., et al. (2017). *LightGBM: A Highly Efficient Gradient Boosting Decision Tree*. NeurIPS 2017.
6. Akiba, T., Sano, S., Yanase, T., Ohta, T., & Koyama, M. (2019). *Optuna: A Next-generation Hyperparameter Optimization Framework*. KDD 2019.
7. Arik, S. Ö., & Pfister, T. (2021). *TabNet: Attentive Interpretable Tabular Learning*. AAAI 2021.
8. Lundberg, S. M., & Lee, S.-I. (2017). *A Unified Approach to Interpreting Model Predictions (SHAP)*. NeurIPS 2017.
9. Pedregosa, F., et al. (2011). *Scikit-learn: Machine Learning in Python*. JMLR 12, 2825–2830.

---

## Appendices (Consolidated Index)

- **Appendix A (Compliance Audit):** Full 18-requirement audit in `reports/final/ACADEMIC_COMPLIANCE_MATRIX.csv` (`PASS: 15`, `CONDITIONAL: 1`, `PENDING_ORAL_DEFENSE: 2`).
- **Appendix B (Experiment & Evidence Registries):** `reports/final/FINAL_EXPERIMENT_REGISTRY.csv` and `reports/final/FINAL_EVIDENCE_REGISTRY.csv`.
- **Appendix C (Figure & Table Indexes):** `reports/final/FINAL_FIGURE_INDEX.csv` (19 curated figures, all 6 mandatory plots verified) and `reports/final/FINAL_TABLE_INDEX.csv` (15 curated tables).
- **Appendix D (Resource Audit & Errata):** `reports/final/FINAL_RESOURCE_USAGE.csv` and `reports/final/VERIFIED_ERRATA.md`.
- **Appendix E (Reproducibility, Oral Defense & TASK-25 Handoff):** `REPRODUCIBILITY_GUIDE.md`, `ORAL_DEFENSE_QA_EN_TR.md` (45 EN/TR Q&A), and `TASK25_PRESENTATION_BLUEPRINT.md` (50 slides).
