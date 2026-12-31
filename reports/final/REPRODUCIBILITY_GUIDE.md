# Reproducibility Guide & Live Code Defense Architecture

## 1. Environment & Determinism Contract

- **Python:** `3.11.0` in isolated `.venv` (`C:\Users\Enes\Desktop\archive\USAccidentSeverityPrediction\.venv`)
- **Pinned Core Packages (Verified via `pip check`):** `numpy==2.3.3`, `pandas==2.3.3`, `scikit-learn==1.9.1`, `imbalanced-learn==0.14.2`, `duckdb==1.4.3`, `lightgbm==4.7.0`, `optuna==5.1.0`, `ctgan==0.13.0`, `torch==2.15.0+cpu`, `pytorch-tabnet==4.1.0`, `python-docx==1.2.0` (reporting only).
- **Determinism:** Fixed random seed (`42` primary; `43` TASK-14A recovery; `44` TASK-16 utility pools), sequential CPU execution (`<=4` threads), SHA-256 locked manifests (`configs/*.json`), and read-only audit hooks (`sys.addaudithook`) preventing leakage or overwrite of locked artifacts.

## 2. Verified Module Map for Live Code Defense

| Pipeline Stage | Verified Source File(s) | Key Functions / Classes | Defense Focus |
|---|---|---|---|
| Data Audit & Working Split | `src/01_data_audit.py` – `src/06_working_dataset_builder.py` | DuckDB streaming audit, `PCG64.choice` without replacement | Chronological split (`2016-2020`, `2020-2021`, `2022-2023`), zero overlap |
| Deterministic Preparation | `src/deterministic_preparation.py` | `prepare()` | Parsing, validity rules, `Weather_Timestamp <= Start_Time` guard |
| Missingness & Imputation | `src/08_academic_missingness.py`, `src/10_imputation_benchmark.py` | `B0` Median/Mode vs `A1` `IterativeImputer(BayesianRidge)` | R1/R2/R3 reconstruction NMAE/NRMSE, 29-vs-35 5% denominator |
| Unified Preprocessing | `src/unified_preprocessing.py` | `UnifiedPreprocessor`, `PreparedBatch`, `CompletedMixed` | Train-only fit, OHE (182 cols), TabNet IDs (35 cols), Robust+fallback scaling |
| Synthetic Generation | `src/13_smotenc_generation.py`, `src/14_ctgan_generation.py`, `src/14a_ctgan_sampling_recovery.py`, `src/ctgan_adapter.py` | Bounded conditional rejection sampling, donor exclusion (`raw_row_index=2638812`) | Matched 11,756 full-TRAIN + fold-local budgets; TASK-14A 909-row recovery |
| Fidelity & Utility | `src/15_synthetic_fidelity.py`, `src/16_synthetic_utility.py`, `src/utility_evaluation.py` | KS, Wasserstein, TVD, Corr Delta, TRTR/TSTR/ROS | `TSTR_WITH_FROZEN_REAL_PREPROCESSING` vs synthetic-only preprocessing |
| Model Training (3 Families) | `src/17_perceptron_training.py`, `src/18_lightgbm_optuna.py`, `src/19_tabnet_training.py`, `src/tabnet_utils.py` | `Perceptron.partial_fit`, `optuna` TPE 30 trials, `TabNetClassifier` | Expanding 3-fold temporal CV, explicit loss/sample weighting (no double weight) |
| Imbalance & Decision Policy | `src/20_imbalance_decision_policy.py`, `src/decision_policy_utils.py` | `apply_decision_policy()`, 540 OOF grid search | Minority FPR `<=0.01` guardrail, `P_IDENTITY` fallback, 10-candidate lock |
| Final Locked TEST | `src/21_final_test_evaluation.py`, `src/final_test_utils.py` | `task21_guard`, `transform_authorized_test_mixed_type`, `calendar_week_block_bootstrap_macro_f1` | Prediction SHA-256 lock BEFORE reading TEST `Severity` labels |
| Error & Drift Analysis | `src/22_error_analysis.py`, `src/error_analysis_utils.py` | `compute_group_metrics`, `compute_confidence_and_calibration`, `compute_model_agreement` | Label/Source/Covariate shift, absent 2023 classes, TASK-21 errata |
| Explainability & Masks | `src/23_feature_importance_explainability.py`, `src/explainability_utils.py` | `build_frozen_feature_lineage`, `compute_grouped_permutation_importance`, `compute_lightgbm_treeshap` | VALIDATION-only scope, TreeSHAP additivity (`<=3.20e-14`), TabNet 3-step masks |
| Final Academic Report | `src/24_final_report_builder.py`, `src/final_report_registries.py`, `src/final_report_documents.py` | Compliance audit, evidence reconciliation, DOCX/Markdown builder | Zero retraining/inference, verified errata, TASK-25 blueprint |

## 3. Recommended 3-Student Team Role Allocation (Per Instructor Rubric)

> **Note:** Actual student names, IDs, and internal work splits are not recorded in the repository; the allocation below is a **recommended alignment** with the instructor's `Tabular_Data_Classification_Project_HW.docx` rubric.

- **Student 1 — Data Architect & Quality Specialist (`[Student 1 Name / ID Placeholder]`):**
  - *Exclusive Oral Presenter (100% Oral Presentation — 16 pts):* Presents domain context (traffic-flow impact), dataset scale & quality (IQR, duplicates, 703.1 mph anomaly), temporal split & weather guard, MVI (B0 vs A1), SMOTENC vs CTGAN fidelity/utility, error/drift findings, and non-deployment business conclusions.
- **Student 2 — Classical & Tree-Based Model Specialist (`[Student 2 Name / ID Placeholder]`):**
  - *Code Presenter 1 (Live Code Defense — shared 16 pts):* Walks line-by-line through `deterministic_preparation.py`, `unified_preprocessing.py`, MVI pipelines, `17_perceptron_training.py` (`partial_fit` epoch loop), and `18_lightgbm_optuna.py` (30-trial TPE, Trial #15, `sample_weight` without double weighting).
- **Student 3 — TabNet & Comparative Analytics Specialist (`[Student 3 Name / ID Placeholder]`):**
  - *Code Presenter 2 (Live Code Defense — shared 16 pts):* Walks line-by-line through `19_tabnet_training.py` / `tabnet_utils.py` (sparsemax masks, `CrossEntropyLoss` weighting, `weights=0`), `21_final_test_evaluation.py` (prediction lock + calendar-week block bootstrap), `22_error_analysis.py`, and `23_feature_importance_explainability.py` (TreeSHAP additivity + GBDT vs TabNet mask figure).
