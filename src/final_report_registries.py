"""Build verified compliance, evidence, experiment, figure, table, and resource registries for TASK-24."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd


def _sha_fn(io_mod, path: Path) -> str:
    return io_mod.sha(path) if path.exists() else "MISSING"


def build_academic_compliance_matrix(root: Path, hw_docx_verified: bool) -> pd.DataFrame:
    """Map every instructor constraint from Tabular_Data_Classification_Project_HW.docx to verified disk evidence."""
    rows = [
        dict(
            requirement_id="REQ-01",
            category="Dataset Scale",
            original_requirement_text="Minimum 20,000 instances.",
            evidence="Raw dataset = 7,728,394 rows; locked working dataset = 250,000 sampled rows (150,000 TRAIN, 50,000 VALIDATION, 50,000 TEST).",
            source_task="TASK-01, TASK-06",
            source_artefact="configs/working_dataset_manifest.json",
            compliance_status="PASS",
            limitation="Working sample is 250,000 rows drawn deterministically without replacement from 7.73M raw records.",
        ),
        dict(
            requirement_id="REQ-02",
            category="Feature Count",
            original_requirement_text="Minimum 20 features.",
            evidence="46 raw columns; 29 leak-free base features + 6 deterministic cyclical temporal features = 35 primary predictors (26 in No-Weather control).",
            source_task="TASK-04, TASK-11",
            source_artefact="configs/feature_policy.json; configs/model_representation_manifest.json",
            compliance_status="PASS",
            limitation="17 raw columns excluded as IDs, post-incident leakage, high-cardinality text, or constant/redundant metadata.",
        ),
        dict(
            requirement_id="REQ-03",
            category="Categorical & Preprocessing Share",
            original_requirement_text="At least 30% of features must be categorical or require encoding/preprocessing.",
            evidence="Primary 35 features include 8 nominal categorical + 12 Boolean + 6 cyclical engineered + 9 scaled numerical; 20/29 base (69.0%) are non-numeric (8 nominal + 12 Boolean) and 182 encoded sparse columns are produced.",
            source_task="TASK-04, TASK-11",
            source_artefact="configs/model_representation_manifest.json",
            compliance_status="PASS",
            limitation="Boolean features are binary indicators; nominal-only share is 8/29 (27.6%), while nominal+Boolean+cyclical encoding share exceeds 74%.",
        ),
        dict(
            requirement_id="REQ-04",
            category="Missing Value Bound",
            original_requirement_text="Natural or systematically injected missingness of at least 5% total NaNs.",
            evidence="29-base-feature pre-engineering view: 237,954 natural + 124,546 injected = 362,500 / 7,250,000 = 5.0000%. 35-engineered-feature view: 362,500 / 8,750,000 = 4.1429% (75,000-cell shortfall if 6 zero-missingness cyclical features are in denominator).",
            source_task="TASK-07, TASK-08",
            source_artefact="configs/academic_missingness_manifest.json; reports/tasks/TASK_08_REPORT.md",
            compliance_status="CONDITIONAL",
            limitation="Meets 5.00% strictly on the 29-feature pre-engineering schema; falls to 4.14% on the 35-feature post-engineering denominator. Timestamp masking is excluded from the academic bound.",
        ),
        dict(
            requirement_id="REQ-05",
            category="Class Imbalance / Multiclass",
            original_requirement_text="Binary target >= 1:3 imbalance ratio, OR multi-class problem with >= 3 classes.",
            evidence="4-class traffic-impact target Severity in {1, 2, 3, 4} with extreme natural imbalance (TRAIN: 631 / 101,671 / 43,082 / 4,616; minority-to-majority ratio ~1:161).",
            source_task="TASK-02, TASK-06",
            source_artefact="reports/tables/final_test_dataset_summary.csv",
            compliance_status="PASS",
            limitation="Severity 1 and 4 are severe traffic-impact minorities; class priors shift substantially across 2016–2023.",
        ),
        dict(
            requirement_id="REQ-06",
            category="Data Quality Audit",
            original_requirement_text="Identify outliers, duplicates, and structural anomalies.",
            evidence="Full audit of exact/potential duplicates, validity rules, zero/near-zero variance, IQR fences (with zero-IQR handling for Visibility/Precipitation), and unverified 703.1 mph Wind_Speed anomaly preserved in real TRAIN but excluded from synthetic donors.",
            source_task="TASK-03, TASK-05, TASK-07",
            source_artefact="reports/tables/train_iqr_summary.csv; data/interim/prepared/validity_audit_flags.parquet",
            compliance_status="PASS",
            limitation="Potential repeated incidents are flagged as potential, not confirmed duplicates.",
        ),
        dict(
            requirement_id="REQ-07",
            category="Advanced MVI Comparison",
            original_requirement_text="Implement and compare at least one advanced MVI technique (e.g., KNNImputer, IterativeImputer/MICE) against a baseline strategy.",
            evidence="Compared B0 (Median/Mode baseline) vs A1 (IterativeImputer with BayesianRidge) across R1 MCAR-style, R2 MAR-style, and R3 Weather-block reconstruction plus downstream classification controls.",
            source_task="TASK-09, TASK-10, TASK-17, TASK-18, TASK-19",
            source_artefact="reports/tasks/TASK_10_REPORT.md; configs/preprocessing_pipeline_manifest.json",
            compliance_status="PASS",
            limitation="A1 emitted max_iter=10 convergence warnings on full-TRAIN; improved reconstruction did not uniformly improve downstream classification.",
        ),
        dict(
            requirement_id="REQ-08",
            category="Encoding & Scaling Without Leakage",
            original_requirement_text="Correct application of encoders and scaling methods without data leakage.",
            evidence="UnifiedPreprocessor fits imputers, OHE, nominal vocabularies, and Robust/Standard scalers strictly on authorized TRAIN/fold-TRAIN memberships; zero leakage across 3 expanding temporal folds and outer VALIDATION/TEST.",
            source_task="TASK-11, TASK-12",
            source_artefact="src/unified_preprocessing.py; configs/preprocessing_pipeline_manifest.json",
            compliance_status="PASS",
            limitation="RobustScaler falls back to StandardScaler on zero-IQR features (Visibility, Precipitation).",
        ),
        dict(
            requirement_id="REQ-09",
            category="Two Distinct Synthetic Methods",
            original_requirement_text="Generate synthetic tabular samples using 2 distinct techniques (e.g., SMOTE vs CTGAN).",
            evidence="Implemented SMOTENC (mixed-type k-NN interpolation) and CTGAN (conditional deep tabular GAN, 50 epochs) on identical eligible donor pools, producing matched 11,756 full-TRAIN and fold-local augmentation budgets plus 8,000-row 4-class utility pools.",
            source_task="TASK-13, TASK-14, TASK-14A, TASK-16",
            source_artefact="configs/smotenc_generation_manifest.json; configs/ctgan_sampling_recovery_manifest.json",
            compliance_status="PASS",
            limitation="Original TASK-14 CTGAN had a 909-row Severity 1 shortfall (PARTIAL), resolved without retraining via bounded checkpoint sampling extension in TASK-14A; CTGAN fit was capped at 30,000 rows for CPU feasibility.",
        ),
        dict(
            requirement_id="REQ-10",
            category="Synthetic Fidelity & Utility",
            original_requirement_text="Quantitative evaluation using KS-test, Wasserstein Distance, Correlation Matrix Similarity, and TSTR vs TRTR.",
            evidence="Computed KS, raw/normalized Wasserstein, Categorical TVD, Pearson/Spearman correlation delta, structural diagnostics, diversity, and fixed-LightGBM TRTR/TSTR/balanced/augmented/ROS utility comparisons.",
            source_task="TASK-15, TASK-16",
            source_artefact="configs/synthetic_fidelity_manifest.json; configs/synthetic_utility_results_manifest.json",
            compliance_status="PASS",
            limitation="Primary TSTR uses frozen real-TRAIN preprocessing (labeled TSTR_WITH_FROZEN_REAL_PREPROCESSING); synthetic-only preprocessing sensitivity is reported separately.",
        ),
        dict(
            requirement_id="REQ-11",
            category="Model 1 — Perceptron",
            original_requirement_text="Baseline Perceptron with learning rate adjustment and performance tracking.",
            evidence="Multiclass OvR Perceptron via incremental partial_fit over 12 configurations x 5 epoch checkpoints (60 candidates) across 3 temporal folds; selected ROBUST_FALLBACK / eta0=0.01 / l2 / 20 epochs; evaluated on locked TEST.",
            source_task="TASK-17, TASK-21",
            source_artefact="configs/perceptron_experiment_manifest.json; reports/tables/final_test_model_metrics.csv",
            compliance_status="PASS",
            limitation="Perceptron outputs raw decision scores (not calibrated probabilities); Macro F1 lagged behind tree and deep models.",
        ),
        dict(
            requirement_id="REQ-12",
            category="Model 2 — Tuned GBDT",
            original_requirement_text="XGBoost, LightGBM, or CatBoost with Optuna/GridSearchCV and cross-validation.",
            evidence="LightGBM multiclass GBDT tuned via 30 sequential Optuna TPE trials on 3 expanding temporal folds (selected Trial #15, 400 boosting iterations / 1,600 trees), plus weighting, augmentation, TreeSHAP, and locked TEST evaluation.",
            source_task="TASK-18, TASK-20, TASK-21, TASK-23",
            source_artefact="configs/lightgbm_experiment_manifest.json; reports/tables/lightgbm_optuna_trials.csv",
            compliance_status="PASS",
            limitation="Optuna search was bounded to 30 CPU trials without early stopping on the objective fold.",
        ),
        dict(
            requirement_id="REQ-13",
            category="Model 3 — TabNet & Masks",
            original_requirement_text="Deep tabular TabNet (pytorch-tabnet) with attention mask tuning/visualization.",
            evidence="Trained pytorch-tabnet TabNetClassifier comparing Compact (n_d=8, n_a=8) vs Medium (n_d=16, n_a=16, n_steps=3, 15 epochs, 25,684 full-TRAIN params), extracted 3-step sparsemax masks (uniform & minority 1,000), and evaluated on locked TEST.",
            source_task="TASK-19, TASK-20, TASK-21, TASK-23",
            source_artefact="configs/tabnet_experiment_manifest.json; configs/explainability_manifest.json",
            compliance_status="PASS",
            limitation="2-architecture controlled comparison on CPU rather than exhaustive neural HPO.",
        ),
        dict(
            requirement_id="REQ-14",
            category="6 Mandatory Diagnostic Plots",
            original_requirement_text="Missingness Heatmap/Dendrogram, Real vs Synthetic KDE/Hist, Correlation Difference Matrix, GBDT vs TabNet Masking, Combined ROC & PR Curves, 3-Model Normalized Confusion Matrix Grid.",
            evidence="All 6 mandatory diagnostic plot families generated at 300 DPI in English and verified visually.",
            source_task="TASK-08, TASK-15, TASK-21, TASK-23",
            source_artefact="reports/final/FINAL_FIGURE_INDEX.csv",
            compliance_status="PASS",
            limitation="Explainability GBDT vs TabNet plot is computed on guarded VALIDATION (not TEST) to preserve TEST isolation.",
        ),
        dict(
            requirement_id="REQ-15",
            category="Imbalanced Evaluation Metrics",
            original_requirement_text="Proper use of Macro/Weighted F1, ROC-AUC, and PR-AUC instead of misleading Accuracy.",
            evidence="Macro F1 locked as primary metric; Accuracy, Balanced Accuracy, Weighted F1, per-class P/R/F1, OvR ROC-AUC, Average Precision, and trapezoidal PR-AUC reported separately with paired row & calendar-week block bootstraps.",
            source_task="TASK-16–21",
            source_artefact="reports/tables/final_test_model_metrics.csv; reports/tables/final_test_paired_comparisons.csv",
            compliance_status="PASS",
            limitation="Constant-score Dummy trapezoidal PR-AUC=0.625 is a geometric endpoint artifact (AP=0.2500), documented in Erratum #4.",
        ),
        dict(
            requirement_id="REQ-16",
            category="Reproducibility & Code Hygiene",
            original_requirement_text="Deterministic seeds, pinned dependencies, clean modular repository.",
            evidence="Modular src/ pipeline, unit test fixtures across tasks, SHA-256 locked manifests, deterministic seeds, and clean pip check.",
            source_task="TASK-01–24",
            source_artefact="reports/final/REPRODUCIBILITY_GUIDE.md; configs/final_academic_report_manifest.json",
            compliance_status="PASS",
            limitation="Instructor rubric scores are not self-assigned; PEP-8/GitHub review remains subject to instructor inspection.",
        ),
        dict(
            requirement_id="REQ-17",
            category="Team Role Allocation (3 Students)",
            original_requirement_text="Student 1: Exclusive Oral Presenter; Student 2: Code Presenter 1 (Prep/MVI/Perc/GBDT); Student 3: Code Presenter 2 (TabNet/Masks/Plots/Metrics).",
            evidence="Recommended 3-student role allocation documented in REPRODUCIBILITY_GUIDE.md and TASK25_PRESENTATION_BLUEPRINT.md matching the instructor rubric.",
            source_task="TASK-24",
            source_artefact="reports/final/REPRODUCIBILITY_GUIDE.md",
            compliance_status="PENDING_ORAL_DEFENSE",
            limitation="Actual student names/IDs are left as explicit placeholders; role division is a recommended plan pending team confirmation.",
        ),
        dict(
            requirement_id="REQ-18",
            category="Oral Presentation & Live Code Defense",
            original_requirement_text="Live oral presentation (16 pts) and line-by-line Python code defense + Q&A (16 pts).",
            evidence="Prepared 50-slide TASK-25 presentation blueprint and 45 EN/TR oral defense Q&A items anchored to verified metrics and exact code files.",
            source_task="TASK-24",
            source_artefact="reports/final/ORAL_DEFENSE_QA_EN_TR.md; reports/final/TASK25_PRESENTATION_BLUEPRINT.md",
            compliance_status="PENDING_ORAL_DEFENSE",
            limitation="Oral presentation and live defense have not yet occurred; cannot be marked PASS prior to instructor evaluation.",
        ),
    ]
    df = pd.DataFrame(rows)
    df["instructor_docx_verified"] = hw_docx_verified
    return df


def build_final_experiment_registry(root: Path) -> pd.DataFrame:
    """Consolidate the 10 locked TEST candidates + key development experiments from existing CSVs."""
    t21 = pd.read_csv(root / "reports/tables/final_test_model_metrics.csv")
    t21_tg = pd.read_csv(root / "reports/tables/final_test_temporal_generalization.csv").set_index("candidate_id")
    t21_min = pd.read_csv(root / "reports/tables/final_test_minority_diagnostics.csv")

    rows = []
    for _, r in t21.iterrows():
        cid = r["candidate_id"]
        s1 = t21_min[(t21_min["candidate_id"] == cid) & (t21_min["severity_class"] == 1)].iloc[0]
        s4 = t21_min[(t21_min["candidate_id"] == cid) & (t21_min["severity_class"] == 4)].iloc[0]
        tg = t21_tg.loc[cid]
        rows.append(
            dict(
                candidate_id=cid,
                model_family=r["model_family"],
                selection_basis=r["selection_basis"],
                source_experiment_id=r["source_experiment_id"],
                pipeline_id=r["pipeline_id"],
                decision_policy=r["decision_policy"],
                mean_cv_macro_f1=tg["mean_cv_macro_f1"],
                pooled_oof_macro_f1=tg["pooled_oof_macro_f1"],
                val_macro_f1=tg["validation_macro_f1"],
                test_macro_f1=r["macro_f1"],
                test_accuracy=r["accuracy"],
                test_balanced_accuracy=r["balanced_accuracy"],
                test_weighted_f1=r["weighted_f1"],
                test_macro_roc_auc=r["macro_ovr_roc_auc"],
                test_macro_ap=r["macro_average_precision"],
                test_macro_trap_pr_auc=r["macro_trapezoidal_pr_auc"],
                test_sev1_recall=s1["recall"],
                test_sev1_f1=s1["f1"],
                test_sev4_recall=s4["recall"],
                test_sev4_f1=s4["f1"],
            )
        )
    return pd.DataFrame(rows)


def build_evidence_registry(root: Path) -> pd.DataFrame:
    """Trace every major numerical claim in the report to its authoritative disk artifact and priority tier."""
    rows = [
        ("EV-01", "Raw dataset scale", "7,728,394 rows x 46 columns; 3,058,183,727 bytes", "TASK-01, TASK-06", "configs/working_dataset_manifest.json", 2),
        ("EV-02", "Working dataset partition counts", "TRAIN=150,000; VALIDATION=50,000; TEST=50,000 (total 250,000)", "TASK-06", "configs/working_dataset_manifest.json", 2),
        ("EV-03", "Academic missingness injection (29 vs 35 features)", "124,546 injected cells; 362,500/7,250,000 = 5.00% (29 base); 362,500/8,750,000 = 4.1429% (35 eng)", "TASK-08", "configs/academic_missingness_manifest.json", 2),
        ("EV-04", "Synthetic augmentation budgets", "FULL_TRAIN=11,756 (2,524 Sev1 + 9,232 Sev4 -> 161,756); FOLD_1=4,160; FOLD_2=5,806; FOLD_3=7,716", "TASK-13, TASK-14A", "configs/synthetic_augmentation_budget.json", 2),
        ("EV-05", "CTGAN TASK-14A recovery", "Recovered 909 missing Sev1 rows across 4 scopes without GAN retraining (570 FULL, 96 F1, 117 F2, 126 F3)", "TASK-14A", "configs/ctgan_sampling_recovery_manifest.json", 2),
        ("EV-06", "Synthetic fidelity (Full-TRAIN class-macro)", "SMOTENC vs CTGAN Ext: KS 0.02893 vs 0.51419; Norm-W 0.04136 vs 0.25982; TVD 0.04206 vs 0.10048; CorrDelta 0.02681 vs 0.09315", "TASK-15", "configs/synthetic_fidelity_manifest.json", 2),
        ("EV-07", "TASK-16 Fixed LightGBM utility (VAL Macro F1)", "Dummy 0.231388; Real-only 0.304781; Real+SMOTENC 0.312788; Real+CTGAN 0.301158; ROS 0.310250", "TASK-16", "configs/synthetic_utility_results_manifest.json", 2),
        ("EV-08", "Perceptron temporal CV selection", "ROBUST_FALLBACK / eta0=0.01 / l2 / 20 epochs; CV-selected winner P17-06_ROS (CV 0.295338)", "TASK-17", "configs/perceptron_experiment_manifest.json", 2),
        ("EV-09", "LightGBM Optuna Trial #15 selection", "30 trials; Trial #15 n_estimators=400 (1,600 trees), lr=0.1606, depth=6, leaves=28; CV Real 0.366768", "TASK-18", "reports/tables/lightgbm_optuna_trials.csv", 2),
        ("EV-10", "TabNet architecture comparison", "T19-B_MEDIUM (n_d=16, n_a=16, n_steps=3, 15 epochs, 25,684 full-TRAIN params) selected over T19-A_COMPACT", "TASK-19", "reports/tables/tabnet_architecture_comparison.csv", 2),
        ("EV-11", "Decision policy search (TASK-20)", "540 OOF policies evaluated across 18 candidates; 15 admissible non-identity; all CV winners fell back to P_IDENTITY", "TASK-20", "configs/imbalance_decision_policy_manifest.json", 2),
        ("EV-12", "Final locked TEST Primary Macro F1", "PERC=0.176448; LGBM=0.268774; TABN=0.256532 (all P_IDENTITY, n=50,000)", "TASK-21", "reports/tables/final_test_model_metrics.csv", 1),
        ("EV-13", "Final locked TEST Best Observed & Real-Only", "Best observed=SEC_DEV_L18_08_ROS (0.278932); Best real-only=REF_L18_10_NO_WEATHER (0.273161); Real B0 LGBM=0.269112; Dummy=0.239157", "TASK-21", "reports/tables/final_test_model_metrics.csv", 1),
        ("EV-14", "TEST label & Source distribution shift", "TRAIN->TEST label TVD=0.2537 (JSD_base2=0.3050); Source1 27.46%->88.12%; 2023-01..03 absent Sev1 & Sev3", "TASK-22", "reports/tables/temporal_label_distribution_shift.csv", 1),
        ("EV-15", "Severity 1 ranking degradation (VAL -> TEST)", "OvR ROC-AUC: Primary LGBM 0.708->0.433; Primary TabNet 0.769->0.495; All-3-incorrect=9,162 (18.32%)", "TASK-22", "reports/tables/minority_score_distribution_summary.csv", 1),
        ("EV-16", "LightGBM Geography gain share breakdown", "Start_Lng 16.43% + Start_Lat 15.25% + State 13.39% (=45.07%) + Timezone 1.38% = 46.45% total", "TASK-23", "reports/tables/lightgbm_grouped_feature_importance.csv", 2),
        ("EV-17", "Bundle permutation Macro F1 drop (VAL n=10,000)", "Geography: LGBM +0.0610, TabNet +0.0276, Perc +0.0280; Weather: LGBM +0.0027, TabNet -0.0049, Perc +0.0093", "TASK-23", "reports/tables/feature_bundle_permutation_importance.csv", 1),
        ("EV-18", "TabNet sparsemax mask sparsity & TreeSHAP additivity", "Sparsity S0=91.7%(2.9), S1=92.5%(2.6), S2=89.5%(3.7); TreeSHAP max_dev <= 3.20e-14", "TASK-23", "reports/tables/tabnet_decision_step_mask_summary.csv; reports/tables/lightgbm_shap_importance.csv", 1),
    ]
    return pd.DataFrame(rows, columns=["evidence_id", "claim_topic", "verified_value", "source_task", "source_artefact", "priority_tier"])


def build_figure_index(root: Path, io_mod) -> pd.DataFrame:
    """Curated figure index for the final academic report, explicitly tagging all 6 mandatory HW plots."""
    specs = [
        ("FIG-01", "Ch. 3", "TASK-03", False, "TRAIN/VAL", "reports/figures/eda/numerical_histograms_central.png", "Central numerical feature distributions across development partitions."),
        ("FIG-02", "Ch. 4", "TASK-12", False, "PIPELINE", "reports/figures/pipeline/end_to_end_preprocessing_pipeline.png", "End-to-end leak-free preprocessing and temporal validation pipeline."),
        ("FIG-03", "Ch. 5", "TASK-08", True, "TRAIN/VAL", "reports/figures/missingness/guarded_missingness_correlation_heatmap.png", "[MANDATORY PLOT 1a] Guarded missingness correlation heatmap."),
        ("FIG-04", "Ch. 5", "TASK-08", True, "TRAIN/VAL", "reports/figures/missingness/missingness_dendrogram.png", "[MANDATORY PLOT 1b] Hierarchical missingness dendrogram."),
        ("FIG-05", "Ch. 8", "TASK-15", True, "FULL_TRAIN", "reports/figures/synthetic_fidelity/01_real_vs_synthetic_numerical_kde_histogram.png", "[MANDATORY PLOT 2] Real vs. SMOTENC vs. CTGAN Extended numerical KDE/histogram distributions."),
        ("FIG-06", "Ch. 8", "TASK-15", True, "FULL_TRAIN", "reports/figures/synthetic_fidelity/02_absolute_correlation_difference_matrix.png", "[MANDATORY PLOT 3] Absolute Correlation Difference Matrix |Corr_Real - Corr_Synthetic|."),
        ("FIG-07", "Ch. 9", "TASK-18", False, "TEMPORAL_CV", "reports/figures/lightgbm/02_optuna_optimization_history.png", "LightGBM 30-trial sequential Optuna TPE temporal CV optimization history."),
        ("FIG-08", "Ch. 11", "TASK-21", False, "FINAL_TEST", "reports/figures/final_test/04_all_registered_candidates_macro_f1.png", "All 10 locked registered candidates Macro F1 on final TEST (n=50,000)."),
        ("FIG-09", "Ch. 11", "TASK-21", True, "FINAL_TEST", "reports/figures/final_test/06_combined_multiclass_ovr_roc_curves.png", "[MANDATORY PLOT 5a] Combined multi-model OvR ROC curves on final locked TEST."),
        ("FIG-10", "Ch. 11", "TASK-21", True, "FINAL_TEST", "reports/figures/final_test/07_combined_precision_recall_curves.png", "[MANDATORY PLOT 5b] Combined multi-model Precision-Recall curves (AP & trapezoidal PR-AUC separated) on final TEST."),
        ("FIG-11", "Ch. 11", "TASK-21", True, "FINAL_TEST", "reports/figures/final_test/08_three_model_normalized_confusion_matrix_grid.png", "[MANDATORY PLOT 6] Three-model row-normalized confusion matrix grid on final locked TEST."),
        ("FIG-12", "Ch. 11", "TASK-21", False, "FINAL_TEST", "reports/figures/final_test/12_paired_macro_f1_difference_intervals.png", "Paired Macro F1 difference 95% intervals (row-stratified & calendar-week block bootstraps)."),
        ("FIG-13", "Ch. 12", "TASK-22", False, "TRAIN/VAL/TEST", "reports/figures/error_analysis/02_temporal_class_distribution_shift.png", "Split-level and monthly TEST Severity class distribution shift (2016–2023)."),
        ("FIG-14", "Ch. 12", "TASK-22", False, "TRAIN/VAL/TEST", "reports/figures/error_analysis/05_source_specific_error_analysis.png", "Source mix shift across splits and TEST error rates by Source (diagnostic metadata only)."),
        ("FIG-15", "Ch. 12", "TASK-22", False, "VAL_vs_TEST", "reports/figures/error_analysis/11_severity1_score_distribution_shift.png", "Severity 1 probability distribution shift and ROC-AUC collapse from VALIDATION to TEST."),
        ("FIG-16", "Ch. 12", "TASK-22", False, "FINAL_TEST", "reports/figures/error_analysis/12_model_agreement_and_shared_errors.png", "Three-primary-model exact agreement partition and all-three-incorrect rate by class."),
        ("FIG-17", "Ch. 13", "TASK-23", True, "VALIDATION", "reports/figures/explainability/06_gbdt_feature_importance_vs_tabnet_masking.png", "[MANDATORY PLOT 4] GBDT Feature Importance vs. TabNet Sequential Attention Masks (common original feature order)."),
        ("FIG-18", "Ch. 13", "TASK-23", False, "VALIDATION", "reports/figures/explainability/08_feature_bundle_importance.png", "Feature bundle grouped permutation importance (Geography, Road, Temporal, Weather, Daylight)."),
        ("FIG-19", "Ch. 13", "TASK-23", False, "VALIDATION", "reports/figures/explainability/09_class_specific_shap_summary.png", "Primary LightGBM class-specific TreeSHAP summary (signed-first grouped raw margins, n=512)."),
    ]
    rows = []
    for fid, ch, task, mand, scope, rel, cap in specs:
        p = root / rel
        rows.append(
            dict(
                figure_id=fid,
                chapter=ch,
                source_task=task,
                mandatory_hw_plot=mand,
                scope=scope,
                path=rel,
                exists=p.exists(),
                bytes=p.stat().st_size if p.exists() else 0,
                sha256=_sha_fn(io_mod, p),
                caption=cap,
            )
        )
    return pd.DataFrame(rows)


def build_table_index(root: Path, io_mod) -> pd.DataFrame:
    """Curated master table index across all report chapters."""
    specs = [
        ("TBL-01", "Ch. 3", "TASK-07", "TRAIN", "reports/tables/train_iqr_summary.csv", "TRAIN IQR outlier fences and flagged counts."),
        ("TBL-02", "Ch. 9", "TASK-18", "TEMPORAL_CV", "reports/tables/lightgbm_optuna_trials.csv", "LightGBM 30-trial sequential Optuna TPE search results."),
        ("TBL-03", "Ch. 9", "TASK-19", "TEMPORAL_CV", "reports/tables/tabnet_architecture_comparison.csv", "TabNet Compact vs. Medium 3-fold temporal CV comparison."),
        ("TBL-04", "Ch. 11", "TASK-21", "FINAL_TEST", "reports/tables/final_test_model_metrics.csv", "Authoritative final locked TEST metrics for all 10 registered candidates."),
        ("TBL-05", "Ch. 11", "TASK-21", "FINAL_TEST", "reports/tables/final_test_minority_diagnostics.csv", "Final TEST Severity 1 & Severity 4 precision, recall, F1, TP, FP, ROC-AUC, and AP."),
        ("TBL-06", "Ch. 11", "TASK-21", "CV/VAL/TEST", "reports/tables/final_test_temporal_generalization.csv", "CV, Pooled OOF, Outer VALIDATION, and Final TEST Macro F1 generalization ledger."),
        ("TBL-07", "Ch. 11", "TASK-21", "FINAL_TEST", "reports/tables/final_test_paired_comparisons.csv", "Paired row-stratified and calendar-week block bootstrap 95% intervals."),
        ("TBL-08", "Ch. 12", "TASK-22", "FINAL_TEST", "reports/tables/error_analysis_summary.csv", "Class-conditional error rates for all 10 locked candidates on TEST."),
        ("TBL-09", "Ch. 12", "TASK-22", "TRAIN/VAL/TEST", "reports/tables/temporal_label_distribution_shift.csv", "Split, yearly, and monthly label distribution shift (TVD & JSD)."),
        ("TBL-10", "Ch. 12", "TASK-22", "FINAL_TEST", "reports/tables/model_agreement_summary.csv", "Three-primary-model exact agreement partition and pairwise Cohen's kappa."),
        ("TBL-11", "Ch. 13", "TASK-23", "VALIDATION", "reports/tables/lightgbm_grouped_feature_importance.csv", "LightGBM gain and split importance aggregated via frozen lineage."),
        ("TBL-12", "Ch. 13", "TASK-23", "VALIDATION", "reports/tables/feature_bundle_permutation_importance.csv", "Feature bundle grouped permutation Macro F1 drops (n=10,000, 3 repeats)."),
        ("TBL-13", "Ch. 13", "TASK-23", "VALIDATION", "reports/tables/tabnet_decision_step_mask_summary.csv", "TabNet 3-step sparsemax mask sparsity and top active features."),
        ("TBL-14", "Ch. 13", "TASK-23", "VALIDATION", "reports/tables/lightgbm_shap_importance.csv", "Native LightGBM TreeSHAP signed-first grouped raw-margin importance (n=512)."),
        ("TBL-15", "App. F", "TASK-24", "AUDIT", "reports/final/ACADEMIC_COMPLIANCE_MATRIX.csv", "Full 18-requirement academic compliance audit against instructor guidelines."),
    ]
    rows = []
    for tid, ch, task, scope, rel, cap in specs:
        p = root / rel
        n_rows = len(pd.read_csv(p)) if p.exists() else 0
        rows.append(
            dict(
                table_id=tid,
                chapter=ch,
                source_task=task,
                scope=scope,
                path=rel,
                exists=p.exists(),
                rows=n_rows,
                sha256=_sha_fn(io_mod, p),
                caption=cap,
            )
        )
    return pd.DataFrame(rows)


def build_resource_usage_table(root: Path) -> pd.DataFrame:
    """Compile verified per-task runtime & peak RAM without double-counting overlapping runs or fabricating missing totals."""
    rows = [
        dict(task="TASK-21", scope="Final locked TEST evaluation (10 candidates, 1,000x bootstraps)", measured_wall_seconds="47.25", peak_ram_mib="878.65", note="Successful final run only; cumulative aborted pre-scoring runs = NOT_MEASURED"),
        dict(task="TASK-22", scope="Post-evaluation error analysis & temporal shift (14 tables, 12 figures)", measured_wall_seconds="15.25", peak_ram_mib="NOT_MEASURED", note="Final polished run=15.25s (initial run=16.09s); Peak RAM=0.0 MiB in TASK-22 log corrected to NOT_MEASURED due to key mismatch"),
        dict(task="TASK-23", scope="Explainability: 6x grouped perm (10k), TreeSHAP (512), TabNet masks, 12 figures", measured_wall_seconds="201.42", peak_ram_mib="769.34", note="Valid Windows OS peak working set recorded via peak_process_ram_mib"),
    ]
    # Also scan TASK-13..20 summary JSONs where available
    for tnum in ["13", "14", "14A", "15", "16", "17", "18", "19", "20"]:
        sp = root / f"reports/tasks/TASK_{tnum}_SUMMARY.json"
        if sp.exists():
            data = json.loads(sp.read_text(encoding="utf-8"))
            sec = data.get("execution_seconds") or data.get("runtime_seconds") or data.get("resource_usage", {}).get("execution_seconds") or "SEE_TASK_REPORT"
            ram = data.get("peak_ram_mib") or data.get("resource_usage", {}).get("peak_process_ram_mib") or "SEE_TASK_REPORT"
            rows.append(dict(task=f"TASK-{tnum}", scope=f"Historical technical stage TASK-{tnum}", measured_wall_seconds=str(sec), peak_ram_mib=str(ram), note="Not summed into synthetic project total to prevent overlap/aborted-run distortion"))
    df = pd.DataFrame(rows)
    return df.sort_values("task").reset_index(drop=True)
