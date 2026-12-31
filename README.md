# US Traffic Accident Severity Prediction

**University:** Alanya Alaaddin Keykubat University (ALKU)  
**Course:** SEC 401.13 Data Science  
**Instructor:** Asst. Prof. Dr. Enis Arslan  
**Author:** Enes Baylav (220254047)

A reproducible, time-aware multiclass classification study of reported traffic-impact severity in the US Accidents (March 2023) dataset. The project compares a linear Perceptron, LightGBM, and TabNet, and evaluates class-imbalance strategies and synthetic-data methods without treating the majority-class accuracy as evidence of useful minority-class prediction.

The target is the provider's reported `Severity` traffic-impact label (classes 1–4), not injury severity or causal accident risk. This is retrospective research, not an operational safety system.

## Project at a glance

| Requirement | Project implementation / status |
|---|---|
| Study sample | 250,000 real observations, split chronologically into 150,000 TRAIN, 50,000 VALIDATION, and 50,000 locked TEST observations |
| Predictors | 29 base predictors and 6 cyclical time features (35 engineered predictors); the source has 46 original columns |
| Missingness requirement | Conditional: exactly 5.0000% on the 29-feature base denominator; 4.1429% on the 35-feature engineered denominator |
| Target classes | Four highly imbalanced severity classes; accuracy is reported with macro-F1 and balanced accuracy, not on its own |
| Synthetic-data methods | SMOTENC and CTGAN |
| Model families | Perceptron, LightGBM, and TabNet |
| Evaluation protocol | Time-aware development and a locked TEST evaluation; model selection and tuning are not performed on TEST |
| Reproducibility | Seeded sampling, checksummed manifests, pinned Python dependencies, and task-level reports/tests |

The missingness percentage depends on the stated denominator; the 35-feature result does not satisfy a strict 5% threshold. The project's final compliance record therefore marks this requirement **CONDITIONAL**, not an unqualified pass.

## Mandatory figures

The six required figure categories are provided as eight PNG files:

| Required category | Figure files |
|---|---|
| Missingness heatmap and dendrogram | [Guarded missingness correlation heatmap](reports/figures/missingness/guarded_missingness_correlation_heatmap.png) · [Missingness dendrogram](reports/figures/missingness/missingness_dendrogram.png) |
| Real vs. synthetic numerical distribution | [KDE and histogram comparison](reports/figures/synthetic_fidelity/01_real_vs_synthetic_numerical_kde_histogram.png) |
| Correlation fidelity | [Absolute correlation-difference matrix](reports/figures/synthetic_fidelity/02_absolute_correlation_difference_matrix.png) |
| GBDT vs. TabNet explanation | [Feature importance vs. TabNet masking](reports/figures/explainability/06_gbdt_feature_importance_vs_tabnet_masking.png) |
| ROC and precision–recall | [Combined multiclass OvR ROC curves](reports/figures/final_test/06_combined_multiclass_ovr_roc_curves.png) · [Combined precision–recall curves](reports/figures/final_test/07_combined_precision_recall_curves.png) |
| Confusion matrices | [Three-model normalized confusion-matrix grid](reports/figures/final_test/08_three_model_normalized_confusion_matrix_grid.png) |

## Locked TEST results

The table reports the primary and reference candidates from [`final_test_model_metrics.csv`](reports/tables/final_test_model_metrics.csv). Values are rounded consistently to six decimal places. The three primary rows are the CV-selected candidates; the secondary result does not replace the primary LightGBM. The majority baseline's high accuracy reflects the severe class imbalance.

| Model / reference | TEST Accuracy | TEST Balanced Accuracy | TEST Macro F1 | TEST Weighted F1 | TEST Macro OvR ROC-AUC | TEST Macro AP |
|---|---:|---:|---:|---:|---:|---:|
| Primary Perceptron (ROS) | 0.399220 | 0.270171 | 0.176448 | 0.522592 | 0.503513 | 0.247186 |
| Primary LightGBM (ROS, weight 0.25) | 0.651700 | 0.371173 | 0.268774 | 0.730436 | 0.618854 | 0.276569 |
| Primary TabNet (ROS, weight 0.25) | 0.657100 | 0.320907 | 0.256532 | 0.735551 | 0.587091 | 0.264261 |
| Majority-class dummy baseline | 0.916860 | 0.250000 | 0.239157 | 0.877093 | 0.500000 | 0.250000 |
| Secondary LightGBM + ROS | 0.704480 | 0.356244 | 0.278932 | 0.766209 | 0.620798 | 0.277364 |

The secondary candidate is reported separately from the prespecified primary comparison. All rows use the locked four-class TEST metrics.

## Deliverables

| Deliverable | File |
|---|---|
| Final academic report (30 pages, English) | [Download the final report](reports/final/US_Traffic_Accident_Severity_Prediction_Enes_Baylav_EN.pdf) |
| Final presentation (31 slides, English) | [Open the final presentation](presentation/Trafik_Kazasi_Sunum_EN.pptx) |

## Repository layout

```text
configs/                      Experiment plans, policies, manifests, and archived task requirements
reports/
  figures/                     Required and supporting visualizations
  final/                       Final reports, summaries, and figure/table indexes
  tasks/                       Task reports and moved task-level README notes
src/                           Data preparation, analysis, training, evaluation, reporting code
tests/                         Deterministic fixture and regression checks
data/                          Local/generated data; large files are ignored by Git
presentation/                  Final 31-slide English presentation
requirements.txt               Complete pinned environment snapshot
pyproject.toml                 Ruff style/lint defaults (Python 3.11, 100 columns)
```

The repository's sole presentation is the [final 31-slide English deck](presentation/Trafik_Kazasi_Sunum_EN.pptx). `reports/final/presentation/` contains legacy 68-slide exports and is ignored; those files remain on disk. `PRESENTATION_SOURCE_PACKAGE/` and its ZIP are also excluded. `data/` is excluded except for six explicitly allowlisted lightweight metadata files; raw datasets, generated arrays, Parquet partitions, model files, caches, and logs remain local. Reports and the eight required PNGs are retained.

## Setup and external dataset

### 1. Obtain the source CSV

Download `US_Accidents_March23.csv` from the [US Accidents dataset page on Kaggle](https://www.kaggle.com/datasets/sobhanmoosavi/us-accidents). The original CSV is approximately 2.85 GiB and is intentionally not included in this repository. Review the current source-page terms before using or redistributing it; this repository does not redistribute the dataset.

Keep the CSV outside the repository if possible. The first full audit may need **at least 12 GiB of free disk space** for the audit cache and intermediate work. Additional space is needed for later modeling and generated artifacts. A fresh full reproduction is substantially more resource-intensive than inspecting the committed reports and figures.

### 2. Create the Python 3.11 environment

From the repository root in Windows PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip check
```

The requirements are pinned from the project's verified Python 3.11 environment. Tests use the standard-library `unittest` framework; no separate pytest dependency is required by the current suite.

### 3. Point the validator at the external CSV

Set the environment variable, then pass it to the validator's `--dataset` option:

```powershell
$env:US_ACCIDENTS_CSV = "D:\datasets\US_Accidents_March23.csv"
python src\01_validate_raw_dataset.py --dataset "$env:US_ACCIDENTS_CSV"
```

The path is configurable; do not replace it with a machine-specific path in project files. The checked-in working-dataset manifest stores a portable path template while retaining source size, SHA-256, schema, sampling, and partition provenance.

### 4. Reproduce the pipeline

Run the numbered stages from the repository root in dependency order, beginning with source validation and following each task's report and CLI instructions under `reports/tasks/`. The principal entry points are `src/01_validate_raw_dataset.py` through `src/24_final_report_builder.py` (including `src/14a_ctgan_sampling_recovery.py` where its task protocol requires it). Earlier stages create the reports, audit cache, and locked working partitions consumed by later stages; a clean clone must therefore regenerate intermediate artifacts before training/evaluation. Do not rerun a locked TEST, sampling, or artifact-generation stage without first checking its manifest and task report.

For an existing local project state, verify the immutable working partition with:

```powershell
python src\06_create_working_dataset.py --verify
```

Run the focused deterministic guard fixtures with:

```powershell
python tests\test_task22_error_analysis.py
python tests\test_task23_explainability.py
```

For TASK-24, the instructor rubric is optional. Supply `--instructor-rubric "D:\path\to\rubric.docx"` or set `INSTRUCTOR_RUBRIC_DOCX`; when omitted, the builder records it as unverified instead of referring to a local user directory.

## Data and evaluation notes

- The source dataset contains 7,728,394 rows and 46 original columns; the study uses a fixed 250,000-row sample. The raw CSV must be obtained independently.
- TRAIN, VALIDATION, and TEST are temporally separated. TEST is reserved for final evaluation after candidate and decision-rule selection.
- The four-class target is strongly imbalanced. Reported accuracy can be dominated by the majority class; macro-F1 and balanced accuracy are more informative here.
- The project retains documented limitations, compliance qualifications, and artifact provenance in `reports/final/` and `reports/tasks/`. Consult the final academic report and executive summary for the full analysis.
