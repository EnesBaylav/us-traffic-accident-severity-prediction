# TASK-04 — Scope, Constraints & Data Leakage Policy

## 1. Executive Summary

Accepted research design for US Traffic Accident Severity Prediction. 29 base candidates plus six planned cyclical components give 35 pre-encoding inputs. No-Weather contains 26. Policies are specified and validated, before quality review.

## 2. Project Scope and Constraints

| Scope | Activity |
| --- | --- |
| In Scope | Retrospective classification of reported traffic impact, Severity 1–4 |
| In Scope | Chronological evaluation, guarded-weather and No-Weather comparison |
| Out of Scope | Accident occurrence prediction |
| Out of Scope | Fatality prediction |
| Out of Scope | Injury severity prediction |
| Out of Scope | Causal inference |
| Out of Scope | Real-time deployment |
| Out of Scope | Individual driver risk assessment |

## 3. Prediction Objective

Multiclass Tabular Classification of the reported traffic impact of an already recorded incident using features assumed available at start. This is a retrospective prediction study. First-report time, label creation time, revision history and real-time access remain unverified. Production readiness and real-time validation cannot be established from these artifacts.

## 4. Academic Requirement Compliance

| requirement_id | requirement | planned_method | current_evidence | status | responsible_task | verification_method |
| --- | --- | --- | --- | --- | --- | --- |
| R01 | Minimum 20,000 instances | 250,000 real working rows | 7,728,394 raw rows measured; working selection pending | PASS | TASK-01 / TASK-07 | Count actual selected real rows |
| R02 | Minimum 20 model features | 29 base plus 6 meaningful cyclical components | 35-feature design before train-quality review | PROVISIONAL_PASS | TASK-05 / future preprocessing | Count final usable features excluding target, identifiers and metadata |
| R03 | At least 30% categorical or preprocessing-required | 20/29 raw candidates; 6/6 planned cyclical transforms reported separately | Raw ratio 68.9655%; combined transformation-required design 26/35 | PROVISIONAL_PASS | TASK-05 / future preprocessing | Recalculate final feature numerator and denominator |
| R04 | At least 5% natural or systematically injected missingness | Measure after validity/timestamp guard; decide TASK-09 injection only if needed | Raw 3.611892%; 29 candidates 2.623139%; later stages unmeasured | FAIL | TASK-09 | Unique missing cells divided by active feature cells |
| R05 | Multiclass with at least 3 classes | Retain Severity 1–4 | Four classes measured in full data and development EDA sample | PASS | TASK-01 / TASK-07 | Verify realized per-partition and per-fold support |
| R06 | Baseline and advanced MVI comparison | Median/mode vs IterativeImputer; held-out valid-cell experiment | Specification only | PENDING | Future MVI task (number pending) | Reconstruction errors plus downstream validation metrics |
| R07 | Encoding and scaling | Unknown-safe nominal and Boolean encoding; cyclical components; Standard/Robust scaling | Specification only | PENDING | Future preprocessing task | Training-only fitted pipeline and unknown-category checks |
| R08 | Two distinct synthetic methods | SMOTENC and CTGAN on training only | Specification only | PENDING | Future synthetic task | Generation logs and method-specific artifacts |
| R09 | Synthetic fidelity, structure and utility | KS/Wasserstein/categories/correlation/logical checks/TSTR/TRTR | Specification only | PENDING | Future synthetic evaluation | Measured fidelity and controlled locked real evaluation |
| R10 | Perceptron baseline | Multiclass Perceptron with decision-margin semantics | Specification only | PENDING | Future model task | Actual training and validation logs |
| R11 | Optimized gradient boosting | LightGBM plus Optuna and temporal CV | Specification only | PENDING | Future model tuning task | Trials, fold-local preprocessing and selected configuration |
| R12 | TabNet | pytorch-tabnet architecture, mask/step settings and epoch logs | Included by design despite optional wording | PENDING | Future TabNet task | Actual losses, checkpoints, masks and hyperparameters |
| R13 | Six mandatory diagnostic plot families | Missingness heatmap/dendrogram; real-synthetic distributions; correlation delta; GBDT importance plus TabNet masks; multiclass ROC/PR; normalized confusion grid | EDA plots exist; required fitted-model and synthetic diagnostic families incomplete | PENDING | Future diagnostics task | Verify all six measured plot families |
| R14 | Macro F1, Weighted F1, ROC-AUC and PR-AUC | Macro F1 primary; class-aligned OvR ROC-AUC and macro AP | Metric specification only | PENDING | Future evaluation task | Metrics from saved real evaluation predictions |
| R15 | Reproducible repository structure | Isolated environment, pinned dependencies, seed 42 and executable task scripts | TASK-01/02/03 scripts and measured outputs present | PASS | All tasks | Re-run manifest, dependencies and artifact provenance |
| R16 | Three-person presentation and live code defense | One oral presenter plus two code presenters following template roles | Role design only | PENDING | Final presentation task | Team assignments and code-defense rehearsal |

PASS reflects existing evidence. PROVISIONAL_PASS marks design counts awaiting final quality review. FAIL records the currently observed below-5% natural missingness. Planned execution remains PENDING. TabNet is retained because grading and required attention diagnostics reference it.

## 5. Temporal Split Policy

| partition | start_inclusive | end_exclusive | target_real_rows | population_rows_before_quality | expected_severity_1 | counts_status | sampling_status | design_status | recheck |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| TRAIN | 2016-01-01 | 2020-05-01 | 150000 | 3328427 | 665.9902710800027 | POPULATION_MEASURED_PRE_QUALITY; SAMPLE_COUNTS_EXPECTED | NOT_EXECUTED | ACCEPTED_WORKING_PLAN | TASK-05 quality feasibility; TASK-07 realized class distribution |
| VALIDATION | 2020-05-01 | 2022-01-01 | 50000 | 2390882 | 307.68979815816925 | POPULATION_MEASURED_PRE_QUALITY; SAMPLE_COUNTS_EXPECTED | NOT_EXECUTED | ACCEPTED_WORKING_PLAN | TASK-05 quality feasibility; TASK-07 realized class distribution |
| TEST | 2022-01-01 | 2023-04-01 | 50000 | 2009085 | 942.593270070704 | POPULATION_MEASURED_PRE_QUALITY; SAMPLE_COUNTS_EXPECTED | NOT_EXECUTED | ACCEPTED_WORKING_PLAN | TASK-05 quality feasibility; TASK-07 realized class distribution |

TASK-03 score = min(expected train Severity 1 / 200, expected validation Severity 1 / 100), maximized among diagnostic-feasible candidates. Selected score 3.076898. These reference counts are diagnostic, with no statistical sufficiency guarantee. Boundaries use recorded calendar timestamps, with no unverified timezone conversion. Test performance was not used. Train/validation source total variation distance is 0.411108. Population sizes precede quality decisions. Expected class counts are sampling expectations, not observed selections. TASK-05 rechecks feasibility and TASK-07 verifies realized support. Changes require a versioned rationale.

## 6. Feature Governance

| attribute_name | policy | reason |
| --- | --- | --- |
| ID | EXCLUDE_IDENTIFIER | Record identifier without predictive context. |
| Source | METADATA_ONLY | Provider-specific labels and coverage; audit only. |
| Severity | TARGET | Reported traffic impact class, outcome only. |
| Start_Time | DERIVE_FEATURES | Partition assignment and six recorded-time cyclical components only. |
| End_Time | EXCLUDE_LEAKAGE | End time becomes available after start. |
| Start_Lat | INCLUDE | Base event-context candidate; train quality audit still pending. |
| Start_Lng | INCLUDE | Base event-context candidate; train quality audit still pending. |
| End_Lat | EXCLUDE_LEAKAGE | Final affected-area endpoint may be revised. |
| End_Lng | EXCLUDE_LEAKAGE | Final affected-area endpoint may be revised. |
| Distance(mi) | EXCLUDE_LEAKAGE | Affected road extent may reflect later updates. |
| Description | EXCLUDE_LEAKAGE | Free text may include impact or later incident updates. |
| Street | EXCLUDE_HIGH_CARDINALITY | Fine location identity and many levels; State is the chosen location granularity. |
| City | EXCLUDE_HIGH_CARDINALITY | Fine location and many observed levels; generalization review deferred. |
| County | EXCLUDE_REDUNDANCY | Design choice to use State-level location; statistical redundancy has not been established. |
| State | INCLUDE | Base event-context candidate; train quality audit still pending. |
| Zipcode | EXCLUDE_HIGH_CARDINALITY | Nominal postal identifier with fine geographic granularity; preserve leading zeros in audit. |
| Country | EXCLUDE_ZERO_VARIANCE | Single observed country value in TASK-01. |
| Timezone | INCLUDE | Base event-context candidate; train quality audit still pending. |
| Airport_Code | METADATA_ONLY | Station provenance and selection audit; availability review remains pending. |
| Weather_Timestamp | METADATA_ONLY | Weather guard and timing audit only. |
| Temperature(F) | INCLUDE_CONDITIONAL | Use only after weather timestamp guard. |
| Wind_Chill(F) | INCLUDE_CONDITIONAL | Use only after weather timestamp guard. |
| Humidity(%) | INCLUDE_CONDITIONAL | Use only after weather timestamp guard. |
| Pressure(in) | INCLUDE_CONDITIONAL | Use only after weather timestamp guard. |
| Visibility(mi) | INCLUDE_CONDITIONAL | Use only after weather timestamp guard. |
| Wind_Direction | INCLUDE_CONDITIONAL | Use only after weather timestamp guard. |
| Wind_Speed(mph) | INCLUDE_CONDITIONAL | Use only after weather timestamp guard. |
| Precipitation(in) | INCLUDE_CONDITIONAL | Use only after weather timestamp guard. |
| Weather_Condition | INCLUDE_CONDITIONAL | Use only after weather timestamp guard. |
| Amenity | INCLUDE | Base event-context candidate; train quality audit still pending. |
| Bump | INCLUDE | Base event-context candidate; train quality audit still pending. |
| Crossing | INCLUDE | Base event-context candidate; train quality audit still pending. |
| Give_Way | INCLUDE | Base event-context candidate; train quality audit still pending. |
| Junction | INCLUDE | Base event-context candidate; train quality audit still pending. |
| No_Exit | INCLUDE | Base event-context candidate; train quality audit still pending. |
| Railway | INCLUDE | Base event-context candidate; train quality audit still pending. |
| Roundabout | INCLUDE | Base event-context candidate; train quality audit still pending. |
| Station | INCLUDE | Base event-context candidate; train quality audit still pending. |
| Stop | INCLUDE | Base event-context candidate; train quality audit still pending. |
| Traffic_Calming | INCLUDE | Base event-context candidate; train quality audit still pending. |
| Traffic_Signal | INCLUDE | Base event-context candidate; train quality audit still pending. |
| Turning_Loop | EXCLUDE_ZERO_VARIANCE | Single nonmissing Boolean level over the full raw dataset. |
| Sunrise_Sunset | INCLUDE | Base event-context candidate; train quality audit still pending. |
| Civil_Twilight | INCLUDE | Base event-context candidate; train quality audit still pending. |
| Nautical_Twilight | INCLUDE | Base event-context candidate; train quality audit still pending. |
| Astronomical_Twilight | INCLUDE | Base event-context candidate; train quality audit still pending. |

Raw categorical/Boolean ratio 20/29 = 68.9655%. Six of six derived features require cyclical engineering. Within 35 planned inputs, categorical/Boolean alone is 20/35 = 57.1429%, and categorical or engineering-required is 26/35 = 74.2857%. The raw 29 already meet the feature lower bound. These are distinct denominators. Rare infrastructure is retained until train-quality review.

## 7. Temporal Feature Engineering

| Feature | Formula | Component | Domain |
| --- | --- | --- | --- |
| Hour_Sin | sin(2*pi*Hour/24) | Hour | 0–23 |
| Hour_Cos | cos(2*pi*Hour/24) | Hour | 0–23 |
| DayOfWeek_Sin | sin(2*pi*DayOfWeek/7) | DayOfWeek | Monday=0, Sunday=6 |
| DayOfWeek_Cos | cos(2*pi*DayOfWeek/7) | DayOfWeek | Monday=0, Sunday=6 |
| Month_Sin | sin(2*pi*(Month-1)/12) | Month | 1–12 |
| Month_Cos | cos(2*pi*(Month-1)/12) | Month | 1–12 |

Formulas are specifications only. Recorded components are used. Invalid datetime can yield missing derived components. Raw timestamp, year and absolute index are not direct model inputs.

## 8. Data Leakage Prevention

Source and weather timestamps are retained solely for audit. Target, IDs, outcome endpoints/duration proxies and description are blocked as direct inputs. All 46 columns have explicit policies. Metadata and availability flags stay outside learned feature lists. Repeated-event groups across partitions require TASK-05 decisions that preserve chronology.

## 9. Weather Availability Policy

| group | comparison | observed_eda_sample_count | action |
| --- | --- | --- | --- |
| BEFORE_START | Weather_Timestamp < Start_Time | 49007 | KEEP_EXISTING_VALUES |
| AT_START | Weather_Timestamp = Start_Time | 423 | KEEP_EXISTING_VALUES |
| AFTER_START | Weather_Timestamp > Start_Time | 49111 | MASK_ALL_NINE_WEATHER_CELLS |
| UNKNOWN | Missing, invalid or incomparable timestamps | 1459 | MASK_ALL_NINE_WEATHER_CELLS |

These counts come from TASK-03's 100,000-record development EDA sample. The nine weather cells are guarded before imputer, encoder, scaler, generator or model fitting. Natural missing cells remain missing. Only newly suppressed observed cells count as TIMESTAMP_MASKED. Earlier/equal observation timestamps do not verify publication or access time. Mask patterns may proxy provider or future-recording behavior, motivating the No-Weather control.

## 10. Missingness Policy

~~~json
{
  "types": [
    "NATURAL_MISSING",
    "INVALID_TO_MISSING",
    "TIMESTAMP_MASKED",
    "INJECTED_MISSING"
  ],
  "ownership": "Cell-keyed exclusive primary cause. Preserve NATURAL if originally missing; assign INVALID only when observed invalid becomes missing; TIMESTAMP only for still-observed blocked weather; INJECTED only for eligible observed valid cells.",
  "union_formula": "100 * unique missing (row_id,feature) pairs / (rows * active model features)",
  "audit_overlap": "Overlapping rule flags may be retained in audit, but count a missing cell once.",
  "stages": [
    "Raw natural",
    "Selected features natural",
    "After validity",
    "After timestamp guard",
    "After controlled injection",
    "After imputation"
  ],
  "stages_status": "Selected 35-feature and later-stage rates PENDING; do not transfer raw 29-feature rate to a changed denominator",
  "task09_recheck": "Recalculate after actual quality and timestamp rules before deciding on artificial missingness",
  "threshold": "If rate >=5%, no extra injection merely to reach the academic threshold",
  "imputation_evaluation": "Retain a separate controlled masking experiment on known-valid pre-start/at-start training/development observations. Keep truth and mask keys in restricted evaluation artifacts, outside all fit inputs.",
  "prohibited_truth": "Future weather and unknown-availability weather never form imputation ground truth",
  "imputed_value_semantics": "Estimated value, not a real historical weather observation"
}
~~~

## 11. Model and Synthetic Data Protocol

~~~json
{
  "models": [
    "Majority Class Dummy Baseline",
    "Perceptron",
    "LightGBM + Optuna",
    "TabNet"
  ],
  "primary_metric": "Macro F1",
  "secondary_metrics": [
    "Accuracy",
    "Balanced Accuracy",
    "Weighted F1",
    "Macro Precision",
    "Macro Recall",
    "Per-class Precision Recall F1",
    "Multiclass OvR ROC-AUC",
    "Macro OvR Average Precision",
    "Per-class PR curves",
    "Normalized Confusion Matrix"
  ],
  "score_semantics": {
    "Perceptron": "Decision margins, not probabilities. Compute per-class OvR ranking ROC-AUC/AP then macro-average; do not pass margins as multiclass probabilities.",
    "LightGBM_TabNet": "Class-aligned probabilities for OvR curves and macro metrics.",
    "pr_auc": "Report Average Precision by name. Trapezoidal PR-AUC, if added, is a separately labeled integral.",
    "missing_class": "Log unsupported class/metric explicitly as not estimable; do not silently omit a rare class from macro results."
  },
  "preprocessing": {
    "baseline_imputation": "Training numeric median, categorical mode with defined unknown fallback",
    "advanced_imputation": "IterativeImputer / MICE-style iterative approach for numeric data; valid categorical/Boolean structure must be preserved",
    "encoding": "Nominal OneHotEncoder with unknown handling; Boolean to integer; cyclical temporal specification",
    "scaling": "Compare StandardScaler / RobustScaler for scale-sensitive models",
    "zero_variance": "Detect and decide using training records only; log changes from accepted design",
    "fit_rule": "Every learned parameter only on train, or fold-train within temporal CV",
    "order": [
      "Quality rules",
      "Timestamp guard",
      "Missing provenance",
      "Fold-local learned preprocessing",
      "Train-only generator/rebalancing",
      "Model"
    ]
  },
  "temporal_cv": {
    "method": "Expanding or rolling chronological folds within TRAIN only",
    "fold_boundaries": "PENDING rare-class and event-group feasibility checks",
    "refit_each_fold": [
      "imputer",
      "encoder",
      "scaler",
      "feature filters",
      "generator",
      "model"
    ],
    "random_kfold_as_primary": false
  },
  "test_isolation": {
    "selection_and_tuning": "Train and development validation only",
    "test_role": "Final locked evaluation after models, hyperparameters and decision rules are fixed",
    "prior_exposure": "TASK-01/02 full descriptive summaries included test; TASK-03 feature-target EDA used 2016\u20132021 only",
    "validation_role": "Development data; included in TASK-03 EDA, not an untouched confirmatory set",
    "test_artificial_injection": false,
    "test_rebalancing": false
  },
  "synthetic": {
    "methods": [
      "SMOTENC",
      "CTGAN"
    ],
    "fit_scope": "TRAIN or fold-train only",
    "quality": [
      "KS statistic",
      "Wasserstein Distance",
      "Categorical distribution similarity",
      "Correlation difference matrix",
      "Logical validity",
      "TSTR",
      "TRTR"
    ],
    "tstr_trtr": "Fix actual real validation/test rows and learner/preprocessing settings; compare train-synthetic/test-real against train-real/test-real. Test used for final locked comparisons only.",
    "structure_rules": {
      "nominal": "Only documented or training-learned levels; no fractional labels or invented ordinal meaning",
      "boolean": "Only 0/1 or legitimate missing; no fractional flags",
      "coordinates": "Check geographic support, valid latitude/longitude and joint state/location plausibility",
      "cyclical_pairs": "sin^2+cos^2 approximately 1 for valid complete pairs. Prefer regenerate from valid synthetic components, otherwise audit/reject invalid pairs; do not silently accept interpolation inside unit circle.",
      "time_components": "Hour 0\u201323, weekday 0\u20136, month 1\u201312 if used by generation; helpers remain outside model features."
    }
  },
  "rebalancing": [
    "Original imbalanced training",
    "Class weights where supported",
    "SMOTENC augmentation",
    "CTGAN augmentation"
  ]
}
~~~

At minimum, compare both feature sets with LightGBM on the same real rows and locked test partition. No winner is assumed. Validation is development data because TASK-03 EDA included its future calendar span. Validation/test are never oversampled or synthesized.

## 12. Data Quality Policy

~~~json
{
  "checks": [
    "Exact duplicates",
    "Duplicate IDs",
    "Repeated incidents",
    "Conflicting labels",
    "Cross-partition duplicates",
    "Physical validity",
    "Invalid categories",
    "Date consistency",
    "Zero variance",
    "Near-zero variance",
    "Statistical outliers"
  ],
  "duplicate_decision": "Finalize in TASK-05; preserve chronology, never redistribute future incident records into historical training",
  "cross_partition": "Identify incident groups and log retention/exclusion decision without moving records backwards in time",
  "outlier_policy": "IQR flag alone is not sufficient for deletion; distinguish physical invalidity from statistical rarity",
  "invalid_values": "Evaluate cell-level missing conversion only for verified invalid values; preserve audit provenance",
  "learned_thresholds": "Train or fold-train only for IQR/distribution-derived cutoffs"
}
~~~

Keep statistical rarity distinct from verified physical invalidity. No IQR flag alone authorizes deletion. Cell-level missing conversion is considered only after validity confirmation. IQR/distribution thresholds are learned within train/fold-train. Duplicate/conflicting-label handling is finalized in TASK-05.

## 13. Planned Pipeline

![Planned architecture](../figures/scope/planned_ml_pipeline.png)

The diagram is planned architecture, not an executed pipeline. All learned transformations, filtering, generator and model steps fit only on train or fold-train. Artificial weather contract inputs validate decisions only.

| Presentation title | Material |
| --- | --- |
| Scope and Constraints | Use the scope table in section 2. |
| Prediction Objective | Use the retrospective objective in section 3. |
| Feature Inclusion and Exclusion | Use section 6 and final_candidate_feature_policy.csv. |
| Temporal Split Design | Use temporal_split_design.png and measured pre-quality support. |
| Data Leakage Prevention | Use the blocked-input register and fold-local protocol. |
| Weather Timestamp Guard | Use weather_leakage_policy.png; publication time remains unverified. |
| Dataset Bias and Distribution Shift | Reuse TASK-03 source_distribution_grid.png and temporal split TVD. |
| End-to-End Machine Learning Pipeline | Use planned_ml_pipeline.png, labeled not yet implemented. |
| Academic Requirement Traceability | Use academic_constraint_register.csv with measured/pending statuses. |
| Research Limitations | Use risk register, unverified publication/label timing and prior test-description exposure. |

## 14. Risks and Limitations

| risk_id | risk | impact | mitigation | status |
| --- | --- | --- | --- | --- |
| K01 | Target and first-report times unverified | HIGH | Retrospective study, document label/availability uncertainty | UNRESOLVED |
| K02 | Future or unknown weather | HIGH | Guard all nine before learned preprocessing | POLICY_DEFINED_NOT_APPLIED |
| K03 | Earlier weather may have publication delay | HIGH | No-weather LightGBM control on identical real rows | UNRESOLVED |
| K04 | Mask pattern may proxy provider/future recording behavior | HIGH | Exclude availability flags; compare No-Weather control and source audits | MONITOR |
| K05 | Source and time distribution shift | HIGH | Report train/validation TVD 0.411108 and subgroup support; no causal/provider shortcut claim | OBSERVED |
| K06 | Same incident across temporal partitions | HIGH | TASK-05 group/duplicate audit; preserve chronology | PENDING |
| K07 | Rare Severity 1 and rare CV-fold support | HIGH | Recheck after quality and sampling; support-aware temporal CV | PENDING |
| K08 | Validation already explored in TASK-03 | MEDIUM | Treat validation as development; reserve test for locked final evaluation | DISCLOSED |
| K09 | Natural missingness below academic threshold | MEDIUM | Recalculate unique missing cells after actual guard, then TASK-09 decision | OPEN |
| K10 | Physically suspect values vs statistical outliers | HIGH | Verify invalidity and learn thresholds on training only | PENDING |
| K11 | Synthetic logical consistency and leakage | HIGH | Fold-train-only generators; Boolean/category/coordinate/cyclical checks | PENDING |
| K12 | Unverified column descriptions and data license provenance | MEDIUM | Retain INFERRED labels and previous provenance caveats | UNRESOLVED |
| K13 | Recorded local/UTC convention uncertain | MEDIUM | Use recorded cyclical components and day boundaries; no unverified conversion | DISCLOSED |
| K14 | Pre-quality populations are not realized sample supports | MEDIUM | TASK-05 feasibility then TASK-07 realized distribution validation | PENDING |

Raw content was not opened; size and mtime match the prior record. SHA-256 was not recomputed. Previous report artifacts were hash-compared and preserved. Eight artificial decision-contract inputs are not real records or synthetic training data. Resource usage refers to this design script.

~~~json
{
  "execution_seconds": 0.524,
  "peak_process_ram_bytes": 187895808,
  "peak_process_ram_mib": 179.19,
  "measurement": "Windows OS peak working set and 100 ms process RSS sampling",
  "scope": "This Python process, from validator startup through artifact generation"
}
~~~

## 15. Generated Artifacts

- src/04_scope_constraints_leakage.py
- configs/feature_policy.json
- configs/experiment_protocol.json
- configs/project_config.json (accepted design update)
- README.md (TASK-04 usage)

- reports/tables/academic_constraint_register.csv
- reports/tables/final_candidate_feature_policy.csv
- reports/tables/derived_feature_specification.csv
- reports/tables/data_leakage_register.csv
- reports/tables/weather_availability_policy.csv
- reports/tables/temporal_split_design.csv
- reports/tables/experiment_comparison_plan.csv
- reports/tables/project_risk_register.csv

- reports/figures/scope/temporal_split_design.png
- reports/figures/scope/weather_leakage_policy.png
- reports/figures/scope/planned_ml_pipeline.png

- reports/tasks/TASK_04_REPORT.md
- reports/tasks/TASK_04_SUMMARY.json
- reports/tasks/TASK_04_TERMINAL.txt

## 16. Final Task Status

COMPLETE_WITH_WARNINGS

Policy and persisted-config consistency checks passed. Execution of cleaning, sampling, transformations and model fitting belongs to subsequent tasks.
