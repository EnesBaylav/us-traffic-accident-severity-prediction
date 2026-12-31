"""TASK-04: research design, feature governance and policy contract validation."""

import hashlib
import importlib.util
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT / "reports/tables"
TASK = ROOT / "reports/tasks"
FIG = ROOT / "reports/figures/scope"
WEATHER = [
    "Temperature(F)",
    "Wind_Chill(F)",
    "Humidity(%)",
    "Pressure(in)",
    "Visibility(mi)",
    "Wind_Direction",
    "Wind_Speed(mph)",
    "Precipitation(in)",
    "Weather_Condition",
]
FORMULAS = [
    ("Hour_Sin", "sin(2*pi*Hour/24)", "Hour", "0–23"),
    ("Hour_Cos", "cos(2*pi*Hour/24)", "Hour", "0–23"),
    (
        "DayOfWeek_Sin",
        "sin(2*pi*DayOfWeek/7)",
        "DayOfWeek",
        "Monday=0, Sunday=6",
    ),
    (
        "DayOfWeek_Cos",
        "cos(2*pi*DayOfWeek/7)",
        "DayOfWeek",
        "Monday=0, Sunday=6",
    ),
    ("Month_Sin", "sin(2*pi*(Month-1)/12)", "Month", "1–12"),
    ("Month_Cos", "cos(2*pi*(Month-1)/12)", "Month", "1–12"),
]
EXCLUDED_INPUTS = {
    "ID",
    "Source",
    "End_Time",
    "End_Lat",
    "End_Lng",
    "Distance(mi)",
    "Description",
    "Weather_Timestamp",
    "Severity",
    "Start_Time",
    "Street",
    "City",
    "County",
    "Zipcode",
    "Country",
    "Airport_Code",
    "Turning_Loop",
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def json_write(path, content):
    path.write_text(
        json.dumps(content, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def table_write(name, records):
    frame = (
        records if isinstance(records, pd.DataFrame) else pd.DataFrame(records)
    )
    frame.to_csv(TABLE / f"{name}.csv", index=False, encoding="utf-8-sig")
    return frame


def markdown(frame):
    def cell(value):
        return str(value).replace("|", "\\|").replace("\n", " ")

    rows = [
        list(frame.columns),
        ["---"] * len(frame.columns),
        *frame.values.tolist(),
    ]
    return "\n".join("| " + " | ".join(map(cell, row)) + " |" for row in rows)


def weather_group(start, weather):
    """Classify tiny policy-contract inputs. No real feature values are changed."""
    try:
        start, weather = pd.Timestamp(start), pd.Timestamp(weather)
        if pd.isna(start) or pd.isna(weather):
            return "UNKNOWN"
        if (start.tzinfo is None) != (weather.tzinfo is None):
            return "UNKNOWN"
        if (
            start.tzinfo is not None
            and start.utcoffset() != weather.utcoffset()
        ):
            return "UNKNOWN"
        if weather < start:
            return "BEFORE_START"
        return "AT_START" if weather == start else "AFTER_START"
    except (TypeError, ValueError, OverflowError):
        return "UNKNOWN"


def build_features(dictionary, previous):
    base = previous["missing"]["candidate_features"]
    derived = [row[0] for row in FORMULAS]
    rules = {
        "ID": (
            "EXCLUDE_IDENTIFIER",
            "Record identifier without predictive context.",
        ),
        "Severity": ("TARGET", "Reported traffic impact class, outcome only."),
        "Source": (
            "METADATA_ONLY",
            "Provider-specific labels and coverage; audit only.",
        ),
        "Start_Time": (
            "DERIVE_FEATURES",
            "Partition assignment and six recorded-time cyclical components only.",
        ),
        "Weather_Timestamp": (
            "METADATA_ONLY",
            "Weather guard and timing audit only.",
        ),
        "End_Time": (
            "EXCLUDE_LEAKAGE",
            "End time becomes available after start.",
        ),
        "End_Lat": (
            "EXCLUDE_LEAKAGE",
            "Final affected-area endpoint may be revised.",
        ),
        "End_Lng": (
            "EXCLUDE_LEAKAGE",
            "Final affected-area endpoint may be revised.",
        ),
        "Distance(mi)": (
            "EXCLUDE_LEAKAGE",
            "Affected road extent may reflect later updates.",
        ),
        "Description": (
            "EXCLUDE_LEAKAGE",
            "Free text may include impact or later incident updates.",
        ),
        "Street": (
            "EXCLUDE_HIGH_CARDINALITY",
            "Fine location identity and many levels; State is the chosen location granularity.",
        ),
        "City": (
            "EXCLUDE_HIGH_CARDINALITY",
            "Fine location and many observed levels; generalization review deferred.",
        ),
        "Zipcode": (
            "EXCLUDE_HIGH_CARDINALITY",
            "Nominal postal identifier with fine geographic granularity; preserve leading zeros in audit.",
        ),
        "County": (
            "EXCLUDE_REDUNDANCY",
            "Design choice to use State-level location; statistical redundancy has not been established.",
        ),
        "Country": (
            "EXCLUDE_ZERO_VARIANCE",
            "Single observed country value in TASK-01.",
        ),
        "Airport_Code": (
            "METADATA_ONLY",
            "Station provenance and selection audit; availability review remains pending.",
        ),
        "Turning_Loop": (
            "EXCLUDE_ZERO_VARIANCE",
            "Single nonmissing Boolean level over the full raw dataset.",
        ),
    }
    rows = []
    for item in dictionary.to_dict("records"):
        name = item["attribute_name"]
        policy, reason = rules.get(
            name,
            (
                "INCLUDE_CONDITIONAL" if name in WEATHER else "INCLUDE",
                "Use only after weather timestamp guard."
                if name in WEATHER
                else "Base event-context candidate; train quality audit still pending.",
            ),
        )
        rows.append(
            {
                "attribute_name": name,
                "policy": policy,
                "is_base_model_feature": name in base,
                "feature_set_a": name in base,
                "feature_set_b": name in base and name not in WEATHER,
                "feature_group": item["feature_group"],
                "logical_type": item["logical_data_type"],
                "reason": reason,
                "evidence": "TASK-01/02/03 artifacts and accepted TASK-04 design",
                "decision_level": "Accepted design, subject to documented TASK-05 train-quality review",
                "description_evidence": item["evidence_status"],
            }
        )
    policy = {
        "version": "TASK-04",
        "status": "ACCEPTED_DESIGN_PRE_QUALITY",
        "target": "Severity",
        "class_order": [1, 2, 3, 4],
        "raw_attribute_policies": rows,
        "base_features": base,
        "derived_features": derived,
        "conditional_weather_features": WEATHER,
        "feature_sets": {
            "FEATURE_SET_A": {
                "name": "Timestamp-Guarded Weather",
                "features": base + derived,
                "expected_pre_encoding_count": 35,
            },
            "FEATURE_SET_B": {
                "name": "No-Weather",
                "features": [c for c in base if c not in WEATHER] + derived,
                "expected_pre_encoding_count": 26,
            },
        },
        "prohibited_direct_inputs": sorted(EXCLUDED_INPUTS),
        "additional_prohibited_inputs": [
            "Year",
            "Absolute_Time_Index",
            "Weather_Availability_Group",
            "AFTER_START_Flag",
        ],
        "train_quality_review": "Retain rare Bump, Roundabout and Traffic_Calming until train-only assessment.",
        "ratios": {
            "raw_categorical_boolean": {
                "numerator": 20,
                "denominator": 29,
                "percentage": 20 / 29 * 100,
            },
            "derived_requiring_cyclical_engineering": {
                "numerator": 6,
                "denominator": 6,
                "percentage": 100.0,
            },
            "primary_categorical_boolean_only": {
                "numerator": 20,
                "denominator": 35,
                "percentage": 20 / 35 * 100,
            },
            "primary_categorical_or_engineering_required": {
                "numerator": 26,
                "denominator": 35,
                "percentage": 26 / 35 * 100,
            },
            "definition": "Raw numerator includes eight nominal and twelve Boolean columns. Derived numerator counts the six planned cyclical transforms. Model minimum is met by 29 raw candidates independently of derivatives.",
        },
        "weather_guard": {
            "apply_before": [
                "imputer_fit",
                "encoder_fit",
                "scaler_fit",
                "synthetic_generator_fit",
                "model_fit",
            ],
            "rules": {
                "BEFORE_START": "KEEP_EXISTING_VALUES",
                "AT_START": "KEEP_EXISTING_VALUES",
                "AFTER_START": "MASK_ALL_NINE_WEATHER_CELLS",
                "UNKNOWN": "MASK_ALL_NINE_WEATHER_CELLS",
            },
            "preserve_natural_missing": True,
            "timestamp_convention": "Compare recorded timestamps only if comparable; no unverified timezone conversion.",
            "publication_access_times": "UNVERIFIED",
            "audit_only": [
                "Weather_Timestamp",
                "Weather_Availability_Group",
                "future_weather_presence",
            ],
        },
    }
    derived_rows = [
        {
            "feature": name,
            "source_attribute": "Start_Time",
            "component": component,
            "formula": formula,
            "component_domain": domain,
            "output_range": "[-1, 1]",
            "invalid_datetime_action": "Missing derived features; do not impute the timestamp to invent an event date",
            "timezone_policy": "Use recorded components, convention unverified; no timezone conversion",
            "status": "SPECIFICATION_ONLY",
            "feature_set_a": True,
            "feature_set_b": True,
        }
        for name, formula, component, domain in FORMULAS
    ]
    return policy, rows, derived_rows


def split_design(config, previous, eda):
    best = eda["recommended_boundary"]
    rows = []
    dates = [
        (
            "TRAIN",
            "2016-01-01",
            "2020-05-01",
            150000,
            int(best["train_population"]),
            best["train_expected_severity_1"],
        ),
        (
            "VALIDATION",
            "2020-05-01",
            "2022-01-01",
            50000,
            int(best["validation_population"]),
            best["validation_expected_severity_1"],
        ),
        (
            "TEST",
            "2022-01-01",
            "2023-04-01",
            50000,
            2009085,
            best["expected_test_severity_1"],
        ),
    ]
    for label, start, end, size, population, expected in dates:
        rows.append(
            {
                "partition": label,
                "start_inclusive": start,
                "end_exclusive": end,
                "target_real_rows": size,
                "population_rows_before_quality": population,
                "expected_severity_1": expected,
                "counts_status": "POPULATION_MEASURED_PRE_QUALITY; SAMPLE_COUNTS_EXPECTED",
                "sampling_status": "NOT_EXECUTED",
                "design_status": "ACCEPTED_WORKING_PLAN",
                "recheck": "TASK-05 quality feasibility; TASK-07 realized class distribution",
            }
        )
    old = config.get("proposed_split")
    desired = {
        r["partition"].title(): [r["start_inclusive"], r["end_exclusive"]]
        for r in rows
    }
    if old != desired:
        config.setdefault("split_design_history", []).append(
            {
                "task": "TASK-04",
                "previous_proposed_split": old,
                "reason": "Adopt TASK-03 development-only diagnostic balance result per user instruction.",
            }
        )
    config["proposed_split"] = {
        r["partition"].title(): [r["start_inclusive"], r["end_exclusive"]]
        for r in rows
    }
    config["accepted_temporal_split"] = {
        "status": "ACCEPTED_WORKING_PLAN_PRE_QUALITY",
        "partitions": rows,
        "selection_criterion": "Maximize min(expected train Severity1 / 200, expected validation Severity1 / 100), among diagnostic-feasible chronological candidates",
        "diagnostic_balance_score": best["diagnostic_balance_score"],
        "diagnostic_references": {
            "train_severity_1": 200,
            "validation_severity_1": 100,
        },
        "references_are_mandatory_or_sufficiency_guarantees": False,
        "source_train_validation_tvd": best["source_total_variation_distance"],
        "test_performance_used_for_selection": False,
        "post_quality_change_rule": "Record reason, impacted population/support and new design version separately.",
    }
    config["working_dataset_plan"].update(
        {
            "temporal_boundaries_status": "ACCEPTED_WORKING_PLAN_PRE_QUALITY",
            "sampling_status": "NOT_EXECUTED",
            "sampling_method": "Equal probability within each temporal partition, without replacement, seed 42",
            "preserve_natural_class_distribution": True,
            "no_validation_test_oversampling": True,
            "no_synthetic_validation_test": True,
            "no_shared_source_rows_across_partitions": True,
        }
    )
    config["feature_policy_file"] = "configs/feature_policy.json"
    config["experiment_protocol_file"] = "configs/experiment_protocol.json"
    return rows


def experiment_protocol():
    return {
        "status": "PLANNED_NOT_IMPLEMENTED",
        "study": "Retrospective multiclass prediction",
        "models": [
            "Majority Class Dummy Baseline",
            "Perceptron",
            "LightGBM + Optuna",
            "TabNet",
        ],
        "tabnet_rationale": "Included because grading and required attention visualizations reference it, despite optional wording.",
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
            "Normalized Confusion Matrix",
        ],
        "score_semantics": {
            "Perceptron": "Decision margins, not probabilities. Compute per-class OvR ranking ROC-AUC/AP then macro-average; do not pass margins as multiclass probabilities.",
            "LightGBM_TabNet": "Class-aligned probabilities for OvR curves and macro metrics.",
            "pr_auc": "Report Average Precision by name. Trapezoidal PR-AUC, if added, is a separately labeled integral.",
            "missing_class": "Log unsupported class/metric explicitly as not estimable; do not silently omit a rare class from macro results.",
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
                "Model",
            ],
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
                "model",
            ],
            "random_kfold_as_primary": False,
        },
        "test_isolation": {
            "selection_and_tuning": "Train and development validation only",
            "test_role": "Final locked evaluation after models, hyperparameters and decision rules are fixed",
            "prior_exposure": "TASK-01/02 full descriptive summaries included test; TASK-03 feature-target EDA used 2016–2021 only",
            "validation_role": "Development data; included in TASK-03 EDA, not an untouched confirmatory set",
            "test_artificial_injection": False,
            "test_rebalancing": False,
        },
        "weather_order": "Guard every real input partition before any fit/transform using learned parameters. Future observed values never reach learned preprocessing or generators.",
        "missingness": {
            "types": [
                "NATURAL_MISSING",
                "INVALID_TO_MISSING",
                "TIMESTAMP_MASKED",
                "INJECTED_MISSING",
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
                "After imputation",
            ],
            "stages_status": "Selected 35-feature and later-stage rates PENDING; do not transfer raw 29-feature rate to a changed denominator",
            "task09_recheck": "Recalculate after actual quality and timestamp rules before deciding on artificial missingness",
            "threshold": "If rate >=5%, no extra injection merely to reach the academic threshold",
            "imputation_evaluation": "Retain a separate controlled masking experiment on known-valid pre-start/at-start training/development observations. Keep truth and mask keys in restricted evaluation artifacts, outside all fit inputs.",
            "prohibited_truth": "Future weather and unknown-availability weather never form imputation ground truth",
            "imputed_value_semantics": "Estimated value, not a real historical weather observation",
        },
        "synthetic": {
            "methods": ["SMOTENC", "CTGAN"],
            "fit_scope": "TRAIN or fold-train only",
            "quality": [
                "KS statistic",
                "Wasserstein Distance",
                "Categorical distribution similarity",
                "Correlation difference matrix",
                "Logical validity",
                "TSTR",
                "TRTR",
            ],
            "tstr_trtr": "Fix actual real validation/test rows and learner/preprocessing settings; compare train-synthetic/test-real against train-real/test-real. Test used for final locked comparisons only.",
            "structure_rules": {
                "nominal": "Only documented or training-learned levels; no fractional labels or invented ordinal meaning",
                "boolean": "Only 0/1 or legitimate missing; no fractional flags",
                "coordinates": "Check geographic support, valid latitude/longitude and joint state/location plausibility",
                "cyclical_pairs": "sin^2+cos^2 approximately 1 for valid complete pairs. Prefer regenerate from valid synthetic components, otherwise audit/reject invalid pairs; do not silently accept interpolation inside unit circle.",
                "time_components": "Hour 0–23, weekday 0–6, month 1–12 if used by generation; helpers remain outside model features.",
            },
        },
        "rebalancing": [
            "Original imbalanced training",
            "Class weights where supported",
            "SMOTENC augmentation",
            "CTGAN augmentation",
        ],
        "quality_policy": {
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
                "Statistical outliers",
            ],
            "duplicate_decision": "Finalize in TASK-05; preserve chronology, never redistribute future incident records into historical training",
            "cross_partition": "Identify incident groups and log retention/exclusion decision without moving records backwards in time",
            "outlier_policy": "IQR flag alone is not sufficient for deletion; distinguish physical invalidity from statistical rarity",
            "invalid_values": "Evaluate cell-level missing conversion only for verified invalid values; preserve audit provenance",
            "learned_thresholds": "Train or fold-train only for IQR/distribution-derived cutoffs",
        },
        "team_defense": {
            "student1": "Full oral presentation, data quality/MVI/synthetic/business conclusions",
            "student2": "Live code defense for preprocessing, Perceptron and gradient boosting",
            "student3": "Live code defense for TabNet, masks and comparative diagnostics",
        },
        "winner_assumption": "None. Compare all settings on identical real validation/test partitions.",
    }


def academic_register(previous):
    # Planned methods are design commitments. Only existing measurements pass.
    specs = [
        (
            "R01",
            "Minimum 20,000 instances",
            "250,000 real working rows",
            "7,728,394 raw rows measured; working selection pending",
            "PASS",
            "TASK-01 / TASK-07",
            "Count actual selected real rows",
        ),
        (
            "R02",
            "Minimum 20 model features",
            "29 base plus 6 meaningful cyclical components",
            "35-feature design before train-quality review",
            "PROVISIONAL_PASS",
            "TASK-05 / future preprocessing",
            "Count final usable features excluding target, identifiers and metadata",
        ),
        (
            "R03",
            "At least 30% categorical or preprocessing-required",
            "20/29 raw candidates; 6/6 planned cyclical transforms reported separately",
            "Raw ratio 68.9655%; combined transformation-required design 26/35",
            "PROVISIONAL_PASS",
            "TASK-05 / future preprocessing",
            "Recalculate final feature numerator and denominator",
        ),
        (
            "R04",
            "At least 5% natural or systematically injected missingness",
            "Measure after validity/timestamp guard; decide TASK-09 injection only if needed",
            f"Raw {previous['missing']['raw_missing_percent']:.6f}%; 29 candidates {previous['missing']['candidate_missing_percent']:.6f}%; later stages unmeasured",
            "FAIL",
            "TASK-09",
            "Unique missing cells divided by active feature cells",
        ),
        (
            "R05",
            "Multiclass with at least 3 classes",
            "Retain Severity 1–4",
            "Four classes measured in full data and development EDA sample",
            "PASS",
            "TASK-01 / TASK-07",
            "Verify realized per-partition and per-fold support",
        ),
        (
            "R06",
            "Baseline and advanced MVI comparison",
            "Median/mode vs IterativeImputer; held-out valid-cell experiment",
            "Specification only",
            "PENDING",
            "Future MVI task (number pending)",
            "Reconstruction errors plus downstream validation metrics",
        ),
        (
            "R07",
            "Encoding and scaling",
            "Unknown-safe nominal and Boolean encoding; cyclical components; Standard/Robust scaling",
            "Specification only",
            "PENDING",
            "Future preprocessing task",
            "Training-only fitted pipeline and unknown-category checks",
        ),
        (
            "R08",
            "Two distinct synthetic methods",
            "SMOTENC and CTGAN on training only",
            "Specification only",
            "PENDING",
            "Future synthetic task",
            "Generation logs and method-specific artifacts",
        ),
        (
            "R09",
            "Synthetic fidelity, structure and utility",
            "KS/Wasserstein/categories/correlation/logical checks/TSTR/TRTR",
            "Specification only",
            "PENDING",
            "Future synthetic evaluation",
            "Measured fidelity and controlled locked real evaluation",
        ),
        (
            "R10",
            "Perceptron baseline",
            "Multiclass Perceptron with decision-margin semantics",
            "Specification only",
            "PENDING",
            "Future model task",
            "Actual training and validation logs",
        ),
        (
            "R11",
            "Optimized gradient boosting",
            "LightGBM plus Optuna and temporal CV",
            "Specification only",
            "PENDING",
            "Future model tuning task",
            "Trials, fold-local preprocessing and selected configuration",
        ),
        (
            "R12",
            "TabNet",
            "pytorch-tabnet architecture, mask/step settings and epoch logs",
            "Included by design despite optional wording",
            "PENDING",
            "Future TabNet task",
            "Actual losses, checkpoints, masks and hyperparameters",
        ),
        (
            "R13",
            "Six mandatory diagnostic plot families",
            "Missingness heatmap/dendrogram; real-synthetic distributions; correlation delta; GBDT importance plus TabNet masks; multiclass ROC/PR; normalized confusion grid",
            "EDA plots exist; required fitted-model and synthetic diagnostic families incomplete",
            "PENDING",
            "Future diagnostics task",
            "Verify all six measured plot families",
        ),
        (
            "R14",
            "Macro F1, Weighted F1, ROC-AUC and PR-AUC",
            "Macro F1 primary; class-aligned OvR ROC-AUC and macro AP",
            "Metric specification only",
            "PENDING",
            "Future evaluation task",
            "Metrics from saved real evaluation predictions",
        ),
        (
            "R15",
            "Reproducible repository structure",
            "Isolated environment, pinned dependencies, seed 42 and executable task scripts",
            "TASK-01/02/03 scripts and measured outputs present",
            "PASS",
            "All tasks",
            "Re-run manifest, dependencies and artifact provenance",
        ),
        (
            "R16",
            "Three-person presentation and live code defense",
            "One oral presenter plus two code presenters following template roles",
            "Role design only",
            "PENDING",
            "Final presentation task",
            "Team assignments and code-defense rehearsal",
        ),
    ]
    return pd.DataFrame(
        [
            dict(
                zip(
                    [
                        "requirement_id",
                        "requirement",
                        "planned_method",
                        "current_evidence",
                        "status",
                        "responsible_task",
                        "verification_method",
                    ],
                    row,
                )
            )
            for row in specs
        ]
    )


def plan_tables(policy, protocol):
    weather_rows = [
        {
            "group": group,
            "comparison": comparison,
            "observed_eda_sample_count": count,
            "observed_scope": "DEVELOPMENT_EDA_SAMPLE; TASK-03 n=100000",
            "action": policy["weather_guard"]["rules"][group],
            "features": json.dumps(WEATHER),
            "execution_status": "POLICY_ONLY",
            "natural_missing": "Preserve; newly masked observed cells counted separately",
            "before_fit": "Imputer, encoder, scaler, generator, model",
            "caveat": "Earlier/equal observation timestamp does not verify publication/access time",
        }
        for group, comparison, count in [
            ("BEFORE_START", "Weather_Timestamp < Start_Time", 49007),
            ("AT_START", "Weather_Timestamp = Start_Time", 423),
            ("AFTER_START", "Weather_Timestamp > Start_Time", 49111),
            ("UNKNOWN", "Missing, invalid or incomparable timestamps", 1459),
        ]
    ]
    comparison = []
    for feature_set in ["FEATURE_SET_A", "FEATURE_SET_B"]:
        for model in protocol["models"]:
            comparison.append(
                {
                    "experiment": f"{feature_set} / {model}",
                    "feature_set": feature_set,
                    "model": model,
                    "expected_features": policy["feature_sets"][feature_set][
                        "expected_pre_encoding_count"
                    ],
                    "training_variants": "Original; supported class weights; SMOTENC; CTGAN (non-dummy exploratory arms)",
                    "comparison_rows": "Identical real rows and temporal partitions",
                    "primary_metric": "Macro F1",
                    "selection_scope": "TRAIN temporal CV and development VALIDATION",
                    "test_policy": "Locked final evaluation only",
                    "status": "PLANNED_NOT_EXECUTED",
                }
            )
    risks = [
        (
            "K01",
            "Target and first-report times unverified",
            "HIGH",
            "Retrospective study, document label/availability uncertainty",
            "UNRESOLVED",
        ),
        (
            "K02",
            "Future or unknown weather",
            "HIGH",
            "Guard all nine before learned preprocessing",
            "POLICY_DEFINED_NOT_APPLIED",
        ),
        (
            "K03",
            "Earlier weather may have publication delay",
            "HIGH",
            "No-weather LightGBM control on identical real rows",
            "UNRESOLVED",
        ),
        (
            "K04",
            "Mask pattern may proxy provider/future recording behavior",
            "HIGH",
            "Exclude availability flags; compare No-Weather control and source audits",
            "MONITOR",
        ),
        (
            "K05",
            "Source and time distribution shift",
            "HIGH",
            "Report train/validation TVD 0.411108 and subgroup support; no causal/provider shortcut claim",
            "OBSERVED",
        ),
        (
            "K06",
            "Same incident across temporal partitions",
            "HIGH",
            "TASK-05 group/duplicate audit; preserve chronology",
            "PENDING",
        ),
        (
            "K07",
            "Rare Severity 1 and rare CV-fold support",
            "HIGH",
            "Recheck after quality and sampling; support-aware temporal CV",
            "PENDING",
        ),
        (
            "K08",
            "Validation already explored in TASK-03",
            "MEDIUM",
            "Treat validation as development; reserve test for locked final evaluation",
            "DISCLOSED",
        ),
        (
            "K09",
            "Natural missingness below academic threshold",
            "MEDIUM",
            "Recalculate unique missing cells after actual guard, then TASK-09 decision",
            "OPEN",
        ),
        (
            "K10",
            "Physically suspect values vs statistical outliers",
            "HIGH",
            "Verify invalidity and learn thresholds on training only",
            "PENDING",
        ),
        (
            "K11",
            "Synthetic logical consistency and leakage",
            "HIGH",
            "Fold-train-only generators; Boolean/category/coordinate/cyclical checks",
            "PENDING",
        ),
        (
            "K12",
            "Unverified column descriptions and data license provenance",
            "MEDIUM",
            "Retain INFERRED labels and previous provenance caveats",
            "UNRESOLVED",
        ),
        (
            "K13",
            "Recorded local/UTC convention uncertain",
            "MEDIUM",
            "Use recorded cyclical components and day boundaries; no unverified conversion",
            "DISCLOSED",
        ),
        (
            "K14",
            "Pre-quality populations are not realized sample supports",
            "MEDIUM",
            "TASK-05 feasibility then TASK-07 realized distribution validation",
            "PENDING",
        ),
    ]
    risks = pd.DataFrame(
        [
            dict(
                zip(["risk_id", "risk", "impact", "mitigation", "status"], row)
            )
            for row in risks
        ]
    )
    return weather_rows, comparison, risks


def draw_figures(splits):
    FIG.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12})

    def finish(fig, filename, note):
        fig.text(0.5, -0.04, note, ha="center", fontsize=9)
        fig.savefig(FIG / filename, dpi=300, bbox_inches="tight")
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(13, 4.5), layout="constrained")
    colors = ["#5470a0", "#16898a", "#965f9d"]
    for index, (row, color) in enumerate(zip(splits, colors)):
        start, end = (
            pd.Timestamp(row["start_inclusive"]),
            pd.Timestamp(row["end_exclusive"]),
        )
        ax.barh(
            index, (end - start).days, left=start, height=0.55, color=color
        )
        ax.text(
            start + (end - start) / 2,
            index,
            f"{row['partition']}\nTarget {row['target_real_rows']:,} real rows",
            ha="center",
            va="center",
            color="white",
            fontsize=11,
        )
    import matplotlib.dates as mdates

    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.set(
        yticks=[],
        xlabel="Recorded calendar time",
        title="Accepted Temporal Split Design — Before Quality Review",
    )
    ticks = [pd.Timestamp(splits[0]["start_inclusive"])] + [
        pd.Timestamp(r["end_exclusive"]) for r in splits
    ]
    ax.set_xticks(ticks, [t.strftime("%Y-%m-%d") for t in ticks], fontsize=10)
    finish(
        fig,
        "temporal_split_design.png",
        "Half-open intervals [start, end) | Design only; sampling NOT executed | Test starts 2022-01-01",
    )

    def diagram(filename, title, boxes, note, columns, branch=False):
        rows = 2 if branch else (len(boxes) + columns - 1) // columns
        fig, ax = plt.subplots(figsize=(14, max(4.5, rows * 2.4)))
        ax.set(xlim=(0, columns * 4), ylim=(-0.2, rows * 2.4 + 0.4))
        ax.axis("off")
        for i, (heading, body) in enumerate(boxes):
            x, y = (
                (i % columns) * 4 + 0.15,
                (rows - 1 - i // columns) * 2.4 + 0.15,
            )
            if branch:
                x, y = [(0.15, 1.35), (4.15, 2.55), (4.15, 0.15)][i]
            ax.add_patch(
                FancyBboxPatch(
                    (x, y),
                    3.65,
                    1.8,
                    boxstyle="round,pad=0.08",
                    facecolor="#eff5f6",
                    edgecolor="#16898a",
                )
            )
            ax.text(
                x + 1.82,
                y + 1.42,
                heading,
                ha="center",
                va="center",
                fontweight="bold",
                fontsize=13,
                color="#142b42",
            )
            ax.text(
                x + 1.82,
                y + 0.65,
                body,
                ha="center",
                va="center",
                fontsize=11,
                color="#142b42",
            )
            if not branch and i % columns < columns - 1 and i + 1 < len(boxes):
                ax.add_patch(
                    FancyArrowPatch(
                        (x + 3.7, y + 0.9),
                        (x + 3.95, y + 0.9),
                        arrowstyle="-|>",
                        mutation_scale=16,
                        color="#16898a",
                    )
                )
        if branch:
            for endpoint in [(4.1, 3.45), (4.1, 1.05)]:
                ax.add_patch(
                    FancyArrowPatch(
                        (3.9, 2.25),
                        endpoint,
                        arrowstyle="-|>",
                        mutation_scale=16,
                        color="#16898a",
                    )
                )
        fig.suptitle(title, fontsize=18)
        finish(fig, filename, note)

    diagram(
        "weather_leakage_policy.png",
        "Weather Timestamp Guard — Planned Policy",
        [
            (
                "Compare timestamps",
                "Recorded Start_Time\nand Weather_Timestamp\nMissing/invalid/incomparable = UNKNOWN",
            ),
            (
                "BEFORE_START / AT_START",
                "Keep existing nine weather values\nPreserve natural missingness\nPublication time remains unverified",
            ),
            (
                "AFTER_START / UNKNOWN",
                "Mask all nine weather features\nCount newly missing cells separately\nAudit flags stay outside model inputs",
            ),
        ],
        "Guard precedes every imputer, encoder, scaler, generator and model fit | Policy specified, real data unchanged",
        2,
        branch=True,
    )
    diagram(
        "planned_ml_pipeline.png",
        "Planned Machine Learning Architecture — Not Yet Implemented",
        [
            (
                "Audit and partition",
                "Quality and repeated-incident audit\nAccepted chronological windows\nEqual-probability real sampling",
            ),
            (
                "Deterministic safeguards",
                "Validity decisions and weather guard\nSix recorded-time cyclical features\nMissingness provenance",
            ),
            (
                "Learn on train only",
                "Fold-local imputation and encoding\nScale-sensitive model scaling\nTrain-only SMOTENC / CTGAN",
            ),
            (
                "Develop models",
                "Dummy / Perceptron\nLightGBM + Optuna / TabNet\nTemporal CV and real validation",
            ),
            (
                "Lock and evaluate",
                "Freeze choices before test\nIdentical real test rows across arms\nMacro F1 and multiclass diagnostics",
            ),
            (
                "Interpret and report",
                "Synthetic fidelity and TSTR/TRTR\nGBDT importance and TabNet masks\nNo-Weather control and limitations",
            ),
        ],
        "Boxes read left to right within each row, then continue on the next row | Accepted design only",
        3,
    )


def validate(policy, config, protocol, rows, dictionary):
    checks = []

    def check(name, condition):
        checks.append(
            {"check": name, "status": "PASS" if bool(condition) else "FAIL"}
        )

    base, derived = policy["base_features"], policy["derived_features"]
    a = policy["feature_sets"]["FEATURE_SET_A"]["features"]
    b = policy["feature_sets"]["FEATURE_SET_B"]["features"]
    check(
        "46 unique raw attribute policies",
        len(rows) == len({r["attribute_name"] for r in rows}) == 46,
    )
    check(
        "Dictionary and policies cover identical columns",
        set(dictionary.attribute_name) == {r["attribute_name"] for r in rows},
    )
    check("29 unique base features", len(base) == len(set(base)) == 29)
    check(
        "6 unique derived temporal features",
        len(derived) == len(set(derived)) == 6
        and not set(base) & set(derived),
    )
    check("35-feature primary design", len(a) == len(set(a)) == 35)
    check(
        "26-feature no-weather design",
        len(b) == len(set(b)) == 26 and set(b) == set(a) - set(WEATHER),
    )
    check(
        "All nine weather columns conditional",
        {
            r["attribute_name"]
            for r in rows
            if r["policy"] == "INCLUDE_CONDITIONAL"
        }
        == set(WEATHER),
    )
    check("No prohibited raw inputs", not (set(a) | set(b)) & EXCLUDED_INPUTS)
    check(
        "Severity target only",
        [r["policy"] for r in rows if r["attribute_name"] == "Severity"]
        == ["TARGET"],
    )
    check(
        "Policy input flags match feature lists",
        {r["attribute_name"] for r in rows if r["is_base_model_feature"]}
        == set(base),
    )
    splits = config["accepted_temporal_split"]["partitions"]
    check(
        "Half-open chronological non-overlap",
        all(
            pd.Timestamp(r["start_inclusive"])
            < pd.Timestamp(r["end_exclusive"])
            for r in splits
        )
        and all(
            splits[i]["end_exclusive"] == splits[i + 1]["start_inclusive"]
            for i in range(2)
        ),
    )
    check(
        "Config split keys consistent",
        all(
            config["proposed_split"][r["partition"].title()]
            == [r["start_inclusive"], r["end_exclusive"]]
            for r in splits
        ),
    )
    check(
        "250000 real target rows",
        sum(r["target_real_rows"] for r in splits)
        == config["working_dataset_plan"]["target_real_rows"]
        == 250000,
    )
    check(
        "150000 / 50000 / 50000 rows",
        [r["target_real_rows"] for r in splits] == [150000, 50000, 50000],
    )
    check(
        "Accepted cutoff 2020-05-01",
        splits[0]["end_exclusive"] == "2020-05-01",
    )
    check(
        "Seed and no physical sampling",
        config["random_seed"] == 42
        and config["working_dataset_plan"]["sampling_status"]
        == "NOT_EXECUTED",
    )
    check(
        "Train-only and fold-local fit specified",
        protocol["temporal_cv"]["refit_each_fold"]
        == [
            "imputer",
            "encoder",
            "scaler",
            "feature filters",
            "generator",
            "model",
        ],
    )
    check(
        "Test isolation and no artificial injection",
        protocol["test_isolation"]["test_artificial_injection"] is False
        and not config["accepted_temporal_split"][
            "test_performance_used_for_selection"
        ],
    )
    check(
        "Every feature-set count matches JSON declaration",
        all(
            len(v["features"]) == v["expected_pre_encoding_count"]
            for v in policy["feature_sets"].values()
        ),
    )
    check(
        "Rare infrastructure retained",
        {"Bump", "Roundabout", "Traffic_Calming"}.issubset(base),
    )
    for i, (start, observed, expected) in enumerate(
        [
            ("2020-01-01 12:00", "2020-01-01 11:59", "BEFORE_START"),
            ("2020-01-01 12:00", "2020-01-01 12:00", "AT_START"),
            ("2020-01-01 12:00", "2020-01-01 12:01", "AFTER_START"),
            ("2020-01-01 12:00", None, "UNKNOWN"),
            ("invalid", "2020-01-01 12:00", "UNKNOWN"),
            (None, None, "UNKNOWN"),
            ("2020-01-01 12:00", "2020-01-01 12:00+03:00", "UNKNOWN"),
            ("2020-01-01 12:00+03:00", "2020-01-01 12:00+00:00", "UNKNOWN"),
        ],
        1,
    ):
        actual = weather_group(start, observed)
        check(
            f"Artificial weather decision contract {i}: {expected}",
            actual == expected,
        )
        check(
            f"Guard action contract {i}",
            policy["weather_guard"]["rules"][actual]
            == (
                "KEEP_EXISTING_VALUES"
                if expected in {"BEFORE_START", "AT_START"}
                else "MASK_ALL_NINE_WEATHER_CELLS"
            ),
        )
    return checks


def main():
    spec = importlib.util.spec_from_file_location(
        "task01", ROOT / "src/01_validate_raw_dataset.py"
    )
    task01 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(task01)
    own_names = {
        "academic_constraint_register.csv",
        "final_candidate_feature_policy.csv",
        "derived_feature_specification.csv",
        "data_leakage_register.csv",
        "weather_availability_policy.csv",
        "temporal_split_design.csv",
        "experiment_comparison_plan.csv",
        "project_risk_register.csv",
        "temporal_split_design.png",
        "weather_leakage_policy.png",
        "planned_ml_pipeline.png",
        "TASK_04_REPORT.md",
        "TASK_04_SUMMARY.json",
        "TASK_04_TERMINAL.txt",
    }
    with task01.ResourceMonitor() as monitor:
        old_reports = {
            p: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (ROOT / "reports").rglob("*")
            if p.is_file() and p.name not in own_names
        }
        previous = read_json(TASK / "TASK_01_SUMMARY.json")
        eda = read_json(TASK / "TASK_03_SUMMARY.json")
        for number in [1, 2, 3]:
            (TASK / f"TASK_0{number}_REPORT.md").read_text(encoding="utf-8")
        dictionary = pd.read_csv(TABLE / "attribute_dictionary.csv")
        config_path = ROOT / "configs/project_config.json"
        config = read_json(config_path)
        raw_path = Path(previous["provenance"]["absolute_path"])
        before = raw_path.stat()
        policy, feature_rows, derived_rows = build_features(
            dictionary, previous
        )
        split_rows = split_design(config, previous, eda)
        protocol = experiment_protocol()
        weather_rows, comparisons, risks = plan_tables(policy, protocol)
        checks = validate(policy, config, protocol, feature_rows, dictionary)
        failed = [c for c in checks if c["status"] == "FAIL"]
        if failed:
            json_write(
                TASK / "TASK_04_SUMMARY.json",
                {"status": "FAILED", "validation": checks},
            )
            raise RuntimeError(f"Policy validation failed: {failed}")
        json_write(config_path, config)
        json_write(ROOT / "configs/feature_policy.json", policy)
        json_write(ROOT / "configs/experiment_protocol.json", protocol)
        # Validate the persisted JSON files too.
        assert read_json(ROOT / "configs/feature_policy.json") == policy
        assert read_json(ROOT / "configs/experiment_protocol.json") == protocol
        assert read_json(config_path) == config
        academic = academic_register(previous)
        table_write("academic_constraint_register", academic)
        table_write("final_candidate_feature_policy", feature_rows)
        table_write("derived_feature_specification", derived_rows)
        table_write("weather_availability_policy", weather_rows)
        table_write("temporal_split_design", split_rows)
        table_write("experiment_comparison_plan", comparisons)
        table_write("project_risk_register", risks)
        leakage = []
        for row in feature_rows:
            leakage.append(
                {
                    "attribute_name": row["attribute_name"],
                    "policy": row["policy"],
                    "direct_model_input": row["is_base_model_feature"],
                    "rationale": row["reason"],
                    "risk": "Future observation/access uncertainty and mask-pattern proxy"
                    if row["attribute_name"] in WEATHER
                    else row["reason"],
                    "mitigation": "Timestamp guard before every learned fit; No-Weather control"
                    if row["attribute_name"] in WEATHER
                    else row["policy"],
                    "stage": "DESIGN_ONLY",
                }
            )
        table_write("data_leakage_register", leakage)
        draw_figures(split_rows)
        assert all(
            hashlib.sha256(p.read_bytes()).hexdigest() == h
            for p, h in old_reports.items()
        )
        after = raw_path.stat()
        assert (before.st_size, before.st_mtime_ns) == (
            after.st_size,
            after.st_mtime_ns,
        )
        assert (
            before.st_size
            == previous["validation"]["input_file_stat_after"]["bytes"]
        )
        assert (
            before.st_mtime_ns
            == previous["validation"]["input_file_stat_after"]["mtime_ns"]
        )
        status_counts = academic.status.value_counts().to_dict()
        summary = {
            "task": "TASK-04",
            "status": "COMPLETE_WITH_WARNINGS",
            "raw_attributes": 46,
            "base_candidate_features": 29,
            "derived_temporal_features": 6,
            "primary_features": 35,
            "no_weather_features": 26,
            "conditional_weather_features": 9,
            "excluded_attribute_count": sum(
                r["policy"].startswith("EXCLUDE_") for r in feature_rows
            ),
            "non_direct_model_attribute_count": sum(
                not r["is_base_model_feature"] for r in feature_rows
            ),
            "ratios": policy["ratios"],
            "academic_status_counts": status_counts,
            "accepted_split": config["accepted_temporal_split"],
            "validation": checks,
            "validation_passed": len(checks),
            "validation_failed": 0,
            "persisted_json_consistency": "PASS",
            "previous_report_artifacts_hashes_unchanged": True,
            "raw_integrity_check": "Size and mtime compared to TASK-01 and before/after. SHA-256 NOT recomputed. Raw content not opened.",
            "full_csv_rescanned": False,
            "physical_sampling": False,
            "real_data_cleaning": False,
            "feature_engineering": False,
            "model_training": False,
            "weather_contract_inputs": "8 artificial decision-only cases; not training data",
            "resources": monitor.result(),
            "limitations": [
                "Timestamp publication and first-report/label/revision history unverified",
                "Missingness after quality/guard and final feature availability pending",
                "Train-validation source TVD approximately 0.411108",
                "Feature definitions retain TASK-02 INFERRED status",
            ],
        }
        report(summary, policy, protocol, academic, risks, split_rows)
        json_write(TASK / "TASK_04_SUMMARY.json", summary)
        terminal = terminal_summary(summary, status_counts)
        (TASK / "TASK_04_TERMINAL.txt").write_text(terminal, encoding="utf-8")
        print(terminal)


def report(s, policy, protocol, academic, risks, splits):
    scope = pd.DataFrame(
        [
            (
                "In Scope",
                "Retrospective classification of reported traffic impact, Severity 1–4",
            ),
            (
                "In Scope",
                "Chronological evaluation, guarded-weather and No-Weather comparison",
            ),
            ("Out of Scope", "Accident occurrence prediction"),
            ("Out of Scope", "Fatality prediction"),
            ("Out of Scope", "Injury severity prediction"),
            ("Out of Scope", "Causal inference"),
            ("Out of Scope", "Real-time deployment"),
            ("Out of Scope", "Individual driver risk assessment"),
        ],
        columns=["Scope", "Activity"],
    )
    parts = [
        (
            "Executive Summary",
            "Accepted research design for US Traffic Accident Severity Prediction. 29 base candidates plus six planned cyclical components give 35 pre-encoding inputs. No-Weather contains 26. Policies are specified and validated, before quality review.",
        ),
        ("Project Scope and Constraints", markdown(scope)),
        (
            "Prediction Objective",
            "Multiclass Tabular Classification of the reported traffic impact of an already recorded incident using features assumed available at start. This is a retrospective prediction study. First-report time, label creation time, revision history and real-time access remain unverified. Production readiness and real-time validation cannot be established from these artifacts.",
        ),
        (
            "Academic Requirement Compliance",
            markdown(academic)
            + "\n\nPASS reflects existing evidence. PROVISIONAL_PASS marks design counts awaiting final quality review. FAIL records the currently observed below-5% natural missingness. Planned execution remains PENDING. TabNet is retained because grading and required attention diagnostics reference it.",
        ),
        (
            "Temporal Split Policy",
            markdown(pd.DataFrame(splits))
            + "\n\nTASK-03 score = min(expected train Severity 1 / 200, expected validation Severity 1 / 100), maximized among diagnostic-feasible candidates. Selected score 3.076898. These reference counts are diagnostic, with no statistical sufficiency guarantee. Boundaries use recorded calendar timestamps, with no unverified timezone conversion. Test performance was not used. Train/validation source total variation distance is 0.411108. Population sizes precede quality decisions. Expected class counts are sampling expectations, not observed selections. TASK-05 rechecks feasibility and TASK-07 verifies realized support. Changes require a versioned rationale.",
        ),
        (
            "Feature Governance",
            markdown(
                pd.DataFrame(policy["raw_attribute_policies"])[
                    ["attribute_name", "policy", "reason"]
                ]
            )
            + "\n\nRaw categorical/Boolean ratio 20/29 = 68.9655%. Six of six derived features require cyclical engineering. Within 35 planned inputs, categorical/Boolean alone is 20/35 = 57.1429%, and categorical or engineering-required is 26/35 = 74.2857%. The raw 29 already meet the feature lower bound. These are distinct denominators. Rare infrastructure is retained until train-quality review.",
        ),
        (
            "Temporal Feature Engineering",
            markdown(
                pd.DataFrame(
                    FORMULAS,
                    columns=["Feature", "Formula", "Component", "Domain"],
                )
            )
            + "\n\nFormulas are specifications only. Recorded components are used. Invalid datetime can yield missing derived components. Raw timestamp, year and absolute index are not direct model inputs.",
        ),
        (
            "Data Leakage Prevention",
            "Source and weather timestamps are retained solely for audit. Target, IDs, outcome endpoints/duration proxies and description are blocked as direct inputs. All 46 columns have explicit policies. Metadata and availability flags stay outside learned feature lists. Repeated-event groups across partitions require TASK-05 decisions that preserve chronology.",
        ),
        (
            "Weather Availability Policy",
            markdown(
                pd.read_csv(TABLE / "weather_availability_policy.csv")[
                    [
                        "group",
                        "comparison",
                        "observed_eda_sample_count",
                        "action",
                    ]
                ]
            )
            + "\n\nThese counts come from TASK-03's 100,000-record development EDA sample. The nine weather cells are guarded before imputer, encoder, scaler, generator or model fitting. Natural missing cells remain missing. Only newly suppressed observed cells count as TIMESTAMP_MASKED. Earlier/equal observation timestamps do not verify publication or access time. Mask patterns may proxy provider or future-recording behavior, motivating the No-Weather control.",
        ),
        (
            "Missingness Policy",
            "~~~json\n"
            + json.dumps(protocol["missingness"], indent=2)
            + "\n~~~",
        ),
        (
            "Model and Synthetic Data Protocol",
            "~~~json\n"
            + json.dumps(
                {
                    k: protocol[k]
                    for k in [
                        "models",
                        "primary_metric",
                        "secondary_metrics",
                        "score_semantics",
                        "preprocessing",
                        "temporal_cv",
                        "test_isolation",
                        "synthetic",
                        "rebalancing",
                    ]
                },
                indent=2,
            )
            + "\n~~~\n\nAt minimum, compare both feature sets with LightGBM on the same real rows and locked test partition. No winner is assumed. Validation is development data because TASK-03 EDA included its future calendar span. Validation/test are never oversampled or synthesized.",
        ),
        (
            "Data Quality Policy",
            "~~~json\n"
            + json.dumps(protocol["quality_policy"], indent=2)
            + "\n~~~\n\nKeep statistical rarity distinct from verified physical invalidity. No IQR flag alone authorizes deletion. Cell-level missing conversion is considered only after validity confirmation. IQR/distribution thresholds are learned within train/fold-train. Duplicate/conflicting-label handling is finalized in TASK-05.",
        ),
        (
            "Planned Pipeline",
            "![Planned architecture](../figures/scope/planned_ml_pipeline.png)\n\nThe diagram is planned architecture, not an executed pipeline. All learned transformations, filtering, generator and model steps fit only on train or fold-train. Artificial weather contract inputs validate decisions only.\n\n"
            + markdown(
                pd.DataFrame(
                    [
                        (
                            "Scope and Constraints",
                            "Use the scope table in section 2.",
                        ),
                        (
                            "Prediction Objective",
                            "Use the retrospective objective in section 3.",
                        ),
                        (
                            "Feature Inclusion and Exclusion",
                            "Use section 6 and final_candidate_feature_policy.csv.",
                        ),
                        (
                            "Temporal Split Design",
                            "Use temporal_split_design.png and measured pre-quality support.",
                        ),
                        (
                            "Data Leakage Prevention",
                            "Use the blocked-input register and fold-local protocol.",
                        ),
                        (
                            "Weather Timestamp Guard",
                            "Use weather_leakage_policy.png; publication time remains unverified.",
                        ),
                        (
                            "Dataset Bias and Distribution Shift",
                            "Reuse TASK-03 source_distribution_grid.png and temporal split TVD.",
                        ),
                        (
                            "End-to-End Machine Learning Pipeline",
                            "Use planned_ml_pipeline.png, labeled not yet implemented.",
                        ),
                        (
                            "Academic Requirement Traceability",
                            "Use academic_constraint_register.csv with measured/pending statuses.",
                        ),
                        (
                            "Research Limitations",
                            "Use risk register, unverified publication/label timing and prior test-description exposure.",
                        ),
                    ],
                    columns=["Presentation title", "Material"],
                )
            ),
        ),
        (
            "Risks and Limitations",
            markdown(risks)
            + "\n\nRaw content was not opened; size and mtime match the prior record. SHA-256 was not recomputed. Previous report artifacts were hash-compared and preserved. Eight artificial decision-contract inputs are not real records or synthetic training data. Resource usage refers to this design script.\n\n~~~json\n"
            + json.dumps(s["resources"], indent=2)
            + "\n~~~",
        ),
        (
            "Generated Artifacts",
            "- src/04_scope_constraints_leakage.py\n- configs/feature_policy.json\n- configs/experiment_protocol.json\n- configs/project_config.json (accepted design update)\n- README.md (TASK-04 usage)\n\n"
            + "\n".join(
                "- reports/tables/" + n + ".csv"
                for n in [
                    "academic_constraint_register",
                    "final_candidate_feature_policy",
                    "derived_feature_specification",
                    "data_leakage_register",
                    "weather_availability_policy",
                    "temporal_split_design",
                    "experiment_comparison_plan",
                    "project_risk_register",
                ]
            )
            + "\n\n"
            + "\n".join(
                "- reports/figures/scope/" + n + ".png"
                for n in [
                    "temporal_split_design",
                    "weather_leakage_policy",
                    "planned_ml_pipeline",
                ]
            )
            + "\n\n- reports/tasks/TASK_04_REPORT.md\n- reports/tasks/TASK_04_SUMMARY.json\n- reports/tasks/TASK_04_TERMINAL.txt",
        ),
        (
            "Final Task Status",
            s["status"]
            + "\n\nPolicy and persisted-config consistency checks passed. Execution of cleaning, sampling, transformations and model fitting belongs to subsequent tasks.",
        ),
    ]
    text = "# TASK-04 — Scope, Constraints & Data Leakage Policy\n\n"
    text += "\n\n".join(
        f"## {i}. {name}\n\n{body}" for i, (name, body) in enumerate(parts, 1)
    )
    (TASK / "TASK_04_REPORT.md").write_text(text + "\n", encoding="utf-8")


def terminal_summary(s, counts):
    return "\n".join(
        [
            "=" * 60,
            "TASK-04 — SCOPE, CONSTRAINTS & DATA LEAKAGE",
            "=" * 60,
            "Raw attributes: 46",
            "Documented attribute policies: 46",
            "\nFEATURE POLICY",
            "Base candidate features: 29",
            "Derived temporal features: 6",
            "Primary planned features: 35",
            "No-weather planned features: 26",
            "Conditional weather features: 9",
            f"Excluded attributes: {s['excluded_attribute_count']} EXCLUDE_* decisions; {s['non_direct_model_attribute_count']} raw columns outside direct input",
            "\nTEMPORAL SPLIT DESIGN",
            "Train end exclusive: 2020-05-01",
            "Validation end exclusive: 2022-01-01",
            "Test end exclusive: 2023-04-01",
            "Planned train rows: 150000",
            "Planned validation rows: 50000",
            "Planned test rows: 50000",
            "Total planned rows: 250000",
            "\nLEAKAGE POLICY",
            "Future weather masking: ALL NINE, BEFORE FIT (policy only)",
            "Unknown weather masking: ALL NINE, BEFORE FIT (policy only)",
            "Target excluded: YES",
            "Source excluded: YES (audit metadata only)",
            "Train-only fit: REQUIRED",
            "Test isolation: REQUIRED",
            "\nACADEMIC REQUIREMENTS",
            *[
                f"{name}: {counts.get(name, 0)}"
                for name in ["PASS", "PROVISIONAL_PASS", "FAIL", "PENDING"]
            ],
            "\nVALIDATION",
            "Policy consistency: PASS",
            "Config consistency: PASS",
            f"Validation checks passed: {s['validation_passed']}",
            "Validation checks failed: 0",
            "Full CSV rescanned: NO",
            "Raw data modified: NO",
            "Physical sampling executed: NO",
            "Model training executed: NO",
            "\nRESOURCE USAGE",
            f"Execution time: {s['resources']['execution_seconds']} seconds",
            f"Peak RAM usage: {s['resources']['peak_process_ram_mib']} MiB",
            "\nFINAL STATUS: COMPLETE_WITH_WARNINGS",
            "=" * 60,
            "",
        ]
    )


if __name__ == "__main__":
    main()
