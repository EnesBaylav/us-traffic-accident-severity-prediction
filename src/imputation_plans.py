"""Plans only. This module contains no imputer or real-data mask generation."""

from deterministic_preparation import NUMERICAL

DOC = "https://scikit-learn.org/stable/modules/generated/sklearn.impute.IterativeImputer.html"
MECHANISMS = "https://academic.oup.com/ije/article/48/4/1294/5382162"


def build_plans(injection, eligible_counts):
    primary = injection.loc[
        (injection.scope == "WORKING_DATASET_29")
        & (injection.target_fraction == "0.05")
    ].iloc[0]
    imputation = dict(
        version="TASK08_IMPUTATION_PLAN_V1",
        status="PLANNED_NOT_EXECUTED",
        random_seed=42,
        source_dataset="GUARDED_DEVELOPMENT_V1 derived from WORKING_DATASET_V1",
        experiments={
            "MVI-B0": dict(
                numerical="TRAIN/fold-train median",
                categorical="TRAIN/fold-train mode with deterministic tie policy",
                boolean="Mode only if missing",
            ),
            "MVI-A1": dict(
                numerical="IterativeImputer / MICE-style chained regression",
                categorical="Identical mode policy as MVI-B0",
                boolean="Identical mode policy as MVI-B0, only if missing",
            ),
        },
        fair_comparison="Same rows, observed inputs, benchmark masks/truth and categorical rules. No claim advanced will outperform baseline.",
        primary_numerical_predictors=NUMERICAL,
        primary_predictor_design="Nine approved numerical features only; do not represent nominal categories as ordinal continuous values",
        auxiliary_predictor_assessment={
            "coordinates": "Observed TRAIN coordinates permitted; State/geography joint plausibility remains a constraint",
            "State": "Approved nominal feature. Optional secondary ablation may use fold-train one-hot State predictors after TASK11 encoding design; not ordinal codes",
            "road_booleans": "Approved; optional predictors only after explicit type handling, held fixed between comparable runs",
            "weather": "Only remaining guarded observed weather. Entire missing weather blocks reduce available information; estimates are not historical truth",
        },
        forbidden_predictors=[
            "Severity",
            "ID",
            "Source",
            "raw_row_index",
            "Start_Time",
            "Weather_Timestamp",
            "Weather_Availability_Group",
            "missingness cause metadata",
            "availability flags",
            "benchmark truth",
        ],
        learned_fit_scope="TRAIN/fold-train only. VALIDATION transform only. TEST untouched until final locked evaluation.",
        no_weather_control="Preserve TASK04 No-Weather design: 20 base features now, six temporal components later, 26 total planned",
        risk_register=[
            "Precipitation and Visibility IQR=0: median may intensify dominant-value concentration.",
            "703.1 mph observed suspicious TRAIN wind remains unchanged; exclude from reconstruction truth. It may influence regressions and scalers; predeclare sensitivity assessment without automatic deletion.",
            "High weather block missingness can cause predictor extrapolation and imputation uncertainty.",
            "State and latitude/longitude joint consistency cannot be guaranteed by independent numeric bounds.",
        ],
        physical_validity_plan="TASK10/11: use documented hard bounds for imputed outputs and audit violations. No observed value clipping. Strict positive pressure needs an explicitly declared positive imputed-output bound. Unverified operational thresholds remain suspicious only.",
        scaling_plan="TASK11: fit on train/fold-train. For zero IQR scale evaluate explicit standard-deviation/identity fallback; log zero-scale behavior. No scaler fit here.",
        reconstruction_benchmark=dict(
            status="DESIGN_ONLY_NO_MASKS_OR_TRUTH_FILES_CREATED",
            primary_split="Chronological held-out tail within TRAIN; initial 80% fit, final 20% temporary reconstruction evaluation. Timestamp used for split only, never predictor.",
            scenarios={
                "MCAR_STYLE": "Uniform random masking of eligible observed cells at predeclared 5/10/20% benchmark rates; seed 42; these rates refer to eligible benchmark cells, not academic denominator.",
                "MAR_STYLE": "Mask probability depends only on permitted always-observed State and/or coordinates. Fit any group boundaries on fold-train, declare rates before comparisons; never use target, Source or availability flags.",
                "BLOCK_SENSITIVITY": "Optional later diagnostic masks simultaneous observed weather numericals in previously eligible pre-start/at-start rows; no future/unknown weather truth.",
                "MNAR_STYLE": "Optional research sensitivity only; cannot establish actual MNAR from observations.",
            },
            eligible_truth="Observed, valid, non-suspicious and timestamp-allowed original measurements; exclude natural, invalid, timestamp-masked, already imputed and pending-review cells.",
            truth_isolation="Future evaluation-only truth and mask-key artifacts separate from fit/transform inputs, model feature tables and generators. Evaluator joins truth only after predictions are fixed.",
            planned_artifacts={
                "mask_keys": "data/evaluation/imputation/<scenario>/mask_keys.parquet [NOT_CREATED]",
                "truth": "data/evaluation/imputation/<scenario>/truth.parquet [NOT_CREATED]",
            },
            metrics=[
                "Feature-wise MAE",
                "Feature-wise RMSE",
                "Feature-wise normalized MAE/RMSE",
                "Categorical accuracy if evaluated",
                "Fit seconds",
                "Transform seconds",
                "Peak process RAM",
            ],
            normalization="Scale from eligible observed fold-fit data only: IQR if positive; else sample std if positive; else 1 original unit with CONSTANT_SCALE_FALLBACK flag. No truth/validation-derived scale; no pooled cross-unit raw MAE.",
            interpretation="Reconstruction estimates ability to recover known available measurements, not unknown historical weather or downstream classification performance.",
            downstream_plan="TASK10 controlled comparison on fixed real development rows; keep masking, preprocessing and learner settings comparable. No TEST-based selection.",
        ),
        computational_plan=dict(
            status="PROPOSED_UNMEASURED",
            hardware="i7-1255U, 40 GB RAM, Windows CPU",
            full_train="150000 x 9 numerical values = 10.8 MB decimal dense float64 matrix; this is not peak RAM or runtime measurement.",
            fit_pilots=[20000, 50000],
            fit_subsample="Future deterministic seed-42 TRAIN-only sample; no target quota. No pilot indices created now.",
            max_iter_candidates=[5, 10, 20],
            tol_candidate=0.001,
            n_nearest_features_candidates=[None, 5],
            initial_strategy_candidate="median",
            sample_posterior_candidate=False,
            imputation_order_candidate="ascending",
            batch_transform_candidates=[10000, 25000],
            fit_runtime_seconds="NOT_MEASURED",
            transform_runtime_seconds="NOT_MEASURED",
            peak_imputer_ram="NOT_MEASURED",
            version_policy="Do not install/fit sklearn in TASK08. Pin and validate the actual version/API at TASK10; current reference docs are not an installed-version claim.",
            risks="Repeated regressions scale with rows, predictors and iterations. Numeric feature count is small, but convergence and CPU cost need pilot evidence. Batch transform cannot make fitting inherently incremental.",
        ),
        citations=[
            dict(
                title="scikit-learn IterativeImputer API",
                url=DOC,
                access_date="2026-12-13",
            ),
            dict(
                title="Missing-data assumptions and observed-data limitations",
                url=MECHANISMS,
                access_date="2026-12-13",
            ),
        ],
    )
    injection_plan = dict(
        version="TASK08_MISSINGNESS_INJECTION_PLAN_V1",
        status="PLANNED_NOT_APPLIED",
        objectives=[
            "ACADEMIC_MISSINGNESS_COMPLIANCE",
            "IMPUTATION_RECONSTRUCTION_BENCHMARK",
        ],
        objectives_are_separate=True,
        academic_denominator="Primary explicit planning denominator: 250000 real rows x 29 base model candidates = 7250000 cells. Teacher acceptance of final active-feature denominator remains to be confirmed in rubric interpretation, not assumed.",
        existing_eligible_missing="NATURAL_MISSING + previously controlled INJECTED_MISSING (currently zero). Exclude TIMESTAMP_MASKED and INVALID_TO_MISSING from this academic accounting.",
        target_fraction_candidates=["0.05", "0.055", "0.10"],
        formula="max(0, ceil(target_fraction * denominator) - eligible_existing_missing_cells)",
        change_scope="Only a new derived TRAIN experimental view may be masked later. Original TRAIN, VALIDATION, TEST and prepared files stay immutable.",
        preferred_cell_pool="Observed non-suspicious guarded TRAIN numerical weather cells; do not concentrate solely in an already-extreme feature. Check per-feature observed support and predeclare allocation.",
        fallback_pool="Other approved observed valid TRAIN numerical cells only if the declared design requires it; never metadata, target, natural/invalid/blocked/suspicious cells.",
        eligible_train_counts=eligible_counts,
        primary_29_minimum_injection_cells=int(
            primary.required_additional_cells
        ),
        recommended_plan="Do not apply injection in TASK08. TASK09 should resolve final 29/35 denominator and academic interpretation; if 29-feature whole-working natural+injected criterion is used, prefer the minimum 5% plan with TRAIN-only masking. 5.5% is an optional margin, not a requirement; 10% imposes unnecessary information loss absent another scientific purpose.",
        engineered_35="PENDING actual feature creation. Conditional estimates assume all six additional cyclical features are complete; they are not realized missingness rates.",
        future_seed=42,
        sampling_rule="No real-data experimental mask or truth artifact generated here. Reuse identical reconstruction masks across B0/A1 later.",
        test_policy="Only stored TASK06 aggregate natural missing counts used; no TEST content read, analysis or injection.",
        guarded_rate_is_not_academic_natural_plus_injected_rate=True,
        policy_clarification="TASK08 user request supersedes the historical shortcut that guarded missingness above 5% alone obviates natural/injected academic accounting. Existing protocol files remain historical and unchanged.",
        all_scenarios=injection.to_dict("records"),
    )
    return imputation, injection_plan
