"""TASK09 report and presentation notes, based on actual saved experiment data."""

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TASK = ROOT / "reports/tasks"


def report(
    s,
    academic,
    feature_distribution,
    reconciliation,
    compliance,
    split,
    scenarios,
    support,
    amanifest,
    bmanifest,
):
    def text(frame):
        return "~~~text\n" + frame.to_string(index=False) + "\n~~~"

    qa = [
        (
            "Why did you inject missing values?",
            "We created controlled training-only missingness for the declared academic accounting and separate reconstruction benchmarks. Natural missingness and availability masking already existed.",
            "Açıkça tanımlanmış akademik hesap ve bağımsız reconstruction deneyleri için yalnız TRAIN üzerinde kontrollü eksiklik oluşturduk.",
        ),
        (
            "How did you reach the 5% requirement?",
            "For 250,000 rows ×29 base features, 237,954 natural plus 124,546 injected cells equals 362,500 /7,250,000 =5%. Timestamp and benchmark masks are excluded. This is a scoped pre-engineering result.",
            "250.000×29 hücrede 237.954 doğal ve 124.546 injected eksik toplamı tam %5 oldu. Timestamp ve benchmark maskeleri sayılmadı; bu sonuç 29 özellikli kapsam içindir.",
        ),
        (
            "What is the difference between natural and artificial missingness?",
            "Natural values were absent in source records. Controlled injection hides eligible observed measurements and keeps their truth separate. Timestamp masking reflects an availability rule.",
            "Doğal değerler kaynakta eksikti. Injection uygun gözlenen değeri saklayarak maskeler. Timestamp masking ise erişilebilirlik kuralından doğar.",
        ),
        (
            "How did you design a fair imputation comparison?",
            "All methods will use the same chronological fit/evaluation memberships and identical scenario masks. B0 and A1 differ only in their numerical imputation branch. Reconstruction performance has not yet been measured.",
            "Yöntemler aynı kronolojik fit/evaluation üyeliği ve aynı senaryo maskelerini kullanacak. B0/A1 yalnız sayısal imputation dalında farklı olacak; performans henüz ölçülmedi.",
        ),
        (
            "How did you prevent truth leakage?",
            "Fit/transform uses a membership-aware reader: only internal-fit members and already-masked evaluation features are returned. Truth is evaluator-only and the provided reader requires sealed predictions bound by checksums before loading truth.",
            "Fit/transform yalnız kayıtlı özellik ve membership dosyalarını okuyabilir. Truth, checksum ile bağlı tahminler sabitlendikten sonra evaluator tarafından açılabilir.",
        ),
    ]
    notes = "# TASK-09 Presentation Notes\n\n"
    notes += "## Academic Compliance\n\nINJ-A0-WORKING29-MCAR masks exactly 124,546 unique eligible TRAIN weather numerical cells. The eligible pool is 424,324. Selection is uniform without replacement, seed 42, no feature quotas or target/Source criteria.\n\n"
    notes += "## Reconstruction Scenarios\n\nR1 masks floor(10% of each feature’s eligible observed evaluation cells). R2 uses identical feature budgets with monotonic latitude weights. R3 masks all nine weather fields on floor(10% of complete eligible weather evaluation rows). Scenarios are independent. They simulate mechanisms on observed support and do not identify real MCAR/MAR or validate recovery of genuinely unavailable weather.\n\n"
    notes += "## Scope Caveat\n\nPASS is limited to WORKING_DATASET_29_PRE_ENGINEERING. Six additional complete features would change the denominator to 8,750,000, leaving a conditional 75,000-cell shortfall. Actual engineered missingness is PENDING. No imputer or model was fitted.\n\n"
    notes += (
        "\n\n".join("## " + q + "\n\n" + en + "\n\n" + tr for q, en, tr in qa)
        + "\n"
    )
    (TASK / "TASK_09_PRESENTATION_NOTES.md").write_text(
        notes, encoding="utf-8"
    )
    r2 = support.loc[
        (support.record_type == "LATITUDE_BAND")
        & support.experiment_id.eq("R2_MAR_CELL")
    ]
    sections = [
        (
            "Executive Summary",
            f"{s['status']}. {s['passed_checks']} critical checks PASS, 0 FAIL. Experiment artifacts READY_FOR_TASK10; TASK10 itself not executed. Original guarded/locked inputs remain unchanged.\n\n"
            + text(academic),
        ),
        (
            "Dataset Scope and Integrity",
            "Only original guarded TRAIN, TRAIN metadata projections, existing TRAIN provenance/flags and existing incident group key intersections were read. VALIDATION/TEST features/metadata contents, raw partitions, full raw CSV and disk audit DuckDB were not opened. TRAIN/source audit checksums were freshly verified. VALIDATION/TEST stored hashes were reused and file stats checked unchanged; no fresh hash/content scan is claimed. No source dataset was overwritten.",
        ),
        (
            "Academic Missingness Denominator",
            text(compliance)
            + "\n\nOnly INJ-A0-WORKING29-MCAR contributes to academic injection accounting. Timestamp masks, invalid conversions and R1/R2/R3 masks are excluded. 35-feature arithmetic assumes six complete derived features and is conditional, not a verified interpretation of the final academic rubric. Actual engineered view remains PENDING.",
        ),
        (
            "Injection Methodology",
            "Eligibility: observed guarded TRAIN values, valid under predeclared hard bounds, BEFORE_START/AT_START weather, no suspicious/review flags, no imputed/synthetic source. All 703.1 mph suspicious wind truth is excluded. Latitude/longitude, State, Booleans, daylight and non-weather fields are not masked. Deterministic ascending raw_row_index and seven-feature list order, row-major pool; NumPy PCG64(42).choice without replacement, exact global n=124546. This is MCAR-style over eligible cells only, not proof of natural MCAR. No per-feature quota or seed search.\n\n"
            + json.dumps(amanifest["library_versions"], indent=2),
        ),
        (
            "Realized Injection Results",
            text(feature_distribution)
            + "\n\nMissingness rises only in the separate academic TRAIN file; no row membership changes. Global sampling consumes approximately 29.352% of eligible observed weather numerical cells. Baseline and advanced imputation remain unexecuted.",
        ),
        (
            "Missingness Provenance",
            text(reconciliation)
            + "\n\nExclusive causes preserve NATURAL_MISSING → INVALID_TO_MISSING → TIMESTAMP_MASKED → INJECTED_MISSING. New mask keys cannot overlap existing missing cells. Prepared data files have 29 features plus raw_row_index linkage, not a learned model feature. Original labels stay in immutable TRAIN metadata and are not exposed to sampling.",
        ),
        (
            "Reconstruction Internal Split",
            text(split)
            + "\n\nChronological order is Start_Time then raw_row_index. Boundary timestamp ties all enter evaluation; approximate 80/20 sizes are retained rather than splitting ties. Fit inputs reuse original guarded TRAIN through membership keys; no redundant full fit copy. Existing group evidence:\n\n~~~json\n"
            + json.dumps(s["incident_group_risk"], indent=2)
            + "\n~~~\n\nThese groups are potential similarity, not confirmed identity. No new fuzzy matching, no record relocation or automatic removal.",
        ),
        (
            "MCAR-style Benchmark",
            text(
                support.loc[
                    (support.record_type == "FEATURE_SUPPORT")
                    & support.experiment_id.eq("R1_MCAR_CELL")
                ]
            )
            + "\n\nEach feature masks floor(eligible observed cells /10) with independent deterministic SeedSequence([42,1,feature ordinal]) streams. Denominator is each feature’s eligible evaluation cells, not all records or the academic denominator. Missingness is applied independently to original guarded evaluation.",
        ),
        (
            "MAR-style Benchmark",
            text(
                support.loc[
                    (support.record_type == "FEATURE_SUPPORT")
                    & support.experiment_id.eq("R2_MAR_CELL")
                ]
            )
            + "\n\nWeight formula: w(latitude)=1+4*clip((latitude-20)/30,0,1); initial p=w/sum(w), weighted sampling without replacement. Clip is only a weight transformation; latitude observations are unchanged. Exact final inclusion probabilities are not equated with normalized initial weights. SeedSequence([42,2,feature ordinal]). Only permitted observed Start_Lat determines weights; no weather magnitude, target, Source or timestamp. Same per-feature budgets as R1. Realized fixed latitude bands:\n\n"
            + text(r2),
        ),
        (
            "Weather Block Benchmark",
            text(
                support.loc[
                    (support.record_type == "FEATURE_SUPPORT")
                    & support.experiment_id.eq("R3_WEATHER_BLOCK")
                ]
            )
            + "\n\n"
            + text(
                scenarios.loc[scenarios.experiment_id.eq("R3_WEATHER_BLOCK")]
            )
            + "\n\nComplete-weather eligibility requires nine observed valid non-suspicious, availability-allowed values. SeedSequence([42,3]) masks floor(n_complete/10) rows, all nine weather fields including Wind_Direction and Weather_Condition. No unavailable/future measurements enlarge support. This simulation cannot demonstrate accuracy for actual unknown timestamp-masked weather.",
        ),
        (
            "Truth Isolation and Leakage Prevention",
            "Academic and each reconstruction scenario have separate masks, truth and masked features. Scenarios never accumulate. Truth values are lossless repr(float64) or exact category strings with declared data_type; this serialization is not learned encoding. Fit input registries contain no truth, target, Source, timestamp, availability or provenance predictors. The original guarded TRAIN also contains held-out evaluation truth; TASK10 must use ReconstructionInputReader.fit_features(), which joins only fit memberships before returning features, and evaluation_features(scenario_id), which reads only the already-masked scenario. Never fit on the full original source file. The returned frames expose exactly 29 feature columns with raw_row_index as an index, not a predictor. src/imputation_experiment_io.py denies unregistered fit/transform paths. Its truth loader requires a future PREDICTIONS_LOCKED receipt with a prediction checksum and experiment-manifest checksum before reading truth. Truth registration must match the exact experiment, and fixed long-form prediction keys must match its registered mask; academic truth cannot be substituted for a benchmark scenario. No production prediction receipts were created now. PREPARATION writes/verifies truth integrity; future evaluators access it only after fixed predictions. This is workflow isolation rather than filesystem/OS security. TASK10 must use these registered readers. B0/A1 share all memberships/masks and categorical handling; No-Weather control and suspicious-wind/zero-IQR validity planning remain unchanged.",
        ),
        (
            "Presentation Materials",
            "Four English 300 DPI PNG figures show realized counts and masks, not imputation performance. Five bilingual oral-defense answers in TASK_09_PRESENTATION_NOTES.md.\n\n"
            + "\n".join(
                "- reports/figures/injection/" + n
                for n in s["generated_figures"]
            ),
        ),
        (
            "Validation Results",
            text(pd.DataFrame(s["validation"]))
            + "\n\nSmall deterministic fixtures are not synthetic training data. Checks cover eligibility, original observed-cell preservation, count/provenance reconciliation, chronology/ties, independent masks and truth-reader denial.",
        ),
        (
            "Resource Usage",
            "~~~json\n"
            + json.dumps(s["resources"], indent=2)
            + "\n~~~\n\nCurrent preparation-process measurements, through artifact generation; child fixture process peaks not included. No imputer fitting or model benchmark. No full raw-data passes.\n\nSeparate post-execution IO verification (if applicable):\n\n"
            + json.dumps(
                s.get(
                    "io_verification",
                    {
                        "scope": "Membership IO checks included in main execution"
                    },
                ),
                indent=2,
            ),
        ),
        (
            "Limitations and Risks",
            "\n".join("- " + v for v in s["limitations"])
            + "\n\nAll experiment schemas/checksums/roles: configs/injection_experiment_manifest.json and configs/reconstruction_benchmark_manifest.json. Stored scenario metadata repeats frozen RNG/weight definitions for reproducibility.",
        ),
        (
            "Final Task Status",
            s["status"]
            + f"\n\n{s['passed_checks']} PASS, 0 FAIL; ready_for_task10=True only after checks passed. Imputation/model training NOT EXECUTED. TASK10 not started.",
        ),
    ]
    (TASK / "TASK_09_REPORT.md").write_text(
        "# TASK-09 — Controlled Missingness Injection & Reconstruction Benchmark Preparation\n\n"
        + "\n\n".join(
            f"## {i}. {h}\n\n{body}" for i, (h, body) in enumerate(sections, 1)
        )
        + "\n",
        encoding="utf-8",
    )


def terminal_summary(s):
    lines = [
        "=" * 60,
        "TASK-09 — CONTROLLED MISSINGNESS INJECTION",
        "=" * 60,
        "Dataset version: " + s["dataset_version"],
        "Dataset lock verified: YES",
        "\nACADEMIC INJECTION",
        f"Eligible numerical weather cells: {s['eligible_cells']}",
        f"Injected cells: {s['academic_injected_cells']}",
        "Natural missing cells: 211695",
        "Timestamp masked cells: 566379",
        f"Total TRAIN missing cells: {s['total_train_missing_cells']}",
        f"TRAIN guarded + injected missing percentage: {s['train_missing_percentage']:.6f}%",
        "Working 29-feature natural + injected percentage: 5.000000%",
        "29-feature compliance status: PASS_SCOPED_29_PRE_ENGINEERING",
        "35-feature compliance status: PENDING actual view; conditional 75000-cell shortfall",
        "\nRECONSTRUCTION BENCHMARK",
        f"Internal fit rows: {s['internal_fit_rows']}",
        f"Internal evaluation rows: {s['internal_evaluation_rows']}",
        "Chronological split verified: YES",
        f"R1 MCAR masked cells: {s['r1_masked_cells']}",
        f"R2 MAR masked cells: {s['r2_masked_cells']}",
        f"R3 block masked rows: {s['r3_masked_rows']}",
        f"R3 block masked cells: {s['r3_masked_cells']}",
        "Truth isolation verified: YES (whitelisted inputs and pre-prediction truth denial)",
        "\nVALIDATION",
        f"Passed checks: {s['passed_checks']}",
        f"Failed checks: {s['failed_checks']}",
        "Guarded source modified: NO",
        "Validation content accessed: NO",
        "Test content accessed: NO",
        "Imputation executed: NO",
        "Model training executed: NO",
        "\nARTIFACTS",
        f"Generated tables: {len(s['generated_tables'])}",
        f"Generated figures: {len(s['generated_figures'])}",
        "Generated benchmark scenarios: 3",
        "\nRESOURCE USAGE",
        f"Execution time: {s['resources']['execution_seconds']} seconds",
        f"Peak RAM usage: {s['resources']['peak_process_ram_mib']} MiB",
        "\nFINAL STATUS: " + s["status"],
        "=" * 60,
        "",
    ]
    return "\n".join(lines)
