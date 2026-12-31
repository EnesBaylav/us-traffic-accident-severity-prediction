"""TASK08 narrative and oral-defense notes from measured tables and plans."""

import json
from pathlib import Path

import pandas as pd

from imputation_plans import DOC, MECHANISMS

ROOT = Path(__file__).resolve().parents[1]
TASK = ROOT / "reports/tasks"


def report(
    s,
    features,
    rows,
    causes,
    patterns,
    mechanisms,
    shift,
    feasibility,
    injection,
    imputation_plan,
    injection_plan,
):
    def text(frame):
        return "~~~text\n" + frame.to_string(index=False) + "\n~~~"

    t = features.loc[features.partition.eq("TRAIN")]
    key_features = features.loc[
        features.feature.isin(["Precipitation(in)", "Wind_Chill(F)"])
    ]
    minimum = injection.loc[
        (injection.scope == "WORKING_DATASET_29")
        & injection.target_fraction.isin(["0.05", "0.055", "0.10"])
    ]
    natural = s["train_natural_missing_cells"] / (150000 * 29) * 100
    train_rate = s["train_guarded_missing_cells"] / (150000 * 29) * 100
    validation_rate = (
        s["validation_guarded_missing_cells"] / (50000 * 29) * 100
    )
    slides = [
        (
            "Missing Value Analysis",
            f"TRAIN has {s['train_natural_missing_cells']:,} natural missing cells ({natural:.4f}%) and {s['train_timestamp_masked_cells']:,} timestamp-masked cells. Guarded missingness is {train_rate:.4f}%. All denominators use 29 base features.",
        ),
        (
            "Missingness Heatmap",
            "Natural and guarded indicator matrices use the same seed-42 sample of 2,000 TRAIN rows. Correlations and all statistics use the full 150,000 TRAIN rows. Constant indicators have N/A correlation, not zero.",
        ),
        (
            "Missingness Dendrogram",
            "Natural and guarded views are clustered separately using average linkage and sqrt(2*(1-phi)) distance. All-observed/all-missing constant indicators are excluded and explicitly listed. Clustering describes patterns, not causality.",
        ),
        (
            "Natural vs. Systematic Missingness",
            "Timestamp availability masking is a deterministic rule. It is distinct from natural missingness and controlled experimental injection. Causes are exclusive at each row/feature cell; row-level combinations can include both causes.",
        ),
        (
            "Missingness Patterns",
            "Weather block missingness is prominent after the guard. Complete, natural-only, timestamp-only and mixed-cause rows are counted separately; incomplete records are retained.",
        ),
        (
            "Train/Validation Missingness Shift",
            f"Guarded missingness is {train_rate:.4f}% in TRAIN and {validation_rate:.4f}% in VALIDATION. Feature-level natural and guarded shifts are reported separately; fit preprocessing on TRAIN only.",
        ),
        (
            "Imputation Strategy",
            "MVI-B0 uses numeric medians and categorical modes. MVI-A1 changes only the numerical branch to iterative imputation, keeping categorical/Boolean handling fixed. No-Weather remains a control. Neither method is assumed to win.",
        ),
        (
            "Controlled Missingness Experiment Design",
            f"For a whole-working 29-feature natural+injected target of 5%, {injection_plan['primary_29_minimum_injection_cells']:,} additional eligible TRAIN cells are needed. Validation/test remain unchanged. Academic compliance and reconstruction benchmarking have separate denominators and purposes.",
        ),
        (
            "Imputation: What We Learned",
            "Current findings concern missingness structure, temporal shift, block availability and reconstruction eligibility only. No imputation performance exists yet. Complete this slide with measured method comparisons after TASK10.",
        ),
    ]
    questions = [
        (
            "How much missing data do you have?",
            f"Using 29 features, natural TRAIN missingness is {natural:.4f}%. After availability guarding it is {train_rate:.4f}%; VALIDATION is {validation_rate:.4f}%. These are different quantities.",
            f"29 özellikte TRAIN doğal eksikliği %{natural:.4f}. Zaman kuralı sonrası %{train_rate:.4f}, VALIDATION %{validation_rate:.4f}. Nedenleri ve paydaları ayrı raporladık.",
        ),
        (
            "Why did you not delete incomplete records?",
            "Deletion would remove many weather-block records and could alter period/source representation. We preserve rows and compare imputation with a No-Weather control.",
            "Hava bloğu eksikliği çok sayıda kaydı etkiliyor. Silme dönem ve kaynak temsilini değiştirebilir. Satırları koruyup imputation ve No-Weather kontrolünü karşılaştıracağız.",
        ),
        (
            "Why is simple mean or median imputation insufficient?",
            "A single center can ignore multivariate relationships and intensify dominant values. It remains a necessary baseline; its inferiority has not been demonstrated here.",
            "Tek merkez değeri değişkenler arası ilişkileri yansıtmayabilir ve baskın değerleri yoğunlaştırabilir. Ancak baseline gereklidir; burada daha kötü olduğu gösterilmedi.",
        ),
        (
            "Why do you need advanced imputation?",
            "We will test whether conditional numerical relationships improve reconstruction and downstream results. Extra complexity is justified only if measured benefits support it.",
            "Sayısal ilişkilerin yeniden oluşturmayı ve sonraki sınıflandırmayı iyileştirip iyileştirmediğini test edeceğiz. İleri yöntemin üstünlüğünü varsaymıyoruz.",
        ),
        (
            "How will you measure imputation accuracy?",
            "Use shared eligible held-out masks and separate evaluation-only truth. Compare feature-wise MAE/RMSE, declared-scale normalized errors, time and RAM; classification is a separate evaluation.",
            "Aynı uygun hücre maskeleri ve ayrı değerlendirme gerçekleriyle özellik bazlı MAE/RMSE, açıklanmış ölçekli hata, süre ve RAM karşılaştırılacak. Sınıflandırma başarısı ayrı değerlendirilecek.",
        ),
        (
            "How did you prevent data leakage during imputation?",
            "Fit on TRAIN/fold-train only. Exclude target, Source, timestamps and audit flags from predictors. Block future/unknown weather; keep truth outside fit/transform inputs and TEST untouched.",
            "Fit yalnız TRAIN/fold-train üzerinde yapılacak. Hedef, Source, timestamp ve audit alanları predictor olmayacak. Future/unknown hava ve gerçek değerler girdilere sızmayacak; TEST korunacak.",
        ),
    ]
    notes = "# TASK-08 Presentation Notes\n\n" + "\n\n".join(
        "## " + title + "\n\n" + body for title, body in slides
    )
    notes += "\n\n## Oral Defense — English and Turkish\n\n" + "\n\n".join(
        "**" + q + "**\n\n" + en + "\n\n" + tr for q, en, tr in questions
    )
    notes += "\n\nNo imputation, artificial masking, model fitting or claimed reconstruction scores were produced in TASK08.\n"
    (TASK / "TASK_08_PRESENTATION_NOTES.md").write_text(
        notes, encoding="utf-8"
    )
    sections = [
        (
            "Executive Summary",
            f"{s['status']}. {s['passed_checks']} checks PASS, 0 FAIL. Prepared TRAIN and VALIDATION only. No injection or imputation. Highest guarded missingness feature: {t.sort_values('guarded_missing_percentage', ascending=False).iloc[0].feature}.\n\n"
            + text(key_features),
        ),
        (
            "Dataset Scope and Integrity",
            "WORKING_DATASET_V1 remains LOCKED. GUARDed source manifest and every prepared checksum were verified. No raw CSV, disk DuckDB, raw partition content or TEST content was opened. Metadata paths come from configs/guarded_dataset_manifest.json. Only TRAIN metadata (including target) is loaded for diagnostic grouping; VALIDATION targets are not loaded. Existing datasets/policies remain unchanged.",
        ),
        (
            "Feature-Level Missingness",
            text(features)
            + "\n\nDiagnostic bands: NONE=0; LOW=(0,5); MODERATE=[5,20); HIGH=[20,50); VERY_HIGH=[50,80); EXTREME>=80 percent. These are reporting labels, not deletion/method-selection criteria. 35 engineered feature missingness remains PENDING.",
        ),
        (
            "Row-Level Missingness",
            text(rows)
            + "\n\n"
            + text(causes)
            + "\n\nCell causes are exclusive. Cause-specific affected row totals can overlap, so ROW_CAUSE_GROUP records give disjoint combinations. No row is removed.",
        ),
        (
            "Missingness Patterns and Correlations",
            text(patterns.groupby("view").head(8))
            + "\n\nPairwise counts use int64, avoiding Boolean/uint8 count overflow. Joint percentages use all 150,000 TRAIN rows. Natural and guarded indicator Pearson/phi correlations are separate; constant indicators are undefined and remain N/A. Dendrograms exclude constant indicators, use sqrt(2*(1-phi)) Euclidean chord distance and average linkage. Guarded correlations partly reflect the mask rule, not natural collection mechanisms. Exact specifications and visual sample membership are in data/interim/missingness_analysis/.",
        ),
        (
            "Missingness Mechanism Assessment",
            text(mechanisms)
            + f"\n\nMechanism assessment is observational. MAR and MNAR cannot be established or separated conclusively from these observed values alone. [Methodological discussion]({MECHANISMS}).",
        ),
        (
            "Temporal and Source Associations",
            "Group tables contain TRAIN-only Source, year, month-of-year, State, weather availability and Severity associations with natural/guarded missingness. Feature-wise denominator is group row count; ALL_29 denominator is group rows ×29. Groups n<100 receive a diagnostic flag. Cramér’s V is descriptive, with expected sparse-cell warnings in group_associations.json. Top natural context associations:\n\n"
            + text(pd.DataFrame(s["top_natural_group_associations"]))
            + "\n\nTASK03 source/temporal shift is reused through TASK04 source TVD and TASK06 source marginals (prior_shift_evidence.json); no population data was reopened. Group differences cannot justify adding prohibited Source/time/target fields as imputer predictors.",
        ),
        (
            "Train/Validation Missingness Shift",
            text(shift)
            + "\n\nDifferences are VALIDATION minus TRAIN percentage points. Distribution shift motivates train/fold-train-only fitting. Never fit a single imputer over combined TRAIN/VALIDATION/TEST. Largest natural shift: "
            + json.dumps(s["largest_natural_shift"])
            + "\n\nLargest guarded shift: "
            + json.dumps(s["largest_guarded_shift"]),
        ),
        (
            "Imputation Feasibility",
            text(feasibility)
            + "\n\nB0: numerical median, nominal mode, Boolean mode only when missing. A1: numerical iterative regression, same categorical/Boolean strategy. Numeric-only primary predictor branch uses the approved nine numerical features; State one-hot and road-Boolean auxiliaries are optional later ablations, not an operation here. Severity, Source, IDs, timestamps, availability and missingness causes are excluded. No observed value is changed; suspicious wind 703.1 mph remains a regression/scaling risk and is excluded from benchmark truth.",
        ),
        (
            "Academic Missingness Compliance",
            "User-reported rubric phrase: minimum 5% natural or systematically injected missingness / total NaNs. Explicit primary planning denominator: 250,000 ×29 =7,250,000 cells. Stored whole-working natural count is 237,954 (3.282124%). TRAIN-only natural rate is 4.866552%; guarded rates above 5% do not automatically establish compliance. Existing eligible academic count includes natural plus controlled injected cells (injected=0), not timestamp masks or invalid conversion. TEST natural counts are reused from TASK06 only.\n\n"
            + text(minimum)
            + "\n\nFor 35 features, actual rate PENDING; conditional arithmetic assumes six extra features are fully observed. It is not an actual engineered dataset result.",
        ),
        (
            "Controlled Injection Design",
            text(injection)
            + "\n\n"
            + injection_plan["recommended_plan"]
            + "\n\nEach count uses max(0,ceil(target×denominator)-natural/injected count). Mask only observed, valid, non-suspicious and availability-permitted TRAIN cells in a new later experimental view. The preferred weather-numerical pool and larger numerical pool are both reported. Adding 5,805 TRAIN cells meets TRAIN-29 5% only; it does not meet the whole-working criterion. Academic compliance and reconstruction benchmark masks are distinct designs. No experimental mask keys or truth artifacts exist yet.",
        ),
        (
            "Imputation Reconstruction Benchmark Plan",
            "Chronological 80/20 internal TRAIN fit/evaluation design; no VAL/TEST fit. Planned MCAR-style uniform and MAR-style permitted-observed-variable scenarios; optional block/MNAR sensitivity only. Use identical masks for B0/A1. Exclude natural missing, invalid, suspicious, future/unknown, already-imputed cells from truth. Keep evaluation truth outside all fit/transform tables. Feature-wise MAE/RMSE and declared fold-fit-scale normalization, optional categorical accuracy, fit/transform time and peak RAM are planned. Reconstruction and downstream classification measure different outcomes; TASK10 must evaluate both under controlled settings. No reconstruction results exist.",
        ),
        (
            "Computational Considerations",
            "150,000×9 float64 entries occupy 10.8 MB decimal for one dense numerical array; actual imputer peak RAM/runtime are NOT_MEASURED. CPU-based full TRAIN fitting is a candidate, not a measured guarantee. Future deterministic 20k/50k fit pilots, max_iter 5/10/20 and batched transform 10k/25k are proposed. All pilot parameters and API/library versions must be pinned at TASK10. Numeric-only predictors avoid nominal codes; more auxiliary columns increase regression cost. The baseline comparison must distinguish method effects from fit-subsample differences. "
            + f"[IterativeImputer parameter reference]({DOC}).",
        ),
        (
            "Presentation Materials",
            "English slide notes and six bilingual oral-defense answers: TASK_08_PRESENTATION_NOTES.md. “Imputation: What We Learned” contains missingness findings only; performance completion is deferred until TASK10.\n\n"
            + "\n".join(
                "- reports/figures/missingness/" + f
                for f in s["generated_figures"]
            ),
        ),
        (
            "Validation Results",
            text(pd.DataFrame(s["validation"]))
            + "\n\nFour deterministic fixtures cover reconstruction, exclusivity, integer count safety, constant correlations and exact injection arithmetic. These are not synthetic training data.",
        ),
        (
            "Resource Usage",
            "~~~json\n"
            + json.dumps(s["resources"], indent=2)
            + "\n~~~\n\nThese are current missingness-analysis process measurements, not imputer fit/transform benchmarks. No full raw source passes.",
        ),
        (
            "Limitations and Risks",
            "\n".join("- " + v for v in s["limitations"])
            + "\n\nNew plans clarify academic accounting requested in TASK08 without rewriting historical experiment_protocol.json. Prediction and causal missingness assumptions remain separate. Generated 15 tables, 10 figures, two plan configs, reports/notes and audit JSON files are analysis/design artifacts only.",
        ),
        (
            "Final Task Status",
            s["status"]
            + f"\n\n{s['passed_checks']} PASS, 0 FAIL. No row/feature removal, no artificial injection, imputation, scaling, encoding, synthesis or model training. TASK09 not started.",
        ),
    ]
    (TASK / "TASK_08_REPORT.md").write_text(
        "# TASK-08 — Missing Value Analysis & Imputation Experiment Design\n\n"
        + "\n\n".join(
            f"## {i}. {h}\n\n{b}" for i, (h, b) in enumerate(sections, 1)
        )
        + "\n",
        encoding="utf-8",
    )


def terminal_summary(s, features, rows, patterns, injection):
    train = features.loc[features.partition.eq("TRAIN")]
    highest = train.sort_values(
        "guarded_missing_percentage", ascending=False
    ).iloc[0]
    row = rows.loc[rows.partition.eq("TRAIN")].iloc[0]
    p = patterns.loc[patterns.view.eq("GUARDED")].iloc[0]
    plan = injection.loc[injection.scope.eq("WORKING_DATASET_29")].set_index(
        "target_fraction"
    )
    lines = [
        "=" * 60,
        "TASK-08 — MISSING VALUE ANALYSIS",
        "=" * 60,
        "Dataset version: " + s["dataset_version"],
        "Dataset lock verified: YES",
        "Train rows: 150000",
        "Validation rows: 50000",
        "Candidate features: 29",
        "\nMISSINGNESS",
        f"Train natural missing cells: {s['train_natural_missing_cells']}",
        f"Train timestamp-masked cells: {s['train_timestamp_masked_cells']}",
        f"Train total missing cells: {s['train_guarded_missing_cells']}",
        f"Train guarded missing percentage: {100 * s['train_guarded_missing_cells'] / (150000 * 29):.6f}%",
        f"Validation guarded missing percentage: {100 * s['validation_guarded_missing_cells'] / (50000 * 29):.6f}%",
        f"Development guarded missing percentage: {100 * (s['train_guarded_missing_cells'] + s['validation_guarded_missing_cells']) / (200000 * 29):.6f}%",
        f"Highest missingness feature: {highest.feature} ({highest.guarded_missing_percentage:.6f}%)",
        "Features above 50% missingness: "
        + str(
            train.loc[
                train.guarded_missing_percentage.gt(50), "feature"
            ].tolist()
        ),
        "Features above 80% missingness: "
        + str(
            train.loc[
                train.guarded_missing_percentage.gt(80), "feature"
            ].tolist()
        ),
        "Completely missing features: "
        + str(train.loc[train.observed_cells.eq(0), "feature"].tolist()),
        "\nMISSINGNESS PATTERNS",
        f"Complete train rows: {row.complete_rows}",
        f"Incomplete train rows: {row.rows_with_at_least_one_missing}",
        f"Train rows with all weather features missing: {row.all_nine_weather_missing_rows}",
        f"Most frequent missingness pattern (guarded): {p.pattern}; {p.row_count} rows",
        "Strongest natural missingness context associations: "
        + str(
            [
                (v["group_variable"], v["feature"], round(v["cramers_v"], 4))
                for v in s["top_natural_group_associations"][:3]
            ]
        ),
        "Largest train-validation natural shift: "
        + s["largest_natural_shift"]["feature"]
        + f" ({s['largest_natural_shift']['natural_difference_percentage_points']:.4f} pp)",
        "\nACADEMIC COMPLIANCE",
        "Natural missingness status: FAIL 5% threshold under current 29-feature whole-working denominator",
        "Guarded missingness status: Above 5%; does NOT automatically establish natural/injected compliance",
        f"Required injection cells for 5%: {plan.loc['0.05', 'required_additional_cells']} (WORKING 250000 x29; TRAIN-only masking)",
        f"Required injection cells for 5.5%: {plan.loc['0.055', 'required_additional_cells']}",
        f"Injection feasibility: {bool(plan.loc['0.05', 'feasible_train_only_numerical'])}; eligible TRAIN numerical cells {s['eligible_train_counts']['numerical_9']}",
        "Recommended injection plan: Minimum only after TASK09 denominator review; no injection performed now",
        "\nIMPUTATION PLAN",
        "Baseline method: MVI-B0 numerical median; categorical/Boolean mode",
        "Advanced method: MVI-A1 numeric iterative imputation; same categorical method",
        "Reconstruction benchmark: Shared eligible MCAR/MAR-style masks, isolated truth; internal TRAIN holdout",
        "Imputation executed: NO",
        "\nARTIFACTS",
        f"Generated tables: {len(s['generated_tables'])}",
        f"Generated figures: {len(s['generated_figures'])}",
        "Mandatory missingness heatmap: Natural and Guarded matrices + correlation heatmaps",
        "Missingness dendrogram: Natural and Guarded, average linkage",
        "\nVALIDATION",
        f"Passed checks: {s['passed_checks']}",
        f"Failed checks: {s['failed_checks']}",
        "Raw CSV accessed: NO",
        "Full DuckDB accessed: NO",
        "Test content accessed: NO",
        "Data injection executed: NO",
        "Model training executed: NO",
        "\nRESOURCE USAGE",
        f"Execution time: {s['resources']['execution_seconds']} seconds",
        f"Peak RAM usage: {s['resources']['peak_process_ram_mib']} MiB",
        "\nFINAL STATUS: " + s["status"],
        "=" * 60,
        "",
    ]
    return "\n".join(lines)
