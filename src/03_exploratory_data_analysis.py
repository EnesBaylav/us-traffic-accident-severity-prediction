"""TASK-03 EDA with a single streaming read and development-only sampling."""

import hashlib
import importlib.util
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT / "reports/tables"
TASK = ROOT / "reports/tasks"
FIG = ROOT / "reports/figures/eda"
SCOPE = "DEVELOPMENT_EDA_SAMPLE"
FULL = "DEVELOPMENT_PERIOD_FULL"
COLORS = ["#5470a0", "#16898a", "#dc9449", "#965f9d"]
GENERATED = []


def load(name):
    return pd.read_csv(TABLE / f"{name}.csv")


def save(name, frame, scope=SCOPE, index=False):
    frame = frame.copy()
    if not index:
        frame["scope"] = (
            frame["measurement_scope"]
            if scope == "MIXED_EXPLICIT_MEASUREMENT_SCOPE"
            else scope
        )
    file = TABLE / f"{name}.csv"
    if name not in GENERATED and file.exists():
        raise FileExistsError(
            f"Existing artifact would be overwritten: {file}"
        )
    frame.to_csv(file, index=index, encoding="utf-8-sig")
    GENERATED.append(name)
    return frame


def aggregate(counter, frame, columns):
    counter.update(frame.groupby(columns, dropna=False).size().to_dict())


def counter_frame(counter, columns):
    rows = []
    for key, count in counter.items():
        key = key if isinstance(key, tuple) else (key,)
        rows.append(dict(zip(columns, key)) | {"count": count})
    return pd.DataFrame(rows).sort_values(columns).reset_index(drop=True)


def stream(config, candidates):
    keys, sample = np.array([]), None
    rng = np.random.default_rng(42)
    counters = {
        name: Counter()
        for name in [
            "monthly",
            "source_monthly",
            "hour",
            "weekday",
            "hour_day",
            "state",
            "state_source",
        ]
    }
    scanned = development = 0
    usecols = list(
        dict.fromkeys(
            candidates
            + ["Start_Time", "Weather_Timestamp", "Source", "Severity"]
        )
    )
    for chunk in pd.read_csv(
        (ROOT / config["dataset_path"]).resolve(),
        usecols=usecols,
        chunksize=100000,
        dtype={"Source": str, "State": str},
        on_bad_lines="error",
    ):
        scanned += len(chunk)
        dates = pd.to_datetime(
            chunk.Start_Time, format="mixed", errors="coerce"
        )
        mask = dates.ge("2016-01-01") & dates.lt("2022-01-01")
        data = chunk.loc[mask].copy()
        if not len(data):
            continue
        dates = dates[mask]
        data["_row_index"] = data.index
        data["_time"] = dates
        temporal = pd.DataFrame(
            {
                "month": dates.dt.strftime("%Y-%m"),
                "Severity": data.Severity,
                "Source": data.Source.fillna("MISSING"),
                "State": data.State.fillna("MISSING"),
                "hour": dates.dt.hour,
                "weekday": dates.dt.dayofweek,
            }
        )
        aggregate(counters["monthly"], temporal, ["month", "Severity"])
        aggregate(
            counters["source_monthly"],
            temporal,
            ["month", "Source", "Severity"],
        )
        aggregate(counters["hour"], temporal, ["hour", "Severity"])
        aggregate(counters["weekday"], temporal, ["weekday", "Severity"])
        aggregate(counters["hour_day"], temporal, ["weekday", "hour"])
        aggregate(counters["state"], temporal, ["State", "Severity"])
        aggregate(counters["state_source"], temporal, ["State", "Source"])
        combined_keys = np.concatenate([keys, rng.random(len(data))])
        combined = (
            pd.concat([sample, data], ignore_index=True)
            if sample is not None
            else data
        )
        k = min(100000, len(combined))
        keep = np.argpartition(combined_keys, k - 1)[:k]
        sample, keys = (
            combined.iloc[keep].reset_index(drop=True),
            combined_keys[keep],
        )
        development += len(data)
        if scanned % 500000 == 0:
            print(
                f"Scanned {scanned:,}; development records {development:,}",
                flush=True,
            )
    return sample, development, scanned, counters


def temporal_tables(counters):
    month = counter_frame(counters["monthly"], ["month", "Severity"])
    month["percentage_within_month"] = (
        month["count"] / month.groupby("month")["count"].transform("sum") * 100
    )
    save("monthly_severity_distribution", month, FULL)
    source = counter_frame(
        counters["source_monthly"], ["month", "Source", "Severity"]
    )
    source["percentage_within_source_month"] = (
        source["count"]
        / source.groupby(["month", "Source"])["count"].transform("sum")
        * 100
    )
    save("monthly_source_severity_distribution", source, FULL)
    for name, key in [
        ("hourly_distribution", "hour"),
        ("weekday_distribution", "weekday"),
    ]:
        save(name, counter_frame(counters[key], [key, "Severity"]), FULL)
    for name, key, columns in [
        ("eda_hour_day_distribution", "hour_day", ["weekday", "hour"]),
        ("state_severity_distribution", "state", ["State", "Severity"]),
        ("eda_state_source_distribution", "state_source", ["State", "Source"]),
    ]:
        frame = counter_frame(counters[key], columns)
        frame["percentage_within_" + columns[0]] = (
            frame["count"]
            / frame.groupby(columns[0])["count"].transform("sum")
            * 100
        )
        save(name, frame, FULL)
    monthly = (
        month.assign(month_of_year=month.month.str[-2:].astype(int))
        .groupby("month_of_year")["count"]
        .sum()
        .reset_index()
    )
    save("eda_month_of_year_distribution", monthly, FULL)
    weekday = counter_frame(counters["weekday"], ["weekday", "Severity"])
    weekday["day_type"] = np.where(weekday.weekday >= 5, "Weekend", "Weekday")
    save(
        "eda_weekend_distribution",
        weekday.groupby(["day_type", "Severity"])["count"].sum().reset_index(),
        FULL,
    )
    return month, source


def candidates(month, source):
    rows, classes = [], []
    fixed_test = load("temporal_sampling_feasibility")
    expected_test = float(
        fixed_test.loc[
            (fixed_test.plan == "A_CURRENT")
            & (fixed_test.split == "Test")
            & (fixed_test.severity == 1),
            "expected_sample_class_count",
        ].iloc[0]
    )
    for cutoff in pd.date_range("2020-01-01", "2020-12-01", freq="MS"):
        boundary = cutoff.strftime("%Y-%m")
        record = {
            "boundary": str(cutoff.date()),
            "expected_test_severity_1": expected_test,
        }
        proportions = []
        for split, mask, size, start, end in [
            (
                "Train",
                month.month < boundary,
                150000,
                pd.Timestamp("2016-01-01"),
                cutoff,
            ),
            (
                "Validation",
                month.month >= boundary,
                50000,
                cutoff,
                pd.Timestamp("2022-01-01"),
            ),
        ]:
            counts = month.loc[mask].groupby("Severity")["count"].sum()
            population = int(counts.sum())
            record[split.lower() + "_population"] = population
            record[split.lower() + "_duration_days"] = (end - start).days
            smask = (
                source.month < boundary
                if split == "Train"
                else source.month >= boundary
            )
            sources = source.loc[smask].groupby("Source")["count"].sum()
            proportions.append(sources / sources.sum())
            record[split.lower() + "_source_proportions"] = json.dumps(
                (sources / sources.sum()).to_dict()
            )
            for cls in [1, 2, 3, 4]:
                count = int(counts.get(cls, 0))
                p = count / population
                pzero = (
                    float(
                        np.exp(
                            np.log1p(
                                -count / (population - np.arange(size))
                            ).sum()
                        )
                    )
                    if population - count >= size
                    else 0.0
                )
                classes.append(
                    {
                        "boundary": str(cutoff.date()),
                        "split": split,
                        "Severity": cls,
                        "population": population,
                        "population_class_count": count,
                        "planned_sample_size": size,
                        "expected_count": size * p,
                        "expected_std": math.sqrt(
                            size
                            * p
                            * (1 - p)
                            * (population - size)
                            / (population - 1)
                        ),
                        "probability_zero": pzero,
                        "result_kind": "EXPECTED_WITHOUT_REPLACEMENT",
                    }
                )
                if cls == 1:
                    record[split.lower() + "_expected_severity_1"] = size * p
        joined = pd.concat(proportions, axis=1).fillna(0)
        record["source_total_variation_distance"] = float(
            abs(joined.iloc[:, 0] - joined.iloc[:, 1]).sum() / 2
        )
        record["diagnostic_reference_met"] = (
            record["train_expected_severity_1"] >= 200
            and record["validation_expected_severity_1"] >= 100
        )
        record["diagnostic_balance_score"] = min(
            record["train_expected_severity_1"] / 200,
            record["validation_expected_severity_1"] / 100,
        )
        rows.append(record)
    frame = pd.DataFrame(rows).sort_values(
        ["diagnostic_reference_met", "diagnostic_balance_score"],
        ascending=False,
    )
    frame["rank"] = np.arange(1, len(frame) + 1)
    save("temporal_split_candidates", frame, FULL)
    save("temporal_split_candidate_class_counts", pd.DataFrame(classes), FULL)
    return frame


def distribution(frame, columns):
    records = []
    for col in columns:
        values = pd.to_numeric(frame[col], errors="coerce")
        row = values.describe().to_dict()
        row.update(
            attribute=col,
            skewness=values.skew(),
            kurtosis=values.kurt(),
            zero_percentage=values.eq(0).mean() * 100,
            missing_percentage=values.isna().mean() * 100,
            scope=SCOPE,
            rows=len(frame),
        )
        records.append(row)
    return pd.DataFrame(records)


def associations(frame, cols, numeric, weather):
    rows, conditional, numeric_by_class = [], [], []
    for col in cols:
        data = frame.loc[frame._weather_safe] if col in weather else frame
        observed = data[[col, "Severity"]].dropna()
        if col in numeric:
            means = observed.groupby("Severity")[col].agg(["size", "mean"])
            grand = observed[col].mean()
            total = ((observed[col] - grand) ** 2).sum()
            effect = (
                float(
                    (means["size"] * (means["mean"] - grand) ** 2).sum()
                    / total
                )
                if total > 0
                else np.nan
            )
            method = "eta_squared"
            for cls, group in observed.groupby("Severity"):
                numeric_by_class.append(
                    {
                        "attribute": col,
                        "Severity": cls,
                        "n": len(group),
                        "mean": group[col].mean(),
                        "median": group[col].median(),
                        "analysis_condition": "TIMESTAMP_BEFORE_OR_AT"
                        if col in weather
                        else "ALL_SAMPLE",
                    }
                )
        else:
            counts = pd.crosstab(observed[col], observed.Severity)
            expected = (
                np.outer(counts.sum(axis=1), counts.sum(axis=0))
                / counts.to_numpy().sum()
                if len(counts)
                else np.empty((0, 0))
            )
            denom = min(counts.shape) - 1
            effect = (
                math.sqrt(
                    float(
                        ((counts.to_numpy() - expected) ** 2 / expected).sum()
                    )
                    / (len(observed) * denom)
                )
                if denom > 0
                else np.nan
            )
            method = "cramers_v_uncorrected"
            for value in counts.index:
                for cls in counts.columns:
                    conditional.append(
                        {
                            "attribute": col,
                            "value": str(value),
                            "Severity": cls,
                            "count": int(counts.loc[value, cls]),
                            "percentage_within_value": counts.loc[value, cls]
                            / counts.loc[value].sum()
                            * 100,
                            "analysis_condition": "TIMESTAMP_BEFORE_OR_AT"
                            if col in weather
                            else "ALL_SAMPLE",
                        }
                    )
        rows.append(
            {
                "attribute": col,
                "metric": method,
                "value": effect,
                "n_complete": len(observed),
                "smallest_class_n": int(
                    observed.groupby("Severity").size().min()
                )
                if len(observed)
                else 0,
                "analysis_condition": "TIMESTAMP_BEFORE_OR_AT"
                if col in weather
                else "ALL_SAMPLE",
                "interpretation": "Association only; metrics have different meanings; uncorrected V may favor many categories",
            }
        )
    save("feature_target_associations", pd.DataFrame(rows))
    save("eda_conditional_class_proportions", pd.DataFrame(conditional))
    save("eda_numerical_by_severity", pd.DataFrame(numeric_by_class))
    return pd.DataFrame(rows), pd.DataFrame(conditional)


def analysis(sample, numeric, cats, bools, weather, previous):
    times = pd.to_datetime(
        sample.Weather_Timestamp, format="mixed", errors="coerce"
    )
    delta = (times - sample._time).dt.total_seconds() / 60
    sample["_weather_group"] = np.select(
        [delta.lt(0), delta.eq(0), delta.gt(0)],
        ["BEFORE_START", "AT_START", "AFTER_START"],
        default="UNKNOWN",
    )
    sample["_weather_safe"] = sample._weather_group.isin(
        ["BEFORE_START", "AT_START"]
    )
    safe = sample.loc[sample._weather_safe]
    availability = (
        sample._weather_group.value_counts()
        .rename_axis("group")
        .reset_index(name="count")
    )
    availability["percentage"] = availability["count"] / len(sample) * 100
    save("weather_availability_eda", availability)
    raw = distribution(sample, numeric)
    save("numerical_distribution_summary", raw)
    safe_dist = distribution(safe, [c for c in numeric if c in weather])
    safe_dist["condition"] = "TIMESTAMP_BEFORE_OR_AT; PUBLICATION_UNVERIFIED"
    save("eda_weather_conditional_distribution", safe_dist)
    catrows, boolrows = [], []
    for col in cats:
        counts = sample[col].value_counts(dropna=False)
        for value, count in counts.items():
            catrows.append(
                {
                    "attribute": col,
                    "value": str(value),
                    "count": count,
                    "percentage": count / len(sample) * 100,
                    "observed_cardinality": sample[col].nunique(),
                    "missing_count": int(sample[col].isna().sum()),
                    "rare_definition": "nonmissing category with <100 observations (<0.1% of 100000)",
                    "rare_category": bool(pd.notna(value) and count < 100),
                }
            )
    save("categorical_distribution_summary", pd.DataFrame(catrows))
    for col in bools + ["Turning_Loop"]:
        boolrows.append(
            {
                "attribute": col,
                "true_count": int(sample[col].eq(True).sum()),
                "false_count": int(sample[col].eq(False).sum()),
                "missing_count": int(sample[col].isna().sum()),
                "true_percentage": sample[col].eq(True).mean() * 100,
                "sample_unique_nonmissing": sample[col].nunique(),
            }
        )
    save("boolean_distribution_summary", pd.DataFrame(boolrows))
    for name, frame in [
        ("pearson_correlation", sample[numeric].corr("pearson")),
        ("spearman_correlation", sample[numeric].corr("spearman")),
        (
            "correlation_pairwise_counts",
            sample[numeric].notna().astype(int).T
            @ sample[numeric].notna().astype(int),
        ),
        ("eda_boolean_correlation", sample[bools].astype(float).corr()),
        ("eda_weather_safe_pearson", safe[numeric].corr()),
        ("eda_weather_safe_spearman", safe[numeric].corr("spearman")),
        (
            "eda_weather_safe_pairwise_counts",
            safe[numeric].notna().astype(int).T
            @ safe[numeric].notna().astype(int),
        ),
    ]:
        assert np.allclose(frame, frame.T, equal_nan=True)
        save(name, frame, index=True)
    effects, conditional = associations(
        sample, numeric + cats + bools, numeric, weather
    )
    source = (
        pd.crosstab(sample.Source, sample.Severity)
        .stack()
        .rename("count")
        .reset_index()
    )
    source["percentage_within_source"] = (
        source["count"]
        / source.groupby("Source")["count"].transform("sum")
        * 100
    )
    save("source_severity_eda", source)
    return raw, availability, delta, effects, conditional


def main():
    spec = importlib.util.spec_from_file_location(
        "task01", ROOT / "src/01_validate_raw_dataset.py"
    )
    task01 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(task01)
    with task01.ResourceMonitor() as monitor:
        old_files = [p for p in (ROOT / "reports").rglob("*") if p.is_file()]
        hashes = {
            p: hashlib.sha256(p.read_bytes()).hexdigest() for p in old_files
        }
        previous = json.loads(
            (TASK / "TASK_01_SUMMARY.json").read_text(encoding="utf-8")
        )
        task02 = json.loads(
            (TASK / "TASK_02_SUMMARY.json").read_text(encoding="utf-8")
        )
        (TASK / "TASK_01_REPORT.md").read_text(encoding="utf-8")
        (TASK / "TASK_02_REPORT.md").read_text(encoding="utf-8")
        config = json.loads((ROOT / "configs/project_config.json").read_text())
        schema = load("dataset_schema").set_index("column")
        dictionary = load("attribute_dictionary").set_index("attribute_name")
        candidates_list = previous["missing"]["candidate_features"]
        numeric = [
            c
            for c in candidates_list
            if schema.loc[c, "logical_type"] == "numerical"
        ]
        cats = [
            c
            for c in candidates_list
            if schema.loc[c, "logical_type"] == "categorical"
        ]
        bools = [
            c
            for c in candidates_list
            if schema.loc[c, "logical_type"] == "boolean"
        ]
        weather = [
            c
            for c in candidates_list
            if dictionary.loc[c, "feature_group"] == "Weather"
        ]
        path = (ROOT / config["dataset_path"]).resolve()
        before = path.stat()
        assert (
            before.st_size
            == previous["validation"]["input_file_stat_after"]["bytes"]
        )
        assert (
            before.st_mtime_ns
            == previous["validation"]["input_file_stat_after"]["mtime_ns"]
        )
        sample, population, scanned, counters = stream(
            config, candidates_list + ["Turning_Loop"]
        )
        assert scanned == previous["shape"][0]
        expected_dev = int(
            load("yearly_distribution").query("year <= 2021")["count"].sum()
        )
        assert population == expected_dev
        assert len(sample) <= 100000 and sample._row_index.is_unique
        assert (
            sample._time.ge("2016-01-01").all()
            and sample._time.lt("2022-01-01").all()
        )
        actual = sample.Severity.value_counts().sort_index()
        sample_rows = []
        fullclasses = load("severity_distribution").set_index("Severity")
        devclasses = (
            counter_frame(counters["monthly"], ["month", "Severity"])
            .groupby("Severity")["count"]
            .sum()
        )
        for cls in [1, 2, 3, 4]:
            sample_rows.append(
                {
                    "Severity": cls,
                    "count": int(actual.get(cls, 0)),
                    "percentage": actual.get(cls, 0) / len(sample) * 100,
                    "development_population_count": int(devclasses[cls]),
                    "development_population_percentage": devclasses[cls]
                    / population
                    * 100,
                    "full_dataset_percentage_existing": fullclasses.loc[
                        cls, "percent"
                    ],
                    "sample_minus_development_pp": actual.get(cls, 0)
                    / len(sample)
                    * 100
                    - devclasses[cls] / population * 100,
                    "sample_minus_full_pp": actual.get(cls, 0)
                    / len(sample)
                    * 100
                    - fullclasses.loc[cls, "percent"],
                    "sample_size": len(sample),
                    "sampling_method": "seed42 uniform random priorities without replacement",
                    "development_population": population,
                }
            )
        save("eda_sample_summary", pd.DataFrame(sample_rows))
        imbalance = []
        for label, counts in [
            ("FULL_DATASET_EXISTING", fullclasses["count"]),
            ("DEVELOPMENT_PERIOD_FULL", devclasses),
            ("DEVELOPMENT_EDA_SAMPLE", actual),
        ]:
            for cls, count in counts.items():
                imbalance.append(
                    {
                        "Severity": cls,
                        "count": int(count),
                        "percentage": count / counts.sum() * 100,
                        "ratio_to_largest_class": count / counts.max(),
                        "majority_class": int(counts.idxmax()),
                        "minority_class": int(counts.idxmin()),
                        "imbalance_ratio": counts.max() / counts.min(),
                        "majority_baseline_accuracy": counts.max()
                        / counts.sum(),
                        "measurement_scope": label,
                    }
                )
        save(
            "class_imbalance_summary",
            pd.DataFrame(imbalance),
            "MIXED_EXPLICIT_MEASUREMENT_SCOPE",
        )
        month, source = temporal_tables(counters)
        assert (
            month["count"].sum() == population
            and source["count"].sum() == population
        )
        plans = candidates(month, source)
        raw, availability, delta, effects, conditional = analysis(
            sample, numeric, cats, bools, weather, previous
        )
        from eda_figures import generate

        FIG.mkdir(parents=True, exist_ok=True)
        figures = generate(
            sample,
            numeric,
            cats,
            bools,
            weather,
            month,
            source,
            raw,
            availability,
            delta,
            effects,
            conditional,
            population,
        )
        after = path.stat()
        assert (before.st_size, before.st_mtime_ns) == (
            after.st_size,
            after.st_mtime_ns,
        )
        assert all(
            hashlib.sha256(p.read_bytes()).hexdigest() == value
            for p, value in hashes.items()
        )
        assert all((TABLE / (name + ".csv")).is_file() for name in GENERATED)
        assert all((FIG / name).is_file() for name in figures)
        best = plans.iloc[0]
        resources = monitor.result()
        summary = {
            "task": "TASK-03",
            "status": "COMPLETE_WITH_WARNINGS",
            "raw_rows": scanned,
            "development_rows": population,
            "sample_rows": len(sample),
            "seed": 42,
            "sample_index_sha256": hashlib.sha256(
                np.sort(sample._row_index.to_numpy()).tobytes()
            ).hexdigest(),
            "sampling_method": "Uniform random priorities without replacement; 2016–2021 only",
            "correlations": "Pairwise complete observations; raw and timestamp-conditioned matrices separate",
            "weather_target_policy": "AFTER_START and UNKNOWN excluded from every weather-target association",
            "recommended_boundary": best.to_dict(),
            "top_three": plans.head(3).to_dict("records"),
            "full_dataset_imbalance": imbalance[0]["imbalance_ratio"],
            "full_baseline": imbalance[0]["majority_baseline_accuracy"],
            "generated_tables": GENERATED,
            "generated_figures": figures,
            "resources": resources,
            "validation": {
                "checks": "PASS",
                "sample_unique_indices": True,
                "development_only": True,
                "previous_artifacts_sha256_unchanged": True,
                "raw_check": "size and mtime before/after; SHA-256 NOT recomputed",
                "final_sampling": False,
                "model_training": False,
                "test_optimization": False,
            },
        }
        report(summary, raw, effects, availability, task02)
        (TASK / "TASK_03_SUMMARY.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2, default=str),
            encoding="utf-8",
        )
        lines = [
            "=" * 60,
            "TASK-03 — EXPLORATORY DATA ANALYSIS",
            "=" * 60,
            f"Raw dataset rows: {scanned}",
            f"Development population rows: {population}",
            f"EDA sample rows: {len(sample)}",
            "EDA sampling method: uniform priorities without replacement",
            "Random seed: 42",
            "\nCLASS IMBALANCE",
            "Majority class: 2",
            "Minority class: 1",
            f"Imbalance ratio: {summary['full_dataset_imbalance']:.4f}",
            f"Majority baseline accuracy: {summary['full_baseline']:.6f}",
            "\nTEMPORAL SPLIT ANALYSIS",
            f"Evaluated candidate boundaries: {len(plans)}",
            f"Recommended boundary: {best.boundary} (provisional)",
            f"Expected train Severity 1: {best.train_expected_severity_1:.2f}",
            f"Expected validation Severity 1: {best.validation_expected_severity_1:.2f}",
            f"Expected test Severity 1: {best.expected_test_severity_1:.2f}",
            f"Alternative boundaries: {plans.head(3).boundary.tolist()}",
            "Temporal split finalized: NO",
            "\nDATA ANALYSIS",
            f"Numerical features analyzed: {len(numeric)}",
            f"Categorical features analyzed: {len(cats)}",
            f"Boolean features analyzed: {len(bools)} plus Turning_Loop audit",
            f"Highest missingness feature: {raw.sort_values('missing_percentage').iloc[-1].attribute}",
            "Zero variance findings: see boolean_distribution_summary and TASK-02; sample variance distinguished",
            "Strongest feature associations: "
            + str(
                effects.sort_values("value", ascending=False)
                .head(5)[["attribute", "metric", "value"]]
                .to_dict("records")
            ),
            "Weather availability findings: "
            + str(availability[["group", "count"]].to_dict("records")),
            "Source distribution shift findings: source/month/class table generated; provider association requires review",
            "\nARTIFACTS",
            f"Generated tables: {len(GENERATED)}",
            f"Generated figures: {len(figures)}",
            "\nVALIDATION",
            "Raw data modified: NO",
            "Final sampling executed: NO",
            "Model training executed: NO",
            "Test used for optimization: NO",
            "Validation checks: PASS",
            "\nRESOURCE USAGE",
            f"Execution time: {resources['execution_seconds']} seconds",
            f"Peak RAM usage: {resources['peak_process_ram_mib']} MiB",
            "\nFINAL STATUS: COMPLETE_WITH_WARNINGS",
            "=" * 60,
        ]
        terminal = "\n".join(lines) + "\n"
        (TASK / "TASK_03_TERMINAL.txt").write_text(terminal, encoding="utf-8")
        print(terminal)


def report(s, raw, effects, availability, task02):
    def table(frame):
        return "~~~text\n" + frame.to_string(index=False) + "\n~~~"

    source_month = load("monthly_source_severity_distribution")
    source_counts = (
        source_month.groupby(["Source", "Severity"])["count"]
        .sum()
        .unstack(fill_value=0)
    )
    source_shares = source_counts.div(source_counts.sum(axis=1), axis=0) * 100
    source_year = (
        source_month.assign(year=source_month.month.str[:4])
        .groupby(["year", "Source"])["count"]
        .sum()
        .unstack(fill_value=0)
    )
    source_year_shares = source_year.div(source_year.sum(axis=1), axis=0) * 100

    sections = [
        (
            "Executive Summary",
            f"{s['development_rows']:,} geliştirme kaydından {s['sample_rows']:,} gerçek kayıt seçildi. 2020 içindeki 12 ay başlangıcı karşılaştırıldı.",
        ),
        (
            "EDA Methodology and Sampling",
            "Tek CSV geçişi, 100.000 satırlık parçalar ve seed 42 ile eşit olasılıklı rastgele öncelik örneklemesi kullanıldı. Örneklem 2016–2021 dönemiyle sınırlıdır. Bu geçici EDA örneği RAM’de tutuldu. Tüm tablolarda kapsam belirtildi. Matrislerin kapsamı DEVELOPMENT_EDA_SAMPLE, sütun/indeksleri özellik adıdır.",
        ),
        (
            "Target Distribution and Class Imbalance",
            f"Tam veri tanıtım sayımları TASK-01’den alındı. En büyük sınıf 2, en küçük sınıf 1. Oran {s['full_dataset_imbalance']:.3f}, çoğunluk doğruluk tabanı %{s['full_baseline'] * 100:.3f}. Örneklem ve geliştirme payları eda_sample_summary.csv içinde ayrı karşılaştırıldı. Severity trafik etki düzeyidir.",
        ),
        (
            "Temporal Distribution",
            "Aylık, kaynak-ay-sınıf, saat, hafta günü, ay ve hafta sonu sayımları geliştirme döneminin tamamına aittir. Zaman damgalarının yerel saat/UTC anlamı doğrulanmadı. Saat dilimi dönüşümü uygulanmadı. Sağlayıcı kapsamı dönemler arasında değişebilir.",
        ),
        (
            "Temporal Split Candidate Evaluation",
            table(pd.DataFrame(s["top_three"]))
            + "\n\nSıralama yalnız geliştirme dağılımında min(beklenen train Severity 1 / 200, beklenen validation Severity 1 / 100) ölçütünü en yükseğe çıkarır. 200/100 tanısal referanslardır, yeterlilik garantisi değildir. Tarihler öneridir. Test Severity 1 beklentisi TASK-02 sabit planından alındı. A/B planları TASK-02’den yeniden kullanıldı.\n\n"
            + table(
                pd.DataFrame(task02["rare_class_expected_counts"])[
                    ["plan", "split", "expected_sample_class_count"]
                ]
            ),
        ),
        (
            "Numerical Feature Distribution",
            table(raw)
            + "\n\nMerkezi görünümler %1–%99 eksen aralığını gösterir, tam aralıklar ayrı çizilir. Sayısal gözlemler değiştirilmedi. IQR eşikleri hesaplanmadı. TASK-02’nin tam veri uçları (207 °F, 58,63 inHg, 1087 mph vb.) inceleme gerektirir. Distance yalnız mevcut veri tanıtımında kaldı.",
        ),
        (
            "Categorical and Boolean Analysis",
            "Kategori frekansları, kardinaliteler, eksikler ve <100 gözlemli nadir kategoriler örneklemden hesaplandı. Bu nadirlik tanımı yalnız EDA içindir. Turning_Loop tam veride sabittir. Roundabout, Bump ve Traffic_Calming tam veri seyrekliği TASK-02’den bilinir. Örneklemde tek değerli olmak tam veri sabitliği anlamına gelmez.",
        ),
        (
            "Weather Availability Analysis",
            table(availability)
            + "\n\nZaman farkı hava zamanı eksi kaza başlangıcıdır. Hava-hedef ilişkileri yalnız BEFORE_START ve AT_START gözlemlerini kullanır. Ölçüm öncesinde olsa bile yayın ve erişim zamanı doğrulanmış değildir. Nihai politika daha sonraki görevde belirlenecek.",
        ),
        (
            "Feature Correlation Analysis",
            "Pearson, Spearman ve pairwise geçerli gözlem sayıları aday sayısal sütunlar için üretildi. Boolean korelasyon ayrı tutuldu. Zaman koşullu sayısal korelasyonlar ve sayımları ayrı dosyalardadır. Eksikler çift bazında dışarıda bırakıldı, doldurulmadı.",
        ),
        (
            "Feature-Target Relationships",
            table(
                effects.sort_values(
                    ["metric", "value"], ascending=[True, False]
                )
            )
            + "\n\nEta-squared sayısal değişkende sınıf grupları arasındaki varyans payıdır. Cramér’s V kategorik/ikili ilişki ölçüsüdür ve düzeltilmemiştir. Yüksek kardinalite ve seyrek hücreler V’yi etkileyebilir. Bu iki metriğin büyüklüklerini doğrudan yarıştırmayın. İlişkiler nedensellik veya model önemi değildir. Her satırda tamamlanmış gözlem sayısı ve en küçük sınıf sayısı raporlandı.",
        ),
        (
            "Geographical Distribution",
            "Eyalet-sınıf ve eyalet-kaynak dağılımları geliştirme evreni üzerinden toplandı. Konum hexbin görünümü geliştirme örnekleminden gelir. Kayıt kapsamı, nüfus ve trafik hacmi paydaları bulunmadığından kayıt sayıları gerçek kaza riski olarak yorumlanamaz.",
        ),
        (
            "Source Distribution Shift",
            "Kaynak-ay-sınıf dağılımı tam geliştirme dönemi için üretildi. Kaynak içi Severity yüzdeleri ayrıca örneklemde hesaplandı. Sağlayıcılar arasındaki farklılık nedensel açıklama oluşturmaz. TASK-02’de 2023 için Severity 1 ve 3 kaydı bulunmadığı görülmüştü. Bu mevcut uyarı dışında test döneminde yeni ayrıntılı ilişki analizi yapılmadı.\n\nGeliştirme evreninde kaynak içi sınıf payları (%)\n\n"
            + table(source_shares.reset_index())
            + "\n\nYıl içindeki sağlayıcı payları (%)\n\n"
            + table(source_year_shares.reset_index()),
        ),
        (
            "Key Findings",
            f"Önerilen aday {s['recommended_boundary']['boundary']}. Beklenen train/validation Severity 1 sayıları {s['recommended_boundary']['train_expected_severity_1']:.2f} / {s['recommended_boundary']['validation_expected_severity_1']:.2f}. Aylık kapsam, kaynak değişimi ve hava erişilebilirliği birlikte gözden geçirilmelidir.",
        ),
        (
            "Presentation Materials",
            "\n".join(
                "- reports/figures/eda/" + p for p in s["generated_figures"]
            )
            + "\n\nDataset Examples ve describe için önceki görevlerin gerçek örnekleri ve terminal çıktıları referans alınır.",
        ),
        (
            "Computational Resource Usage",
            "~~~json\n" + json.dumps(s["resources"], indent=2) + "\n~~~",
        ),
        (
            "Limitations and Risks",
            "Ham dosya bütünlüğü boyut ve mtime ile denetlendi. SHA-256 tekrar hesaplanmadı. Önceki reports artefact’larının hashleri karşılaştırıldı. Çalışma gözlemseldir. Nadir sınıf ve seyrek kategori ilişkileri kararsız olabilir. EDA örnekleminin kapsamı her grafikte yer alır. Nihai veri seti, encoder/scaler/imputer ve modeller bu görevin çıktısı değildir.",
        ),
        ("Final Task Status", s["status"]),
    ]
    (TASK / "TASK_03_REPORT.md").write_text(
        "# TASK-03 — Exploratory Data Analysis\n\n"
        + "\n\n".join(
            f"## {i}. {h}\n\n{body}" for i, (h, body) in enumerate(sections, 1)
        )
        + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
