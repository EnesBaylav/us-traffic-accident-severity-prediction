"""TASK-02: dictionary and variable analysis from validated TASK-01 artifacts."""

import importlib.util
import json
import math
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT / "reports/tables"
FIG = ROOT / "reports/figures"
TASK = ROOT / "reports/tasks"
OFFICIAL = "https://www.kaggle.com/datasets/sobhanmoosavi/us-accidents"
# Column semantics are editorial inferences when primary field documentation
# cannot be read. Local evidence verifies values and types, not descriptions.
DEFINITIONS = {
    "ID": ("Record identifier", "Kayıt kimliği", "Identifier", "code"),
    "Source": (
        "Traffic data provider label",
        "Trafik verisi sağlayıcı etiketi",
        "Source Metadata",
        "category",
    ),
    "Severity": (
        "Reported traffic impact level (1–4)",
        "Bildirilen trafik etki düzeyi (1–4)",
        "Target",
        "ordinal label",
    ),
    "Start_Time": (
        "Recorded accident start time",
        "Kaydedilen kaza başlangıç zamanı",
        "Temporal",
        "local timestamp",
    ),
    "End_Time": (
        "Recorded accident end time",
        "Kaydedilen kaza bitiş zamanı",
        "Accident Outcome",
        "local timestamp",
    ),
    "Start_Lat": (
        "Latitude of the accident start point",
        "Kaza başlangıç noktasının enlemi",
        "Geospatial",
        "degrees",
    ),
    "Start_Lng": (
        "Longitude of the accident start point",
        "Kaza başlangıç noktasının boylamı",
        "Geospatial",
        "degrees",
    ),
    "End_Lat": (
        "Latitude of the reported end point",
        "Bildirilen bitiş noktasının enlemi",
        "Accident Outcome",
        "degrees",
    ),
    "End_Lng": (
        "Longitude of the reported end point",
        "Bildirilen bitiş noktasının boylamı",
        "Accident Outcome",
        "degrees",
    ),
    "Distance(mi)": (
        "Reported length of affected road",
        "Etkilendiği bildirilen yol uzunluğu",
        "Accident Outcome",
        "miles",
    ),
    "Description": (
        "Text describing the reported traffic incident",
        "Bildirilen trafik olayının metin açıklaması",
        "Accident Description",
        "text",
    ),
    "Street": (
        "Street name associated with the location",
        "Konumla ilişkili sokak veya yol adı",
        "Address and Location",
        "category",
    ),
    "City": (
        "City associated with the location",
        "Konumla ilişkili şehir",
        "Address and Location",
        "category",
    ),
    "County": (
        "County associated with the location",
        "Konumla ilişkili ilçe",
        "Address and Location",
        "category",
    ),
    "State": (
        "US state code associated with the location",
        "Konumla ilişkili ABD eyalet kodu",
        "Address and Location",
        "code",
    ),
    "Zipcode": (
        "Postal code associated with the location",
        "Konumla ilişkili posta kodu",
        "Address and Location",
        "code",
    ),
    "Country": (
        "Country code associated with the location",
        "Konumla ilişkili ülke kodu",
        "Address and Location",
        "code",
    ),
    "Timezone": (
        "Time zone label for the recorded location",
        "Kaydedilen konumun zaman dilimi etiketi",
        "Temporal",
        "category",
    ),
    "Airport_Code": (
        "Airport or station code linked to weather data",
        "Hava verisiyle ilişkili havaalanı veya istasyon kodu",
        "Weather",
        "code",
    ),
    "Weather_Timestamp": (
        "Timestamp associated with the weather observation",
        "Hava gözlemiyle ilişkili zaman damgası",
        "Weather",
        "timestamp",
    ),
    "Temperature(F)": (
        "Recorded air temperature",
        "Kaydedilen hava sıcaklığı",
        "Weather",
        "degrees Fahrenheit",
    ),
    "Wind_Chill(F)": (
        "Recorded wind chill temperature",
        "Kaydedilen rüzgâr etkili hissedilen sıcaklık",
        "Weather",
        "degrees Fahrenheit",
    ),
    "Humidity(%)": (
        "Recorded relative humidity",
        "Kaydedilen bağıl nem",
        "Weather",
        "percent",
    ),
    "Pressure(in)": (
        "Recorded atmospheric pressure",
        "Kaydedilen atmosfer basıncı",
        "Weather",
        "inches of mercury",
    ),
    "Visibility(mi)": (
        "Recorded visibility distance",
        "Kaydedilen görüş mesafesi",
        "Weather",
        "miles",
    ),
    "Wind_Direction": (
        "Recorded wind direction category",
        "Kaydedilen rüzgâr yönü kategorisi",
        "Weather",
        "category",
    ),
    "Wind_Speed(mph)": (
        "Recorded wind speed",
        "Kaydedilen rüzgâr hızı",
        "Weather",
        "miles per hour",
    ),
    "Precipitation(in)": (
        "Recorded precipitation amount",
        "Kaydedilen yağış miktarı",
        "Weather",
        "inches",
    ),
    "Weather_Condition": (
        "Recorded weather condition category",
        "Kaydedilen hava durumu kategorisi",
        "Weather",
        "category",
    ),
    "Amenity": (
        "Indicator of a nearby amenity",
        "Yakındaki hizmet veya olanak noktası göstergesi",
        "Points of Interest",
        "boolean",
    ),
    "Bump": (
        "Indicator of a nearby road bump",
        "Yakındaki yol kasisi göstergesi",
        "Road Infrastructure",
        "boolean",
    ),
    "Crossing": (
        "Indicator of a nearby crossing",
        "Yakındaki geçit göstergesi",
        "Road Infrastructure",
        "boolean",
    ),
    "Give_Way": (
        "Indicator of a nearby yield sign",
        "Yakındaki yol ver işareti göstergesi",
        "Road Infrastructure",
        "boolean",
    ),
    "Junction": (
        "Indicator of a nearby junction",
        "Yakındaki yol birleşimi göstergesi",
        "Road Infrastructure",
        "boolean",
    ),
    "No_Exit": (
        "Indicator of a nearby no-exit road",
        "Yakındaki çıkmaz yol göstergesi",
        "Road Infrastructure",
        "boolean",
    ),
    "Railway": (
        "Indicator of a nearby railway feature",
        "Yakındaki demiryolu unsuru göstergesi",
        "Road Infrastructure",
        "boolean",
    ),
    "Roundabout": (
        "Indicator of a nearby roundabout",
        "Yakındaki dönel kavşak göstergesi",
        "Road Infrastructure",
        "boolean",
    ),
    "Station": (
        "Indicator of a nearby transport station",
        "Yakındaki ulaşım istasyonu göstergesi",
        "Points of Interest",
        "boolean",
    ),
    "Stop": (
        "Indicator of a nearby stop sign",
        "Yakındaki dur işareti göstergesi",
        "Road Infrastructure",
        "boolean",
    ),
    "Traffic_Calming": (
        "Indicator of a nearby traffic-calming feature",
        "Yakındaki trafik yatıştırma unsuru göstergesi",
        "Road Infrastructure",
        "boolean",
    ),
    "Traffic_Signal": (
        "Indicator of a nearby traffic signal",
        "Yakındaki trafik ışığı göstergesi",
        "Road Infrastructure",
        "boolean",
    ),
    "Turning_Loop": (
        "Indicator of a nearby turning loop",
        "Yakındaki dönüş halkası göstergesi",
        "Road Infrastructure",
        "boolean",
    ),
    "Sunrise_Sunset": (
        "Day or night label using sunrise and sunset",
        "Gün doğumu ve batımına göre gündüz/gece etiketi",
        "Daylight and Twilight",
        "category",
    ),
    "Civil_Twilight": (
        "Day or night label using civil twilight",
        "Sivil alacakaranlığa göre gündüz/gece etiketi",
        "Daylight and Twilight",
        "category",
    ),
    "Nautical_Twilight": (
        "Day or night label using nautical twilight",
        "Denizcilik alacakaranlığına göre gündüz/gece etiketi",
        "Daylight and Twilight",
        "category",
    ),
    "Astronomical_Twilight": (
        "Day or night label using astronomical twilight",
        "Astronomik alacakaranlığa göre gündüz/gece etiketi",
        "Daylight and Twilight",
        "category",
    ),
}


def load(name):
    return pd.read_csv(TABLE / f"{name}.csv", keep_default_na=False)


def save(name, records):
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


def preprocessing(name, kind, role, group):
    if role != "CANDIDATE":
        return "Exclusion from model provisionally; review role before final selection"
    if kind == "boolean":
        return "Boolean to Integer; missing indicator if needed"
    if kind == "categorical":
        return (
            "OneHotEncoder; explicit missing category; review rare categories"
        )
    return (
        "Compare Median Imputation with IterativeImputer; RobustScaler or "
        "StandardScaler for scale-sensitive models; fit on training only"
    )


def dictionary(summary):
    schema = load("dataset_schema").set_index("column")
    values = load("variable_values").set_index("column")
    missing = load("missing_values_raw").set_index("column")
    roles = load("preliminary_feature_audit").set_index("column")
    records = []
    for name in summary["column_names"]:
        en, tr, group, unit = DEFINITIONS[name]
        role = roles.loc[name, "decision"]
        kind = schema.loc[name, "logical_type"]
        risk = "HIGH" if role == "POTENTIAL_LEAKAGE" else "REVIEW_REQUIRED"
        availability = "PLAUSIBLE_REQUIRES_VERIFICATION"
        if group == "Weather":
            availability = "TIMESTAMP_AND_PUBLICATION_DELAY_REVIEW"
            risk = "AVAILABILITY_RISK"
        if name == "Source":
            risk = "PROVIDER_LABEL_POLICY_RISK"
        if role in {"TARGET", "POTENTIAL_LEAKAGE"}:
            availability = "AFTER_START_OR_UPDATED_LATER"
        if role in {"IDENTIFIER", "METADATA"}:
            availability = "METADATA_NOT_EVENT_CONTEXT"
        if name == "Severity":
            risk = "TARGET_LEAKAGE_IF_USED_AS_INPUT"
        high = values.loc[name, "distinct_nonmissing_count"] == "NOT_MEASURED"
        notes = (
            "Full cardinality NOT_MEASURED after TASK-01 cap of 2,000; examples from sample."
            if high
            else "Cardinality and top values measured over full dataset."
        )
        if name == "Zipcode":
            notes += " Postal code is nominal. Preserve leading zeros."
        if name in {"Country", "Turning_Loop"}:
            notes += " Observed constant; final selection remains pending."
        if kind == "categorical":
            notes += " OrdinalEncoder can impose an artificial order on nominal categories."
        if role == "TARGET":
            notes += " Outcome label only; excluded from all model inputs."
        records.append(
            dict(
                attribute_name=name,
                description_en=en,
                description_tr=tr,
                logical_data_type=kind,
                observed_data_type=schema.loc[
                    name, "pandas_compatible_inferred_dtype"
                ],
                feature_group=group,
                measurement_unit=unit,
                example_values=values.loc[name, "examples_top5_json"],
                missing_count=int(
                    missing.loc[name, "pandas_default_missing_count"]
                ),
                missing_percentage=float(
                    missing.loc[name, "pandas_default_missing_percent"]
                ),
                unique_count=values.loc[name, "distinct_nonmissing_count"],
                unique_count_status="NOT_MEASURED" if high else "FULL_DATASET",
                model_role=role,
                availability_at_prediction_time=availability,
                potential_leakage=risk,
                proposed_preprocessing=preprocessing(name, kind, role, group),
                description_source=f"Column semantics inferred from TASK-01 values/types; primary field reference attempted: {OFFICIAL}",
                evidence_status="INFERRED",
                measurement_evidence_status="VERIFIED_TASK01_ARTIFACT",
                high_cardinality_review=high,
                notes=notes,
            )
        )
    return save("attribute_dictionary", records)


def variables(dictionary_frame, summary):
    values = load("variable_values").set_index("column")
    desc = load("describe_numeric").set_index("statistic")
    numerical, categorical, boolean, general = [], [], [], []
    total = summary["shape"][0]
    for row in dictionary_frame.to_dict("records"):
        name, kind = row["attribute_name"], row["logical_data_type"]
        common = dict(
            attribute_name=name,
            logical_type=kind,
            missing_count=row["missing_count"],
            missing_percentage=row["missing_percentage"],
            missing_scope="FULL_DATASET",
        )
        v = values.loc[name]
        top = json.loads(v.examples_top5_json)
        scope = (
            "FULL_DATASET"
            if v.examples_scope == "FULL_DATASET_EXACT"
            else "SAMPLE_20000"
        )
        common.update(
            examples_json=v.examples_top5_json,
            examples_scope=scope,
            cardinality=row["unique_count"],
            cardinality_scope=row["unique_count_status"],
            usage=row["model_role"],
        )
        details = {}
        if kind == "numerical":
            details = dict(
                minimum=v.minimum_full,
                maximum=v.maximum_full,
                minimum_scope="FULL_DATASET",
                maximum_scope="FULL_DATASET",
            )
            for label, key in [
                ("mean", "mean"),
                ("standard_deviation", "std"),
                ("q1", "25%"),
                ("median", "50%"),
                ("q3", "75%"),
            ]:
                details[label] = float(desc.loc[key, name])
                details[label + "_scope"] = "SAMPLE_20000"
            details["sample_nonmissing_count"] = int(
                float(desc.loc["count", name])
            )
            numerical.append(common | details)
        elif kind == "categorical":
            denominator = total if scope == "FULL_DATASET" else 20000
            for value, frequency in top:
                categorical.append(
                    common
                    | dict(
                        observed_cardinality=row["unique_count"],
                        value=value,
                        frequency=frequency,
                        percentage=frequency / denominator * 100,
                        frequency_scope=scope,
                        percentage_scope=scope,
                        percentage_denominator="All records in stated scope, including missing",
                        coverage="Top five available values only",
                    )
                )
        elif kind == "boolean":
            counts = dict(top)
            details = dict(
                true_count=counts.get("True", 0),
                false_count=counts.get("False", 0),
                true_percentage=counts.get("True", 0) / total * 100,
                false_percentage=counts.get("False", 0) / total * 100,
                count_scope="FULL_DATASET",
                percentage_scope="FULL_DATASET",
            )
            boolean.append(common | details)
        elif kind == "datetime":
            details = dict(
                minimum_date=v.date_min_full,
                maximum_date=v.date_max_full,
                datetime_scope="FULL_DATASET",
                parsing_status="PASS"
                if summary["dates"][name]["parse_errors"] == 0
                else "ERRORS",
                parse_errors=summary["dates"][name]["parse_errors"],
            )
        general.append(
            common
            | dict(measurements_json=json.dumps(details, ensure_ascii=False))
        )
    return (
        save("variable_value_summary", general),
        save("numerical_variable_summary", numerical),
        save("categorical_variable_summary", categorical),
        save("boolean_variable_summary", boolean),
    )


def temporal_feasibility():
    yearly = load("yearly_severity_distribution")
    yearly["year"] = yearly.year.astype(int)
    yearly["Severity"] = yearly.Severity.astype(int)
    plans = {
        "A_CURRENT": [(2016, 2020), (2021, 2021), (2022, 2023)],
        "B_ALTERNATIVE": [(2016, 2019), (2020, 2021), (2022, 2023)],
    }
    rows = []
    for plan, periods in plans.items():
        for split, size, (low, high) in zip(
            ["Train", "Validation", "Test"], [150000, 50000, 50000], periods
        ):
            counts = (
                yearly.loc[yearly.year.between(low, high)]
                .groupby("Severity")["count"]
                .sum()
            )
            population = int(counts.sum())
            for severity in range(1, 5):
                count = int(counts.get(severity, 0))
                p = count / population
                log_zero = (
                    (np.log1p(-count / (population - np.arange(size)))).sum()
                    if size <= population - count
                    else -np.inf
                )
                rows.append(
                    dict(
                        plan=plan,
                        split=split,
                        start_year=low,
                        end_year=high,
                        population_rows=population,
                        planned_sample_rows=size,
                        severity=severity,
                        population_class_count=count,
                        population_class_percentage=p * 100,
                        expected_sample_class_count=size * p,
                        expected_count_std=math.sqrt(
                            size
                            * p
                            * (1 - p)
                            * (population - size)
                            / (population - 1)
                        ),
                        probability_zero_class=float(np.exp(log_zero)),
                        measurement_scope="FULL_DATASET",
                        result_kind="EXPECTED_UNIFORM_WITHOUT_REPLACEMENT",
                        sampling_executed=False,
                        boundaries_finalized=False,
                    )
                )
    return save("temporal_sampling_feasibility", rows)


def plots(dictionary_frame, groups, summary):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})
    specifications = [
        (
            "feature_type_distribution",
            "Feature Type Distribution",
            dictionary_frame.logical_data_type.value_counts(),
        ),
        (
            "feature_group_distribution",
            "Feature Groups",
            groups.set_index("feature_group").column_count,
        ),
        (
            "feature_role_distribution",
            "Preliminary Feature Roles",
            dictionary_frame.model_role.value_counts(),
        ),
    ]
    for filename, title, counts in specifications:
        fig, ax = plt.subplots(figsize=(10, 6), layout="constrained")
        bars = ax.barh(counts.index, counts.values, color="#137c83")
        ax.bar_label(bars, padding=4)
        ax.set(
            title=title,
            xlabel="Number of attributes",
            xlim=(0, counts.max() * 1.2),
        )
        fig.savefig(FIG / f"{filename}.png", dpi=300)
        plt.close(fig)
    years = (
        load("yearly_severity_distribution")
        .pivot(index="year", columns="Severity", values="count")
        .fillna(0)
    )
    shares = years.div(years.sum(axis=1), axis=0) * 100
    fig, axs = plt.subplots(2, 2, figsize=(12, 7), layout="constrained")
    for ax, severity in zip(axs.flat, sorted(shares.columns)):
        ax.plot(shares.index, shares[severity], marker="o", color="#137c83")
        ax.set(
            title=f"Severity {severity}",
            xlabel="Year",
            ylabel="Share within year (%)",
        )
        ax.set_ylim(bottom=0)
        ax.grid(alpha=0.2)
    fig.suptitle("Temporal Class Distribution Shift — Full Dataset")
    fig.savefig(FIG / "temporal_class_distribution_shift.png", dpi=300)
    plt.close(fig)


def main():
    started = time.perf_counter()
    spec = importlib.util.spec_from_file_location(
        "task01", ROOT / "src/01_validate_raw_dataset.py"
    )
    task01 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(task01)
    with task01.ResourceMonitor() as monitor:
        summary = json.loads(
            (TASK / "TASK_01_SUMMARY.json").read_text(encoding="utf-8")
        )
        # Read existing evidence, including the preserved actual describe command.
        for name in ["TASK_01_REPORT.md", "TASK_01_TERMINAL.txt"]:
            (TASK / name).read_text(encoding="utf-8")
        (TABLE / "describe_output.txt").read_text(encoding="utf-8")
        load("missing_values_candidates")
        load("source_year_severity_distribution")
        d = dictionary(summary)
        variable, numeric, categorical, boolean = variables(d, summary)
        groups = []
        for group, frame in d.groupby("feature_group", sort=False):
            groups.append(
                dict(
                    feature_group=group,
                    column_count=len(frame),
                    candidate_count=int(
                        frame.model_role.eq("CANDIDATE").sum()
                    ),
                    numerical_count=int(
                        frame.logical_data_type.eq("numerical").sum()
                    ),
                    categorical_count=int(
                        frame.logical_data_type.eq("categorical").sum()
                    ),
                    boolean_count=int(
                        frame.logical_data_type.eq("boolean").sum()
                    ),
                    missing_count=int(frame.missing_count.sum()),
                    missing_percentage=frame.missing_count.sum()
                    / (len(frame) * summary["shape"][0])
                    * 100,
                    leakage_suspected_count=int(
                        frame.potential_leakage.isin(
                            [
                                "HIGH",
                                "TARGET_LEAKAGE_IF_USED_AS_INPUT",
                                "AVAILABILITY_RISK",
                                "PROVIDER_LABEL_POLICY_RISK",
                            ]
                        ).sum()
                    ),
                    scope="FULL_DATASET",
                )
            )
        g = save("feature_group_summary", groups)
        save(
            "preprocessing_plan",
            d[
                [
                    "attribute_name",
                    "model_role",
                    "high_cardinality_review",
                    "proposed_preprocessing",
                    "notes",
                ]
            ].assign(plan_status="PROPOSAL_ONLY"),
        )
        priority = [
            "ID",
            "Source",
            "Severity",
            "Start_Time",
            "End_Time",
            "End_Lat",
            "End_Lng",
            "Distance(mi)",
            "Description",
            "Weather_Timestamp",
        ]
        leakage = d[
            d.attribute_name.isin(priority) | d.feature_group.eq("Weather")
        ].copy()
        leakage["availability_note"] = (
            "Measurement timestamp before start does not establish publication or access time."
        )
        save("attribute_leakage_review", leakage)
        temporal = temporal_feasibility()
        save(
            "presentation_dataset_examples",
            load("raw_sample_head10")[
                [
                    "ID",
                    "Severity",
                    "Start_Time",
                    "State",
                    "Temperature(F)",
                    "Weather_Condition",
                    "Traffic_Signal",
                ]
            ],
        )
        (TABLE / "attribute_dictionary.md").write_text(
            "# Attribute Description Table\n\n"
            "Descriptions are INFERRED. Types and values reuse TASK-01 whole-file evidence. "
            "Full cardinalities above the TASK-01 cap remain NOT_MEASURED.\n\n"
            + markdown(
                d[
                    [
                        "attribute_name",
                        "description_en",
                        "description_tr",
                        "measurement_unit",
                        "model_role",
                        "evidence_status",
                    ]
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        plots(d, g, summary)
        assert len(d) == d.attribute_name.nunique() == 46
        assert set(d.attribute_name) == set(summary["column_names"])
        assert g.column_count.sum() == 46
        assert g.missing_count.sum() == summary["missing"]["raw_missing_cells"]
        assert d.model_role.eq("CANDIDATE").sum() == 29
        assert (
            d.loc[d.attribute_name.eq("Severity"), "model_role"].item()
            == "TARGET"
        )
        assert (
            len(variable) == 46 and len(numeric) == 13 and len(boolean) == 13
        )
        assert all(
            boolean.true_count + boolean.false_count + boolean.missing_count
            == summary["shape"][0]
        )
        for _, frame in temporal.groupby(["plan", "split"]):
            assert np.isclose(
                frame.expected_sample_class_count.sum(),
                frame.planned_sample_rows.iloc[0],
            )
        raw = Path(summary["provenance"]["absolute_path"])
        stat = raw.stat()
        assert (
            stat.st_size
            == summary["validation"]["input_file_stat_after"]["bytes"]
        )
        assert (
            stat.st_mtime_ns
            == summary["validation"]["input_file_stat_after"]["mtime_ns"]
        )
        resources = monitor.result()
        resources["execution_seconds"] = round(
            time.perf_counter() - started, 3
        )
        counts = d.evidence_status.value_counts().to_dict()
        rare = temporal[temporal.severity.eq(1)]
        results = dict(
            task="TASK-02",
            status="COMPLETE_WITH_WARNINGS",
            attributes=46,
            documented_attributes=46,
            description_evidence_counts=counts,
            feature_groups=len(g),
            candidate_features=29,
            categorical_boolean_candidate_percentage=summary["constraints"][
                "minimum_30_percent_categorical_preprocessing"
            ]["observed_percent"],
            working_dataset_plan=json.loads(
                (ROOT / "configs/project_config.json").read_text()
            )["working_dataset_plan"],
            sampling_executed=False,
            temporal_split_finalized=False,
            rare_class_expected_counts=rare.to_dict("records"),
            recommended_split="B_ALTERNATIVE for discussion only; final decision pending",
            recommendation_reason="Expected Severity 1 validation count improves from 4.83 to about 520; train falls to about 49, so training remains a constraint.",
            validation={
                "schema": "PASS",
                "missingness": "PASS",
                "dictionary_completeness": "PASS",
                "candidate_count": "PASS",
                "scope_separation": "PASS",
                "target_excluded": "PASS",
                "raw_data": "READ_NOT_OPENED; file size and mtime unchanged, checksum reused from TASK-01",
            },
            weather_timing=summary["weather_timing"],
            resources=resources,
            sources={
                "primary_attempts": [
                    OFFICIAL,
                    "https://smoosavi.org/datasets/us_accidents",
                ],
                "primary_field_documentation": "UNAVAILABLE",
                "secondary_schema": "https://huggingface.co/datasets/yuvidhepe/us-accidents-updated/viewer",
                "semantics": "INFERRED from column names and measured values; exact proximity radii and timestamp conventions UNVERIFIED",
            },
        )
        names = [
            "attribute_dictionary.csv",
            "attribute_dictionary.md",
            "feature_group_summary.csv",
            "variable_value_summary.csv",
            "numerical_variable_summary.csv",
            "categorical_variable_summary.csv",
            "boolean_variable_summary.csv",
            "preprocessing_plan.csv",
            "attribute_leakage_review.csv",
            "temporal_sampling_feasibility.csv",
            "presentation_dataset_examples.csv",
        ]
        figures = [
            "feature_type_distribution.png",
            "feature_group_distribution.png",
            "feature_role_distribution.png",
            "temporal_class_distribution_shift.png",
        ]
        results["generated_tables"] = names
        results["generated_figures"] = figures
        assert all((TABLE / n).stat().st_size > 0 for n in names)
        assert all((FIG / n).stat().st_size > 0 for n in figures)
        report(results, d, g, numeric, boolean, rare, summary)
        (TASK / "TASK_02_SUMMARY.json").write_text(
            json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        terminal = (
            "=" * 60
            + "\nTASK-02 — ATTRIBUTE & VARIABLE ANALYSIS\n"
            + "=" * 60
            + f"\nTotal attributes: 46\nDocumented attributes: 46\nVerified descriptions: 0\nInferred descriptions: 46\nUnverified descriptions: 0\nFeature groups: {len(g)}\nProvisional candidate features: 29\nCategorical + Boolean candidate ratio: {results['categorical_boolean_candidate_percentage']:.4f}%"
            + "\n\nWORKING DATASET PLAN\nTarget real rows: 250000\nPlanned train rows: 150000\nPlanned validation rows: 50000\nPlanned test rows: 50000"
            + "\n\nTEMPORAL SAMPLING\nSampling executed: NO\nTemporal split finalized: NO\nRare class feasibility:\n"
            + rare[
                [
                    "plan",
                    "split",
                    "population_class_count",
                    "expected_sample_class_count",
                ]
            ].to_string(index=False)
            + "\nRecommended split: B_ALTERNATIVE, provisional; train rare class remains limited"
            + "\n\nVALIDATION\nSchema consistency: PASS\nMissingness consistency: PASS\nData dictionary completeness: PASS\nRaw data modified: NO"
            + f"\nGenerated figures: {len(figures)}\nGenerated tables: {len(names)}"
            + f"\n\nRESOURCE USAGE\nExecution time: {resources['execution_seconds']} seconds\nPeak RAM usage: {resources['peak_process_ram_mib']} MiB"
            + "\n\nFINAL STATUS: COMPLETE_WITH_WARNINGS\n"
            + "=" * 60
            + "\n"
        )
        (TASK / "TASK_02_TERMINAL.txt").write_text(terminal, encoding="utf-8")
        print(terminal)


def report(result, d, g, numeric, boolean, rare, previous):
    sections = [
        (
            "Executive Summary",
            "46 attribute için çift dilli sözlük, değişken tabloları ve dört 300 DPI grafik üretildi. TASK-01 artefact’ları kullanıldı.",
        ),
        (
            "Attribute Data Dictionary",
            "Birincil alan dokümantasyonu erişilebilir olmadığından 46 açıklama INFERRED olarak işaretlendi. Yerel değer ve tip ölçümlerinin kanıtı VERIFIED_TASK01_ARTIFACT. Açıklamalardaki yakınlık mesafesi, istasyon atama yöntemi ve zaman damgası anlamı ayrıca doğrulanmalıdır.\n\n"
            + markdown(
                d[
                    [
                        "attribute_name",
                        "description_en",
                        "logical_data_type",
                        "model_role",
                    ]
                ]
            ),
        ),
        ("Feature Group Analysis", markdown(g)),
        (
            "Variable Value Analysis",
            "Minimum ve maksimum tam veri ölçümüdür. Ortalama, standart sapma ve çeyrekler TASK-01’in seed 42 ile seçilen 20.000 satırlık örnekleminden geldi. Her istatistiğin kapsamı CSV’de ayrı sütundur. Sayısal hedef Severity de tanımlayıcı istatistiklere dahildir. Kategorik frekanslar mevcut en sık beş değerle sınırlıdır. Boolean frekansları tam veri üzerinden hesaplandı.\n\n"
            + markdown(
                numeric[
                    [
                        "attribute_name",
                        "minimum",
                        "maximum",
                        "mean",
                        "standard_deviation",
                        "median",
                        "missing_percentage",
                    ]
                ]
            )
            + "\n\n"
            + markdown(
                boolean[
                    [
                        "attribute_name",
                        "true_count",
                        "false_count",
                        "true_percentage",
                        "missing_count",
                    ]
                ]
            ),
        ),
        (
            "Preliminary Preprocessing Plan",
            "Aday nominal kategoriler için OneHotEncoder ve ikili göstergeler için Boolean to Integer önerilir. Nominal alanlarda ordinal encoding yapay sıralama oluşturabilir. Zipcode nominal posta kodudur. Sayısal alanlarda medyan ve IterativeImputer karşılaştırması, ölçeğe duyarlı modeller için RobustScaler/StandardScaler düşünülebilir. Start_Time daha sonraki bir kararla saat/gün döngüsel özelliklerine ayrılabilir. Bütün yöntemler öneridir, nihai özellik seçimi bekliyor.",
        ),
        (
            "Leakage and Prediction-Time Availability",
            "Hedef Severity model girdilerinden ayrıdır. End_Time, bitiş koordinatları, Distance ve Description olay sonrası veya güncellenmiş bilgi içerebilir. Source sağlayıcının etiketleme davranışına duyarlı olabilir.\n\nHava zaman karşılaştırmaları\n\n"
            + markdown(pd.DataFrame([previous["weather_timing"]]))
            + "\n\nKaza sonrasına ait hava bilgisi girdi olursa gelecek bilgisi sızıntısı oluşur. Önceki ölçümlerde de yayın/erişim zamanı doğrulanmalıdır.",
        ),
        (
            "Temporal Sampling Feasibility",
            markdown(
                rare[
                    [
                        "plan",
                        "split",
                        "population_class_count",
                        "planned_sample_rows",
                        "expected_sample_class_count",
                        "expected_count_std",
                        "probability_zero_class",
                    ]
                ]
            )
            + "\n\nBeklenen sayılar n × K/N formülünden gelir. Sonuçlar örneklem ölçümü değildir. Standart sapma sonlu evrenden yerine koymadan örnekleme düzeltmesini içerir. A planı 2016–2020 / 2021 / 2022–Mart 2023, B planı 2016–2019 / 2020–2021 / 2022–Mart 2023 dönemleridir. B planı validation Severity 1 beklentisini yaklaşık 520’ye çıkarır, eğitimde yaklaşık 49 bırakır. Bu nedenle B yalnızca tartışma için önerilir. Nadir sınıfın hem eğitim hem validation yeterliliği çözülmelidir. Doğal dağılım için tarih sınırları belirlendikten sonra her dönem içinde seed 42 ile eşit olasılıklı yerine koymadan örnekleme uygundur. Yıl/kaynak oranlarını koruyan oransal tabakalama da değerlendirilebilir. Nadir sınıfı sabit sayıya zorlamak doğal dağılımı değiştirir. Test metrikleri split seçimine temel alınmaz.",
        ),
        (
            "Academic Constraint Review",
            "TASK-01’deki 4 PASS ve 1 FAIL durumu sürüyor. Ham eksiklik %3,611892 ve aday eksikliği %2,623139. 250.000 hedef büyüklük plan olarak kaydedildi. Planlanan sayılar örnekleme veya sınır onayı anlamına gelmez.",
        ),
        (
            "Presentation Materials",
            "Başlık ve grafik etiketleri İngilizce. Feature type grafiği ham 46 sütunu, role grafiği geçici rolleri gösterir. Zaman grafiğinde her yıl kendi paydasını kullanır. 2023’te Severity 1 ve 3 için kayıt bulunmadığından payları sıfırdır. Dataset examples gerçek ilk 10 kayıttan seçilmiştir. TASK-01 terminal ve describe çıktıları kaynak olarak korunur.",
        ),
        (
            "Generated Artifacts",
            "\n".join(
                "- reports/tables/" + n for n in result["generated_tables"]
            )
            + "\n"
            + "\n".join(
                "- reports/figures/" + n for n in result["generated_figures"]
            )
            + "\n- reports/tasks/TASK_02_REPORT.md\n- reports/tasks/TASK_02_SUMMARY.json\n- reports/tasks/TASK_02_TERMINAL.txt\n- src/02_attribute_analysis.py",
        ),
        (
            "Limitations and Risks",
            "2.000 benzersiz değer sınırını aşan sütunların tam cardinality değeri NOT_MEASURED. Örneklem frekanslarının paydası 20.000, tam veri frekanslarının paydası 7.728.394 olarak etiketlendi. Açıklamalar INFERRED, birincil alan tanımları teyit bekliyor. Tam CSV yeniden okunmadı. Ham dosyanın değişmeme kontrolü bu görevde boyut ve mtime üzerinden yapıldı, checksum TASK-01’den alındı.\n\nKaynak denemeleri [Kaggle]("
            + OFFICIAL
            + ") ve [yazar sitesi](https://smoosavi.org/datasets/us_accidents). İkincil şema [Hugging Face](https://huggingface.co/datasets/yuvidhepe/us-accidents-updated/viewer) üzerinden karşılaştırıldı. Bu şema açıklama doğrulaması yerine geçmez.\n\nKaynak kullanımı\n\n~~~json\n"
            + json.dumps(result["resources"], indent=2)
            + "\n~~~",
        ),
        ("Final Task Status", "COMPLETE_WITH_WARNINGS"),
    ]
    text = "# TASK-02 — Attribute Description & Variable Analysis\n\n"
    text += "\n\n".join(
        f"## {i}. {title}\n\n{body}"
        for i, (title, body) in enumerate(sections, 1)
    )
    (TASK / "TASK_02_REPORT.md").write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
