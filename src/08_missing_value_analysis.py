"""Prepared development data only: missingness diagnostics and future plans."""

import hashlib
import importlib.util
import json
import logging
import subprocess
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from deterministic_preparation import NUMERICAL
from imputation_plans import build_plans
from missingness_methods import (
    CAUSES,
    association,
    category,
    grouped_rates,
    indicator_statistics,
    pattern_table,
    reconstruct,
    required_cells,
)

ROOT = Path(__file__).resolve().parents[1]
TASK = ROOT / "reports/tasks"
TABLE = ROOT / "reports/tables"
AUDIT = ROOT / "data/interim/missingness_analysis"
NAMES = [
    "feature_missingness_analysis",
    "row_missingness_distribution",
    "missingness_cause_summary",
    "natural_missingness_correlation",
    "guarded_missingness_correlation",
    "missingness_cooccurrence",
    "missingness_patterns",
    "missingness_by_source",
    "missingness_by_time",
    "missingness_by_state",
    "missingness_by_severity",
    "missingness_mechanism_assessment",
    "missingness_partition_shift",
    "imputation_feasibility",
    "injection_feasibility",
]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def normalize(value):
    if isinstance(value, dict):
        return {str(k): normalize(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [normalize(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    return value


def write_json(path, value):
    path.write_text(
        json.dumps(
            normalize(value), indent=2, ensure_ascii=False, allow_nan=False
        )
        + "\n",
        encoding="utf-8",
    )


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def table(name, value):
    frame = value if isinstance(value, pd.DataFrame) else pd.DataFrame(value)
    frame.to_csv(
        TABLE / (name + ".csv"),
        index=False,
        encoding="utf-8-sig",
        na_rep="N/A",
    )
    return frame


def scope_guard(event, args):
    if event == "open" and args and isinstance(args[0], (str, bytes)):
        path = str(args[0]).lower()
        if (
            path.endswith("us_accidents_march23.csv")
            or ".duckdb" in path
            or path.endswith("_raw.parquet")
        ):
            raise PermissionError(
                "TASK08 forbids raw CSV/disk DuckDB/raw partition file opens"
            )


def load(path, access, role):
    resolved = path.resolve()
    if not resolved.is_relative_to((ROOT / "data/interim/prepared").resolve()):
        raise PermissionError(
            "Content reader restricted to prepared development artifacts"
        )
    access.append(
        dict(
            operation="READ_PREPARED_PARQUET",
            role=role,
            path=str(path.relative_to(ROOT)),
        )
    )
    escaped = str(path.as_posix()).replace("'", "''")
    with duckdb.connect() as db:
        return db.execute("SELECT * FROM read_parquet('" + escaped + "')").df()


def execute(resource):
    AUDIT.mkdir(parents=True, exist_ok=True)
    guarded = read_json(ROOT / "configs/guarded_dataset_manifest.json")
    working = read_json(ROOT / "configs/working_dataset_manifest.json")
    feature_policy = read_json(ROOT / "configs/feature_policy.json")
    project = read_json(ROOT / "configs/project_config.json")
    for name in [
        "experiment_protocol",
        "data_quality_policy",
        "outlier_policy",
    ]:
        read_json(ROOT / "configs" / f"{name}.json")
    (TASK / "TASK_07_REPORT.md").read_text(encoding="utf-8")
    stages = pd.read_csv(TABLE / "guarded_missingness_summary.csv")
    pd.read_csv(TABLE / "weather_guard_summary.csv")
    protected = [
        p
        for p in (ROOT / "reports").rglob("*")
        if p.is_file()
        and not p.name.startswith("TASK_08")
        and p.stem not in NAMES
        and "missingness" not in p.parts
    ]
    protected += [
        p
        for p in (ROOT / "configs").glob("*.json")
        if p.name
        not in [
            "imputation_experiment_plan.json",
            "missingness_injection_plan.json",
        ]
    ]
    hashes = {str(p): sha(p) for p in protected}
    checks = []

    def check(name, condition):
        checks.append(dict(check=name, status="PASS" if condition else "FAIL"))
        if not condition:
            raise RuntimeError("Critical validation failed: " + name)

    check(
        "WORKING_DATASET_V1 LOCKED and guarded source manifest hash preserved",
        working["lock_status"] == "LOCKED"
        and working["dataset_version"] == "WORKING_DATASET_V1"
        and sha(ROOT / "configs/working_dataset_manifest.json")
        == guarded["source_manifest_sha256"],
    )
    check(
        "All guarded data and metadata checksums match manifest",
        all(
            sha(ROOT / v["path"]) == v["sha256"]
            for v in guarded["files"].values()
        ),
    )
    fixture = subprocess.run(
        [
            sys.executable,
            "-m",
            "unittest",
            "discover",
            "-s",
            str(ROOT / "tests"),
            "-p",
            "test_task08_missingness.py",
        ],
        capture_output=True,
        text=True,
        cwd=ROOT,
    )
    write_json(
        AUDIT / "fixture_results.json",
        dict(
            command="python -m unittest discover -s tests -p test_task08_missingness.py",
            returncode=fixture.returncode,
            output=fixture.stdout + fixture.stderr,
        ),
    )
    check(
        "Mask reconstruction, exclusive causes, constant indicator and exact injection fixtures pass",
        fixture.returncode == 0,
    )
    base = guarded["feature_columns"]
    weather = feature_policy["conditional_weather_features"]
    types = {
        v["attribute_name"]: v["logical_type"]
        for v in feature_policy["raw_attribute_policies"]
    }
    access = []
    prov = load(
        ROOT / guarded["files"]["PROVENANCE"]["path"],
        access,
        "existing exclusive missingness provenance",
    )
    frames, masks = {}, {}
    feature_rows, row_rows, cause_rows, patterns = [], [], [], []
    for label, n in [("TRAIN", 150000), ("VALIDATION", 50000)]:
        logging.info("Reconstructing %s existing missingness causes", label)
        x = load(
            ROOT / guarded["files"][label]["path"],
            access,
            label + " guarded features",
        ).set_index("raw_row_index")[base]
        frames[label] = x
        m = reconstruct(x, prov.loc[prov.partition.eq(label)])
        masks[label] = m
        check(
            label + " row count and 29 candidate columns unchanged",
            len(x) == n and len(x.columns) == 29 and x.index.is_unique,
        )
        check(
            label
            + " exclusive causes reconstruct guarded feature missingness",
            m["GUARDED"].equals(x.isna())
            and sum(int(m[c].to_numpy().sum()) for c in CAUSES)
            == int(m["GUARDED"].to_numpy().sum()),
        )
        check(
            label + " no prior or new injected missing cells",
            not m["INJECTED_MISSING"].any().any(),
        )
        for scope, key in [
            ("RAW_29_NATURAL", "NATURAL_MISSING"),
            ("AFTER_TIMESTAMP_GUARD", "GUARDED"),
        ]:
            expected = int(
                stages.loc[
                    stages.partition.eq(label) & stages.stage.eq(scope),
                    "missing_cells",
                ].item()
            )
            check(
                label + " counts reconcile to TASK07 " + scope,
                int(m[key].to_numpy().sum()) == expected,
            )
        for f in base:
            counts = {c: int(m[c][f].sum()) for c in CAUSES}
            total = int(m["GUARDED"][f].sum())
            feature_rows.append(
                dict(
                    partition=label,
                    feature=f,
                    feature_type=types[f],
                    total_rows=n,
                    observed_cells=n - total,
                    natural_missing_cells=counts["NATURAL_MISSING"],
                    invalid_to_missing_cells=counts["INVALID_TO_MISSING"],
                    timestamp_masked_cells=counts["TIMESTAMP_MASKED"],
                    injected_missing_cells=counts["INJECTED_MISSING"],
                    total_missing_cells=total,
                    natural_missing_percentage=100
                    * counts["NATURAL_MISSING"]
                    / n,
                    guarded_missing_percentage=100 * total / n,
                    observed_percentage=100 * (n - total) / n,
                    missingness_category=category(100 * total / n),
                    category_policy="Diagnostic only; no automatic deletion or method choice",
                    engineered_35_missingness="PENDING",
                )
            )
        per_row = m["GUARDED"].sum(axis=1)
        row_rows.append(
            dict(
                partition=label,
                total_rows=n,
                complete_rows=int(per_row.eq(0).sum()),
                rows_with_at_least_one_missing=int(per_row.gt(0).sum()),
                rows_1_to_3_missing=int(per_row.between(1, 3).sum()),
                rows_4_to_8_missing=int(per_row.between(4, 8).sum()),
                rows_9_or_more_missing=int(per_row.ge(9).sum()),
                mean_missing_features_per_row=float(per_row.mean()),
                median_missing_features_per_row=float(per_row.median()),
                max_missing_features_per_row=int(per_row.max()),
                all_nine_weather_missing_rows=int(
                    m["GUARDED"][weather].all(axis=1).sum()
                ),
                at_least_one_observed_weather_rows=int(
                    (~m["GUARDED"][weather]).any(axis=1).sum()
                ),
            )
        )
        check(
            label + " feature-level and row-level missing counts reconcile",
            int(per_row.sum())
            == sum(
                r["total_missing_cells"]
                for r in feature_rows
                if r["partition"] == label
            ),
        )
        check(
            label + " complete and disjoint row-count bins reconcile",
            int(
                per_row.eq(0).sum()
                + per_row.between(1, 3).sum()
                + per_row.between(4, 8).sum()
                + per_row.ge(9).sum()
            )
            == n,
        )
        for c in CAUSES:
            cause_rows.append(
                dict(
                    partition=label,
                    record_type="CELL_CAUSE",
                    cause=c,
                    cell_count=int(m[c].to_numpy().sum()),
                    cell_denominator=n * 29,
                    missing_percentage=100 * m[c].to_numpy().sum() / (n * 29),
                    row_count=int(m[c].any(axis=1).sum()),
                    row_groups_overlap="Cause-specific affected row counts can overlap; use ROW_CAUSE_GROUP for disjoint counts",
                )
            )
        presence = np.column_stack(
            [m[c].any(axis=1).to_numpy() for c in CAUSES]
        )
        combinations, counts = np.unique(presence, axis=0, return_counts=True)
        for combination, count in zip(combinations, counts):
            name = (
                " + ".join(c for c, v in zip(CAUSES, combination) if v)
                or "NO_MISSINGNESS"
            )
            cause_rows.append(
                dict(
                    partition=label,
                    record_type="ROW_CAUSE_GROUP",
                    cause=name,
                    cell_count="NOT_APPLICABLE",
                    cell_denominator="NOT_APPLICABLE",
                    missing_percentage="NOT_APPLICABLE",
                    row_count=int(count),
                    row_percentage=100 * count / n,
                    row_groups_overlap="DISJOINT",
                )
            )
        check(
            label + " disjoint cause row groups sum to partition size",
            int(counts.sum()) == n,
        )
    features = table("feature_missingness_analysis", feature_rows)
    row_distribution = table("row_missingness_distribution", row_rows)
    causes = table("missingness_cause_summary", cause_rows)
    logging.info(
        "Computing full-TRAIN natural/guarded indicator correlations and patterns"
    )
    correlations, cooccurrence = {}, []
    for view, key in [("NATURAL", "NATURAL_MISSING"), ("GUARDED", "GUARDED")]:
        mask = masks["TRAIN"][key]
        counts, corr = indicator_statistics(mask)
        correlations[view] = corr
        corr.rename_axis("feature").reset_index().to_csv(
            TABLE / (view.lower() + "_missingness_correlation.csv"),
            index=False,
            encoding="utf-8-sig",
            na_rep="N/A",
        )
        for a in base:
            for b in base:
                cooccurrence.append(
                    dict(
                        partition="TRAIN",
                        view=view,
                        feature_a=a,
                        feature_b=b,
                        both_missing_count=int(counts.loc[a, b]),
                        denominator_rows=150000,
                        joint_missing_percentage=100
                        * counts.loc[a, b]
                        / 150000,
                    )
                )
        patterns += pattern_table(mask, "TRAIN", view, weather)
        constant = mask.nunique().eq(1)
        check(
            view + " constant indicator correlations explicitly undefined",
            corr.loc[constant].isna().all().all()
            and corr.loc[:, constant].isna().all().all(),
        )
        check(
            view + " pairwise cooccurrence diagonal and symmetry reconcile",
            np.array_equal(np.diag(counts), mask.sum().to_numpy())
            and counts.equals(counts.T),
        )
    table("missingness_cooccurrence", cooccurrence)
    patterns = table("missingness_patterns", patterns)
    check(
        "Natural and guarded pattern counts each sum to 150000 TRAIN rows",
        patterns.groupby("view").row_count.sum().eq(150000).all(),
    )
    logging.info(
        "Assessing TRAIN-only metadata associations; never joins VALIDATION targets"
    )
    meta = (
        load(
            ROOT / guarded["files"]["TRAIN_METADATA"]["path"],
            access,
            "TRAIN metadata for descriptive associations only",
        )
        .set_index("raw_row_index")
        .reindex(frames["TRAIN"].index)
    )
    check(
        "TRAIN metadata source indices align exactly and target associations restricted to TRAIN",
        meta.index.equals(frames["TRAIN"].index)
        and meta.Severity.notna().all(),
    )
    time = pd.to_datetime(meta.Start_Time, format="mixed", errors="raise")
    groups = {
        "Source": meta.Source,
        "Year": time.dt.year.astype(str),
        "Month": time.dt.month.astype(str),
        "State": frames["TRAIN"].State,
        "Weather_Availability_Group": meta.Weather_Availability_Group,
        "Severity": meta.Severity,
    }
    by_group, associations = {}, []
    for group, labels in groups.items():
        by_group[group] = grouped_rates(
            masks["TRAIN"]["NATURAL_MISSING"],
            masks["TRAIN"]["GUARDED"],
            labels,
            group,
        )
        for view, key in [
            ("NATURAL", "NATURAL_MISSING"),
            ("GUARDED", "GUARDED"),
        ]:
            for feature in base:
                stats = association(masks["TRAIN"][key][feature], labels)
                subset = pd.DataFrame(by_group[group]).query(
                    "feature == @feature"
                )
                column = (
                    "natural_missing_percentage"
                    if view == "NATURAL"
                    else "guarded_missing_percentage"
                )
                associations.append(
                    dict(
                        partition="TRAIN",
                        view=view,
                        group_variable=group,
                        feature=feature,
                        **stats,
                        max_minus_min_group_percentage_points=float(
                            subset[column].max() - subset[column].min()
                        ),
                        low_sample_group_count=int(
                            subset.low_sample_group.sum()
                        ),
                        evidence="Association only; guard group relationships are partly deterministic by design",
                    )
                )
    table("missingness_by_source", by_group["Source"])
    table(
        "missingness_by_time",
        by_group["Year"]
        + by_group["Month"]
        + by_group["Weather_Availability_Group"],
    )
    table("missingness_by_state", by_group["State"])
    table("missingness_by_severity", by_group["Severity"])
    write_json(AUDIT / "group_associations.json", associations)
    observed_associations = pd.DataFrame(associations)
    natural_association = (
        observed_associations.loc[
            (observed_associations.view == "NATURAL")
            & observed_associations.group_variable.isin(
                ["Source", "Year", "Month", "State"]
            )
        ]
        .dropna(subset=["cramers_v"])
        .sort_values("cramers_v", ascending=False)
    )
    evidence = natural_association.head(5).to_dict("records")
    mechanisms = table(
        "missingness_mechanism_assessment",
        [
            dict(
                mechanism="MCAR",
                observed_evidence=json.dumps(evidence),
                compatible_hypothesis="Unconditional MCAR should not be assumed when strong observed group associations exist",
                limitations="Descriptive association is not a causal or definitive mechanism test",
                evidence_status="OBSERVATIONAL_DIAGNOSTIC_ONLY",
            ),
            dict(
                mechanism="MAR",
                observed_evidence="Source/time/State observed group-rate differences in TRAIN; see group_associations.json",
                compatible_hypothesis="Some natural missingness may depend on observed collection context",
                limitations="MAR cannot be established solely from observed data. Diagnostic Source/time are prohibited imputer predictors; numeric-only A1 may not capture these associations",
                evidence_status="COMPATIBLE_NOT_PROVEN",
            ),
            dict(
                mechanism="MNAR",
                observed_evidence="Unobserved missing measurements cannot be directly compared with their unavailable truth",
                compatible_hypothesis="Dependence on unavailable values remains possible",
                limitations="MAR versus MNAR cannot be distinguished conclusively from these observations",
                evidence_status="NOT_IDENTIFIABLE_FROM_OBSERVED_DATA",
            ),
            dict(
                mechanism="SYSTEMATIC_RULE_BASED_MASKING",
                observed_evidence="TASK07 guard masks AFTER_START/UNKNOWN weather, preserving earlier missing causes",
                compatible_hypothesis="Deterministic availability policy explains substantial guarded block missingness",
                limitations="This is not natural collection missingness and does not verify publication/access timestamps",
                evidence_status="VERIFIED_PIPELINE_RULE",
            ),
        ],
    )
    indexed = {
        p: features.loc[features.partition.eq(p)].set_index("feature")
        for p in ["TRAIN", "VALIDATION"]
    }
    shift = []
    for f in base:
        t, v = indexed["TRAIN"].loc[f], indexed["VALIDATION"].loc[f]
        shift.append(
            dict(
                feature=f,
                train_natural_percentage=t.natural_missing_percentage,
                validation_natural_percentage=v.natural_missing_percentage,
                natural_difference_percentage_points=v.natural_missing_percentage
                - t.natural_missing_percentage,
                train_guarded_percentage=t.guarded_missing_percentage,
                validation_guarded_percentage=v.guarded_missing_percentage,
                guarded_difference_percentage_points=v.guarded_missing_percentage
                - t.guarded_missing_percentage,
                train_observed_support=int(t.observed_cells),
                validation_observed_support=int(v.observed_cells),
                difference_direction="VALIDATION_MINUS_TRAIN",
            )
        )
    shift = table("missingness_partition_shift", shift)
    prior_rep = pd.read_csv(TABLE / "sampling_representativeness.csv")
    prior_source = prior_rep.loc[prior_rep.variable.eq("Source")].to_dict(
        "records"
    )
    write_json(
        AUDIT / "prior_shift_evidence.json",
        dict(
            source="TASK06 sampling_representativeness.csv; TASK04 accepted temporal split; TASK03 diagnostics retained",
            source_marginals=prior_source,
            prior_population_source_train_validation_tvd=project[
                "accepted_temporal_split"
            ]["source_train_validation_tvd"],
        ),
    )
    flags = load(
        ROOT / guarded["files"]["VALIDITY_FLAGS"]["path"],
        access,
        "existing validity flags for eligibility counts only",
    )
    eligible = frames["TRAIN"].notna().copy()
    for row in flags.loc[
        flags.partition.eq("TRAIN")
        & flags.category.isin(
            ["HARD_INVALID", "SUSPICIOUS", "PARSING_ERROR", "CATEGORY_REVIEW"]
        )
    ].itertuples():
        eligible.loc[int(row.raw_row_index), row.feature] = False
    feasibility = []
    constraints = {
        "Start_Lat": "[-90,90] degrees; State/location joint plausibility",
        "Start_Lng": "[-180,180] degrees; State/location joint plausibility",
        "Humidity(%)": "[0,100]",
        "Pressure(in)": "Strictly positive; unit inches",
        "Visibility(mi)": "Nonnegative miles",
        "Wind_Speed(mph)": "Nonnegative mph; 703.1 mph remains suspicious",
        "Precipitation(in)": "Nonnegative inches; many zeros; accumulation convention unverified",
    }
    for f in base:
        row = indexed["TRAIN"].loc[f]
        numeric = types[f] == "numerical"
        boolean = types[f] == "boolean"
        n = int(frames["TRAIN"][f].nunique(dropna=True))
        baseline = (
            "Median"
            if numeric
            else "Mode only if missing"
            if boolean
            else "Mode; train-learned unknown fallback"
        )
        risk = (
            "Extreme guarded missingness; block missingness may require extrapolation"
            if row.guarded_missing_percentage >= 50
            else "Train/validation distribution shift; fit only on train"
        )
        if f in ["Precipitation(in)", "Visibility(mi)"]:
            risk += "; IQR=0, median increases dominant-value concentration"
        if f == "Wind_Speed(mph)":
            risk += "; suspicious 703.1 mph can influence regressions/scalers and is excluded from benchmark truth"
        feasibility.append(
            dict(
                feature=f,
                feature_type=types[f],
                observed_train_count=int(row.observed_cells),
                natural_missing_percentage=row.natural_missing_percentage,
                guarded_missing_percentage=row.guarded_missing_percentage,
                all_missing=int(row.observed_cells) == 0,
                zero_variance=n == 1,
                unique_observed_values=n,
                baseline_imputation_candidate=baseline,
                advanced_imputation_candidate="IterativeImputer numerical branch only"
                if numeric
                else "Same mode method as baseline",
                physical_domain_constraints=constraints.get(
                    f,
                    "Preserve valid category/Boolean domain; no ordinal continuous category imputation",
                ),
                imputation_risks=risk,
                eligible_observed_train_truth_cells=int(eligible[f].sum()),
                preliminary_recommendation="No fill needed unless later controlled benchmark masks this feature"
                if int(row.total_missing_cells) == 0
                else "Compare B0/A1 on shared eligible masks; retain No-Weather control; no automatic exclusion",
            )
        )
    feasibility = table("imputation_feasibility", feasibility)
    # TEST information comes exclusively from existing TASK06 aggregate counts.
    stored = pd.read_csv(TABLE / "working_dataset_missingness.csv")
    natural = (
        stored.loc[stored.scope.eq("BASE_29_CANDIDATES")]
        .set_index("partition")
        .missing_cells.astype(int)
    )
    check(
        "Prepared natural counts equal stored TASK06 TRAIN/VALIDATION aggregate counts",
        int(natural["TRAIN"])
        == int(masks["TRAIN"]["NATURAL_MISSING"].values.sum())
        and int(natural["VALIDATION"])
        == int(masks["VALIDATION"]["NATURAL_MISSING"].values.sum()),
    )
    eligible_counts = dict(
        all_29=int(eligible.values.sum()),
        numerical_9=int(eligible[NUMERICAL].values.sum()),
        numerical_weather_7=int(
            eligible[[f for f in NUMERICAL if f in weather]].values.sum()
        ),
    )
    rows = []
    for scope, nrows, existing, guard_count in [
        (
            "TRAIN",
            150000,
            int(natural["TRAIN"]),
            int(masks["TRAIN"]["GUARDED"].values.sum()),
        ),
        (
            "DEVELOPMENT",
            200000,
            int(natural["TRAIN"] + natural["VALIDATION"]),
            int(
                masks["TRAIN"]["GUARDED"].values.sum()
                + masks["VALIDATION"]["GUARDED"].values.sum()
            ),
        ),
        ("WORKING_DATASET", 250000, int(natural.sum()), None),
    ]:
        for width in [29, 35]:
            conditional = width == 35
            denominator = nrows * width
            for rate in ["0.05", "0.055", "0.10"]:
                required = required_cells(existing, denominator, rate)
                rows.append(
                    dict(
                        scope=scope
                        + "_"
                        + str(width)
                        + ("_CONDITIONAL" if conditional else ""),
                        rows=nrows,
                        features=width,
                        denominator_cells=denominator,
                        denominator_definition=f"{nrows} real rows x {width} candidate features",
                        target_fraction=rate,
                        target_percentage=float(rate) * 100,
                        existing_eligible_natural_missing_cells=existing,
                        existing_injected_cells=0,
                        timestamp_cells_counted_as_eligible_missing=0,
                        required_additional_cells=required,
                        post_injection_natural_plus_injected_percentage=100
                        * (existing + required)
                        / denominator,
                        current_guarded_percentage=100
                        * guard_count
                        / denominator
                        if guard_count is not None
                        else "NOT_MEASURED_TEST_NOT_PREPARED",
                        guarded_percentage_after_planned_injection=100
                        * (guard_count + required)
                        / denominator
                        if guard_count is not None
                        else "NOT_MEASURED_TEST_NOT_PREPARED",
                        train_guarded_percentage_after_planned_injection_29=100
                        * (
                            int(masks["TRAIN"]["GUARDED"].values.sum())
                            + required
                        )
                        / (150000 * 29),
                        eligible_train_numerical_cells=eligible_counts[
                            "numerical_9"
                        ],
                        eligible_train_numerical_weather_cells=eligible_counts[
                            "numerical_weather_7"
                        ],
                        feasible_train_only_numerical=required
                        <= eligible_counts["numerical_9"],
                        feasible_preferred_weather_numerical=required
                        <= eligible_counts["numerical_weather_7"],
                        selection_and_application="NONE; feasibility arithmetic only; no mask keys/truth created",
                        estimate_status="CONDITIONAL_ONLY: six new cyclical features assumed complete; actual 35-feature missingness PENDING"
                        if conditional
                        else "EXACT_COUNT_PLANNING_ON_LOCKED_29_SCOPE",
                    )
                )
    injection = table("injection_feasibility", rows)
    check(
        "Injection arithmetic uses explicit denominators and excludes timestamp-masked counts",
        injection.denominator_cells.eq(
            injection.rows * injection.features
        ).all()
        and injection.timestamp_cells_counted_as_eligible_missing.eq(0).all(),
    )
    check(
        "Minimum 5% whole-working 29-feature requirement is 124546 TRAIN-only cells",
        int(
            injection.loc[
                (injection.scope == "WORKING_DATASET_29")
                & (injection.target_fraction == "0.05"),
                "required_additional_cells",
            ].item()
        )
        == 124546,
    )
    imputation_plan, injection_plan = build_plans(injection, eligible_counts)
    check(
        "Imputer predictor plan excludes targets and metadata",
        set(imputation_plan["primary_numerical_predictors"]) <= set(base)
        and not set(imputation_plan["primary_numerical_predictors"])
        & set(imputation_plan["forbidden_predictors"]),
    )
    write_json(
        ROOT / "configs/imputation_experiment_plan.json", imputation_plan
    )
    write_json(
        ROOT / "configs/missingness_injection_plan.json", injection_plan
    )
    # Visualization subsample only. It does not change analytical membership or missingness.
    visual_positions = np.sort(
        np.random.default_rng(42).choice(150000, size=2000, replace=False)
    )
    write_json(
        AUDIT / "visualization_sample.json",
        dict(
            seed=42,
            rows=2000,
            analytical_train_rows=150000,
            raw_row_indices=frames["TRAIN"]
            .index.to_numpy()[visual_positions]
            .tolist(),
            feature_order=base,
        ),
    )
    from missingness_figures import create

    figures, dendrogram = create(
        masks["TRAIN"],
        correlations,
        visual_positions,
        features,
        row_distribution,
        causes,
        patterns,
    )
    write_json(AUDIT / "dendrogram_specification.json", dendrogram)
    check(
        "All five mandatory missingness plots and five additional plots generated",
        len(figures) == 10
        and all(
            (ROOT / "reports/figures/missingness" / f).exists()
            for f in figures
        ),
    )
    check(
        "Natural/guarded visualization uses identical 2000 TRAIN rows and column order",
        masks["TRAIN"]["NATURAL_MISSING"]
        .iloc[visual_positions]
        .index.equals(masks["TRAIN"]["GUARDED"].iloc[visual_positions].index),
    )
    check(
        "Protected reports, policies and lock manifest remain byte-identical",
        all(sha(Path(p)) == h for p, h in hashes.items()),
    )
    check(
        "All guarded data and metadata checksums unchanged after analysis",
        all(
            sha(ROOT / v["path"]) == v["sha256"]
            for v in guarded["files"].values()
        ),
    )
    check(
        "Content access restricted to prepared development artifacts; no TEST/working raw reader",
        all(
            "data/interim/prepared" in str(x["path"]).replace("\\", "/")
            and "test" not in str(x["path"]).lower()
            for x in access
        ),
    )
    write_json(
        AUDIT / "input_access_log.json",
        dict(
            operations=access,
            raw_csv_reads=0,
            full_duckdb_reads=0,
            test_content_reads=0,
            raw_partition_reads=0,
            imputer_fits=0,
            artificial_cell_masks_created=0,
        ),
    )
    summary = dict(
        task="TASK-08",
        status="COMPLETE_WITH_WARNINGS",
        dataset_version="WORKING_DATASET_V1",
        dataset_lock_verified=True,
        train_rows=150000,
        validation_rows=50000,
        candidate_features=29,
        train_natural_missing_cells=int(
            masks["TRAIN"]["NATURAL_MISSING"].values.sum()
        ),
        train_timestamp_masked_cells=int(
            masks["TRAIN"]["TIMESTAMP_MASKED"].values.sum()
        ),
        train_guarded_missing_cells=int(
            masks["TRAIN"]["GUARDED"].values.sum()
        ),
        validation_guarded_missing_cells=int(
            masks["VALIDATION"]["GUARDED"].values.sum()
        ),
        eligible_train_counts=eligible_counts,
        top_natural_group_associations=evidence,
        largest_natural_shift=shift.loc[
            shift.natural_difference_percentage_points.abs().idxmax()
        ].to_dict(),
        largest_guarded_shift=shift.loc[
            shift.guarded_difference_percentage_points.abs().idxmax()
        ].to_dict(),
        generated_tables=NAMES,
        generated_figures=figures,
        validation=checks,
        passed_checks=len(checks),
        failed_checks=0,
        resources=resource.result(),
        source_prepared_manifest_sha256=sha(
            ROOT / "configs/guarded_dataset_manifest.json"
        ),
        raw_csv_accessed=False,
        full_duckdb_accessed=False,
        test_content_accessed=False,
        raw_partitions_accessed=False,
        imputation_executed=False,
        injection_executed=False,
        encoding_executed=False,
        scaling_executed=False,
        model_training_executed=False,
        planned_35_missingness="PENDING",
        limitations=[
            "MCAR/MAR/MNAR mechanisms cannot be established from descriptive associations alone.",
            "Guarded weather correlation is partly imposed by the deterministic timestamp rule.",
            "Whole-working TEST natural counts are reused from TASK06; TEST guarded missingness remains unmeasured.",
            "35-feature estimates assume six complete new features and are conditional only.",
            "All imputation/injection performance, runtime and pilot outcomes are NOT_MEASURED.",
        ],
    )
    from missingness_report import report, terminal_summary

    report(
        summary,
        features,
        row_distribution,
        causes,
        patterns,
        mechanisms,
        shift,
        feasibility,
        injection,
        imputation_plan,
        injection_plan,
    )
    write_json(TASK / "TASK_08_SUMMARY.json", summary)
    terminal = terminal_summary(
        summary, features, row_distribution, patterns, injection
    )
    (TASK / "TASK_08_TERMINAL.txt").write_text(terminal, encoding="utf-8")
    print(terminal)
    logging.info(
        "TASK08 complete; no TASK09 injection or mask generation performed"
    )


if __name__ == "__main__":
    sys.addaudithook(scope_guard)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(TASK / "TASK_08_RUN.log", encoding="utf-8"),
        ],
    )
    spec = importlib.util.spec_from_file_location(
        "resources", ROOT / "src/01_validate_raw_dataset.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    try:
        with module.ResourceMonitor() as resource:
            execute(resource)
    except Exception as exc:
        logging.exception("TASK08 failed")
        write_json(
            TASK / "TASK_08_FAILURE.json",
            dict(status="FAILED", error=str(exc)),
        )
        raise
