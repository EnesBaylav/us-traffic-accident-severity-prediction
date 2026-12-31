"""TASK09: TRAIN-only experimental views and evaluator-only truth artifacts."""

import hashlib
import importlib.util
import json
import logging
import platform
import subprocess
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from controlled_missingness import (
    ACADEMIC_ID,
    NUM_WEATHER,
    block_keys,
    chronological_membership,
    eligibility,
    inject,
    latitude_weights,
    sample_cells,
    scenario_keys,
    validate_injection,
)
from imputation_experiment_io import (
    FitTransformReader,
    ReconstructionInputReader,
    load_evaluation_truth,
)
from missingness_methods import CAUSES, reconstruct

ROOT = Path(__file__).resolve().parents[1]
INJECTION = ROOT / "data/interim/injection"
BENCHMARK = ROOT / "data/interim/reconstruction_benchmark"
TASK = ROOT / "reports/tasks"
TABLE = ROOT / "reports/tables"
NAMES = [
    "academic_injection_summary",
    "injection_feature_distribution",
    "injection_missingness_reconciliation",
    "academic_missingness_compliance",
    "reconstruction_split_summary",
    "reconstruction_scenario_summary",
    "reconstruction_feature_support",
]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    return value


def dump(path, value):
    path.write_text(
        json.dumps(clean(value), indent=2, ensure_ascii=False, allow_nan=False)
        + "\n",
        encoding="utf-8",
    )


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def literal(path):
    return "'" + str(path).replace("'", "''") + "'"


def table(name, records):
    frame = (
        records if isinstance(records, pd.DataFrame) else pd.DataFrame(records)
    )
    frame.to_csv(
        TABLE / (name + ".csv"),
        index=False,
        encoding="utf-8-sig",
        na_rep="N/A",
    )
    return frame


def write_parquet(frame, path, role):
    path.parent.mkdir(parents=True, exist_ok=True)
    with duckdb.connect() as db:
        db.register("export_frame", frame)
        db.execute(
            f"COPY export_frame TO {literal(path.as_posix())} (FORMAT PARQUET, COMPRESSION ZSTD)"
        )
        restored = db.execute(
            f"SELECT * FROM read_parquet({literal(path.as_posix())})"
        ).df()
        schema = db.execute(
            f"DESCRIBE SELECT * FROM read_parquet({literal(path.as_posix())})"
        ).fetchall()
    if list(frame) != list(restored) or not frame.reset_index(
        drop=True
    ).isna().equals(restored.isna()):
        raise RuntimeError(
            "Parquet round-trip schema/missingness changed: " + str(path)
        )
    for f in frame:
        keep = frame[f].notna().to_numpy()
        pd.testing.assert_series_equal(
            frame[f].reset_index(drop=True).loc[keep].reset_index(drop=True),
            restored[f].loc[keep].reset_index(drop=True),
            check_dtype=False,
            check_names=False,
        )
    return dict(
        path=path.relative_to(ROOT).as_posix(),
        rows=len(frame),
        columns=len(frame.columns),
        role=role,
        bytes=path.stat().st_size,
        sha256=sha(path),
        schema=[dict(name=v[0], type=v[1]) for v in schema],
        schema_fingerprint=hashlib.sha256(
            json.dumps([(r[0], r[1]) for r in schema]).encode()
        ).hexdigest(),
    )


def load_train_artifact(guarded, key, access, columns="*"):
    if key not in ["TRAIN", "TRAIN_METADATA", "PROVENANCE", "VALIDITY_FLAGS"]:
        raise PermissionError(
            "Only TRAIN inputs and existing TRAIN audit metadata allowed"
        )
    path = ROOT / guarded["files"][key]["path"]
    predicate = (
        " WHERE partition='TRAIN'"
        if key in ["PROVENANCE", "VALIDITY_FLAGS"]
        else ""
    )
    access.append(
        dict(
            operation="READ_TRAIN_PREPARED",
            path=path.relative_to(ROOT).as_posix(),
            projection=columns,
            predicate=predicate,
        )
    )
    with duckdb.connect() as db:
        return db.execute(
            f"SELECT {columns} FROM read_parquet({literal(path.as_posix())}){predicate}"
        ).df()


def scope_guard(event, args):
    if event == "open" and args and isinstance(args[0], (str, bytes)):
        p = str(args[0]).lower()
        if (
            p.endswith("us_accidents_march23.csv")
            or ".duckdb" in p
            or p.endswith("_raw.parquet")
            or p.endswith("validation_guarded.parquet")
            or p.endswith("test_guarded.parquet")
            or p.endswith("validation_metadata.parquet")
        ):
            raise PermissionError(
                "TASK09 forbids raw/full audit/VALIDATION/TEST file opens"
            )


def temporal_group_risk(train, fit_ids, evaluation_ids, access):
    path = ROOT / "data/interim/quality/potential_repeated_incidents.parquet"
    # This existing metadata manifest is explicitly requested for split risk.
    # No source feature values, labels or new fuzzy matching are read/computed.
    access.append(
        dict(
            operation="EXISTING_STRICT_CANDIDATE_KEY_INTERSECTION",
            path=path.relative_to(ROOT).as_posix(),
            projection="raw_row_index, group_id only, filtered to selected TRAIN",
        )
    )
    membership = pd.DataFrame(
        {
            "raw_row_index": np.concatenate([fit_ids, evaluation_ids]),
            "role": ["FIT"] * len(fit_ids)
            + ["EVALUATION"] * len(evaluation_ids),
        }
    )
    with duckdb.connect() as db:
        db.register("membership", membership)
        selected = db.execute(
            f"SELECT p.raw_row_index,p.group_id,m.role FROM read_parquet({literal(path.as_posix())}) p JOIN membership m USING(raw_row_index)"
        ).df()
    groups = selected.groupby("group_id").role.nunique()
    return dict(
        existing_strict_candidate_manifest=path.relative_to(ROOT).as_posix(),
        manifest_sha256=sha(path),
        selected_train_candidate_members=len(selected),
        touched_groups=int(len(groups)),
        cross_internal_partition_strict_candidate_groups=int(
            groups.gt(1).sum()
        ),
        full_relaxed_internal_boundary_matching="NOT_MEASURED; existing TASK05 relaxed windows cover global split boundaries only",
        interpretation="Potential incident similarity is not confirmed identity; no exclusion, relocation or new fuzzy matching performed",
    )


def execute(resource):
    for d in [INJECTION, BENCHMARK]:
        d.mkdir(parents=True, exist_ok=True)
    guarded = read_json(ROOT / "configs/guarded_dataset_manifest.json")
    working = read_json(ROOT / "configs/working_dataset_manifest.json")
    policy = read_json(ROOT / "configs/feature_policy.json")
    read_json(ROOT / "configs/experiment_protocol.json")
    comparison = read_json(ROOT / "configs/imputation_experiment_plan.json")
    plan = read_json(ROOT / "configs/missingness_injection_plan.json")
    pd.read_csv(TABLE / "injection_feasibility.csv")
    pd.read_csv(TABLE / "imputation_feasibility.csv")
    (TASK / "TASK_08_REPORT.md").read_text(encoding="utf-8")
    protected = [
        p
        for p in (ROOT / "reports").rglob("*")
        if p.is_file()
        and not p.name.startswith("TASK_09")
        and p.stem not in NAMES
        and "injection" not in p.parts
    ]
    protected += [
        p
        for p in (ROOT / "configs").glob("*.json")
        if p.name
        not in [
            "injection_experiment_manifest.json",
            "reconstruction_benchmark_manifest.json",
        ]
    ]
    hashes = {str(p): sha(p) for p in protected}
    source_keys = ["TRAIN", "TRAIN_METADATA", "PROVENANCE", "VALIDITY_FLAGS"]
    original_stats = {
        v["path"]: (
            (ROOT / v["path"]).stat().st_size,
            (ROOT / v["path"]).stat().st_mtime_ns,
        )
        for v in guarded["files"].values()
    }
    original_stats.update(
        {
            v["path"]: (
                (ROOT / v["path"]).stat().st_size,
                (ROOT / v["path"]).stat().st_mtime_ns,
            )
            for k, v in working["files"].items()
            if k in ["TRAIN", "VALIDATION", "TEST"]
        }
    )
    checks = []

    def check(name, condition):
        checks.append(dict(check=name, status="PASS" if condition else "FAIL"))
        if not condition:
            raise RuntimeError("Critical validation failed: " + name)

    check(
        "WORKING_DATASET_V1 remains LOCKED and guarded source manifest matches",
        working["lock_status"] == "LOCKED"
        and working["dataset_version"] == "WORKING_DATASET_V1"
        and sha(ROOT / "configs/working_dataset_manifest.json")
        == guarded["source_manifest_sha256"],
    )
    check(
        "TRAIN source and audit checksums match guarded manifest",
        all(
            sha(ROOT / guarded["files"][k]["path"])
            == guarded["files"][k]["sha256"]
            for k in source_keys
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
            "test_task09_injection.py",
        ],
        capture_output=True,
        text=True,
        cwd=ROOT,
    )
    dump(
        INJECTION / "fixture_results.json",
        dict(
            command="python -m unittest discover -s tests -p test_task09_injection.py",
            returncode=fixture.returncode,
            output=fixture.stdout + fixture.stderr,
        ),
    )
    check(
        "Eligibility, mask uniqueness, provenance, timestamp ties, blocks and truth-gate fixtures pass",
        fixture.returncode == 0,
    )
    access = []
    base = guarded["feature_columns"]
    weather = policy["conditional_weather_features"]
    train = (
        load_train_artifact(guarded, "TRAIN", access)
        .set_index("raw_row_index")
        .sort_index()[base]
    )
    metadata = (
        load_train_artifact(
            guarded,
            "TRAIN_METADATA",
            access,
            "raw_row_index, Start_Time, Weather_Availability_Group",
        )
        .set_index("raw_row_index")
        .reindex(train.index)
    )
    old_prov = load_train_artifact(guarded, "PROVENANCE", access)
    flags = load_train_artifact(guarded, "VALIDITY_FLAGS", access)
    old_masks = reconstruct(train, old_prov)
    check(
        "TRAIN has 150000 unique rows and exactly 29 approved features",
        len(train) == 150000 and train.index.is_unique and len(base) == 29,
    )
    check(
        "Original natural/invalid/timestamp counts match prior tasks",
        int(old_masks["NATURAL_MISSING"].values.sum()) == 211695
        and int(old_masks["INVALID_TO_MISSING"].values.sum()) == 0
        and int(old_masks["TIMESTAMP_MASKED"].values.sum()) == 566379,
    )
    all_eligible = eligibility(train, metadata, flags, weather)
    e = all_eligible[NUM_WEATHER]
    check(
        "Eligible numerical weather pool exactly 424324 observed valid cells",
        int(e.values.sum())
        == 424324
        == plan["eligible_train_counts"]["numerical_weather_7"],
    )
    suspicious = flags.loc[flags.category.eq("SUSPICIOUS")]
    check(
        "703.1 mph suspicious wind and all flagged cells excluded from eligible truth",
        all(
            not all_eligible.loc[int(r.raw_row_index), r.feature]
            for r in suspicious.itertuples()
            if r.feature in weather
        ),
    )
    logging.info(
        "Selecting exactly 124546 academic cells uniformly from eligible TRAIN weather pool"
    )
    akeys = sample_cells(e, 124546, 42)
    check(
        "Academic masks deterministic with seed 42",
        akeys.equals(sample_cells(e, 124546, 42)),
    )
    academic, amask, atruth = inject(train, akeys, ACADEMIC_ID)
    check(
        "Exactly 124546 unique academic mask keys, only seven allowed weather features",
        len(amask) == 124546
        and not amask.duplicated(["raw_row_index", "feature_name"]).any()
        and set(amask.feature_name) <= set(NUM_WEATHER),
    )
    check(
        "Academic observed/eligible values and original rows preserved; truth round-trips",
        validate_injection(train, academic, akeys, atruth, all_eligible),
    )
    added = akeys.rename(columns={"feature_name": "feature"}).assign(
        partition="TRAIN", cause="INJECTED_MISSING"
    )
    aprovenance = pd.concat([old_prov, added], ignore_index=True).assign(
        experiment_id=ACADEMIC_ID
    )
    a_masks = reconstruct(academic, aprovenance)
    check(
        "All academic missingness causes exclusive and reconcile",
        int(a_masks["GUARDED"].values.sum()) == 902620
        and all(
            int(a_masks[c].values.sum()) == v
            for c, v in zip(CAUSES, [211695, 0, 566379, 124546])
        ),
    )
    check(
        "Natural/invalid/timestamp missingness untouched by injection",
        all(a_masks[c].equals(old_masks[c]) for c in CAUSES[:3]),
    )
    afiles = {
        "TRAIN_FEATURES": write_parquet(
            academic.reset_index(),
            INJECTION / "train_academic_injected.parquet",
            "FIT_TRANSFORM_FEATURES_WITH_AUDIT_INDEX",
        ),
        "MASK": write_parquet(
            amask,
            INJECTION / "academic_injection_mask.parquet",
            "AUDIT_EVALUATION_ONLY",
        ),
        "TRUTH": write_parquet(
            atruth,
            INJECTION / "academic_injection_truth.parquet",
            "EVALUATION_ONLY_TRUTH_NEVER_FIT",
        ),
        "PROVENANCE": write_parquet(
            aprovenance,
            INJECTION / "academic_missingness_provenance.parquet",
            "AUDIT_ONLY_NOT_PREDICTORS",
        ),
    }
    feature_distribution = []
    for f in NUM_WEATHER:
        count = int(akeys.feature_name.eq(f).sum())
        feature_distribution.append(
            dict(
                experiment_id=ACADEMIC_ID,
                feature=f,
                eligible_cells=int(e[f].sum()),
                injected_cells=count,
                masking_percentage_among_eligible=100
                * count
                / int(e[f].sum()),
                original_observed_cells=int(train[f].notna().sum()),
                remaining_observed_cells=int(academic[f].notna().sum()),
                global_sampling_fraction=124546 / 424324,
                selection="Uniform WOR across all eligible row-feature pairs; no per-feature quotas",
            )
        )
    feature_distribution = table(
        "injection_feature_distribution", feature_distribution
    )
    check(
        "Academic feature masking counts sum to global injection count",
        int(feature_distribution.injected_cells.sum()) == 124546,
    )
    reconciliation = []
    for c in CAUSES:
        reconciliation.append(
            dict(
                experiment_id=ACADEMIC_ID,
                cause=c,
                before_cells=int(old_masks[c].values.sum()),
                after_cells=int(a_masks[c].values.sum()),
            )
        )
    reconciliation.append(
        dict(
            experiment_id=ACADEMIC_ID,
            cause="TOTAL_MISSING",
            before_cells=int(old_masks["GUARDED"].values.sum()),
            after_cells=int(a_masks["GUARDED"].values.sum()),
        )
    )
    reconciliation = table(
        "injection_missingness_reconciliation", reconciliation
    )
    academic_summary = table(
        "academic_injection_summary",
        [
            dict(
                experiment_id=ACADEMIC_ID,
                train_rows=150000,
                features=29,
                eligible_weather_cells=424324,
                injected_cells=124546,
                natural_missing_cells=211695,
                invalid_to_missing_cells=0,
                timestamp_masked_cells=566379,
                total_train_missing_cells=902620,
                guarded_plus_injected_percentage=100 * 902620 / (150000 * 29),
                injected_fraction_of_eligible_pool=124546 / 424324,
                synthetic_records=0,
                imputation_executed=False,
                random_seed=42,
            )
        ],
    )
    compliance = table(
        "academic_missingness_compliance",
        [
            dict(
                scope="WORKING_DATASET_29_PRE_ENGINEERING",
                rows=250000,
                features=29,
                denominator_cells=7250000,
                target_percentage=5,
                existing_natural_cells=237954,
                injected_cells_counted=124546,
                benchmark_cells_counted=0,
                timestamp_cells_counted=0,
                natural_plus_injected_cells=362500,
                natural_plus_injected_percentage=5.0,
                additional_cells_needed=0,
                status="PASS_SCOPED_29_PRE_ENGINEERING",
            ),
            dict(
                scope="PLANNED_35_CONDITIONAL_ONLY",
                rows=250000,
                features=35,
                denominator_cells=8750000,
                target_percentage=5,
                existing_natural_cells=237954,
                injected_cells_counted=124546,
                benchmark_cells_counted=0,
                timestamp_cells_counted=0,
                natural_plus_injected_cells=362500,
                natural_plus_injected_percentage=100 * 362500 / 8750000,
                additional_cells_needed=75000,
                status="CONDITIONAL_SHORTFALL; ACTUAL_ENGINEERED_MISSINGNESS_PENDING",
            ),
        ],
    )
    check(
        "Working 29-feature natural+injected missingness exactly 362500 / 7250000 = 5%",
        237954 + len(amask) == 362500 and 362500 / 7250000 == 0.05,
    )
    logging.info(
        "Creating timestamp-tie-preserving internal 80/20 chronological memberships"
    )
    fit_ids, evaluation_ids, boundary = chronological_membership(metadata)
    check(
        "Internal fit/evaluation disjoint and complete TRAIN partition",
        not set(fit_ids) & set(evaluation_ids)
        and set(fit_ids) | set(evaluation_ids) == set(train.index),
    )
    times = pd.to_datetime(metadata.Start_Time, format="mixed", errors="raise")
    check(
        "Internal chronology strict and identical timestamps never split",
        times.loc[fit_ids].max() < times.loc[evaluation_ids].min()
        and times.loc[fit_ids].max() < boundary,
    )
    group_risk = temporal_group_risk(train, fit_ids, evaluation_ids, access)
    dump(BENCHMARK / "existing_incident_group_risk.json", group_risk)
    memberships = {
        "FIT": write_parquet(
            pd.DataFrame({"raw_row_index": fit_ids}),
            BENCHMARK / "internal_fit_membership.parquet",
            "MEMBERSHIP_ONLY",
        ),
        "EVALUATION": write_parquet(
            pd.DataFrame({"raw_row_index": evaluation_ids}),
            BENCHMARK / "internal_evaluation_membership.parquet",
            "MEMBERSHIP_ONLY",
        ),
    }
    split_rows = []
    for role, ids in [("FIT", fit_ids), ("EVALUATION", evaluation_ids)]:
        split_rows.append(
            dict(
                role=role,
                rows=len(ids),
                fraction=len(ids) / 150000,
                min_Start_Time=times.loc[ids].min().isoformat(),
                max_Start_Time=times.loc[ids].max().isoformat(),
                boundary_timestamp=boundary.isoformat(),
                timestamp_tie_policy="All boundary timestamp rows go to evaluation",
                strict_candidate_cross_partition_groups=group_risk[
                    "cross_internal_partition_strict_candidate_groups"
                ],
                relaxed_risk="NOT_MEASURED; no new matching",
            )
        )
    split_summary = table("reconstruction_split_summary", split_rows)
    evaluation = train.loc[evaluation_ids].copy()
    ev_eligible = all_eligible.loc[evaluation_ids]
    scenarios, scenario_views, scenario_masks = {}, {}, {}
    scenario_rows, support = [], []
    r1_keys, budgets = scenario_keys(
        ev_eligible, evaluation.Start_Lat, "R1_MCAR_CELL"
    )
    r2_keys, budgets2 = scenario_keys(
        ev_eligible, evaluation.Start_Lat, "R2_MAR_CELL"
    )
    r3_keys, complete_pool, selected_blocks = block_keys(ev_eligible, weather)
    check(
        "R1 and R2 preserve exactly identical per-feature budgets",
        budgets == budgets2
        and r1_keys.feature_name.value_counts()
        .sort_index()
        .equals(r2_keys.feature_name.value_counts().sort_index()),
    )
    check(
        "R1 deterministic per-feature seed streams",
        r1_keys.equals(
            scenario_keys(ev_eligible, evaluation.Start_Lat, "R1_MCAR_CELL")[0]
        ),
    )
    check(
        "R2 deterministic weighted per-feature seed streams",
        r2_keys.equals(
            scenario_keys(ev_eligible, evaluation.Start_Lat, "R2_MAR_CELL")[0]
        ),
    )
    check(
        "R3 deterministic complete-weather row selection",
        r3_keys.equals(block_keys(ev_eligible, weather)[0]),
    )
    check(
        "R3 selected rows complete, eligible and nine cells per selected row",
        ev_eligible.loc[selected_blocks, weather].all().all()
        and len(r3_keys) == 9 * len(selected_blocks)
        and r3_keys.groupby("raw_row_index")
        .feature_name.nunique()
        .eq(9)
        .all(),
    )
    for experiment_id, keys in [
        ("R1_MCAR_CELL", r1_keys),
        ("R2_MAR_CELL", r2_keys),
        ("R3_WEATHER_BLOCK", r3_keys),
    ]:
        logging.info(
            "Creating %s independent masked evaluation and evaluation-only truth",
            experiment_id,
        )
        masked, mask, truth = inject(evaluation, keys, experiment_id)
        check(
            experiment_id
            + " eligible original truth and only selected cells changed",
            validate_injection(evaluation, masked, keys, truth, ev_eligible),
        )
        check(
            experiment_id + " no academic or other scenario masks accumulated",
            int(masked.isna().values.sum())
            == int(evaluation.isna().values.sum()) + len(keys),
        )
        scenario_views[experiment_id] = masked
        scenario_masks[experiment_id] = mask
        files = {
            "EVALUATION_FEATURES": write_parquet(
                masked.reset_index(),
                BENCHMARK / experiment_id / "masked_evaluation.parquet",
                "FIT_TRANSFORM_FEATURES_WITH_AUDIT_INDEX",
            ),
            "MASK": write_parquet(
                mask,
                BENCHMARK / experiment_id / "mask.parquet",
                "AUDIT_EVALUATION_ONLY",
            ),
            "TRUTH": write_parquet(
                truth,
                BENCHMARK
                / "evaluation_only"
                / experiment_id
                / "truth.parquet",
                "EVALUATION_ONLY_TRUTH_NEVER_FIT",
            ),
        }
        seed_info = dict(
            algorithm="NumPy PCG64",
            master_seed=42,
            feature_streams="SeedSequence([42,1,feature_ordinal_0_to_6])"
            if experiment_id == "R1_MCAR_CELL"
            else "SeedSequence([42,2,feature_ordinal_0_to_6])"
            if experiment_id == "R2_MAR_CELL"
            else "SeedSequence([42,3])",
        )
        specification = dict(
            experiment_id=experiment_id,
            files=files,
            seed_configuration=seed_info,
            source="ORIGINAL_GUARDED_TRAIN_INTERNAL_EVALUATION",
            mask_cells=len(mask),
            masked_rows=int(mask.raw_row_index.nunique()),
            evaluation_rows=len(evaluation),
            rate_denominator="Eligible observed cells within each feature, floor(n/10)"
            if experiment_id != "R3_WEATHER_BLOCK"
            else "Complete eligible nine-weather rows, floor(n/10); nine cells masked together",
            mar_formula="w(latitude)=1+4*clip((latitude-20)/30,0,1); initial p=w/sum(w), weighted WOR. Clip affects weights only. Final inclusion probabilities are not asserted to equal initial normalized weights."
            if experiment_id == "R2_MAR_CELL"
            else "NOT_APPLICABLE",
            predictor_formula_inputs=["Start_Lat"]
            if experiment_id == "R2_MAR_CELL"
            else [],
            reconstruction_performance="NOT_MEASURED; no imputer fitted",
            fit_transform_inputs=[
                guarded["files"]["TRAIN"]["path"],
                memberships["FIT"]["path"],
                files["EVALUATION_FEATURES"]["path"],
            ],
            truth_encoding="original_observed_value is lossless repr(float64) or exact category string; decode by data_type. This is truth serialization, not learned encoding.",
            natural_missingness_mechanism_claim="None; artificial MCAR/MAR-style experiment restricted to eligible observed cells",
        )
        scenarios[experiment_id] = specification
        dump(
            BENCHMARK / experiment_id / "scenario_metadata.json", specification
        )
        scenario_rows.append(
            dict(
                experiment_id=experiment_id,
                evaluation_rows=len(evaluation),
                masked_rows=int(mask.raw_row_index.nunique()),
                masked_cells=len(mask),
                eligible_complete_weather_rows=len(complete_pool)
                if experiment_id == "R3_WEATHER_BLOCK"
                else "NOT_APPLICABLE",
                block_row_rate=100 * len(selected_blocks) / len(complete_pool)
                if experiment_id == "R3_WEATHER_BLOCK" and len(complete_pool)
                else "NOT_APPLICABLE",
                sparse_support_warning=bool(len(complete_pool) < 100)
                if experiment_id == "R3_WEATHER_BLOCK"
                else False,
                independent_from_academic=True,
                independent_not_cumulative=True,
                performance="NOT_MEASURED",
            )
        )
        for f in (
            weather if experiment_id == "R3_WEATHER_BLOCK" else NUM_WEATHER
        ):
            neligible = (
                len(complete_pool)
                if experiment_id == "R3_WEATHER_BLOCK"
                else int(ev_eligible[f].sum())
            )
            count = int(keys.feature_name.eq(f).sum())
            support.append(
                dict(
                    record_type="FEATURE_SUPPORT",
                    experiment_id=experiment_id,
                    feature=f,
                    eligible_cells=neligible,
                    injected_cells=count,
                    realized_masking_percentage=100 * count / neligible
                    if neligible
                    else 0,
                    remaining_eligible_cells=neligible - count,
                    remaining_observed_cells=int(masked[f].notna().sum()),
                    original_observed_cells=int(evaluation[f].notna().sum()),
                    denominator="Eligible observed feature cells"
                    if experiment_id != "R3_WEATHER_BLOCK"
                    else "Complete nine-weather eligible records",
                )
            )
    # Show realized MAR auxiliary distributions, not only the weight formula.
    bands = pd.cut(
        evaluation.Start_Lat,
        bins=[-90, 30, 35, 40, 45, 90],
        labels=["[-90,30]", "(30,35]", "(35,40]", "(40,45]", "(45,90]"],
        include_lowest=True,
    )
    for experiment_id, keys in [
        ("R1_MCAR_CELL", r1_keys),
        ("R2_MAR_CELL", r2_keys),
    ]:
        for f in NUM_WEATHER:
            selected = set(keys.loc[keys.feature_name.eq(f), "raw_row_index"])
            for band in bands.cat.categories:
                ids = evaluation.index[bands.eq(band) & ev_eligible[f]]
                k = sum(i in selected for i in ids)
                support.append(
                    dict(
                        record_type="LATITUDE_BAND",
                        experiment_id=experiment_id,
                        feature=f,
                        latitude_band=str(band),
                        eligible_cells=len(ids),
                        injected_cells=k,
                        realized_masking_percentage=100 * k / len(ids)
                        if len(ids)
                        else "N/A_NO_SUPPORT",
                        mean_sampling_weight=1.0
                        if experiment_id == "R1_MCAR_CELL" and len(ids)
                        else float(
                            latitude_weights(
                                evaluation.loc[ids, "Start_Lat"]
                            ).mean()
                        )
                        if len(ids)
                        else "N/A_NO_SUPPORT",
                        denominator="Eligible feature cells within fixed latitude band; counts sum to feature budget",
                    )
                )
    scenario_summary = table("reconstruction_scenario_summary", scenario_rows)
    support = table("reconstruction_feature_support", support)
    check(
        "Every R1/R2 feature has floor(10% of eligible cells) masks",
        all(
            int(
                support.loc[
                    (support.record_type == "FEATURE_SUPPORT")
                    & (support.experiment_id == sid)
                    & (support.feature == f),
                    "injected_cells",
                ].item()
            )
            == budgets[f]
            for sid in ["R1_MCAR_CELL", "R2_MAR_CELL"]
            for f in NUM_WEATHER
        ),
    )
    check(
        "R3 evaluation rows have all nine weather fields masked",
        scenario_views["R3_WEATHER_BLOCK"]
        .loc[selected_blocks, weather]
        .isna()
        .all()
        .all(),
    )
    # The registered reader cannot access truth or masks; evaluator gate refuses
    # all truth reads until a future predictions-locked receipt exists.
    for sid, specification in scenarios.items():
        reader = FitTransformReader(
            ROOT, specification["fit_transform_inputs"]
        )
        denied = False
        try:
            reader.read(specification["files"]["TRUTH"]["path"])
        except PermissionError:
            denied = True
        check(sid + " truth denied to fit/transform whitelist", denied)
        denied = False
        try:
            load_evaluation_truth(ROOT, specification["files"]["TRUTH"], sid)
        except PermissionError:
            denied = True
        check(
            sid + " evaluator truth denied before predictions are locked",
            denied,
        )
    ar = FitTransformReader(ROOT, [afiles["TRAIN_FEATURES"]["path"]])
    denied = False
    try:
        ar.read(afiles["TRUTH"]["path"])
    except PermissionError:
        denied = True
    check("Academic truth excluded from feature input registry", denied)
    all_files = (
        list(afiles.values())
        + list(memberships.values())
        + [f for spec in scenarios.values() for f in spec["files"].values()]
    )
    check(
        "All exported Parquet checksums verified after lossless round-trip",
        all(sha(ROOT / f["path"]) == f["sha256"] for f in all_files),
    )
    check(
        "Original TRAIN metadata and features unchanged: labels stay linked by immutable source row index",
        all(
            sha(ROOT / guarded["files"][k]["path"])
            == guarded["files"][k]["sha256"]
            for k in source_keys
        ),
    )
    check(
        "VALIDATION/TEST and all source file stats unchanged without content opens",
        all(
            ((ROOT / p).stat().st_size, (ROOT / p).stat().st_mtime_ns) == v
            for p, v in original_stats.items()
        ),
    )
    check(
        "Prior task artifacts and configs preserved",
        all(sha(Path(p)) == v for p, v in hashes.items()),
    )
    from injection_figures import create

    figures = create(
        train,
        academic,
        academic_summary,
        feature_distribution,
        evaluation,
        scenario_masks,
        weather,
    )
    check(
        "Seven requested tables and four figures exist",
        all((TABLE / (n + ".csv")).exists() for n in NAMES)
        and len(figures) == 4
        and all(
            (ROOT / "reports/figures/injection" / n).exists() for n in figures
        ),
    )
    versions = dict(
        python=platform.python_version(),
        numpy=np.__version__,
        pandas=pd.__version__,
        duckdb=duckdb.__version__,
    )
    amanifest = dict(
        version="ACADEMIC_INJECTION_V1",
        experiment_id=ACADEMIC_ID,
        status="READY_FOR_TASK10",
        source_dataset_version="WORKING_DATASET_V1",
        source_guarded_manifest_sha256=hashes[
            str(ROOT / "configs/guarded_dataset_manifest.json")
        ],
        source_train_sha256=guarded["files"]["TRAIN"]["sha256"],
        feature_columns=base,
        index_metadata="raw_row_index; never a predictor",
        target_metadata=guarded["files"]["TRAIN_METADATA"],
        target_policy="Original immutable metadata, linked by raw_row_index; no copied/changed labels",
        files=afiles,
        academic_scope="WORKING_DATASET_29_PRE_ENGINEERING",
        denominator_cells=7250000,
        natural_missing_cells=237954,
        injected_cells=124546,
        natural_plus_injected_cells=362500,
        natural_plus_injected_percentage=5.0,
        compliance="PASS only for explicit 29-feature pre-engineering accounting; final engineered rubric interpretation not authenticated",
        engineered_35=dict(
            actual_missingness="PENDING",
            conditional_denominator=8750000,
            required_injection_for_5pct=199546,
            additional_shortfall=75000,
        ),
        eligible_features=NUM_WEATHER,
        eligible_pool=424324,
        random_seed=42,
        random_engine="NumPy PCG64(42).choice without replacement",
        deterministic_order="Ascending raw_row_index then NUM_WEATHER list order, row-major eligible cells; select exact global count, no quotas/target/source use",
        injection_semantics="Uniform MCAR-style within eligible observed weather pool; no assertion natural missingness is MCAR",
        missingness_priority=CAUSES,
        truth_policy="EVALUATION_ONLY; no fit/transform input, only receipt-gated evaluator after fixed predictions",
        truth_encoding="Lossless numeric repr strings and original category strings with data_type",
        library_versions=versions,
        benchmark_masks_counted_for_academic_compliance=False,
        fit_transform_inputs=[afiles["TRAIN_FEATURES"]["path"]],
        imputation_executed=False,
    )
    bmanifest = dict(
        version="RECONSTRUCTION_BENCHMARK_V1",
        status="READY_FOR_TASK10",
        source_dataset_version="WORKING_DATASET_V1",
        source_train_features=guarded["files"]["TRAIN"],
        source_guarded_manifest_sha256=amanifest[
            "source_guarded_manifest_sha256"
        ],
        feature_columns=base,
        fit_membership=memberships["FIT"],
        evaluation_membership=memberships["EVALUATION"],
        internal_split=dict(
            boundary_timestamp=boundary.isoformat(),
            fit_rows=len(fit_ids),
            evaluation_rows=len(evaluation_ids),
            timestamp_tie_policy="Boundary ties all evaluation",
            ordering="Start_Time then raw_row_index; chronology only, timestamps never predictors",
        ),
        incident_group_risk=group_risk,
        scenarios=scenarios,
        library_versions=versions,
        academic_source_is_not_benchmark_truth=True,
        primary_numerical_predictors=comparison[
            "primary_numerical_predictors"
        ],
        experiments=comparison["experiments"],
        no_weather_control=comparison["no_weather_control"],
        input_reader="src/imputation_experiment_io.py FitTransformReader uses exact path whitelist",
        truth_reader="load_evaluation_truth requires PREDICTIONS_LOCKED receipt with prediction file hash and experiment manifest hash",
        role_separation="PREPARATION can create/validate truth; future FIT_TRANSFORM cannot read it through registered IO. This is workflow enforcement, not OS ACL security.",
        prediction_receipts_created=False,
        imputation_performance="NOT_MEASURED",
        imputation_executed=False,
        validation_content_accessed=False,
        test_content_accessed=False,
    )
    safe_reader = ReconstructionInputReader(ROOT, bmanifest)
    safe_fit = safe_reader.fit_features()
    check(
        "Membership-aware fit reader exposes no original evaluation truth or metadata columns",
        set(safe_fit.index) == set(fit_ids)
        and set(safe_fit.index).isdisjoint(evaluation_ids)
        and list(safe_fit) == base,
    )
    check(
        "Membership-aware evaluation reader exposes masked scenario features only",
        all(
            set(safe_reader.evaluation_features(sid).index)
            == set(evaluation_ids)
            and list(safe_reader.evaluation_features(sid)) == base
            for sid in scenarios
        ),
    )
    bmanifest["input_reader"] = (
        "src/imputation_experiment_io.py ReconstructionInputReader: fit_features() returns only fit members; evaluation_features(scenario_id) returns only masked evaluation. Generic full-source reads are not a fit interface."
    )
    # Readiness is declared only after every critical check above passes.
    dump(ROOT / "configs/injection_experiment_manifest.json", amanifest)
    dump(ROOT / "configs/reconstruction_benchmark_manifest.json", bmanifest)
    dump(
        INJECTION / "input_access_log.json",
        dict(
            operations=access,
            validation_content_reads=0,
            test_content_reads=0,
            raw_csv_reads=0,
            full_duckdb_reads=0,
            notes="VALIDATION/TEST stored hashes reused; current stat unchanged, no fresh content/checksum read. TRAIN and audit hashes verified.",
        ),
    )
    summary = dict(
        task="TASK-09",
        status="COMPLETE_WITH_WARNINGS",
        ready_for_task10=True,
        dataset_version="WORKING_DATASET_V1",
        dataset_lock_verified=True,
        eligible_cells=424324,
        academic_injected_cells=124546,
        total_train_missing_cells=902620,
        train_missing_percentage=100 * 902620 / (150000 * 29),
        working_29_natural_plus_injected_percentage=5.0,
        internal_fit_rows=len(fit_ids),
        internal_evaluation_rows=len(evaluation_ids),
        boundary_timestamp=boundary.isoformat(),
        r1_masked_cells=len(r1_keys),
        r2_masked_cells=len(r2_keys),
        r3_complete_eligible_rows=len(complete_pool),
        r3_masked_rows=len(selected_blocks),
        r3_masked_cells=len(r3_keys),
        incident_group_risk=group_risk,
        validation=checks,
        passed_checks=len(checks),
        failed_checks=0,
        generated_tables=NAMES,
        generated_figures=figures,
        resources=resource.result(),
        source_train_modified=False,
        validation_content_accessed=False,
        test_content_accessed=False,
        imputation_executed=False,
        model_training_executed=False,
        limitations=[
            "29-feature compliance is scoped; 35-feature actual missingness remains PENDING, conditional additional shortfall 75000.",
            "MCAR/MAR experiments concern eligible observed measurements, not verified natural missingness mechanisms.",
            "R3 is a simulation on eligible observed complete weather rows; it cannot establish accuracy for genuinely unobserved future/unknown weather.",
            "Strict candidate group intersection checked; full relaxed risk at internal boundary NOT_MEASURED.",
            "Truth isolation uses registered IO and receipt gates; filesystem permissions are not a separate user-security boundary.",
            "No reconstruction performance, imputer fit/transform runtime or model performance measured.",
        ],
    )
    from injection_report import report, terminal_summary

    report(
        summary,
        academic_summary,
        feature_distribution,
        reconciliation,
        compliance,
        split_summary,
        scenario_summary,
        support,
        amanifest,
        bmanifest,
    )
    dump(TASK / "TASK_09_SUMMARY.json", summary)
    terminal = terminal_summary(summary)
    (TASK / "TASK_09_TERMINAL.txt").write_text(terminal, encoding="utf-8")
    print(terminal)
    logging.info("TASK09 complete. TASK10 not executed.")


if __name__ == "__main__":
    sys.addaudithook(scope_guard)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(TASK / "TASK_09_RUN.log", encoding="utf-8"),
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
        logging.exception(
            "TASK09 failed; do not treat partial artifacts as ready"
        )
        for p in [
            ROOT / "configs/injection_experiment_manifest.json",
            ROOT / "configs/reconstruction_benchmark_manifest.json",
        ]:
            if p.exists():
                d = read_json(p)
                d["status"] = "FAILED_NOT_READY"
                dump(p, d)
        dump(
            TASK / "TASK_09_FAILURE.json",
            dict(status="FAILED", ready_for_task10=False, error=str(exc)),
        )
        raise
