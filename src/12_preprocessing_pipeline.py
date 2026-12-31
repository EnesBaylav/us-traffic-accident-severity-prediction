"""Execute integration/replay/fold smoke tests only; no classifier/generator fit."""

import os

for _key in [
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
]:
    os.environ[_key] = "2"

import gc
import hashlib
import json
import logging
import subprocess
import sys
import time
from pathlib import Path

import duckdb
import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from threadpoolctl import threadpool_limits

import feature_engineering_io as io
from imputation_run_utils import monitor_class, write_parquet
from temporal_pipeline_cv import design
from unified_preprocessing import (
    BASE,
    VERSIONS,
    FitContext,
    PipelineConfig,
    PreparedBatch,
    UnifiedPreprocessor,
    membership_sha256,
)

OUT = io.ROOT / "data/interim/pipeline"
TABLES = [
    "pipeline_variant_summary",
    "temporal_cv_fold_summary",
    "pipeline_representation_summary",
    "pipeline_leakage_checks",
    "pipeline_reproducibility_summary",
    "pipeline_resource_usage",
]
CONFIGS = [
    "preprocessing_pipeline_manifest",
    "temporal_cv_manifest",
    "experiment_execution_schema",
    "synthetic_generation_contract",
]
REPS = ["P1_PERCEPTRON", "P2_LIGHTGBM", "P3_TABNET"]


def digest(a):
    h = hashlib.sha256(str(a.shape).encode())
    if sparse.issparse(a):
        a = a.copy()
        a.sort_indices()
        a.eliminate_zeros()
        for x in [a.data, a.indices, a.indptr]:
            h.update(x.tobytes())
    else:
        h.update(np.asarray(a).tobytes())
    return h.hexdigest()


def equal(a, b):
    if a.shape != b.shape:
        return False, float("inf")
    delta = a - b
    values = delta.data if sparse.issparse(delta) else delta
    error = float(np.max(np.abs(values))) if values.size else 0.0
    return error <= 1e-12, error


def measure(a):
    if sparse.issparse(a):
        memory = a.data.nbytes + a.indices.nbytes + a.indptr.nbytes
        nnz = a.nnz
        fmt = "CSR_SPARSE"
    else:
        memory = a.nbytes
        nnz = np.count_nonzero(a)
        fmt = "DENSE"
    return dict(
        rows=a.shape[0],
        columns=a.shape[1],
        shape=str(a.shape),
        dtype=str(a.dtype),
        format=fmt,
        density=float(nnz / (a.shape[0] * a.shape[1])),
        measured_matrix_buffer_bytes=int(memory),
        representation_sha256=digest(a),
        memory_scope="Actual matrix buffers only, not process RAM",
    )


def table(name, rows):
    d = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    d.to_csv(
        io.TABLE / (name + ".csv"),
        index=False,
        encoding="utf-8-sig",
        na_rep="NOT_MEASURED",
    )
    return d


def execute(resource):
    OUT.mkdir(parents=True, exist_ok=True)
    prior_files = [
        p
        for p in (io.ROOT / "reports").rglob("*")
        if p.is_file()
        and not p.name.startswith("TASK_12")
        and p.stem not in TABLES
        and "pipeline" not in p.parts
    ]
    prior_files += [
        p
        for p in (io.ROOT / "configs").glob("*.json")
        if p.stem not in CONFIGS
    ]
    prior_files += [
        p
        for p in (io.ROOT / "src").glob("*.py")
        if p.name
        not in [
            "12_preprocessing_pipeline.py",
            "unified_preprocessing.py",
            "temporal_pipeline_cv.py",
            "pipeline_materials.py",
        ]
    ]
    prior_hashes = {str(p): io.sha(p) for p in prior_files}
    prior_stats = {
        str(p): (p.stat().st_size, p.stat().st_mtime_ns)
        for p in (io.ROOT / "data/interim").rglob("*")
        if p.is_file() and not p.is_relative_to(OUT)
    }
    checks = []

    def check(name, condition, kind="INTEGRATION"):
        checks.append(
            dict(
                check=name,
                status="PASS" if bool(condition) else "FAIL",
                category=kind,
            )
        )
        if not condition:
            raise RuntimeError("Critical pipeline check failed: " + name)

    names = [
        "working_dataset_manifest",
        "guarded_dataset_manifest",
        "injection_experiment_manifest",
        "imputation_results_manifest",
        "feature_policy",
        "model_representation_manifest",
        "encoding_policy",
        "scaling_policy",
        "synthetic_input_schema",
        "reconstruction_benchmark_manifest",
    ]
    manifests = {
        n: io.load_json(io.ROOT / "configs" / (n + ".json")) for n in names
    }
    working = manifests["working_dataset_manifest"]
    guarded = manifests["guarded_dataset_manifest"]
    academic = manifests["injection_experiment_manifest"]
    check(
        "WORKING_DATASET_V1 LOCKED and TASK11 ready",
        working["lock_status"] == "LOCKED"
        and io.load_json(io.TASK / "TASK_11_SUMMARY.json")["ready_for_task12"],
    )
    sources = [
        guarded["files"][k]
        for k in [
            "TRAIN",
            "VALIDATION",
            "TRAIN_METADATA",
            "VALIDATION_METADATA",
        ]
    ] + [academic["files"][k] for k in ["TRAIN_FEATURES", "MASK"]]
    check(
        "All permitted prepared source/membership input SHA checks pass",
        all(io.sha(io.ROOT / a["path"]) == a["sha256"] for a in sources),
        "INTEGRITY",
    )
    sourcesha = {a["path"]: a["sha256"] for a in sources}
    original = io.read(io.ROOT / guarded["files"]["TRAIN"]["path"]).set_index(
        "raw_row_index"
    )[BASE]
    injected = io.read(
        io.ROOT / academic["files"]["TRAIN_FEATURES"]["path"]
    ).set_index("raw_row_index")[BASE]
    validation = io.read(
        io.ROOT / guarded["files"]["VALIDATION"]["path"]
    ).set_index("raw_row_index")[BASE]
    train_meta = (
        io.read(
            io.ROOT / guarded["files"]["TRAIN_METADATA"]["path"],
            "raw_row_index, Start_Time, Severity",
        )
        .set_index("raw_row_index")
        .reindex(original.index)
    )
    val_meta = (
        io.read(
            io.ROOT / guarded["files"]["VALIDATION_METADATA"]["path"],
            "raw_row_index, Start_Time",
        )
        .set_index("raw_row_index")
        .reindex(validation.index)
    )
    mask = io.read(io.ROOT / academic["files"]["MASK"]["path"])[
        ["raw_row_index", "feature_name"]
    ]
    check(
        "Source roles and memberships align, validation disjoint",
        original.index.equals(injected.index)
        and len(original) == 150000
        and len(validation) == 50000
        and not original.index.isin(validation.index).any(),
    )
    observed = injected.notna()
    same = original.eq(injected) | (original.isna() & injected.isna())
    changed = ~same.fillna(False)
    ii, jj = np.nonzero(changed.to_numpy())
    actualkeys = set(zip(injected.index.to_numpy()[ii], np.array(BASE)[jj]))
    frozenkeys = set(map(tuple, mask.itertuples(index=False, name=None)))
    check(
        "Academic changes equal exactly the existing frozen 124546 mask keys; no new injection",
        actualkeys == frozenkeys
        and int(mask.duplicated().sum()) == 0
        and original.where(observed).equals(injected.where(observed))
        and len(mask) == 124546,
        "LEAKAGE",
    )
    del same, changed, observed, actualkeys, frozenkeys
    # Existing candidate groups projected and joined to TRAIN IDs before returning rows.
    risk = manifests["reconstruction_benchmark_manifest"][
        "incident_group_risk"
    ]
    groupfile = io.ROOT / risk["existing_strict_candidate_manifest"]
    with duckdb.connect() as db:
        db.register("selected_train", original.index.to_frame(index=False))
        groups = db.execute(
            "SELECT p.raw_row_index,p.group_id FROM read_parquet(?) p JOIN selected_train t USING(raw_row_index)",
            [str(groupfile)],
        ).df()
    io.dump(
        OUT / "incident_group_access.json",
        dict(
            path=risk["existing_strict_candidate_manifest"],
            prior_registered_sha256=risk["manifest_sha256"],
            projection="raw_row_index,group_id; SQL inner join to 150000 TRAIN IDs only",
            test_labels_or_features_read=False,
            new_fuzzy_matching=False,
            full_relaxed_risk="NOT_MEASURED",
        ),
    )
    folds, foldrows, blocks = design(train_meta, groups)
    foldmanifest = []
    for f in folds:
        row = f["summary"]
        fid = row["fold_id"]
        directory = OUT / "memberships" / fid
        fitrecord = write_parquet(
            pd.DataFrame({"raw_row_index": f["fit_ids"]}),
            directory / "fit_membership.parquet",
        )
        evalrecord = write_parquet(
            pd.DataFrame({"raw_row_index": f["evaluation_ids"]}),
            directory / "evaluation_membership.parquet",
        )
        submask = mask.loc[mask.raw_row_index.isin(f["fit_ids"])].copy()
        maskrecord = write_parquet(
            submask, directory / "academic_train_existing_mask_subset.parquet"
        )
        row["existing_mask_cells_in_fold_train"] = len(submask)
        row["academic_mask_cells_not_applied_to_fold_evaluation"] = int(
            mask.raw_row_index.isin(f["evaluation_ids"]).sum()
        )
        row["fit_membership_file"] = fitrecord
        row["evaluation_membership_file"] = evalrecord
        row["existing_academic_mask_subset"] = maskrecord
        foldmanifest.append(row)
        check(
            fid
            + " unique/disjoint chronology, class presence, no strict candidate-group overlap",
            set(f["fit_ids"]).isdisjoint(f["evaluation_ids"])
            and row["strict_chronology"]
            and row["all_four_classes_present"]
            and row["strict_incident_group_overlap"] == 0,
            "TEMPORAL_CV",
        )
        check(
            fid + " train mask subset excludes fold evaluation members",
            not submask.raw_row_index.isin(f["evaluation_ids"]).any(),
            "LEAKAGE",
        )
    cv = dict(
        version="TASK12_TEMPORAL_CV_V1",
        status="LOCKED_FOR_PREPROCESSING_SMOKE_TESTS",
        dataset_version="WORKING_DATASET_V1",
        n_splits=3,
        scheme="Expanding: 40% initial TRAIN; three subsequent 20% evaluation blocks",
        ordering="Start_Time then raw_row_index; all boundary timestamp ties assigned to next block",
        boundary_policy="Presence >=1 per class required; minority <20 warns; no performance-based boundary changes",
        outer_validation_included=False,
        test_included=False,
        original_reconstruction_split_modified=False,
        folds=foldmanifest,
        relaxed_duplicate_risk="NOT_MEASURED; no new fuzzy matching",
    )
    io.dump(io.ROOT / "configs/temporal_cv_manifest.json", cv)
    table(
        TABLES[1],
        [
            {
                k: (json.dumps(v) if isinstance(v, dict) else v)
                for k, v in r.items()
            }
            for r in foldrows
        ],
    )
    fixture = subprocess.run(
        [
            sys.executable,
            "-m",
            "unittest",
            "discover",
            "-s",
            "tests",
            "-p",
            "test_task12_pipeline.py",
        ],
        cwd=io.ROOT,
        capture_output=True,
        text=True,
    )
    (OUT / "fixture_results.txt").write_text(
        fixture.stdout + fixture.stderr, encoding="utf-8"
    )
    check(
        "13 behavior fixtures pass, including invalid stage/scope/synthetic cases",
        fixture.returncode == 0,
        "FIXTURE",
    )
    specs = [
        ("P0_PRIMARY_B0", "PRIMARY", "MVI-B0", "ACADEMIC_INJECTED"),
        ("P1_PRIMARY_A1", "PRIMARY", "MVI-A1", "ACADEMIC_INJECTED"),
        ("C0_NO_WEATHER", "NO_WEATHER", "MVI-B0", "ACADEMIC_INJECTED"),
        ("C1_GUARDED_B0", "PRIMARY", "MVI-B0", "GUARDED_ORIGINAL"),
    ]
    jobs = [
        (variant, fs, method, view, None)
        for variant, fs, method, view in specs
    ]
    jobs += [
        ("P0_PRIMARY_B0", "PRIMARY", "MVI-B0", "ACADEMIC_INJECTED", f)
        for f in folds
    ]
    jobs += [
        (variant, fs, method, view, folds[0])
        for variant, fs, method, view in specs[1:]
    ]
    variants = []
    representations = []
    repro = []
    resources = []
    serialized = []
    lineage = {}
    generator_specs = {}
    for variant, fs, method, view, fold in jobs:
        fid = fold["summary"]["fold_id"] if fold else None
        pid = variant + "__" + (fid or "FULL_TRAIN")
        logging.info(
            "Preprocessing smoke test %s; no classifier/generator", pid
        )
        trainids = tuple(
            int(i) for i in (fold["fit_ids"] if fold else original.index)
        )
        evalids = tuple(
            int(i)
            for i in (fold["evaluation_ids"] if fold else validation.index)
        )
        cfg = PipelineConfig(
            fs,
            method,
            view,
            fit_scope="FOLD_TRAIN" if fold else "FULL_TRAIN",
            fold_id=fid,
        )
        source_manifest = (
            "injection_experiment_manifest"
            if view == "ACADEMIC_INJECTED"
            else "guarded_dataset_manifest"
        )
        sourcerecord = (
            academic["files"]["TRAIN_FEATURES"]
            if view == "ACADEMIC_INJECTED"
            else guarded["files"]["TRAIN"]
        )
        maskref = (
            fold["summary"]["existing_academic_mask_subset"]
            if fold and view == "ACADEMIC_INJECTED"
            else academic["files"]["MASK"]
            if view == "ACADEMIC_INJECTED"
            else None
        )
        ctx = FitContext(
            trainids,
            evalids,
            io.sha(io.ROOT / "configs" / (source_manifest + ".json")),
            cfg.fit_scope,
            view,
            fid,
            sourcerecord["sha256"],
            maskref,
        )
        selected = (injected if view == "ACADEMIC_INJECTED" else original).loc[
            list(trainids)
        ]
        fitting = PreparedBatch(
            selected,
            train_meta.loc[list(trainids), ["Start_Time"]],
            "ACADEMIC_INJECTED" if view == "ACADEMIC_INJECTED" else "GUARDED",
            "FOLD_TRAIN" if fold else "TRAIN",
            view,
            dict(
                feature_source=sourcerecord,
                mask_subset_reference=maskref,
                cell_provenance=academic["files"]["PROVENANCE"]
                if view == "ACADEMIC_INJECTED"
                else guarded["files"]["PROVENANCE"],
            ),
        )
        evalframe = original.loc[list(evalids)] if fold else validation
        evalmeta = (
            train_meta.loc[list(evalids), ["Start_Time"]] if fold else val_meta
        )
        evaluating = PreparedBatch(
            evalframe,
            evalmeta,
            "GUARDED",
            "FOLD_EVALUATION" if fold else "VALIDATION",
            "GUARDED_ORIGINAL",
            dict(
                feature_source=guarded["files"]["TRAIN"]
                if fold
                else guarded["files"]["VALIDATION"],
                academic_injection_applied=False,
                cell_provenance=guarded["files"]["PROVENANCE"],
            ),
        )
        path = OUT / "fitted" / (pid + ".joblib")
        tick = time.perf_counter()
        reused_task11 = not fold and view == "ACADEMIC_INJECTED"
        if path.exists():
            pipeline = UnifiedPreprocessor.load(path, ctx)
            execution = "REUSED_TASK12_CHECKPOINT"
        elif reused_task11:
            pipeline = UnifiedPreprocessor.from_task11(cfg, ctx, fitting)
            execution = "REUSED_FROZEN_TASK11_COMPONENTS"
        else:
            pipeline = UnifiedPreprocessor(cfg, ctx).fit(fitting)
            execution = "FRESH_AUTHORIZED_TRAIN_FIT"
        setupseconds = time.perf_counter() - tick
        before = joblib.hash(pipeline)
        check(
            pid
            + " learned components use exact authorized fit rows and no target/audit",
            pipeline.get_fit_provenance()["fit_membership_sha256"]
            == membership_sha256(trainids)
            and pipeline.representation_.fit_rows_ == len(trainids)
            and not set(pipeline.base_columns)
            & {"Severity", "Source", "Start_Time", "raw_row_index", "Year"},
            "LEAKAGE",
        )
        if fold:
            check(
                pid + " forbids full-TRAIN components",
                not pipeline.get_fit_provenance()[
                    "components_reused_from_task11"
                ]
                and len(trainids) < 150000,
                "LEAKAGE",
            )
        transformseconds = 0.0
        for role, batch in [("FIT", fitting), ("EVALUATION", evaluating)]:
            tick = time.perf_counter()
            completed = pipeline.transform_mixed_type(batch)
            if role == "FIT":
                for generator in ["SMOTENC", "CTGAN"]:
                    g = pipeline.generator_input(
                        completed,
                        generator,
                        train_meta.loc[list(trainids), "Severity"],
                    )
                    check(
                        pid
                        + " "
                        + generator
                        + " training-only mixed schema, target separate, no sin/cos",
                        len(g.features) == len(trainids)
                        and "Severity" not in g.features
                        and not any(
                            c.endswith("_Sin") or c.endswith("_Cos")
                            for c in g.features
                        )
                        and g.target.name == "Severity"
                        and [
                            g.features.columns[i]
                            for i in g.contract["categorical_indices"]
                        ]
                        == g.contract["discrete_columns"],
                        "SYNTHETIC_CONTRACT",
                    )
                    generator_specs[pid + "_" + generator] = dict(
                        **g.contract,
                        shape=list(g.features.shape),
                        target_rows=len(g.target),
                        provenance_policy=g.provenance,
                        view_persistence="On demand, no full generator input copy saved",
                        generation_executed=False,
                    )
                    del g
            for rep in REPS:
                matrix = pipeline.transform_completed_mixed_type(
                    completed, rep
                )
                expected = (
                    (26 if fs == "NO_WEATHER" else 35)
                    if rep == "P3_TABNET"
                    else len(pipeline.get_feature_names(rep))
                )
                check(
                    pid + " " + role + " " + rep + " finite shape/order",
                    matrix.shape == (len(batch.features), expected)
                    and np.isfinite(
                        matrix.data if sparse.issparse(matrix) else matrix
                    ).all(),
                )
                if not fold and reused_task11:
                    legacy = io.load_pipeline(method, fs)
                    old = legacy.transform(
                        batch.features, batch.metadata.Start_Time, rep
                    )
                    matches, maxerror = equal(matrix, old)
                    check(
                        pid
                        + " "
                        + role
                        + " "
                        + rep
                        + " full actual TASK11 replay equivalence",
                        matches,
                        "REPLAY",
                    )
                    check(
                        pid + " " + rep + " expected full feature count",
                        matrix.shape[1]
                        == (
                            (26 if fs == "NO_WEATHER" else 35)
                            if rep == "P3_TABNET"
                            else (81 if fs == "NO_WEATHER" else 182)
                        ),
                        "REPLAY",
                    )
                    replay = "PASS"
                    del old, legacy
                else:
                    replay = "NOT_APPLICABLE"
                    maxerror = "NOT_APPLICABLE"
                stats = measure(matrix)
                representations.append(
                    dict(
                        pipeline_id=pid,
                        variant=variant,
                        fit_scope=cfg.fit_scope,
                        fold_id=fid,
                        role=role,
                        representation=rep,
                        scaler="NONE" if rep == "P2_LIGHTGBM" else cfg.scaler,
                        input_pre_encoding=26 if fs == "NO_WEATHER" else 35,
                        cat_idxs=json.dumps(pipeline.representation_.cat_idxs_)
                        if rep == "P3_TABNET"
                        else "[]",
                        cat_dims=json.dumps(pipeline.representation_.cat_dims_)
                        if rep == "P3_TABNET"
                        else "[]",
                        **stats,
                    )
                )
                repro.append(
                    dict(
                        pipeline_id=pid,
                        role=role,
                        representation=rep,
                        full_task11_replay=replay,
                        maximum_absolute_replay_difference=maxerror,
                        deterministic_matrix_sha256=stats[
                            "representation_sha256"
                        ],
                    )
                )
                if role == "EVALUATION":
                    dest = (
                        OUT
                        / "validation_outputs"
                        / (pid + "_" + rep + "_first32")
                    )
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    if sparse.issparse(matrix):
                        sparse.save_npz(str(dest) + ".npz", matrix[:32])
                    else:
                        np.save(
                            str(dest) + ".npy", matrix[:32], allow_pickle=False
                        )
                del matrix
                lineage[pid + "_" + rep] = pipeline.representation_.lineage(
                    rep
                )
            del completed
            transformseconds += time.perf_counter() - tick
        check(
            pid
            + " transforms and generator schema construction never refit learned components",
            before == joblib.hash(pipeline),
            "LEAKAGE",
        )
        if fs == "NO_WEATHER":
            from feature_transformers import WEATHER

            small = PreparedBatch(
                evaluating.features.iloc[:64].copy(),
                evaluating.metadata.iloc[:64].copy(),
                evaluating.stage,
                evaluating.role,
                evaluating.source_view,
            )
            a = pipeline.transform(small)
            small.features[WEATHER] = np.nan
            b = pipeline.transform(small)
            check(
                pid + " full No-Weather invariance to weather changes",
                equal(a, b)[0],
                "LEAKAGE",
            )
        sample = PreparedBatch(
            evaluating.features.iloc[:128].copy(),
            evaluating.metadata.iloc[:128].copy(),
            evaluating.stage,
            evaluating.role,
            evaluating.source_view,
        )
        if not path.exists():
            pipeline.save(path)
        loaded = UnifiedPreprocessor.load(path, ctx)
        for rep in REPS:
            a = pipeline.transform(sample, rep)
            b = loaded.transform(sample, rep)
            c = loaded.transform(sample, rep)
            check(
                pid + " " + rep + " save/load and deterministic replay",
                equal(a, b)[0] and digest(b) == digest(c),
                "SERIALIZATION",
            )
            repro.append(
                dict(
                    pipeline_id=pid,
                    role="EVALUATION_FIRST128",
                    representation=rep,
                    save_load_equivalence="PASS",
                    deterministic_replay="PASS",
                    maximum_absolute_replay_difference=equal(a, b)[1],
                )
            )
        record = io.artifact(path)
        record["metadata"] = io.artifact(path.with_suffix(".json"))
        record["provenance"] = pipeline.get_fit_provenance()
        serialized.append(record)
        p = pipeline.get_fit_provenance()
        variants.append(
            dict(
                pipeline_id=pid,
                variant=variant,
                feature_set=fs,
                imputation=method,
                source_view=view,
                fit_scope=cfg.fit_scope,
                fold_id=fid,
                fit_rows=len(trainids),
                evaluation_rows=len(evalids),
                components_execution=execution,
                fit_membership_sha256=p["fit_membership_sha256"],
                fit_start=p["fit_start"],
                fit_end=p["fit_end"],
                convergence=p["convergence"],
                warnings=json.dumps(p["imputer_warnings"]),
                onehot_columns=len(
                    pipeline.get_feature_names("P1_PERCEPTRON")
                ),
                tabnet_columns=len(pipeline.get_feature_names("P3_TABNET")),
            )
        )
        resources.append(
            dict(
                pipeline_id=pid,
                fit_rows=len(trainids),
                setup_or_fit_seconds=setupseconds,
                fit_performed_this_invocation=execution
                == "FRESH_AUTHORIZED_TRAIN_FIT",
                transform_validation_replay_seconds=transformseconds,
                method_specific_peak_ram="NOT_MEASURED",
                scope="Controller process; per-job RAM not independently measured",
            )
        )
        del (
            loaded,
            pipeline,
            selected,
            fitting,
            evaluating,
            evalframe,
            evalmeta,
            sample,
            a,
            b,
            c,
        )
        gc.collect()
    io.dump(OUT / "feature_lineage.json", lineage)
    io.dump(
        io.ROOT / "configs/synthetic_generation_contract.json",
        dict(
            version="TASK12_SYNTHETIC_CONTRACT_V1",
            status="VALIDATED_NO_GENERATION",
            views=generator_specs,
            interface=dict(
                real_training_input="pipeline.generator_input(completed_real_fit, SMOTENC/CTGAN, separate_target)",
                future_generated_output="pipeline.completed_from_generator(frame, method); then transform_completed_mixed_type",
                target="Never a model feature; CTGAN conditional adapter only may append Severity from separate Series",
            ),
            immutable_real_only_pipeline=True,
            synthetic_fixture_tests_only=True,
            new_synthetic_training_rows=0,
            raw_guard_reapplied_to_completed=False,
            synthetic_provenance="Separate synthetic_id, no invented source row index or observation timestamp; imputed weather not measured truth",
            unit_circle="Do not generate/interpolate sin/cos directly; derive from integral Hour,DayOfWeek,Month",
            temporal_helper_domains=dict(
                Hour=[0, 23], DayOfWeek=[0, 6], Month=[1, 12]
            ),
            physical_validity="Finite numeric; latitude [-90,90], longitude [-180,180], humidity [0,100], pressure >=1e-6, visibility/wind/precipitation >=0; no invented temperature limits",
            fold_isolation="Generator and scaler fit/train membership must match pipeline context",
        ),
    )
    required = [
        "experiment_id",
        "dataset_version",
        "feature_set",
        "training_view",
        "imputation_method",
        "scaler",
        "representation",
        "fit_scope",
        "fold_id",
        "augmentation_method",
        "random_seed",
        "model_id",
        "source_manifest_checksum",
    ]
    plan = []
    for ident, variant, aug in [
        ("REAL_B0", "P0_PRIMARY_B0", "NONE"),
        ("REAL_A1", "P1_PRIMARY_A1", "NONE"),
        ("NO_WEATHER", "C0_NO_WEATHER", "NONE"),
        ("GUARDED_SENSITIVITY", "C1_GUARDED_B0", "NONE"),
        ("B0_SMOTENC", "P0_PRIMARY_B0", "SMOTENC"),
        ("B0_CTGAN", "P0_PRIMARY_B0", "CTGAN"),
    ]:
        fs = "NO_WEATHER" if variant == "C0_NO_WEATHER" else "PRIMARY"
        view = (
            "GUARDED_ORIGINAL"
            if variant == "C1_GUARDED_B0"
            else "ACADEMIC_INJECTED"
        )
        plan.append(
            dict(
                experiment_id=ident,
                dataset_version="WORKING_DATASET_V1",
                feature_set=fs,
                training_view=view,
                imputation_method="MVI-A1"
                if variant == "P1_PRIMARY_A1"
                else "MVI-B0",
                scaler="NONE",
                representation="P2_LIGHTGBM",
                fit_scope="FULL_TRAIN",
                fold_id=None,
                augmentation_method=aug,
                random_seed=42,
                model_id="LIGHTGBM",
                source_manifest_checksum=io.sha(
                    io.ROOT
                    / "configs"
                    / (
                        "injection_experiment_manifest.json"
                        if view == "ACADEMIC_INJECTED"
                        else "guarded_dataset_manifest.json"
                    )
                ),
                status="CONFIGURATION_ONLY_NOT_EXECUTED",
            )
        )
    schema = dict(
        version="TASK12_EXPERIMENT_EXECUTION_V1",
        required_fields=required,
        augmentation_options=["NONE", "SMOTENC", "CTGAN"],
        model_options=["DUMMY", "PERCEPTRON", "LIGHTGBM", "TABNET"],
        pipeline_variants=[v[0] for v in specs],
        representation_model_contract=dict(
            PERCEPTRON="P1_PERCEPTRON",
            LIGHTGBM="P2_LIGHTGBM",
            TABNET="P3_TABNET",
            DUMMY="Target-only baseline; no preprocessing-derived predictor needed",
        ),
        lightgbm_required_parameters=dict(
            zero_as_missing=False, use_missing=True
        ),
        tabnet_unknown_embedding="Unknown index 0 is in range but may be untrained; do not claim unseen-level embedding was learned",
        planned_experiments=plan,
        configuration_only=True,
        classifiers_executed=False,
        augmentation_executed=False,
    )
    check(
        "All six planned experiment records include every required schema field",
        all(set(required) <= set(p) for p in plan),
        "CONTRACT",
    )
    io.dump(io.ROOT / "configs/experiment_execution_schema.json", schema)
    check(
        "TASK01-11 reports, configs and source modules remain byte-identical",
        all(io.sha(Path(p)) == h for p, h in prior_hashes.items()),
        "INTEGRITY",
    )
    check(
        "Prior datasets, frozen masks, fitted artifacts and unread TEST/truth stats unchanged",
        all(
            (Path(p).stat().st_size, Path(p).stat().st_mtime_ns) == v
            for p, v in prior_stats.items()
        ),
        "INTEGRITY",
    )
    check(
        "Permitted source input SHA checks remain unchanged",
        all(io.sha(io.ROOT / p) == h for p, h in sourcesha.items()),
        "INTEGRITY",
    )
    from pipeline_materials import figures, report

    figure_names = figures(
        OUT, pd.DataFrame(foldrows), pd.DataFrame(representations)
    )
    check(
        "Four English pipeline/CV/representation/synthetic architecture figures exist",
        len(figure_names) == 4,
        "DELIVERY",
    )
    artifacts = [
        io.artifact(p)
        for p in OUT.rglob("*")
        if p.is_file() and p.name != "artifact_index.json"
    ]
    check(
        "All serialized pipeline and new artifact checksums verify",
        all(io.sha(io.ROOT / r["path"]) == r["sha256"] for r in artifacts),
        "INTEGRITY",
    )
    summary = dict(
        task="TASK-12",
        status="COMPLETE_WITH_WARNINGS",
        ready_for_task13=True,
        dataset_version="WORKING_DATASET_V1",
        versions=VERSIONS,
        full_train_variants=4,
        fold_smoke_pipelines=6,
        b0_real_folds=3,
        a1_real_folds=1,
        folds=foldrows,
        pipeline_variants=variants,
        full_train_replay_verified=True,
        validation=checks,
        passed_checks=len(checks),
        failed_checks=0,
        fixtures_passed=13,
        resources=resource.result(),
        resource_measurement_scope="Single controller through calculations/figures/checks; sampled just before final small report writes; not method-specific RAM",
        test_accessed=False,
        truth_accessed=False,
        raw_csv_or_full_duckdb_accessed=False,
        classifier_training_executed=False,
        synthetic_training_records_generated=0,
        new_injection_executed=False,
        task13_executed=False,
        academic_35_compliance="UNCHANGED_CONDITIONAL_PENDING",
        generated_tables=TABLES,
        generated_figures=figure_names,
        warnings=[
            "Very low minority support: fold2 evaluation has only 2 Severity=1 rows; class presence is not adequate statistical power",
            "TASK10 academic A1 warning preserved; actual fold A1 convergence reported separately",
            "Unknown TabNet embedding ID is valid but not necessarily learned",
            "Relaxed/fuzzy internal incident duplication risk NOT_MEASURED",
            "35-feature academic whole-working compliance remains conditional/PENDING",
        ],
    )
    for name, rows in [
        (TABLES[0], variants),
        (TABLES[2], representations),
        (TABLES[3], checks),
        (TABLES[4], repro),
        (
            TABLES[5],
            resources
            + [
                dict(
                    pipeline_id="CONTROLLER",
                    execution_seconds=summary["resources"][
                        "execution_seconds"
                    ],
                    peak_process_ram_mib=summary["resources"][
                        "peak_process_ram_mib"
                    ],
                    scope=summary["resource_measurement_scope"],
                )
            ],
        ),
    ]:
        table(name, rows)
    manifest = dict(
        version="TASK12_UNIFIED_PIPELINE_V1",
        status="READY_FOR_TASK13",
        pipelines=serialized,
        fit_scope_guards=True,
        source_checksums=sourcesha,
        source_manifest_checksums={
            n: io.sha(io.ROOT / "configs" / (n + ".json")) for n in names
        },
        versions=VERSIONS,
        academic_35_compliance="UNCHANGED_CONDITIONAL_PENDING",
        API="unified_preprocessing.UnifiedPreprocessor",
        stages=[
            "RAW_ADAPTER_ONLY",
            "GUARDED",
            "ACADEMIC_INJECTED",
            "COMPLETED_MIXED",
            "REPRESENTATION",
        ],
        full_train_reuse="TASK11 only; reject in FOLD_TRAIN",
        raw_files_read=False,
        test_read=False,
        truth_read=False,
        classifiers_trained=False,
        synthetic_generation_executed=False,
        temporal_cv_manifest="configs/temporal_cv_manifest.json",
    )
    io.dump(io.ROOT / "configs/preprocessing_pipeline_manifest.json", manifest)
    io.dump(
        OUT / "artifact_index.json",
        dict(
            artifacts=artifacts,
            source_input_checksums=sources,
            protected_prior_file_checksums=prior_hashes,
        ),
    )
    report(
        summary,
        pd.DataFrame(variants),
        pd.DataFrame(representations),
        pd.DataFrame(repro),
        pd.DataFrame(resources),
    )
    io.dump(io.TASK / "TASK_12_SUMMARY.json", summary)
    print((io.TASK / "TASK_12_TERMINAL.txt").read_text(encoding="utf-8"))
    logging.info("TASK12 COMPLETE_WITH_WARNINGS; TASK13 not started")


if __name__ == "__main__":
    io.configure()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(io.TASK / "TASK_12_RUN.log", encoding="utf-8"),
        ],
    )
    try:
        with threadpool_limits(limits=2), monitor_class()() as resource:
            execute(resource)
    except Exception as exc:
        logging.exception("TASK12 failed; not ready for TASK13")
        io.dump(
            io.TASK / "TASK_12_FAILURE.json",
            dict(status="FAILED", ready_for_task13=False, error=str(exc)),
        )
        raise
