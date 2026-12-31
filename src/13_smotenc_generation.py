"""Fixed-budget SMOTENC orchestration; no evaluation content or classifier."""

import os

for _key in [
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
]:
    os.environ[_key] = "2"

import importlib.metadata
import inspect
import logging
import subprocess
import sys
from pathlib import Path

import imblearn
import numpy as np
import pandas as pd
import sklearn
from imblearn.over_sampling import SMOTENC

import feature_engineering_io as io
from imputation_run_utils import monitor_class, write_parquet
from smotenc_adapter import EXPERIMENT, OUT, SUSPICIOUS, hook, read

SCOPES = ["FULL_TRAIN", "FOLD_1", "FOLD_2", "FOLD_3"]
TABLES = [
    "smotenc_class_distribution",
    "smotenc_generation_summary",
    "smotenc_feature_validity",
    "smotenc_duplicate_analysis",
    "smotenc_fold_summary",
    "smotenc_representation_summary",
    "smotenc_resource_usage",
    "smotenc_presentation_examples",
]


def table(name, rows):
    frame = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    frame.to_csv(
        io.TABLE / (name + ".csv"),
        index=False,
        encoding="utf-8-sig",
        na_rep="NOT_MEASURED",
    )
    return frame


def worker(scope):
    result = OUT / "worker_results" / (scope + ".json")
    if result.exists():
        old = io.load_json(result)
        if old.get("status") == "COMPLETE":
            for a in [
                old["output"],
                old["provenance"],
                old["donor_membership"],
            ]:
                if io.sha(io.ROOT / a["path"]) != a["sha256"]:
                    raise ValueError("Completed SMOTENC checkpoint changed")
            logging.info(
                "Reusing completed %s generation and same-seed replay; no regeneration",
                scope,
            )
            return old
    log = OUT / "logs" / (scope + ".log")
    log.parent.mkdir(parents=True, exist_ok=True)
    logging.info("Generating isolated SMOTENC scope %s", scope)
    with log.open("w", encoding="utf-8") as f:
        process = subprocess.run(
            [
                sys.executable,
                str(io.ROOT / "src/smotenc_worker.py"),
                "--scope",
                scope,
            ],
            cwd=io.ROOT,
            stdout=f,
            stderr=subprocess.STDOUT,
        )
    if process.returncode:
        raise RuntimeError("SMOTENC scope failed; see " + str(log))
    return io.load_json(result)


def execute(resource):
    OUT.mkdir(parents=True, exist_ok=True)
    protected = [
        p
        for p in (io.ROOT / "reports").rglob("*")
        if p.is_file()
        and not p.name.startswith("TASK_13")
        and p.stem not in TABLES
        and "smotenc" not in p.parts
    ]
    protected += [
        p
        for p in (io.ROOT / "configs").glob("*.json")
        if p.stem
        not in ["smotenc_generation_manifest", "synthetic_augmentation_budget"]
    ]
    protected += [
        p
        for p in (io.ROOT / "src").glob("*.py")
        if p.name
        not in [
            "13_smotenc_generation.py",
            "smotenc_adapter.py",
            "smotenc_worker.py",
            "smotenc_materials.py",
            "smotenc_output_qa.py",
        ]
    ]
    protected += [io.ROOT / "requirements.txt"]
    frozen = {str(p): io.sha(p) for p in protected}
    stats = {
        str(p): (p.stat().st_size, p.stat().st_mtime_ns)
        for p in (io.ROOT / "data/interim").rglob("*")
        if p.is_file() and not p.is_relative_to(OUT)
    }
    checks = []

    def check(name, condition):
        checks.append(
            dict(check=name, status="PASS" if bool(condition) else "FAIL")
        )
        if not condition:
            raise RuntimeError("Critical TASK13 check failed: " + name)

    for n in [
        "preprocessing_pipeline_manifest",
        "temporal_cv_manifest",
        "synthetic_generation_contract",
        "synthetic_input_schema",
        "experiment_execution_schema",
    ]:
        io.load_json(io.ROOT / "configs" / (n + ".json"))
    (io.ROOT / "README_TASK12.md").read_text(encoding="utf-8")
    (io.TASK / "TASK_12_REPORT.md").read_text(encoding="utf-8")
    working = io.load_json(io.ROOT / "configs/working_dataset_manifest.json")
    check(
        "WORKING_DATASET_V1 locked and TASK12 READY_FOR_TASK13",
        working["lock_status"] == "LOCKED"
        and io.load_json(io.TASK / "TASK_12_SUMMARY.json")["ready_for_task13"],
    )
    budget = io.load_json(
        io.ROOT / "configs/synthetic_augmentation_budget.json"
    )
    check(
        "Prespecified augmentation counts are frozen, minority only, no full balancing",
        budget["budgets"]
        == {
            "FULL_TRAIN": {"1": 2524, "4": 9232},
            "FOLD_1": {"1": 100, "4": 4060},
            "FOLD_2": {"1": 120, "4": 5686},
            "FOLD_3": {"1": 128, "4": 7588},
        },
    )
    check(
        "Installed SMOTENC supports required API and frozen core versions unchanged",
        {
            "categorical_features",
            "sampling_strategy",
            "random_state",
            "k_neighbors",
        }
        <= set(inspect.signature(SMOTENC).parameters)
        and sklearn.__version__ == "1.9.1"
        and np.__version__ == "2.3.3"
        and pd.__version__ == "2.3.3",
    )
    pip = subprocess.run(
        [sys.executable, "-m", "pip", "check"], capture_output=True, text=True
    )
    check(
        "Pinned added dependency requirements are compatible without core upgrades",
        pip.returncode == 0,
    )
    fixtures = subprocess.run(
        [
            sys.executable,
            "-m",
            "unittest",
            "discover",
            "-s",
            "tests",
            "-p",
            "test_task13_smotenc.py",
        ],
        cwd=io.ROOT,
        capture_output=True,
        text=True,
    )
    (OUT / "fixture_results.txt").write_text(
        fixtures.stdout + fixtures.stderr, encoding="utf-8"
    )
    check(
        "Six fixtures validate mixed sampling, final-count semantics, neighbor eligibility, separation, isolation and seed",
        fixtures.returncode == 0,
    )
    results = {scope: worker(scope) for scope in SCOPES}
    provenance = []
    classrows = []
    generation = []
    validity = []
    duplicates = []
    representations = []
    examples = []
    resources = []
    corrections = []
    all_ids = []
    for scope, r in results.items():
        check(
            scope + " exact fixed synthetic class budgets reconcile",
            {str(c): int(v) for c, v in r["synthetic_budgets"].items()}
            == budget["budgets"][scope]
            and r["synthetic_rows"] == sum(budget["budgets"][scope].values()),
        )
        check(
            scope
            + " real TRAIN retained; classes 2/3 unchanged; no undersampling",
            r["augmented_rows"] == r["real_rows"] + r["synthetic_rows"]
            and all(
                r["final_class_counts"][str(c)]
                == r["real_class_counts"][str(c)]
                for c in [2, 3]
            ),
        )
        check(
            scope
            + " pipeline scope/membership identity correct and no evaluation donors",
            r["source_pipeline"]["provenance"]["fit_scope"]
            == ("FULL_TRAIN" if scope == "FULL_TRAIN" else "FOLD_TRAIN")
            and r["fit_membership_sha256"]
            == r["source_pipeline"]["provenance"]["fit_membership_sha256"]
            and r["no_evaluation_features_read"],
        )
        donor_ids = read(io.ROOT / r["donor_membership"]["path"]).raw_row_index
        member_ids = read(io.ROOT / r["fit_membership"]["path"]).raw_row_index
        check(
            scope
            + " actual donor IDs exactly authorized fit IDs minus the one suspicious reference",
            set(donor_ids) == (set(member_ids) - {SUSPICIOUS})
            and len(donor_ids) == r["eligible_donors"],
        )
        check(
            scope
            + " output finite, complete, domains valid and temporal unit circles hold",
            r["invalid_synthetic_records"] == r["missing_synthetic_cells"] == 0
            and r["temporal_unit_circle"]
            and all(x["invalid_cells"] == 0 for x in r["validity"]),
        )
        check(
            scope + " real-prefix verified before synthetic suffix extraction",
            all(x["real_prefix_verified"] for x in r["sampling_runs"]),
        )
        check(
            scope
            + " same-seed actual generation reproducible and frozen preprocessing unchanged",
            r["same_seed_reproducible"] and r["preprocessing_state_unchanged"],
        )
        check(
            scope + " synthetic representation shapes match own pipeline",
            all(
                v["columns"]
                == (
                    35
                    if v["representation"] == "P3_TABNET"
                    else sum(
                        len(a)
                        for a in r["source_pipeline"]["provenance"][
                            "categorical_vocabulary"
                        ].values()
                    )
                    + 27
                )
                for v in r["representations"]
            ),
        )
        for a in [r["output"], r["provenance"], r["donor_membership"]]:
            check(
                scope
                + " "
                + Path(a["path"]).name
                + " saved checksum verified",
                io.sha(io.ROOT / a["path"]) == a["sha256"],
            )
        saved = read(io.ROOT / r["output"]["path"])
        check(
            scope
            + " synthetic IDs unique, separated namespace and no fake source IDs/timestamps",
            saved.synthetic_id.is_unique
            and saved.synthetic_id.str.startswith("SMOTENC_V1_").all()
            and not set(saved)
            & {"raw_row_index", "Start_Time", "Weather_Timestamp"}
            and saved.Severity.isin([1, 4]).all(),
        )
        all_ids.extend(saved.synthetic_id.tolist())
        provenance.append(read(io.ROOT / r["provenance"]["path"]))
        for c in [1, 2, 3, 4]:
            classrows.append(
                dict(
                    scope=scope,
                    Severity=c,
                    real_count=r["real_class_counts"][str(c)],
                    synthetic_count=r["synthetic_budgets"].get(str(c), 0),
                    augmented_count=r["final_class_counts"][str(c)],
                    real_records_retained=True,
                )
            )
        generation.append(
            dict(
                scope=scope,
                real_rows=r["real_rows"],
                eligible_donors=r["eligible_donors"],
                generator_only_excluded_donors=len(r["excluded_donors"]),
                synthetic_rows=r["synthetic_rows"],
                augmented_rows=r["augmented_rows"],
                imbalance_ratio_before=r["imbalance_ratio_before"],
                imbalance_ratio_after=r["imbalance_ratio_after"],
                k_neighbors=",".join(
                    str(x["k_neighbors"]) for x in r["sampling_runs"]
                ),
                same_seed_reproducible=True,
                roundoff_corrected_cells=len(r["roundoff_corrections"]),
                **r["duplicates"],
                **r["relation_diagnostics"],
            )
        )
        validity += r["validity"]
        duplicates += r["duplicate_rows"]
        representations += [
            {k: v for k, v in x.items() if k != "feature_names"}
            for x in r["representations"]
        ]
        examples += r["examples"]
        corrections += r["roundoff_corrections"]
        resources.append(
            dict(
                scope=scope,
                generation_seconds=r["generation_seconds"],
                same_seed_reproduction_seconds=r[
                    "reproduction_generation_seconds"
                ],
                scope_execution_seconds=r["resources"]["execution_seconds"],
                peak_scope_process_ram_mib=r["resources"][
                    "peak_process_ram_mib"
                ],
                resource_scope="Independent scope child process; peak includes loading, generation, duplicate checks and transforms",
            )
        )
    check(
        "All full/fold synthetic IDs globally unique and partitions distinct",
        len(all_ids) == len(set(all_ids)) == 29438,
    )
    prov = write_parquet(
        pd.concat(provenance, ignore_index=True),
        OUT / "synthetic_provenance.parquet",
    )
    io.dump(
        OUT / "inverse_roundoff_corrections.json",
        dict(
            tolerance_absolute_original_units=1e-10,
            large_clipping_applied=False,
            corrections=corrections,
        ),
    )
    check(
        "Combined provenance row count and checksum verify",
        prov["rows"] == 29438
        and io.sha(io.ROOT / prov["path"]) == prov["sha256"],
    )
    for name, rows in [
        (TABLES[0], classrows),
        (TABLES[1], generation),
        (TABLES[2], validity),
        (TABLES[3], duplicates),
        (TABLES[4], [r for r in generation if r["scope"] != "FULL_TRAIN"]),
        (TABLES[5], representations),
        (TABLES[6], resources),
        (TABLES[7], examples),
    ]:
        table(name, rows)
    check(
        "Previous TASK01-12 reports/configs/modules and base requirements unchanged",
        all(io.sha(Path(p)) == h for p, h in frozen.items()),
    )
    check(
        "Previous real datasets, masks, pipeline artifacts, and unread validation/test/truth stats unchanged",
        all(
            (Path(p).stat().st_size, Path(p).stat().st_mtime_ns) == v
            for p, v in stats.items()
        ),
    )
    from smotenc_materials import figures, report

    figure_names = figures(
        pd.DataFrame(classrows),
        pd.DataFrame(generation),
        pd.DataFrame(validity),
    )
    check(
        "Eight tables and five English 300 DPI presentation figures exist",
        len(figure_names) == 5
        and all((io.TABLE / (n + ".csv")).exists() for n in TABLES),
    )
    versions = dict(
        imbalanced_learn=imblearn.__version__,
        sklearn_compat=importlib.metadata.version("sklearn-compat"),
        sklearn=sklearn.__version__,
        numpy=np.__version__,
        pandas=pd.__version__,
    )
    artifacts = [
        io.artifact(p)
        for p in OUT.rglob("*")
        if p.is_file() and p.name != "artifact_index.json"
    ]
    check(
        "All new synthetic/provenance/membership/result artifact checksums verify",
        all(io.sha(io.ROOT / a["path"]) == a["sha256"] for a in artifacts),
    )
    summary = dict(
        task="TASK-13",
        status="COMPLETE_WITH_WARNINGS",
        ready_for_task14=True,
        experiment_id=EXPERIMENT,
        dataset_version="WORKING_DATASET_V1",
        source_pipeline="P0_PRIMARY_B0__FULL_TRAIN",
        versions=versions,
        random_seed=42,
        k_neighbors=5,
        scopes=generation,
        full_train=results["FULL_TRAIN"],
        resources=resource.result(),
        scope_resources=resources,
        scope_resource_policy="Sequential isolated child processes; parent peak excludes child memory; independent child peaks reported separately",
        validation=checks,
        passed_checks=len(checks),
        failed_checks=0,
        fixtures_passed=6,
        generated_tables=TABLES,
        generated_figures=figure_names,
        synthetic_training_records_generated=29438,
        full_train_synthetic_rows=11756,
        fold_synthetic_rows={
            s: results[s]["synthetic_rows"] for s in SCOPES[1:]
        },
        validation_content_accessed=False,
        test_accessed=False,
        truth_accessed=False,
        raw_csv_full_duckdb_accessed=False,
        classifier_training_executed=False,
        ctgan_executed=False,
        new_injection_executed=False,
        task14_executed=False,
        utility_pool_generated=False,
        academic_35_compliance="UNCHANGED_CONDITIONAL_PENDING",
        warnings=[
            "Synthetic oversampling does not add independent real minority observations",
            "703.1 mph donor excluded only for generation; frozen scaler still reflects that real observation",
            "Statistical relation diagnostics and duplicate counts are not full fidelity/utility evaluation",
            "Minority-only augmentation is not a complete four-class TSTR utility pool",
            "Exact donor/neighbor ancestry NOT_AVAILABLE from public SMOTENC API",
        ],
    )
    manifest = dict(
        version="SYN_SMOTENC_V1",
        experiment_id=EXPERIMENT,
        status="READY_FOR_TASK14",
        versions=versions,
        scopes={
            s: dict(
                output=r["output"],
                provenance=r["provenance"],
                source_pipeline=r["source_pipeline"],
                fit_membership=r["fit_membership"],
                donor_membership=r["donor_membership"],
                excluded_donors=r["excluded_donors"],
                budgets=r["synthetic_budgets"],
                sampler_configuration=r["sampling_runs"],
                generator_contract=r["generator_api_parameters"],
                representations=r["representations"],
                synthetic_digest=r["scaled_synthetic_digest"],
            )
            for s, r in results.items()
        },
        combined_provenance=prov,
        augmented_data_api="smotenc_dataset.augmented_representation(scope, representation); existing real TRAIN plus matching synthetic partition, on demand",
        synthetic_storage="Only 32 original-unit mixed fields/helpers plus synthetic_id and Severity; cyclical columns derived on demand",
        exact_duplicate_policy="Float64 equality, signed zero canonicalized, no rounding; literal categories; int Boolean/helpers; full column equality joins",
        inverse_roundoff_policy="Only <=1e-10 original-unit bound roundoff snapped; larger violations fail and save invalid records",
        exact_ancestry="NOT_AVAILABLE",
        frozen_preprocessing_refitted=False,
        donor_eligibility_contract="configs/synthetic_augmentation_budget.json",
        ctgan_executed=False,
        utility_pool_status="PLANNED_NOT_GENERATED; minority augmentation is not four-class TSTR",
        validation_test_truth_read=False,
        academic_35_compliance="UNCHANGED_CONDITIONAL_PENDING",
        implementation_checksums={
            p: io.sha(io.ROOT / p)
            for p in [
                "src/13_smotenc_generation.py",
                "src/smotenc_adapter.py",
                "src/smotenc_worker.py",
                "src/smotenc_materials.py",
                "tests/test_task13_smotenc.py",
            ]
        },
    )
    io.dump(io.ROOT / "configs/smotenc_generation_manifest.json", manifest)
    io.dump(
        OUT / "artifact_index.json",
        dict(artifacts=artifacts, protected_previous_file_checksums=frozen),
    )
    report(
        summary,
        pd.DataFrame(classrows),
        pd.DataFrame(generation),
        pd.DataFrame(validity),
        pd.DataFrame(duplicates),
        pd.DataFrame(representations),
        pd.DataFrame(resources),
    )
    io.dump(io.TASK / "TASK_13_SUMMARY.json", summary)
    print((io.TASK / "TASK_13_TERMINAL.txt").read_text(encoding="utf-8"))
    logging.info("TASK13 COMPLETE_WITH_WARNINGS; TASK14 not started")


if __name__ == "__main__":
    sys.addaudithook(hook)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(io.TASK / "TASK_13_RUN.log", encoding="utf-8"),
        ],
    )
    try:
        with monitor_class()() as resource:
            execute(resource)
    except Exception as exc:
        logging.exception("TASK13 FAILED; not ready for TASK14")
        io.dump(
            io.TASK / "TASK_13_FAILURE.json",
            dict(status="FAILED", ready_for_task14=False, error=str(exc)),
        )
        raise
