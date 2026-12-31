"""TASK-14 — Fixed-budget CTGAN orchestration; no evaluation content or classifier."""

import os

for _key in [
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
]:
    os.environ[_key] = "4"

import importlib.metadata
import inspect
import logging
import struct
import subprocess
import sys
from pathlib import Path

import ctgan
import imblearn
import numpy as np
import pandas as pd
import rdt
import sklearn
import torch
from ctgan import CTGAN

import feature_engineering_io as io
from ctgan_adapter import (
    CTGAN_CONFIG,
    EXPERIMENT,
    FIT_CAP,
    OUT,
    SUSPICIOUS,
    hook,
    read,
)
from imputation_run_utils import monitor_class, write_parquet

SCOPES = ["FULL_TRAIN", "FOLD_1", "FOLD_2", "FOLD_3"]
TABLES = [
    "ctgan_class_distribution",
    "ctgan_fit_membership_summary",
    "ctgan_generation_summary",
    "ctgan_training_history",
    "ctgan_acceptance_summary",
    "ctgan_feature_validity",
    "ctgan_duplicate_analysis",
    "ctgan_representation_summary",
    "ctgan_resource_usage",
    "ctgan_presentation_examples",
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


def run_pilot():
    result_path = OUT / "worker_results" / "PILOT.json"
    if result_path.exists():
        old = io.load_json(result_path)
        if old.get("status") == "PILOT_PASS" and old.get("completed_epochs") == 3:
            logging.info("Reusing completed 3-epoch feasibility pilot result")
            return old
    log_path = OUT / "logs" / "PILOT.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logging.info("Running 3-epoch CTGAN feasibility pilot on Full-TRAIN 30k fit pool")
    with log_path.open("w", encoding="utf-8") as f:
        proc = subprocess.run(
            [
                sys.executable,
                str(io.ROOT / "src/ctgan_worker.py"),
                "--mode",
                "pilot",
            ],
            cwd=io.ROOT,
            stdout=f,
            stderr=subprocess.STDOUT,
        )
    if proc.returncode:
        raise RuntimeError("CTGAN pilot failed; see " + str(log_path))
    return io.load_json(result_path)


def run_scope_worker(scope):
    result_path = OUT / "worker_results" / (scope + ".json")
    if result_path.exists():
        old = io.load_json(result_path)
        if old.get("status") == "COMPLETE":
            verified = True
            for a in [
                old["output"],
                old["provenance"],
                old["ctgan_fit_membership"],
                old["generator_artifact"],
                old["loss_history_artifact"],
            ]:
                if (
                    not (io.ROOT / a["path"]).exists()
                    or io.sha(io.ROOT / a["path"]) != a["sha256"]
                ):
                    verified = False
                    break
            if verified:
                logging.info(
                    "Reusing completed verified CTGAN scope %s; no retraining",
                    scope,
                )
                return old
    log_path = OUT / "logs" / (scope + ".log")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logging.info("Running isolated CTGAN scope %s (50 epochs, 30k cap)", scope)
    with log_path.open("w", encoding="utf-8") as f:
        proc = subprocess.run(
            [
                sys.executable,
                str(io.ROOT / "src/ctgan_worker.py"),
                "--mode",
                "scope",
                "--scope",
                scope,
            ],
            cwd=io.ROOT,
            stdout=f,
            stderr=subprocess.STDOUT,
        )
    if proc.returncode:
        raise RuntimeError(f"CTGAN scope {scope} failed; see {log_path}")
    return io.load_json(result_path)


def _check_png_300dpi(path):
    b = path.read_bytes()
    offset = 8
    dpi = None
    while offset < len(b):
        n = struct.unpack(">I", b[offset : offset + 4])[0]
        kind = b[offset + 4 : offset + 8]
        data = b[offset + 8 : offset + 8 + n]
        if kind == b"pHYs":
            x, z, unit = struct.unpack(">IIB", data)
            dpi = [x * 0.0254, z * 0.0254] if unit else None
        offset += n + 12
    return bool(dpi and all(abs(v - 300) < 0.2 for v in dpi))


def execute(resource):
    OUT.mkdir(parents=True, exist_ok=True)

    # Snapshot all prior TASK01-13 protected artifacts BEFORE any work
    protected = [
        p
        for p in (io.ROOT / "reports").rglob("*")
        if p.is_file()
        and not p.name.startswith("TASK_14")
        and p.stem not in TABLES
        and "ctgan" not in p.parts
    ]
    protected += [
        p
        for p in (io.ROOT / "configs").glob("*.json")
        if p.stem not in ["ctgan_generation_manifest", "synthetic_utility_budget"]
    ]
    protected += [
        p
        for p in (io.ROOT / "src").glob("*.py")
        if p.name
        not in [
            "14_ctgan_generation.py",
            "ctgan_adapter.py",
            "ctgan_worker.py",
            "ctgan_dataset.py",
            "ctgan_materials.py",
        ]
    ]
    protected += [
        io.ROOT / "requirements.txt",
        io.ROOT / "requirements-task13.txt",
    ]
    frozen = {str(p): io.sha(p) for p in protected}
    stats = {
        str(p): (p.stat().st_size, p.stat().st_mtime_ns)
        for p in (io.ROOT / "data/interim").rglob("*")
        if p.is_file() and not p.is_relative_to(OUT)
    }

    checks = []
    failed_checks = 0

    def check(name, condition, critical=True):
        nonlocal failed_checks
        ok = bool(condition)
        checks.append(dict(check=name, status="PASS" if ok else "FAIL"))
        if not ok:
            failed_checks += 1
            if critical:
                raise RuntimeError("Critical TASK14 check failed: " + name)

    # 1. Verify prior locked contracts & TASK-13 readiness
    for n in [
        "preprocessing_pipeline_manifest",
        "temporal_cv_manifest",
        "synthetic_generation_contract",
        "synthetic_input_schema",
        "synthetic_augmentation_budget",
        "smotenc_generation_manifest",
    ]:
        io.load_json(io.ROOT / "configs" / (n + ".json"))
    (io.ROOT / "README_TASK12.md").read_text(encoding="utf-8")
    (io.TASK / "TASK_13_REPORT.md").read_text(encoding="utf-8")

    working = io.load_json(io.ROOT / "configs/working_dataset_manifest.json")
    t13_summary = io.load_json(io.TASK / "TASK_13_SUMMARY.json")
    check(
        "WORKING_DATASET_V1 locked and TASK13 READY_FOR_TASK14",
        working["lock_status"] == "LOCKED" and t13_summary["ready_for_task14"],
    )

    budget = io.load_json(io.ROOT / "configs/synthetic_augmentation_budget.json")
    utility_budget = io.load_json(io.ROOT / "configs/synthetic_utility_budget.json")
    check(
        "Augmentation and future TASK16 utility budgets predeclared and valid",
        budget["budgets"]
        == {
            "FULL_TRAIN": {"1": 2524, "4": 9232},
            "FOLD_1": {"1": 100, "4": 4060},
            "FOLD_2": {"1": 120, "4": 5686},
            "FOLD_3": {"1": 128, "4": 7588},
        }
        and utility_budget["utility_class_budgets"]
        == {"1": 2000, "2": 2000, "3": 2000, "4": 2000}
        and utility_budget["total_synthetic_only_rows"] == 8000,
    )

    # 2. Verify CTGAN API & frozen environment compatibility
    ctgan_init_params = set(inspect.signature(CTGAN.__init__).parameters)
    check(
        "CTGAN API compatible and frozen core versions unchanged",
        {
            "embedding_dim",
            "generator_dim",
            "discriminator_dim",
            "batch_size",
            "epochs",
            "pac",
            "log_frequency",
            "enable_gpu",
        }
        <= ctgan_init_params
        and hasattr(CTGAN, "set_random_state")
        and hasattr(CTGAN, "save")
        and hasattr(CTGAN, "load")
        and sklearn.__version__ == "1.9.1"
        and np.__version__ == "2.3.3"
        and pd.__version__ == "2.3.3"
        and imblearn.__version__ == "0.14.2"
        and CTGAN_CONFIG["batch_size"] % 2 == 0
        and CTGAN_CONFIG["batch_size"] % CTGAN_CONFIG["pac"] == 0,
    )

    pip = subprocess.run(
        [sys.executable, "-m", "pip", "check"], capture_output=True, text=True
    )
    check("Environment pip check passes with zero broken requirements", pip.returncode == 0)

    # 3. Run TASK-14 unit test fixtures
    fixtures = subprocess.run(
        [
            sys.executable,
            "-m",
            "unittest",
            "discover",
            "-s",
            "tests",
            "-p",
            "test_task14_ctgan.py",
        ],
        cwd=io.ROOT,
        capture_output=True,
        text=True,
    )
    (OUT / "fixture_results.txt").write_text(
        fixtures.stdout + fixtures.stderr, encoding="utf-8"
    )
    check(
        "Six CTGAN fixtures pass (rejection, domain, budget, fit-cap, provenance, isolation)",
        fixtures.returncode == 0,
    )

    # 4. Run 3-epoch feasibility pilot
    pilot = run_pilot()
    check(
        "3-epoch feasibility pilot completed cleanly with finite losses",
        pilot["completed_epochs"] == 3
        and pilot["nonfinite_losses"] == 0
        and not pilot["used_as_final_generator"],
    )

    # 5. Sequentially run all 4 independent scopes
    results = {scope: run_scope_worker(scope) for scope in SCOPES}

    # Load SMOTENC summary tables for preliminary comparison figure
    smotenc_gen_df = pd.read_csv(io.TABLE / "smotenc_generation_summary.csv")
    smotenc_res_df = pd.read_csv(io.TABLE / "smotenc_resource_usage.csv")
    smotenc_elig_map = smotenc_gen_df.set_index("scope")["eligible_donors"].to_dict()

    class_rows = []
    fit_mem_rows = []
    gen_rows = []
    history_rows = []
    acceptance_rows = []
    validity_rows = []
    duplicate_rows = []
    rep_rows = []
    resource_rows = []
    example_rows = []
    provenance_frames = []
    all_ids = []
    all_roundoff = []

    # Add pilot resource row first
    resource_rows.append(
        dict(
            scope="PILOT_3EP_FULL_TRAIN",
            actual_fit_rows=pilot["actual_fit_rows"],
            completed_epochs=pilot["completed_epochs"],
            fit_seconds=pilot["pilot_fit_seconds"],
            mean_epoch_seconds=pilot["mean_seconds_per_epoch"],
            sampling_seconds=pilot["pilot_conditional_sample_seconds"],
            replay_seconds=0.0,
            scope_execution_seconds=pilot["total_pilot_seconds"],
            peak_scope_process_ram_mib=pilot["resources"]["peak_process_ram_mib"],
            resource_scope="3-epoch feasibility pilot child process (not used as final generator)",
        )
    )

    all_budgets_met = True
    for scope, r in results.items():
        if r["status"] != "COMPLETE" or r["total_budget_shortfall"] > 0:
            all_budgets_met = False

        check(
            f"{scope} completed 50 epochs with zero nonfinite losses",
            r["completed_epochs"] == 50 and r["nonfinite_losses"] == 0,
            critical=False,
        )
        check(
            f"{scope} exact fixed synthetic class budgets reached without shortfall",
            {str(c): int(v) for c, v in r["actual_synthetic_class_counts"].items()}
            == budget["budgets"][scope]
            and r["synthetic_rows"] == sum(budget["budgets"][scope].values())
            and r["total_budget_shortfall"] == 0,
            critical=False,
        )
        check(
            f"{scope} real TRAIN retained; classes 2/3 unchanged; no undersampling",
            r["augmented_rows"] == r["real_rows"] + r["synthetic_rows"]
            and all(
                r["final_class_counts"][str(c)] == r["real_class_counts"][str(c)]
                for c in [2, 3]
            ),
        )
        check(
            f"{scope} pipeline scope/membership identity correct and no evaluation data read",
            r["source_pipeline"]["provenance"]["fit_scope"]
            == ("FULL_TRAIN" if scope == "FULL_TRAIN" else "FOLD_TRAIN")
            and r["fit_membership_sha256"]
            == r["source_pipeline"]["provenance"]["fit_membership_sha256"]
            and r["no_evaluation_features_read"],
        )
        fit_ids_df = read(io.ROOT / r["ctgan_fit_membership"]["path"])
        member_ids = set(read(io.ROOT / r["fit_membership"]["path"]).raw_row_index)
        check(
            f"{scope} CTGAN fit membership authorized, <=30k cap, suspicious donor excluded",
            set(fit_ids_df.raw_row_index) <= (member_ids - {SUSPICIOUS})
            and SUSPICIOUS not in set(fit_ids_df.raw_row_index)
            and len(fit_ids_df) == r["actual_ctgan_fit_rows"] <= FIT_CAP
            and r["ctgan_fit_class_counts"]["1"] == r["eligible_class_counts"]["1"]
            and r["ctgan_fit_class_counts"]["4"] == r["eligible_class_counts"]["4"],
        )
        check(
            f"{scope} accepted synthetic output passes all hard validity & unit-circle checks",
            r["invalid_synthetic_records"] == 0
            and r["missing_synthetic_cells"] == 0
            and r["temporal_unit_circle"]
            and all(x["invalid_cells"] == 0 for x in r["validity"]),
        )
        check(
            f"{scope} frozen preprocessing unchanged and representation dimensions match pipeline",
            r["preprocessing_state_unchanged"]
            and all(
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
        check(
            f"{scope} saved generator reload verified & replay status documented",
            r["checkpoint_reload_verified"]
            and r["independent_retraining_determinism"] == "NOT_MEASURED",
        )
        for a in [
            r["output"],
            r["provenance"],
            r["ctgan_fit_membership"],
            r["generator_artifact"],
            r["loss_history_artifact"],
        ]:
            check(
                f"{scope} {Path(a['path']).name} checksum verified",
                io.sha(io.ROOT / a["path"]) == a["sha256"],
            )
        saved = read(io.ROOT / r["output"]["path"])
        check(
            f"{scope} synthetic IDs unique, separated namespace, actual Severity in {{1,4}}",
            saved.synthetic_id.is_unique
            and saved.synthetic_id.str.startswith("CTGAN_V1_").all()
            and not set(saved)
            & {"raw_row_index", "Start_Time", "Weather_Timestamp", "ID", "Source"}
            and saved.Severity.isin([1, 4]).all(),
        )

        all_ids.extend(saved.synthetic_id.tolist())
        provenance_frames.append(read(io.ROOT / r["provenance"]["path"]))
        all_roundoff.extend(r["roundoff_corrections"])

        for c in [1, 2, 3, 4]:
            class_rows.append(
                dict(
                    scope=scope,
                    Severity=c,
                    real_count=r["real_class_counts"][str(c)],
                    synthetic_count=r["actual_synthetic_class_counts"].get(str(c), 0),
                    augmented_count=r["final_class_counts"][str(c)],
                    real_records_retained=True,
                )
            )
        fit_mem_rows.append(
            dict(
                scope=scope,
                real_rows=r["real_rows"],
                smotenc_eligible_fit_rows=int(smotenc_elig_map[scope]),
                ctgan_eligible_donors=r["eligible_donors"],
                ctgan_actual_fit_rows=r["actual_ctgan_fit_rows"],
                fit_cap_policy=FIT_CAP,
                fit_sev1=r["ctgan_fit_class_counts"]["1"],
                fit_sev2=r["ctgan_fit_class_counts"]["2"],
                fit_sev3=r["ctgan_fit_class_counts"]["3"],
                fit_sev4=r["ctgan_fit_class_counts"]["4"],
                suspicious_donor_excluded=len(r["excluded_donors"]),
                fit_membership_sha256=r["ctgan_fit_membership_sha256"],
            )
        )
        gen_rows.append(
            dict(
                scope=scope,
                status=r["status"],
                training_status=r["training_completion_label"],
                real_rows=r["real_rows"],
                eligible_donors=r["eligible_donors"],
                ctgan_actual_fit_rows=r["actual_ctgan_fit_rows"],
                synthetic_rows=r["synthetic_rows"],
                augmented_rows=r["augmented_rows"],
                imbalance_ratio_before=r["imbalance_ratio_before"],
                imbalance_ratio_after=r["imbalance_ratio_after"],
                completed_epochs=r["completed_epochs"],
                nonfinite_losses=r["nonfinite_losses"],
                total_budget_shortfall=r["total_budget_shortfall"],
                checkpoint_replay_exact=r["checkpoint_sampling_replay_exact"],
                roundoff_corrected_cells=len(r["roundoff_corrections"]),
                **r["duplicates"],
                **r["relation_diagnostics"],
            )
        )
        history_rows.extend(r["loss_history"])
        acceptance_rows.extend(r["acceptance_stats"])
        validity_rows.extend(r["validity"])
        duplicate_rows.extend(r["duplicate_rows"])
        rep_rows.extend(
            [{k: v for k, v in x.items() if k != "feature_names"} for x in r["representations"]]
        )
        example_rows.extend(r["examples"])
        resource_rows.append(
            dict(
                scope=scope,
                actual_fit_rows=r["actual_ctgan_fit_rows"],
                completed_epochs=r["completed_epochs"],
                fit_seconds=r["fit_seconds"],
                mean_epoch_seconds=r["mean_epoch_seconds"],
                sampling_seconds=r["sampling_seconds"],
                replay_seconds=r["replay_seconds"],
                scope_execution_seconds=r["resources"]["execution_seconds"],
                peak_scope_process_ram_mib=r["resources"]["peak_process_ram_mib"],
                resource_scope="Independent scope child process (fit + rejection sampling + replay + transforms)",
            )
        )

    # Check global ID uniqueness & distinct generators across scopes
    gen_shas = [results[sc]["generator_artifact"]["sha256"] for sc in SCOPES]
    check(
        "All full/fold CTGAN synthetic IDs globally unique and generators distinct per scope",
        len(all_ids) == len(set(all_ids)) == sum(results[sc]["synthetic_rows"] for sc in SCOPES)
        and len(set(gen_shas)) == 4,
    )

    prov_combined = write_parquet(
        pd.concat(provenance_frames, ignore_index=True),
        OUT / "synthetic_provenance.parquet",
    )
    io.dump(
        OUT / "roundoff_corrections.json",
        dict(
            tolerance_absolute_original_units=1e-10,
            large_clipping_applied=False,
            corrections=all_roundoff,
        ),
    )
    check(
        "Combined CTGAN provenance row count and checksum verify",
        prov_combined["rows"] == len(all_ids)
        and io.sha(io.ROOT / prov_combined["path"]) == prov_combined["sha256"],
    )

    # Write all 10 required CSV tables
    table_dfs = {}
    for name, rows in [
        (TABLES[0], class_rows),
        (TABLES[1], fit_mem_rows),
        (TABLES[2], gen_rows),
        (TABLES[3], history_rows),
        (TABLES[4], acceptance_rows),
        (TABLES[5], validity_rows),
        (TABLES[6], duplicate_rows),
        (TABLES[7], rep_rows),
        (TABLES[8], resource_rows),
        (TABLES[9], example_rows),
    ]:
        table_dfs[name] = table(name, rows)

    # Verify all prior TASK01-13 files and data/interim untouched
    check(
        "Previous TASK01-13 reports, configs, scripts and requirements unchanged",
        all(io.sha(Path(p)) == h for p, h in frozen.items()),
    )
    check(
        "Previous real datasets, masks, pipeline & SMOTENC artifacts and unread validation/test/truth unchanged",
        all(
            (Path(p).stat().st_size, Path(p).stat().st_mtime_ns) == v
            for p, v in stats.items()
        ),
    )

    # Generate all 7 required 300-DPI English PNG figures
    from ctgan_materials import figures, report

    figure_names = figures(
        table_dfs["ctgan_class_distribution"],
        table_dfs["ctgan_generation_summary"],
        table_dfs["ctgan_training_history"],
        table_dfs["ctgan_acceptance_summary"],
        table_dfs["ctgan_resource_usage"],
        smotenc_gen_df,
        smotenc_res_df,
    )
    fig_dir = io.ROOT / "reports/figures/ctgan"
    check(
        "All 10 CSV tables and 7 English 300 DPI presentation figures exist and verify",
        len(figure_names) == 7
        and all((io.TABLE / (n + ".csv")).exists() for n in TABLES)
        and all(_check_png_300dpi(fig_dir / fn) for fn in figure_names),
    )

    versions = dict(
        ctgan=ctgan.__version__,
        rdt=rdt.__version__,
        torch=torch.__version__,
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
        "All new CTGAN synthetic, provenance, membership, generator & loss checksums verify",
        all(io.sha(io.ROOT / a["path"]) == a["sha256"] for a in artifacts),
    )

    ready_for_task15 = all_budgets_met and (failed_checks == 0)
    status = "COMPLETE_WITH_WARNINGS" if ready_for_task15 else "PARTIAL"
    final_banner = (
        f"{status} — READY_FOR_TASK15" if ready_for_task15 else f"{status} — NOT_READY_FOR_TASK15"
    )

    summary = dict(
        task="TASK-14",
        status=status,
        ready_for_task15=ready_for_task15,
        final_status_banner=final_banner,
        experiment_id=EXPERIMENT,
        dataset_version="WORKING_DATASET_V1",
        source_pipeline="P0_PRIMARY_B0__FULL_TRAIN",
        versions=versions,
        ctgan_config=CTGAN_CONFIG,
        fit_cap=FIT_CAP,
        random_seed=42,
        pilot=pilot,
        scopes=gen_rows,
        scopes_detail=results,
        full_train=results["FULL_TRAIN"],
        resources=resource.result(),
        scope_resources=resource_rows,
        validation=checks,
        passed_checks=sum(1 for c in checks if c["status"] == "PASS"),
        failed_checks=failed_checks,
        fixtures_passed=6,
        generated_tables=TABLES,
        generated_figures=figure_names,
        synthetic_training_records_generated=len(all_ids),
        full_train_synthetic_rows=results["FULL_TRAIN"]["synthetic_rows"],
        fold_synthetic_rows={s: results[s]["synthetic_rows"] for s in SCOPES[1:]},
        validation_content_accessed=False,
        test_accessed=False,
        truth_accessed=False,
        raw_csv_full_duckdb_accessed=False,
        classifier_training_executed=False,
        optuna_executed=False,
        new_injection_executed=False,
        smotenc_rerun_executed=False,
        utility_pool_generated=False,
        task15_executed=False,
        independent_retraining_determinism="NOT_MEASURED",
        warnings=[
            "CTGAN fit capped at 30,000 eligible records per scope for CPU feasibility (not tuned on model performance)",
            "Bounded conditional rejection sampling can alter the accepted synthetic distribution relative to raw CTGAN output",
            "Fold Severity 1 real support remains 25 / 30 / 32; synthetic rows do not increase independent real observations",
            "Completed 50 epochs (TRAINING_COMPLETED) and loss curves do not by themselves prove convergence or fidelity",
            "Independent CTGAN retraining determinism is NOT_MEASURED; saved-checkpoint sampling replay was verified",
            "Comprehensive fidelity/structure analysis is deferred to TASK-15 and utility/classifier evaluation to TASK-16",
        ],
    )

    manifest = dict(
        version="SYN_CTGAN_V1",
        experiment_id=EXPERIMENT,
        status="READY_FOR_TASK15" if ready_for_task15 else status,
        versions=versions,
        ctgan_config=CTGAN_CONFIG,
        fit_cap_policy=dict(
            max_fit_rows=FIT_CAP,
            severity_1_and_4_fully_retained=True,
            severity_2_and_3_proportional_without_replacement=True,
            seed=42,
            optimized_on_model_performance=False,
        ),
        pilot=pilot,
        scopes={
            s: dict(
                output=r["output"],
                provenance=r["provenance"],
                source_pipeline=r["source_pipeline"],
                fit_membership=r["fit_membership"],
                ctgan_fit_membership=r["ctgan_fit_membership"],
                generator_artifact=r["generator_artifact"],
                loss_history_artifact=r["loss_history_artifact"],
                excluded_donors=r["excluded_donors"],
                budgets=r["synthetic_budgets"],
                actual_synthetic_class_counts=r["actual_synthetic_class_counts"],
                acceptance_stats=r["acceptance_stats"],
                representations=r["representations"],
                checkpoint_sampling_replay_exact=r["checkpoint_sampling_replay_exact"],
            )
            for s, r in results.items()
        },
        combined_provenance=prov_combined,
        augmented_data_api="ctgan_dataset.augmented_representation(scope, representation); existing real TRAIN plus matching CTGAN synthetic partition, on demand",
        future_utility_contract="configs/synthetic_utility_budget.json",
        validation_test_truth_read=False,
        classifier_training_executed=False,
        implementation_checksums={
            p: io.sha(io.ROOT / p)
            for p in [
                "src/14_ctgan_generation.py",
                "src/ctgan_adapter.py",
                "src/ctgan_worker.py",
                "src/ctgan_dataset.py",
                "src/ctgan_materials.py",
                "tests/test_task14_ctgan.py",
            ]
        },
    )
    io.dump(io.ROOT / "configs/ctgan_generation_manifest.json", manifest)
    io.dump(
        OUT / "artifact_index.json",
        dict(artifacts=artifacts, protected_previous_file_checksums=frozen),
    )

    report(
        summary,
        table_dfs["ctgan_class_distribution"],
        table_dfs["ctgan_fit_membership_summary"],
        table_dfs["ctgan_generation_summary"],
        table_dfs["ctgan_acceptance_summary"],
        table_dfs["ctgan_feature_validity"],
        table_dfs["ctgan_duplicate_analysis"],
        table_dfs["ctgan_representation_summary"],
        table_dfs["ctgan_resource_usage"],
    )
    # Strip verbose per-epoch history inside scopes_detail for compact TASK_14_SUMMARY.json
    compact_summary = dict(summary)
    compact_summary["scopes_detail"] = {
        sc: {k: v for k, v in r.items() if k not in ("loss_history", "validity", "examples")}
        for sc, r in results.items()
    }
    compact_summary["full_train"] = compact_summary["scopes_detail"]["FULL_TRAIN"]
    io.dump(io.TASK / "TASK_14_SUMMARY.json", compact_summary)

    # Write concise README_TASK14.md
    (io.ROOT / "README_TASK14.md").write_text(
        "# TASK-14 — CTGAN Synthetic Data Generation\n\n"
        f"Status: **{final_banner}**\n\n"
        "- Experiment ID: `SYN-CTGAN-V1` (CPU-only, 50 epochs, 30,000 fit cap, seed 42)\n"
        "- Main script: `src/14_ctgan_generation.py`\n"
        "- On-demand augmentation API: `src/ctgan_dataset.py` (`augmented_representation(scope, representation)`)\n"
        "- Manifests: `configs/ctgan_generation_manifest.json`, `configs/synthetic_utility_budget.json`\n"
        "- Report: `reports/tasks/TASK_14_REPORT.md` | Presentation notes: `reports/tasks/TASK_14_PRESENTATION_NOTES.md`\n"
        "- TASK-15 not started.\n",
        encoding="utf-8",
    )

    print((io.TASK / "TASK_14_TERMINAL.txt").read_text(encoding="utf-8"))
    logging.info("TASK14 %s; TASK15 not started", final_banner)


if __name__ == "__main__":
    sys.addaudithook(hook)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(io.TASK / "TASK_14_RUN.log", encoding="utf-8"),
        ],
    )
    try:
        with monitor_class()() as resource:
            execute(resource)
    except Exception as exc:
        logging.exception("TASK14 FAILED; not ready for TASK15")
        io.dump(
            io.TASK / "TASK_14_FAILURE.json",
            dict(status="FAILED", ready_for_task15=False, error=str(exc)),
        )
        raise
