"""Orchestrate fixed imputation experiments, truth gating, and control learners."""

import os

for _key in [
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
]:
    os.environ[_key] = "2"

import inspect
import logging
import subprocess
import sys
import time
from datetime import datetime, timezone

import lightgbm
import numpy as np
import pandas as pd
import sklearn

import imputation_run_utils as io
from deterministic_preparation import NUMERICAL
from imputation_components import IterativeImputer
from imputation_metrics import relative_improvement

NAMES = [
    "imputation_reconstruction_metrics",
    "imputation_scenario_comparison",
    "imputation_feature_improvement",
    "imputation_categorical_metrics",
    "imputation_validity_summary",
    "imputation_distribution_summary",
    "imputation_computational_comparison",
    "imputation_downstream_metrics",
    "imputation_downstream_per_class",
    "imputation_method_decision",
]


def run_worker(phase, method):
    result_file = io.OUT / (
        "pilot_results.json"
        if phase == "pilot"
        else f"worker_results/{method}_{phase}.json"
    )
    if result_file.exists():
        result = io.load_json(result_file)
        if result.get("status") in ["COMPLETE", "FEASIBLE"]:
            logging.info(
                "Reusing completed %s %s result; no additional fit",
                phase,
                method,
            )
            return result
    log = io.OUT / "logs" / f"{method}_{phase}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    logging.info("Running isolated %s %s worker", phase, method)
    with log.open("w", encoding="utf-8") as stream:
        process = subprocess.Popen(
            [
                sys.executable,
                str(io.ROOT / "src/imputation_worker.py"),
                "--phase",
                phase,
                "--method",
                method,
            ],
            cwd=io.ROOT,
            stdout=stream,
            stderr=subprocess.STDOUT,
        )
        heartbeat = time.monotonic()
        while process.poll() is None:
            time.sleep(0.5)
            if time.monotonic() - heartbeat >= 30:
                logging.info(
                    "%s %s still running (no truth access in fit worker)",
                    phase,
                    method,
                )
                heartbeat = time.monotonic()
    if process.returncode:
        raise RuntimeError("Worker failed: " + str(log))
    return io.load_json(result_file)


def seal_all_predictions(reconstruction, manifest):
    manifest_path = io.ROOT / "configs/reconstruction_benchmark_manifest.json"
    if (io.OUT / "all_predictions_locked.json").exists():
        from imputation_evaluator import verify_prediction_batch

        verify_prediction_batch()
        logging.info(
            "Reusing original six prediction locks and timestamps; predictions remain unchanged"
        )
        return
    receipts = []
    for method, result in reconstruction.items():
        for scenario in result["scenarios"]:
            sid = scenario["scenario"]
            saved = scenario["prediction"]
            frame = io.read_parquet(io.ROOT / saved["path"])
            keys = io.read_parquet(
                io.ROOT / manifest["scenarios"][sid]["files"]["MASK"]["path"]
            )
            if frame.duplicated(
                ["raw_row_index", "feature_name"]
            ).any() or set(
                map(tuple, frame[["raw_row_index", "feature_name"]].values)
            ) != set(
                map(tuple, keys[["raw_row_index", "feature_name"]].values)
            ):
                raise RuntimeError(
                    "Prediction keys do not exactly match frozen mask"
                )
            if (
                not frame.method_id.eq(method).all()
                or not frame.experiment_id.eq(sid).all()
            ):
                raise RuntimeError("Method/scenario identity mismatch")
            if io.sha(io.ROOT / saved["path"]) != saved["sha256"]:
                raise RuntimeError("Saved prediction checksum mismatch")
            receipt = dict(
                status="PREDICTIONS_LOCKED",
                method_id=method,
                experiment_id=sid,
                prediction_path=saved["path"],
                prediction_sha256=saved["sha256"],
                experiment_manifest_sha256=io.sha(manifest_path),
                locked_at_utc=datetime.now(timezone.utc).isoformat(),
                truth_opened=False,
            )
            path = io.OUT / "receipts" / f"{method}_{sid}.json"
            io.dump(path, receipt)
            receipts.append(
                dict(
                    method_id=method,
                    experiment_id=sid,
                    receipt_path=path.relative_to(io.ROOT).as_posix(),
                    receipt_sha256=io.sha(path),
                )
            )
    if len(receipts) != 6:
        raise RuntimeError("Exactly six prediction sets required")
    io.dump(
        io.OUT / "all_predictions_locked.json",
        dict(
            status="ALL_PREDICTIONS_LOCKED",
            receipts=receipts,
            locked_at_utc=datetime.now(timezone.utc).isoformat(),
            truth_opened=False,
            benchmark_manifest_sha256=io.sha(manifest_path),
        ),
    )
    logging.info(
        "All six method/scenario predictions LOCKED; only now permit reconstruction truth evaluation"
    )


def execute(resource):
    io.OUT.mkdir(parents=True, exist_ok=True)
    benchmark = io.load_json(
        io.ROOT / "configs/reconstruction_benchmark_manifest.json"
    )
    academic = io.load_json(
        io.ROOT / "configs/injection_experiment_manifest.json"
    )
    guarded = io.load_json(io.ROOT / "configs/guarded_dataset_manifest.json")
    working = io.load_json(io.ROOT / "configs/working_dataset_manifest.json")
    for n in [
        "imputation_experiment_plan",
        "feature_policy",
        "experiment_protocol",
        "data_quality_policy",
    ]:
        io.load_json(io.ROOT / "configs" / f"{n}.json")
    (io.TASK / "TASK_09_REPORT.md").read_text(encoding="utf-8")
    protected = [
        p
        for p in (io.ROOT / "reports").rglob("*")
        if p.is_file()
        and not p.name.startswith("TASK_10")
        and p.stem not in NAMES
        and "imputation" not in p.parts
    ]
    protected += [
        p
        for p in (io.ROOT / "configs").glob("*.json")
        if p.name
        not in [
            "imputation_results_manifest.json",
            "imputation_strategy_recommendation.json",
        ]
    ]
    hashes = {str(p): io.sha(p) for p in protected}
    source_files = [
        guarded["files"]["TRAIN"],
        guarded["files"]["TRAIN_METADATA"],
        academic["files"]["TRAIN_FEATURES"],
        academic["files"]["MASK"],
        academic["files"]["PROVENANCE"],
        benchmark["fit_membership"],
        benchmark["evaluation_membership"],
    ]
    source_files += [
        v
        for s in benchmark["scenarios"].values()
        for k, v in s["files"].items()
        if k != "TRUTH"
    ]
    source_stats = {
        v["path"]: (
            (io.ROOT / v["path"]).stat().st_size,
            (io.ROOT / v["path"]).stat().st_mtime_ns,
        )
        for v in list(guarded["files"].values())
        + list(academic["files"].values())
    }
    source_stats.update(
        {
            v["path"]: (
                (io.ROOT / v["path"]).stat().st_size,
                (io.ROOT / v["path"]).stat().st_mtime_ns,
            )
            for v in working["files"].values()
        }
    )
    checks = []

    def check(name, condition):
        checks.append(dict(check=name, status="PASS" if condition else "FAIL"))
        if not condition:
            raise RuntimeError("Critical validation failed: " + name)

    check(
        "WORKING_DATASET_V1 locked and frozen experiments ready",
        working["lock_status"] == "LOCKED"
        and benchmark["status"] == academic["status"] == "READY_FOR_TASK10",
    )
    check(
        "TRAIN/academic sources, memberships and frozen masks checksum verified; no truth read",
        all(io.sha(io.ROOT / v["path"]) == v["sha256"] for v in source_files),
    )
    requested = {
        "initial_strategy",
        "max_iter",
        "tol",
        "imputation_order",
        "sample_posterior",
        "random_state",
        "add_indicator",
        "skip_complete",
        "n_nearest_features",
        "min_value",
        "max_value",
    }
    check(
        "Installed IterativeImputer and LightGBM support requested fixed APIs",
        requested <= set(inspect.signature(IterativeImputer).parameters)
        and {
            "n_estimators",
            "learning_rate",
            "num_leaves",
            "random_state",
            "n_jobs",
            "class_weight",
        }
        <= set(inspect.signature(lightgbm.LGBMClassifier).parameters),
    )
    fixture = subprocess.run(
        [
            sys.executable,
            "-m",
            "unittest",
            "discover",
            "-s",
            str(io.ROOT / "tests"),
            "-p",
            "test_task10_imputation.py",
        ],
        capture_output=True,
        text=True,
        cwd=io.ROOT,
    )
    io.dump(
        io.OUT / "fixture_results.json",
        dict(
            returncode=fixture.returncode,
            output=fixture.stdout + fixture.stderr,
        ),
    )
    check(
        "Imputation, bounds, observed preservation, batch equivalence, metric and method gate fixtures pass",
        fixture.returncode == 0,
    )
    compat = subprocess.run(
        [
            sys.executable,
            "-m",
            "unittest",
            "discover",
            "-s",
            str(io.ROOT / "tests"),
            "-p",
            "test_task09_injection.py",
        ],
        capture_output=True,
        text=True,
        cwd=io.ROOT,
    )
    io.dump(
        io.OUT / "task09_gate_compatibility_tests.json",
        dict(
            returncode=compat.returncode, output=compat.stdout + compat.stderr
        ),
    )
    check(
        "Method-specific receipt extension remains backward compatible with TASK09 fixtures",
        compat.returncode == 0,
    )
    pilot = run_worker("pilot", "MVI-A1")
    check(
        "20000 internal-FIT pilot finite/valid and feasible before full fit",
        pilot["status"] == "FEASIBLE"
        and pilot["fit_rows"] == 20000
        and not pilot["truth_opened"],
    )
    reconstruction = {
        m: run_worker("reconstruction", m) for m in ["MVI-B0", "MVI-A1"]
    }
    check(
        "Both methods use full identical 120000 internal FIT membership",
        all(r["fit_rows"] == 120000 for r in reconstruction.values())
        and io.read_parquet(
            io.ROOT
            / reconstruction["MVI-B0"]["model"]["fit_membership"]["path"]
        ).equals(
            io.read_parquet(
                io.ROOT
                / reconstruction["MVI-A1"]["model"]["fit_membership"]["path"]
            )
        ),
    )
    check(
        "Exactly approved nine numerical predictors and 29 features; no target or metadata",
        all(
            r["model"]["parameters"]["primary_numeric_predictors"] == NUMERICAL
            and r["model"]["parameters"]["feature_columns"]
            == benchmark["feature_columns"]
            for r in reconstruction.values()
        ),
    )
    check(
        "FIT-only observed STD identical for B0 and A1 normalization",
        reconstruction["MVI-B0"]["fit_std"]
        == reconstruction["MVI-A1"]["fit_std"],
    )
    seal_all_predictions(reconstruction, benchmark)
    check(
        "All six prediction sets locked before any production truth access",
        len(io.load_json(io.OUT / "all_predictions_locked.json")["receipts"])
        == 6,
    )
    from imputation_evaluator import evaluate

    if (io.OUT / "evaluation_complete.json").exists():
        from imputation_evaluator import verify_prediction_batch

        verify_prediction_batch()
        old_evaluation = io.load_json(io.OUT / "evaluation_complete.json")
        if old_evaluation["batch_lock_sha256"] != io.sha(
            io.OUT / "all_predictions_locked.json"
        ):
            raise RuntimeError(
                "Completed evaluation refers to different prediction locks"
            )
        numerical = pd.read_csv(
            io.TABLE / "imputation_reconstruction_metrics.csv"
        )
        categorical = pd.read_csv(
            io.TABLE / "imputation_categorical_metrics.csv"
        )
        scenario = pd.read_csv(io.TABLE / "imputation_scenario_comparison.csv")
        improvement = pd.read_csv(
            io.TABLE / "imputation_feature_improvement.csv"
        )
        logging.info(
            "Reusing completed receipt-gated evaluation; no truth reread and no refit"
        )
    else:
        numerical, categorical, scenario, improvement = evaluate()
    evaluation = io.load_json(io.OUT / "evaluation_complete.json")
    check(
        "All six frozen mask truth sets fully evaluated via receipt gate",
        len(evaluation["keys_evaluated"]) == 6
        and all(r["all_evaluated"] for r in evaluation["keys_evaluated"]),
    )
    check(
        "Categorical predictions identical across methods",
        evaluation["categorical_predictions_identical"],
    )
    logging.info(
        "Locked reconstruction evaluation complete; beginning separate academic TRAIN/VALIDATION control"
    )
    downstream = {m: run_worker("downstream", m) for m in ["MVI-B0", "MVI-A1"]}
    io.PHASE = "DOWNSTREAM"
    check(
        "Downstream imputers fit separately on same full 150000 academic TRAIN membership",
        all(r["fit_rows"] == 150000 for r in downstream.values())
        and downstream["MVI-B0"]["target_membership_hash"]
        == downstream["MVI-A1"]["target_membership_hash"],
    )
    check(
        "Temporary TRAIN-only encoder policy/categories/feature order identical",
        downstream["MVI-B0"]["encoder_policy_sha256"]
        == downstream["MVI-A1"]["encoder_policy_sha256"],
    )
    check(
        "Classifier parameters fixed and equal; no class weighting/tuning",
        downstream["MVI-B0"]["classifier_parameters"]
        == downstream["MVI-A1"]["classifier_parameters"]
        and downstream["MVI-A1"]["classifier_parameters"]["class_weight"]
        is None,
    )
    validity = []
    computational = []
    for method, r in reconstruction.items():
        for item in r["scenarios"]:
            validity.append(
                dict(
                    phase="RECONSTRUCTION",
                    method_id=method,
                    scenario=item["scenario"],
                    **item["validity"],
                )
            )
            computational.append(
                dict(
                    phase="RECONSTRUCTION",
                    method_id=method,
                    scenario=item["scenario"],
                    fit_rows=r["fit_rows"],
                    fit_features=29,
                    numeric_fit_features=9,
                    fit_seconds=r["fit_time_seconds"],
                    transform_seconds=item["transform_seconds"],
                    transform_seconds_per_10000=item[
                        "transform_seconds_per_10000"
                    ],
                    iterations=r["iterations"],
                    convergence_status=r["convergence_status"],
                    warnings=str(r["warnings"]),
                    total_method_process_seconds=r["resources"][
                        "execution_seconds"
                    ],
                    method_process_peak_ram_mib=r["resources"][
                        "peak_process_ram_mib"
                    ],
                    resource_scope=r["resource_scope"],
                )
            )
    for method, r in downstream.items():
        validity += [
            dict(
                phase="DOWNSTREAM",
                method_id=method,
                scenario=v["partition"],
                **{k: x for k, x in v.items() if k != "partition"},
            )
            for v in r["validity"]
        ]
        computational.append(
            dict(
                phase="DOWNSTREAM",
                method_id=method,
                scenario="ACADEMIC_TRAIN_TO_VALIDATION",
                fit_rows=r["fit_rows"],
                fit_features=29,
                numeric_fit_features=9,
                fit_seconds=r["fit_time_seconds"],
                transform_seconds=r["train_transform_seconds"]
                + r["validation_transform_seconds"],
                transform_seconds_per_10000=r["validation_transform_seconds"]
                / 5,
                iterations=r["iterations"],
                convergence_status=r["convergence_status"],
                warnings=str(r["warnings"]),
                method_process_peak_ram_mib=r["resources"][
                    "peak_process_ram_mib"
                ],
                imputation_phase_peak_ram_mib=r["imputation_phase_resources"][
                    "peak_process_ram_mib"
                ],
                encoder_fit_seconds=r["encoder_fit_seconds"],
                classifier_fit_seconds=r["classifier_fit_seconds"],
                classifier_predict_seconds=r["classifier_predict_seconds"],
                resource_scope=r["resource_scope"],
            )
        )
    validity = io.save_table("imputation_validity_summary", validity)
    check(
        "Every observed cell preserved; no invalid, nonfinite, missing or fractional output",
        validity[
            [
                "observed_values_modified",
                "invalid_imputed_numeric_cells",
                "nonfinite_imputed_numeric_cells",
                "invalid_imputed_categories",
                "fractional_boolean_predictions",
                "remaining_missing_cells",
            ]
        ]
        .eq(0)
        .all()
        .all(),
    )
    computational = io.save_table(
        "imputation_computational_comparison", pd.DataFrame(computational).fillna("NOT_MEASURED")
    )
    distributions = io.save_table(
        "imputation_distribution_summary",
        [
            r
            for result in reconstruction.values()
            for r in result["distribution"]
        ],
    )
    downstream_metrics = [downstream["MVI-B0"]["dummy_metrics"]] + [
        r["metrics"] for r in downstream.values()
    ]
    downstream_per_class = downstream["MVI-B0"]["dummy_per_class"] + [
        r for d in downstream.values() for r in d["per_class"]
    ]
    dm = io.save_table("imputation_downstream_metrics", downstream_metrics)
    io.save_table("imputation_downstream_per_class", downstream_per_class)
    overall = scenario.loc[
        scenario.experiment_id.eq("OVERALL_EQUAL_SCENARIO_WEIGHT")
    ].set_index("method_id")
    preferred_reconstruction = overall.macro_NRMSE.idxmin()
    preferred_downstream = (
        dm.loc[dm.method_id.isin(["MVI-B0", "MVI-A1"])]
        .sort_values("macro_f1", ascending=False)
        .iloc[0]
        .method_id
    )
    recommendation = dict(
        status="PRELIMINARY_MEASURED_TRADEOFF",
        preferred_reconstruction_method=preferred_reconstruction,
        preferred_downstream_method=preferred_downstream,
        overall_NRMSE_relative_improvement_percentage=relative_improvement(
            overall.loc["MVI-B0", "macro_NRMSE"],
            overall.loc["MVI-A1", "macro_NRMSE"],
        ),
        overall_NMAE_relative_improvement_percentage=relative_improvement(
            overall.loc["MVI-B0", "macro_NMAE"],
            overall.loc["MVI-A1", "macro_NMAE"],
        ),
        recommendation="Retain both as controlled alternatives until TASK11/12 and model validation; prefer measured reconstruction winner for reconstruction, downstream winner for this fixed learner. No automatic universal winner.",
        convergence={
            m: dict(
                reconstruction=reconstruction[m]["convergence_status"],
                academic_train=downstream[m]["convergence_status"],
            )
            for m in reconstruction
        },
        pilot_convergence=pilot["convergence"],
        no_weather_control_preserved=True,
        suspicious_wind=reconstruction["MVI-A1"]["suspicious_wind"],
        final_preprocessing_strategy="TO_BE_VALIDATED_IN_TASK11_12_AND_LATER_MODEL_EXPERIMENTS",
        no_truth_based_parameter_retuning=True,
    )
    decisions = io.save_table(
        "imputation_method_decision",
        [
            dict(
                criterion="Overall equal-scenario Macro NRMSE",
                preferred=preferred_reconstruction,
                evidence=str(overall.macro_NRMSE.to_dict()),
            ),
            dict(
                criterion="Fixed LightGBM validation Macro F1",
                preferred=preferred_downstream,
                evidence=str(dm.set_index("method_id").macro_f1.to_dict()),
            ),
            dict(
                criterion="Physical validity / observed preservation",
                preferred="BOTH_PASS",
                evidence="All imputed hard bounds, domains and original observed cells checked",
            ),
            dict(
                criterion="Runtime, method-process RAM, convergence",
                preferred="SEE_MEASURED_COMPARISON",
                evidence="Pilot and final fits recorded separately; no unmeasured runtime claims",
            ),
            dict(
                criterion="Preliminary preprocessing strategy",
                preferred="RETAIN_BOTH_UNTIL_NEXT_STAGES",
                evidence=recommendation["recommendation"],
            ),
        ],
    )
    io.dump(
        io.ROOT / "configs/imputation_strategy_recommendation.json",
        recommendation,
    )
    check(
        "All protected prior reports/configs/frozen source manifests preserved",
        all(io.sha(io.Path(p)) == h for p, h in hashes.items()),
    )
    check(
        "Original guarded/academic files, memberships and masks remain byte-identical",
        all(io.sha(io.ROOT / v["path"]) == v["sha256"] for v in source_files),
    )
    check(
        "All other source file stats unchanged including unread academic truth and TEST",
        all(
            ((io.ROOT / p).stat().st_size, (io.ROOT / p).stat().st_mtime_ns)
            == v
            for p, v in source_stats.items()
        ),
    )
    from imputation_figures import create

    figures = create(
        numerical,
        scenario,
        improvement,
        categorical,
        distributions,
        computational,
        dm,
    )
    check(
        "All ten requested tables and eight figures exist",
        all((io.TABLE / (n + ".csv")).exists() for n in NAMES)
        and len(figures) == 8,
    )
    artifacts = []
    for p in io.OUT.rglob("*"):
        if (
            p.is_file()
            and p.suffix in [".parquet", ".joblib", ".txt", ".json"]
            and p.name != "results_artifact_index.json"
        ):
            artifacts.append(
                dict(
                    path=p.relative_to(io.ROOT).as_posix(),
                    bytes=p.stat().st_size,
                    sha256=io.sha(p),
                )
            )
    check(
        "New fitted/prediction/receipt artifacts checksum indexed",
        len(artifacts) > 20
        and all(io.sha(io.ROOT / v["path"]) == v["sha256"] for v in artifacts),
    )
    results = dict(
        version="TASK10_IMPUTATION_RESULTS_V1",
        status="READY_FOR_TASK11",
        dataset_version="WORKING_DATASET_V1",
        source_guarded_manifest_sha256=hashes[
            str(io.ROOT / "configs/guarded_dataset_manifest.json")
        ],
        reconstruction_benchmark_manifest_sha256=hashes[
            str(io.ROOT / "configs/reconstruction_benchmark_manifest.json")
        ],
        source_academic_manifest_sha256=hashes[
            str(io.ROOT / "configs/injection_experiment_manifest.json")
        ],
        methods={
            m: dict(
                internal_fit=reconstruction[m]["model"],
                academic_train=downstream[m]["model"],
            )
            for m in reconstruction
        },
        artifacts=artifacts,
        library_versions=dict(
            sklearn=sklearn.__version__,
            lightgbm=lightgbm.__version__,
            numpy=np.__version__,
            pandas=pd.__version__,
        ),
        normalization="Internal-FIT observed sample std ddof=1; zero/undefined => NOT_ESTIMABLE",
        pressure_imputed_lower_bound=1e-6,
        truth_policy="All six method-specific prediction sets and receipts locked before gated evaluation. Academic truth never opened.",
        test_accessed=False,
        temporal_cv_policy="Refit imputer, encoder and all learned transforms per fold-train; never use saved full-TRAIN fit in CV folds",
        trusted_local_artifacts_only=True,
        task11_encoding_completed=False,
        engineered_35_compliance="PENDING",
        no_hyperparameter_optimization=True,
        fixed_classifier_control="Not final model selection; no class weighting, resampling, threshold tuning or TEST decisions",
    )
    io.dump(io.ROOT / "configs/imputation_results_manifest.json", results)
    summary = dict(
        task="TASK-10",
        status="COMPLETE_WITH_WARNINGS",
        ready_for_task11=True,
        internal_fit_rows=120000,
        internal_evaluation_rows=30000,
        actual_fit_rows={
            "MVI-B0": reconstruction["MVI-B0"]["fit_rows"],
            "MVI-A1": reconstruction["MVI-A1"]["fit_rows"],
        },
        reconstruction=scenario.to_dict("records"),
        recommendation=recommendation,
        downstream_metrics=dm.to_dict("records"),
        validation=checks,
        passed_checks=len(checks),
        failed_checks=0,
        pilot=pilot,
        resources=resource.result(),
        method_resources={
            m: dict(
                reconstruction=reconstruction[m]["resources"],
                downstream=downstream[m]["resources"],
            )
            for m in reconstruction
        },
        generated_tables=NAMES,
        generated_figures=figures,
        imputation_executed=True,
        downstream_classifier_training_executed=True,
        hyperparameter_tuning_executed=False,
        new_injection_executed=False,
        test_accessed=False,
        academic_truth_accessed=False,
        limitations=[
            "Reconstruction covers eligible observed weather only; it cannot validate unavailable historical weather.",
            "Pilot convergence differs from full fits and is reported as measured, not silently relabeled.",
            "703.1 mph is preserved and excluded from truth; sensitivity may be evaluated separately later.",
            "Downstream results describe one fixed learner and validation period, not a final model selection or TEST result.",
            "35-feature engineered compliance remains PENDING; temporary encoding is not TASK11 completion.",
        ],
    )
    summary["controller_resource_scope"] = (
        "Current successful parent invocation only; method-specific child fits/transforms retain their original measured times and RAM. Overall multi-invocation wall time NOT_MEASURED."
    )
    if (io.TASK / "TASK_10_FAILURE.json").exists():
        history = io.load_json(io.TASK / "TASK_10_FAILURE.json")
        history["resolution"] = (
            "RESOLVED: presentation module supplied; completed pilot/reconstruction/downstream outputs and original prediction locks reused without refitting, parameter changes or truth rereading."
        )
        io.dump(io.OUT / "resolved_execution_failure.json", history)
        (io.TASK / "TASK_10_FAILURE.json").unlink()
    io.dump(io.TASK / "TASK_10_SUMMARY.json", summary)
    from imputation_report import report, terminal_summary

    report(
        summary,
        numerical,
        scenario,
        improvement,
        categorical,
        validity,
        distributions,
        computational,
        dm,
        decisions,
    )
    terminal = terminal_summary(summary, computational, categorical)
    (io.TASK / "TASK_10_TERMINAL.txt").write_text(terminal, encoding="utf-8")
    print(terminal)
    logging.info("TASK10 COMPLETE_WITH_WARNINGS; no TASK11 work executed")


if __name__ == "__main__":
    io.configure_scope("RECONSTRUCTION")
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(io.TASK / "TASK_10_RUN.log", encoding="utf-8"),
        ],
    )
    try:
        with io.monitor_class()() as resource:
            execute(resource)
    except Exception as exc:
        logging.exception("TASK10 failed; not ready for next task")
        io.dump(
            io.TASK / "TASK_10_FAILURE.json",
            dict(status="FAILED", ready_for_task11=False, error=str(exc)),
        )
        raise
