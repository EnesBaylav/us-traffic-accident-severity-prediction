"""Only this stage loads frozen reconstruction truth, after all six locks."""

import numpy as np

import imputation_run_utils as io
from deterministic_preparation import NUMERICAL
from imputation_components import numeric_validity
from imputation_experiment_io import load_evaluation_truth
from imputation_metrics import categorical_metrics, numeric_metrics, summarize


def verify_prediction_batch():
    batch = io.load_json(io.OUT / "all_predictions_locked.json")
    expected = {
        (m, s)
        for m in ["MVI-B0", "MVI-A1"]
        for s in ["R1_MCAR_CELL", "R2_MAR_CELL", "R3_WEATHER_BLOCK"]
    }
    if (
        batch["status"] != "ALL_PREDICTIONS_LOCKED"
        or {(r["method_id"], r["experiment_id"]) for r in batch["receipts"]}
        != expected
    ):
        raise PermissionError(
            "All six method/scenario predictions must be sealed before any truth access"
        )
    for item in batch["receipts"]:
        if io.sha(io.ROOT / item["receipt_path"]) != item["receipt_sha256"]:
            raise PermissionError("Receipt changed")
        receipt = io.load_json(io.ROOT / item["receipt_path"])
        if (
            io.sha(io.ROOT / receipt["prediction_path"])
            != receipt["prediction_sha256"]
        ):
            raise PermissionError("Predictions changed")
    return batch


def evaluate():
    batch = verify_prediction_batch()
    io.PHASE = "EVALUATION"
    manifest_path = io.ROOT / "configs/reconstruction_benchmark_manifest.json"
    manifest = io.load_json(manifest_path)
    numerical, categorical = [], []
    keys_evaluated = []
    categorical_predictions = {}
    for item in batch["receipts"]:
        verify_prediction_batch()
        method, scenario = item["method_id"], item["experiment_id"]
        receipt = io.load_json(io.ROOT / item["receipt_path"])
        prediction = io.read_parquet(io.ROOT / receipt["prediction_path"])
        truth = load_evaluation_truth(
            io.ROOT,
            manifest["scenarios"][scenario]["files"]["TRUTH"],
            scenario,
            prediction_receipt=io.ROOT / item["receipt_path"],
            experiment_manifest=manifest_path,
            expected_method_id=method,
        )
        merged = truth.merge(
            prediction,
            on=["experiment_id", "raw_row_index", "feature_name", "data_type"],
            validate="one_to_one",
        )
        if len(merged) != len(truth) or len(truth) != len(prediction):
            raise RuntimeError("Not all truth keys evaluated")
        worker = io.load_json(
            io.OUT / "worker_results" / f"{method}_reconstruction.json"
        )
        for feature, d in merged.groupby("feature_name", sort=False):
            if feature in NUMERICAL:
                actual = d.original_observed_value.astype(float).to_numpy()
                p = d.imputed_value.astype(float).to_numpy()
                stats = numeric_metrics(actual, p, worker["fit_std"][feature])
                matrix = np.zeros((len(p), 9))
                matrix[:, 0] = 35
                matrix[:, 1] = -90
                matrix[:, 4] = 50
                matrix[:, 5] = 30
                matrix[:, NUMERICAL.index(feature)] = p
                invalid, nonfinite = numeric_validity(matrix)
                numerical.append(
                    dict(
                        method_id=method,
                        experiment_id=scenario,
                        feature=feature,
                        **stats,
                        invalid_output_count=int(
                            invalid[:, NUMERICAL.index(feature)].sum()
                        ),
                    )
                )
            else:
                categorical.append(
                    dict(
                        method_id=method,
                        experiment_id=scenario,
                        feature=feature,
                        **categorical_metrics(
                            d.original_observed_value,
                            d.imputed_value,
                            worker["domains"][feature],
                        ),
                    )
                )
                categorical_predictions[(method, feature)] = d.sort_values(
                    "raw_row_index"
                ).imputed_value.tolist()
        keys_evaluated.append(
            dict(
                method_id=method,
                scenario=scenario,
                truth_cells=len(truth),
                prediction_cells=len(prediction),
                all_evaluated=True,
            )
        )
    numerical = io.save_table("imputation_reconstruction_metrics", numerical)
    categorical = io.save_table("imputation_categorical_metrics", categorical)
    scenario, improvements = summarize(numerical)
    io.save_table("imputation_scenario_comparison", scenario)
    io.save_table("imputation_feature_improvement", improvements)
    same = all(
        categorical_predictions[("MVI-B0", f)]
        == categorical_predictions[("MVI-A1", f)]
        for f in ["Wind_Direction", "Weather_Condition"]
    )
    if not same:
        raise RuntimeError(
            "Identical categorical strategies produced inconsistent values"
        )
    io.dump(
        io.OUT / "evaluation_complete.json",
        dict(
            status="EVALUATION_COMPLETE",
            batch_lock_sha256=io.sha(io.OUT / "all_predictions_locked.json"),
            keys_evaluated=keys_evaluated,
            categorical_predictions_identical=same,
            truth_reader="Existing method-specific receipt gate",
            numeric_normalization="Observed internal FIT sample standard deviation ddof=1 only",
            academic_truth_accessed=False,
        ),
    )
    return numerical, categorical, scenario, improvements
