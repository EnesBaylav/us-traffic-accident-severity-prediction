"""One sequential child process per method/scope for honest peak RAM reports."""

import os

for _key in [
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
]:
    os.environ[_key] = "2"

import argparse
import platform
import time

import joblib
import numpy as np
import pandas as pd
import sklearn
from scipy.sparse import csr_matrix, hstack
from threadpoolctl import threadpool_limits

import imputation_run_utils as io
from deterministic_preparation import NUMERICAL
from imputation_components import (
    MixedImputer,
    batched_transform,
    check_completion,
    distribution_records,
)
from imputation_experiment_io import ReconstructionInputReader


def save_model(model, path, scope, fit_membership, source_manifest):
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path, compress=3)
    metadata = dict(
        path=path.relative_to(io.ROOT).as_posix(),
        sha256=io.sha(path),
        fit_scope=scope,
        fit_membership=fit_membership,
        source_manifest_sha256=io.sha(source_manifest),
        library_versions=dict(
            python=platform.python_version(),
            numpy=np.__version__,
            pandas=pd.__version__,
            sklearn=sklearn.__version__,
            joblib=joblib.__version__,
        ),
        parameters=model.parameters(),
        trusted_local_artifact_only=True,
        temporal_cv="Must refit on each fold-train; never reuse full-TRAIN object across folds",
    )
    io.dump(path.with_suffix(".json"), metadata)
    return metadata


def select_fit(frame, n):
    if n == len(frame):
        return frame
    positions = np.sort(
        np.random.default_rng(42).choice(len(frame), n, replace=False)
    )
    return frame.iloc[positions]


def run_reconstruction(method, phase, resource):
    manifest_path = io.ROOT / "configs/reconstruction_benchmark_manifest.json"
    manifest = io.load_json(manifest_path)
    reader = ReconstructionInputReader(io.ROOT, manifest)
    original_fit = reader.fit_features()
    fit = select_fit(original_fit, 20000 if phase == "pilot" else 120000)
    membership = io.write_parquet(
        pd.DataFrame({"raw_row_index": fit.index}),
        io.OUT
        / "memberships"
        / (
            "pilot_fit_membership.parquet"
            if phase == "pilot"
            else method + "_reconstruction_fit.parquet"
        ),
    )
    imputer = MixedImputer(method)
    start = time.perf_counter()
    imputer.fit(fit)
    fit_time = time.perf_counter() - start
    fit_completed = batched_transform(imputer, fit)
    valid = check_completion(fit, fit_completed, imputer)
    assert (
        valid["observed_values_modified"] == 0
        and valid["remaining_missing_cells"] == 0
        and valid["invalid_imputed_numeric_cells"]
        == valid["nonfinite_imputed_numeric_cells"]
        == 0
    ), valid
    suspicious = dict(
        raw_row_index=2638812,
        in_fit=2638812 in fit.index,
        observed_value=float(fit.loc[2638812, "Wind_Speed(mph)"])
        if 2638812 in fit.index
        else None,
        action="Preserve original observed value; never reconstruction truth",
    )
    if phase == "pilot":
        io.dump(
            io.OUT / "pilot_results.json",
            dict(
                status="FEASIBLE",
                fit_rows=len(fit),
                fit_time_seconds=fit_time,
                numeric_fit_time_seconds=imputer.numeric_fit_seconds_,
                convergence=imputer.convergence_status_,
                iterations=imputer.iterations_,
                warnings=imputer.fit_warnings_,
                validity=valid,
                membership=membership,
                resources=resource.result(),
                truth_opened=False,
                parameters=imputer.parameters(),
            ),
        )
        print(
            "Pilot completed",
            len(fit),
            fit_time,
            imputer.convergence_status_,
            flush=True,
        )
        return
    model = save_model(
        imputer,
        io.OUT / "fitted" / f"{method}_internal_fit.joblib",
        "INTERNAL_FIT",
        membership,
        manifest_path,
    )
    records = distribution_records(fit, fit_completed, method, "INTERNAL_FIT")
    numeric_output = {}
    for f in ["Precipitation(in)", "Visibility(mi)"]:
        observed = fit[f].dropna()
        low, high = float(observed.min()), float(observed.max())
        bins = np.linspace(low, high, 51)
        numeric_output[f] = dict(
            bins=bins.tolist(),
            observed_density=np.histogram(observed, bins=bins, density=True)[
                0
            ].tolist(),
            imputed_density=np.histogram(
                fit_completed.loc[fit[f].isna(), f], bins=bins, density=True
            )[0].tolist(),
        )
    scenario_results = []
    for scenario, specification in manifest["scenarios"].items():
        features = reader.evaluation_features(scenario)
        start = time.perf_counter()
        completed = batched_transform(imputer, features)
        duration = time.perf_counter() - start
        validity = check_completion(features, completed, imputer)
        assert (
            validity["observed_values_modified"] == 0
            and validity["remaining_missing_cells"] == 0
            and validity["invalid_imputed_numeric_cells"]
            == validity["nonfinite_imputed_numeric_cells"]
            == validity["invalid_imputed_categories"]
            == validity["fractional_boolean_predictions"]
            == 0
        ), validity
        keys = io.read_parquet(
            io.ROOT / specification["files"]["MASK"]["path"]
        )
        predictions = []
        for f in keys.feature_name.unique():
            ids = keys.loc[keys.feature_name.eq(f), "raw_row_index"]
            values = completed.loc[ids, f]
            data_type = "float64" if f in NUMERICAL else "string"
            predictions += [
                dict(
                    experiment_id=scenario,
                    method_id=method,
                    raw_row_index=int(i),
                    feature_name=f,
                    imputed_value=repr(float(v))
                    if data_type == "float64"
                    else str(v),
                    data_type=data_type,
                    predicted_value=repr(float(v))
                    if data_type == "float64"
                    else str(v),
                )
                for i, v in values.items()
            ]
        saved = io.write_parquet(
            pd.DataFrame(predictions),
            io.OUT / "predictions" / f"{method}_{scenario}.parquet",
        )
        scenario_results.append(
            dict(
                method_id=method,
                scenario=scenario,
                prediction=saved,
                transform_seconds=duration,
                transform_seconds_per_10000=duration * 10000 / len(features),
                validity=validity,
            )
        )
    io.dump(
        io.OUT / "worker_results" / f"{method}_reconstruction.json",
        dict(
            status="COMPLETE",
            phase="RECONSTRUCTION",
            method_id=method,
            fit_rows=len(fit),
            fit_feature_count=29,
            numeric_fit_feature_count=9,
            fit_time_seconds=fit_time,
            numeric_fit_time_seconds=imputer.numeric_fit_seconds_,
            model=model,
            scenarios=scenario_results,
            iterations=imputer.iterations_,
            convergence_status=imputer.convergence_status_,
            warnings=imputer.fit_warnings_,
            fit_std=imputer.fit_std_,
            domains=model["parameters"]["categorical_fit_domains"],
            distribution=records,
            distribution_histograms=numeric_output,
            suspicious_wind=suspicious,
            resources=resource.result(),
            resource_scope="This method-only reconstruction child process; includes data loading, fitting, transforms and artifact generation",
            truth_opened=False,
        ),
    )
    print(
        method,
        "reconstruction complete",
        fit_time,
        imputer.convergence_status_,
        flush=True,
    )


def classification_metrics(y, probabilities, classes, method):
    from sklearn.metrics import (
        accuracy_score,
        average_precision_score,
        balanced_accuracy_score,
        f1_score,
        precision_recall_fscore_support,
        precision_score,
        recall_score,
        roc_auc_score,
    )
    from sklearn.preprocessing import label_binarize

    order = np.array([1, 2, 3, 4])
    positions = [list(classes).index(c) for c in order]
    p = probabilities[:, positions]
    assert np.isfinite(p).all() and np.allclose(p.sum(axis=1), 1)
    pred = order[np.argmax(p, axis=1)]
    metrics = dict(
        method_id=method,
        scope="VALIDATION_ONLY_FIXED_CONTROL",
        accuracy=accuracy_score(y, pred),
        balanced_accuracy=balanced_accuracy_score(y, pred),
        macro_f1=f1_score(
            y, pred, average="macro", labels=order, zero_division=0
        ),
        weighted_f1=f1_score(
            y, pred, average="weighted", labels=order, zero_division=0
        ),
        macro_precision=precision_score(
            y, pred, average="macro", labels=order, zero_division=0
        ),
        macro_recall=recall_score(
            y, pred, average="macro", labels=order, zero_division=0
        ),
        macro_ovr_roc_auc=roc_auc_score(
            y, p, multi_class="ovr", average="macro", labels=order
        ),
        macro_average_precision=average_precision_score(
            label_binarize(y, classes=order), p, average="macro"
        ),
        probability_class_order=order.tolist(),
    )
    pr, re, f1, support = precision_recall_fscore_support(
        y, pred, labels=order, zero_division=0
    )
    perclass = [
        dict(
            method_id=method,
            Severity=int(c),
            precision=float(a),
            recall=float(b),
            f1=float(d),
            support=int(n),
        )
        for c, a, b, d, n in zip(order, pr, re, f1, support)
    ]
    return metrics, perclass, p


def run_downstream(method, resource):
    if not (io.OUT / "evaluation_complete.json").exists():
        raise PermissionError(
            "Downstream stage requires completed locked reconstruction evaluation"
        )
    import lightgbm as lgb
    from sklearn.dummy import DummyClassifier
    from sklearn.preprocessing import OneHotEncoder

    academic = io.load_json(
        io.ROOT / "configs/injection_experiment_manifest.json"
    )
    guarded = io.load_json(io.ROOT / "configs/guarded_dataset_manifest.json")
    source = io.read_parquet(
        io.ROOT / academic["files"]["TRAIN_FEATURES"]["path"]
    ).set_index("raw_row_index")[academic["feature_columns"]]
    validation = io.read_parquet(
        io.ROOT / guarded["files"]["VALIDATION"]["path"]
    ).set_index("raw_row_index")[academic["feature_columns"]]
    imputer = MixedImputer(method)
    start = time.perf_counter()
    imputer.fit(source)
    fit_time = time.perf_counter() - start
    start = time.perf_counter()
    train = batched_transform(imputer, source)
    train_transform = time.perf_counter() - start
    start = time.perf_counter()
    val = batched_transform(imputer, validation)
    val_transform = time.perf_counter() - start
    validity = [
        dict(partition=p, **check_completion(before, after, imputer))
        for p, before, after in [
            ("ACADEMIC_TRAIN", source, train),
            ("VALIDATION", validation, val),
        ]
    ]
    assert all(
        v["remaining_missing_cells"]
        == v["observed_values_modified"]
        == v["invalid_imputed_numeric_cells"]
        == v["nonfinite_imputed_numeric_cells"]
        == v["invalid_imputed_categories"]
        == v["fractional_boolean_predictions"]
        == 0
        for v in validity
    ), validity
    membership = io.write_parquet(
        pd.DataFrame({"raw_row_index": source.index}),
        io.OUT / "memberships" / f"{method}_academic_fit.parquet",
    )
    model = save_model(
        imputer,
        io.OUT / "fitted" / f"{method}_academic_train.joblib",
        "ACADEMIC_TRAIN_ONLY",
        membership,
        io.ROOT / "configs/injection_experiment_manifest.json",
    )
    imputer_phase_resources = resource.result()
    encoder = OneHotEncoder(
        handle_unknown="ignore", sparse_output=True, dtype=np.float64
    )
    cats = imputer.categorical_
    start = time.perf_counter()
    encoded_cat = encoder.fit_transform(train[cats].astype(str))
    encoder_fit_time = time.perf_counter() - start
    xfit = hstack(
        [csr_matrix(train[NUMERICAL].to_numpy()), encoded_cat], format="csr"
    )
    xval = hstack(
        [
            csr_matrix(val[NUMERICAL].to_numpy()),
            encoder.transform(val[cats].astype(str)),
        ],
        format="csr",
    )
    names = NUMERICAL + encoder.get_feature_names_out(cats).tolist()
    # Targets are first loaded only here, after imputation/encoding fits.
    targets = (
        io.read_parquet(
            io.ROOT / guarded["files"]["TRAIN_METADATA"]["path"],
            "raw_row_index, Severity",
        )
        .set_index("raw_row_index")
        .Severity.astype(int)
        .reindex(source.index)
    )
    actual = (
        io.read_parquet(
            io.ROOT / guarded["files"]["VALIDATION_METADATA"]["path"],
            "raw_row_index, Severity",
        )
        .set_index("raw_row_index")
        .Severity.astype(int)
        .reindex(validation.index)
    )
    assert targets.notna().all() and actual.notna().all()
    params = dict(
        objective="multiclass",
        n_estimators=100,
        learning_rate=0.1,
        num_leaves=31,
        random_state=42,
        n_jobs=2,
        class_weight=None,
        verbosity=-1,
    )
    classifier = lgb.LGBMClassifier(**params)
    start = time.perf_counter()
    classifier.fit(xfit, targets)
    classifier_fit = time.perf_counter() - start
    start = time.perf_counter()
    probs = classifier.predict_proba(xval)
    predict_time = time.perf_counter() - start
    metric, per_class, ordered_probs = classification_metrics(
        actual, probs, classifier.classes_, method
    )
    joblib.dump(
        encoder,
        io.OUT / "fitted" / f"{method}_temporary_encoder.joblib",
        compress=3,
    )
    classifier.booster_.save_model(
        str(io.OUT / "fitted" / f"{method}_lightgbm_control.txt")
    )
    io.dump(
        io.OUT / "fitted" / f"{method}_encoder_policy.json",
        dict(
            numeric_passthrough=NUMERICAL,
            categorical_columns=cats,
            categories=[a.tolist() for a in encoder.categories_],
            feature_order=names,
            fit_rows=len(source),
            fit_scope="ACADEMIC_TRAIN_ONLY",
            task11_completed=False,
        ),
    )
    prediction_frame = pd.DataFrame(
        ordered_probs, columns=["P_1", "P_2", "P_3", "P_4"]
    )
    prediction_frame.insert(0, "raw_row_index", validation.index.to_numpy())
    saved_prediction = io.write_parquet(
        prediction_frame,
        io.OUT / "downstream" / f"{method}_validation_probabilities.parquet",
    )
    result = dict(
        status="COMPLETE",
        phase="DOWNSTREAM",
        method_id=method,
        metrics=metric,
        per_class=per_class,
        model=model,
        fit_rows=len(source),
        fit_feature_count=29,
        numeric_fit_feature_count=9,
        fit_time_seconds=fit_time,
        train_transform_seconds=train_transform,
        validation_transform_seconds=val_transform,
        encoder_fit_seconds=encoder_fit_time,
        classifier_fit_seconds=classifier_fit,
        classifier_predict_seconds=predict_time,
        classifier_parameters=params,
        lightgbm_version=lgb.__version__,
        encoded_features=len(names),
        encoder_policy_sha256=io.sha(
            io.OUT / "fitted" / f"{method}_encoder_policy.json"
        ),
        validity=validity,
        iterations=imputer.iterations_,
        convergence_status=imputer.convergence_status_,
        warnings=imputer.fit_warnings_,
        imputation_phase_resources=imputer_phase_resources,
        resources=resource.result(),
        resource_scope="Method-specific downstream child process, includes encoder and classifier; imputation-phase peak separately captured",
        validation_predictions=saved_prediction,
        target_membership_hash=io.sha(
            io.OUT / "memberships" / f"{method}_academic_fit.parquet"
        ),
    )
    if method == "MVI-B0":
        dummy = DummyClassifier(strategy="most_frequent", random_state=42)
        start = time.perf_counter()
        dummy.fit(np.zeros((len(targets), 1)), targets)
        dfit = time.perf_counter() - start
        start = time.perf_counter()
        dummy_prob = dummy.predict_proba(np.zeros((len(actual), 1)))
        dpredict = time.perf_counter() - start
        result["dummy_metrics"], result["dummy_per_class"], _ = (
            classification_metrics(
                actual, dummy_prob, dummy.classes_, "D0_MAJORITY"
            )
        )
        result["dummy_timing"] = dict(
            fit_seconds=dfit, predict_seconds=dpredict
        )
    io.dump(io.OUT / "worker_results" / f"{method}_downstream.json", result)
    print(
        method, "downstream complete Macro F1", metric["macro_f1"], flush=True
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--phase",
        choices=["pilot", "reconstruction", "downstream"],
        required=True,
    )
    parser.add_argument(
        "--method", choices=["MVI-B0", "MVI-A1"], default="MVI-A1"
    )
    args = parser.parse_args()
    io.OUT.mkdir(parents=True, exist_ok=True)
    io.configure_scope(
        "DOWNSTREAM" if args.phase == "downstream" else "RECONSTRUCTION"
    )
    with io.monitor_class()() as resource, threadpool_limits(limits=2):
        try:
            if args.phase == "downstream":
                run_downstream(args.method, resource)
            else:
                run_reconstruction(args.method, args.phase, resource)
        except Exception as exc:
            io.dump(
                io.OUT
                / "worker_results"
                / f"{args.method}_{args.phase}_failure.json",
                dict(
                    status="FAILED",
                    error=str(exc),
                    resources=resource.result(),
                ),
            )
            raise
