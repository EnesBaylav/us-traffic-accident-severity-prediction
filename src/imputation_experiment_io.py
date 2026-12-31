"""Whitelisted fit inputs and receipt-gated truth loading for future TASK10.

This is workflow isolation, not a claim of operating-system access control.
"""

import hashlib
import json
from pathlib import Path

import duckdb


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


class FitTransformReader:
    def __init__(self, root, allowed_paths):
        self.root = Path(root).resolve()
        self.allowed = {(self.root / p).resolve() for p in allowed_paths}

    def read(self, path):
        resolved = (self.root / path).resolve()
        if resolved not in self.allowed or not resolved.is_relative_to(
            self.root
        ):
            raise PermissionError(
                "Not a registered fit/transform input. Truth and audit masks are evaluator-only."
            )
        escaped = resolved.as_posix().replace("'", "''")
        with duckdb.connect() as db:
            return db.execute(
                "SELECT * FROM read_parquet('" + escaped + "')"
            ).df()


def load_evaluation_truth(
    root,
    truth_metadata,
    experiment_id,
    prediction_receipt=None,
    experiment_manifest=None,
    expected_method_id=None,
):
    """No receipt is generated in TASK09. Future predictions must be sealed first."""
    root = Path(root)
    if prediction_receipt is None or experiment_manifest is None:
        raise PermissionError(
            "Truth access requires an existing PREDICTIONS_LOCKED receipt bound to this experiment manifest"
        )
    receipt = json.loads(Path(prediction_receipt).read_text(encoding="utf-8"))
    if (
        receipt.get("status") != "PREDICTIONS_LOCKED"
        or receipt.get("experiment_id") != experiment_id
    ):
        raise PermissionError("Wrong prediction phase or experiment")
    if (
        expected_method_id is not None
        and receipt.get("method_id") != expected_method_id
    ):
        raise PermissionError(
            "Prediction receipt belongs to another imputation method"
        )
    if receipt.get("experiment_manifest_sha256") != sha(experiment_manifest):
        raise PermissionError(
            "Prediction receipt does not match the experiment manifest"
        )
    experiment = json.loads(
        Path(experiment_manifest).read_text(encoding="utf-8")
    )
    if "scenarios" in experiment:
        registered = (
            experiment["scenarios"].get(experiment_id, {}).get("files", {})
        )
    else:
        registered = (
            experiment.get("files", {})
            if experiment.get("experiment_id") == experiment_id
            else {}
        )
    registered_truth = registered.get("TRUTH", {})
    if truth_metadata.get("path") != registered_truth.get(
        "path"
    ) or truth_metadata.get("sha256") != registered_truth.get("sha256"):
        raise PermissionError(
            "Truth is not registered for this experiment; academic truth cannot substitute for benchmark truth"
        )
    predictions = (root / receipt["prediction_path"]).resolve()
    if not predictions.is_relative_to(root.resolve()) or sha(
        predictions
    ) != receipt.get("prediction_sha256"):
        raise PermissionError(
            "Predictions are missing or changed after sealing"
        )
    truth = (root / truth_metadata["path"]).resolve()
    if (
        not truth.is_relative_to(root.resolve())
        or sha(truth) != truth_metadata["sha256"]
    ):
        raise PermissionError("Truth artifact identity mismatch")
    if predictions == truth:
        raise PermissionError(
            "Truth cannot be declared as a prediction artifact"
        )
    prediction_sql = predictions.as_posix().replace("'", "''")
    mask_metadata = registered.get("MASK", {})
    mask_path = (root / mask_metadata.get("path", "")).resolve()
    if not mask_path.is_relative_to(root.resolve()) or sha(
        mask_path
    ) != mask_metadata.get("sha256"):
        raise PermissionError("Registered benchmark mask identity mismatch")
    mask_sql = mask_path.as_posix().replace("'", "''")
    with duckdb.connect() as db:
        output = db.execute(
            "SELECT * FROM read_parquet('" + prediction_sql + "')"
        ).df()
        keys = db.execute(
            "SELECT raw_row_index,feature_name FROM read_parquet('"
            + mask_sql
            + "')"
        ).df()
    if expected_method_id is not None and (
        "method_id" not in output
        or not output.method_id.eq(expected_method_id).all()
    ):
        raise PermissionError(
            "Prediction method identity does not match receipt"
        )
    required = {"raw_row_index", "feature_name", "predicted_value"}
    if (
        not required <= set(output.columns)
        or output.duplicated(["raw_row_index", "feature_name"]).any()
    ):
        raise PermissionError(
            "Predictions must have unique long-form keys and predicted_value"
        )
    if set(
        map(tuple, output[["raw_row_index", "feature_name"]].to_numpy())
    ) != set(map(tuple, keys.to_numpy())):
        raise PermissionError(
            "Fixed predictions do not cover exactly the registered evaluation mask"
        )
    escaped = truth.as_posix().replace("'", "''")
    with duckdb.connect() as db:
        return db.execute("SELECT * FROM read_parquet('" + escaped + "')").df()


class ReconstructionInputReader:
    """Expose only fit-member rows and already-masked evaluation features.

    Original evaluation truth remains in the source TRAIN file, so callers
    must use this membership-aware API instead of reading that full file.
    """

    def __init__(self, root, manifest):
        self.root = Path(root).resolve()
        self.manifest = manifest
        self.columns = manifest["feature_columns"]
        policy = json.loads(
            (self.root / "configs/feature_policy.json").read_text(
                encoding="utf-8"
            )
        )
        if self.columns != policy["base_features"] or len(self.columns) != 29:
            raise PermissionError(
                "Only approved 29 feature columns can be returned"
            )

    def _verified_path(self, metadata):
        path = (self.root / metadata["path"]).resolve()
        if (
            not path.is_relative_to(self.root)
            or sha(path) != metadata["sha256"]
        ):
            raise PermissionError("Registered input identity changed")
        return path

    def _membership(self, role):
        path = self._verified_path(
            self.manifest[
                "fit_membership" if role == "FIT" else "evaluation_membership"
            ]
        )
        escaped = path.as_posix().replace("'", "''")
        with duckdb.connect() as db:
            return (
                db.execute(
                    "SELECT raw_row_index FROM read_parquet('" + escaped + "')"
                )
                .df()
                .raw_row_index.to_numpy()
            )

    def fit_features(self):
        source = self._verified_path(self.manifest["source_train_features"])
        ids = self._membership("FIT")
        import pandas as pd

        escaped = source.as_posix().replace("'", "''")
        projection = ",".join(
            's."' + c.replace('"', '""') + '"'
            for c in ["raw_row_index"] + self.columns
        )
        with duckdb.connect() as db:
            db.register("fit_members", pd.DataFrame({"raw_row_index": ids}))
            frame = (
                db.execute(
                    "SELECT "
                    + projection
                    + " FROM read_parquet('"
                    + escaped
                    + "') s JOIN fit_members m USING(raw_row_index)"
                )
                .df()
                .set_index("raw_row_index")
            )
        if not frame.index.is_unique or set(frame.index) != set(ids):
            raise PermissionError("Fit membership mismatch")
        return frame.loc[ids, self.columns]

    def evaluation_features(self, scenario_id):
        source = self._verified_path(
            self.manifest["scenarios"][scenario_id]["files"][
                "EVALUATION_FEATURES"
            ]
        )
        ids = self._membership("EVALUATION")
        escaped = source.as_posix().replace("'", "''")
        with duckdb.connect() as db:
            frame = (
                db.execute("SELECT * FROM read_parquet('" + escaped + "')")
                .df()
                .set_index("raw_row_index")
            )
        if (
            list(frame) != self.columns
            or not frame.index.is_unique
            or set(frame.index) != set(ids)
        ):
            raise PermissionError("Evaluation feature/membership mismatch")
        return frame.loc[ids, self.columns]
