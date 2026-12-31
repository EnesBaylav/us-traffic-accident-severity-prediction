"""Resolve trusted local registered pipelines without unguarded unpickling."""

from pathlib import Path

import feature_engineering_io as io
from unified_preprocessing import FitContext, UnifiedPreprocessor


def load_registered_pipeline(pipeline_id, fit_scope, fold_id=None):
    """Caller must request full/fold scope explicitly; no scope inference."""
    if fit_scope not in ["FULL_TRAIN", "FOLD_TRAIN"] or (
        fit_scope == "FOLD_TRAIN"
    ) != (fold_id is not None):
        raise ValueError("Explicit compatible fit_scope and fold_id required")
    manifest = io.load_json(
        io.ROOT / "configs/preprocessing_pipeline_manifest.json"
    )
    for path, checksum in manifest.get("implementation_checksums", {}).items():
        if io.sha(io.ROOT / path) != checksum:
            raise ValueError(
                "Pipeline implementation changed after registration"
            )
    found = [
        r for r in manifest["pipelines"] if Path(r["path"]).stem == pipeline_id
    ]
    if len(found) != 1:
        raise KeyError("Unknown or duplicate pipeline registration")
    record = found[0]
    for ref in [record, record["metadata"]]:
        if io.sha(io.ROOT / ref["path"]) != ref["sha256"]:
            raise ValueError(
                "Registered pipeline or metadata checksum mismatch"
            )
    p = record["provenance"]
    source_name = (
        "injection_experiment_manifest"
        if p["source_view"] == "ACADEMIC_INJECTED"
        else "guarded_dataset_manifest"
    )
    source_path = io.ROOT / "configs" / (source_name + ".json")
    if io.sha(source_path) != p["source_manifest_checksum"]:
        raise ValueError("Training source manifest changed")
    source = io.load_json(source_path)["files"][
        "TRAIN_FEATURES"
        if p["source_view"] == "ACADEMIC_INJECTED"
        else "TRAIN"
    ]
    if (
        source["sha256"] != p["source_features_checksum"]
        or io.sha(io.ROOT / source["path"]) != p["source_features_checksum"]
    ):
        raise ValueError("Training source identity/checksum changed")
    if (p["fit_scope"], p["fold_id"]) != (fit_scope, fold_id):
        raise PermissionError("Registered full/fold scope mismatch")
    if fit_scope == "FULL_TRAIN":
        membership = io.load_json(
            io.ROOT / "configs/engineered_feature_manifest.json"
        )["memberships"]
        fit, evaluation = membership["TRAIN"], membership["VALIDATION"]
    else:
        cv = io.load_json(io.ROOT / "configs/temporal_cv_manifest.json")
        fold = next(r for r in cv["folds"] if r["fold_id"] == fold_id)
        fit, evaluation = (
            fold["fit_membership_file"],
            fold["evaluation_membership_file"],
        )
    ids = []
    for ref in [fit, evaluation]:
        if io.sha(io.ROOT / ref["path"]) != ref["sha256"]:
            raise ValueError("Registered membership checksum mismatch")
        ids.append(
            tuple(int(i) for i in io.read(io.ROOT / ref["path"]).raw_row_index)
        )
    ctx = FitContext(
        ids[0],
        ids[1],
        p["source_manifest_checksum"],
        fit_scope,
        p["source_view"],
        fold_id,
        p["source_features_checksum"],
        p["mask_reference"],
    )
    return UnifiedPreprocessor.load(io.ROOT / record["path"], ctx)
