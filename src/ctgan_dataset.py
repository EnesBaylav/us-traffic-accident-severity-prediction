"""On-demand real+CTGAN augmentation, using matching frozen TRAIN pipeline."""

import numpy as np
import pandas as pd
from scipy import sparse

import feature_engineering_io as io
from ctgan_adapter import HELPERS, load_training_pipeline, read
from unified_preprocessing import CompletedMixed, PreparedBatch


def synthetic_partition(scope="FULL_TRAIN"):
    manifest = io.load_json(
        io.ROOT / "configs/ctgan_generation_manifest.json"
    )
    if (
        manifest["status"] not in ("READY_FOR_TASK15", "COMPLETE", "COMPLETE_WITH_WARNINGS")
        or scope not in manifest["scopes"]
    ):
        raise ValueError("Unknown/unverified CTGAN synthetic scope")
    for path, checksum in manifest["implementation_checksums"].items():
        if io.sha(io.ROOT / path) != checksum:
            raise ValueError("CTGAN implementation changed")
    record = manifest["scopes"][scope]
    pipeline, pipelineref, _ = load_training_pipeline(scope)
    if record["source_pipeline"]["sha256"] != pipelineref["sha256"]:
        raise PermissionError("Full/fold synthetic pipeline mismatch")
    file = record["output"]
    if io.sha(io.ROOT / file["path"]) != file["sha256"]:
        raise ValueError("CTGAN synthetic data checksum mismatch")
    frame = read(io.ROOT / file["path"]).set_index("synthetic_id")
    y = frame.Severity.astype("int64")
    mixed = CompletedMixed(
        frame[pipeline.base_columns],
        frame[HELPERS],
        pipeline.config.feature_set,
        "SYNTHETIC",
        dict(
            origin="SYNTHETIC",
            source_row_index=None,
            measurement_timestamp=None,
            generator="CTGAN",
            weather_status="SYNTHETIC_FROM_IMPUTED_TRAIN_NOT_MEASURED",
            scope=scope,
            source_pipeline_checksum=pipelineref["sha256"],
        ),
    )
    return pipeline, mixed, y


def augmented_representation(scope="FULL_TRAIN", representation="P2_LIGHTGBM"):
    """Never reads evaluation data or refits; returns temporary matrix, y, row keys."""
    pipeline, synthetic, synthetic_y = synthetic_partition(scope)
    academic = io.load_json(
        io.ROOT / "configs/injection_experiment_manifest.json"
    )
    guarded = io.load_json(io.ROOT / "configs/guarded_dataset_manifest.json")
    ids = list(pipeline.context.fit_ids)
    real = (
        read(io.ROOT / academic["files"]["TRAIN_FEATURES"]["path"])
        .set_index("raw_row_index")
        .loc[ids, pipeline.base_columns]
    )
    metadata = (
        read(
            io.ROOT / guarded["files"]["TRAIN_METADATA"]["path"],
            "raw_row_index, Start_Time, Severity",
        )
        .set_index("raw_row_index")
        .loc[ids]
    )
    batch = PreparedBatch(
        real,
        metadata[["Start_Time"]],
        "ACADEMIC_INJECTED",
        "TRAIN" if scope == "FULL_TRAIN" else "FOLD_TRAIN",
        "ACADEMIC_INJECTED",
    )
    a = pipeline.transform(batch, representation)
    b = pipeline.transform_completed_mixed_type(synthetic, representation)
    matrix = (
        sparse.vstack([a, b], format="csr")
        if sparse.issparse(a)
        else np.vstack([a, b])
    )
    y = np.concatenate(
        [
            metadata.Severity.to_numpy(dtype="int64"),
            synthetic_y.to_numpy(dtype="int64"),
        ]
    )
    keys = pd.DataFrame(
        dict(
            record_kind=["REAL_TRAIN"] * len(real)
            + ["SYNTHETIC_CTGAN"] * len(synthetic_y),
            record_id=[str(i) for i in real.index]
            + synthetic.features.index.tolist(),
            scope=scope,
        )
    )
    return matrix, y, keys
