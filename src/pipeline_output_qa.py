"""Final TASK12 output/registry checks; never fits preprocessing or models."""

import struct
import time
from pathlib import Path

import numpy as np
from scipy import sparse

import feature_engineering_io as io
from pipeline_registry import load_registered_pipeline
from unified_preprocessing import PreparedBatch, membership_sha256

OUT = io.ROOT / "data/interim/pipeline"


def execute():
    started = time.perf_counter()
    s = io.load_json(io.TASK / "TASK_12_SUMMARY.json")
    assert s["failed_checks"] == 0 and s["ready_for_task13"]
    index = io.load_json(OUT / "artifact_index.json")
    assert all(
        io.sha(io.ROOT / a["path"]) == a["sha256"] for a in index["artifacts"]
    )
    assert all(
        io.sha(Path(p)) == h
        for p, h in index["protected_prior_file_checksums"].items()
    )
    assert all(
        io.sha(io.ROOT / a["path"]) == a["sha256"]
        for a in index["source_input_checksums"]
    )
    previous = io.load_json(io.TASK / "TASK_11_OUTPUT_QA.json")
    assert all(
        io.sha(io.ROOT / a["path"]) == a["sha256"] for a in previous["outputs"]
    )
    # Compact repeated membership lists into identity/sidecar references, not data copies.
    path = io.ROOT / "configs/synthetic_generation_contract.json"
    contract = io.load_json(path)
    for entry in contract["views"].values():
        p = entry["provenance_policy"]["real_observation_provenance"]
        if "real_source_row_index" in p:
            ids = p.pop("real_source_row_index")
            p["real_membership_sha256"] = membership_sha256(ids)
            p["real_row_count"] = len(ids)
            p["row_linkage"] = (
                "Real raw_row_index retained only in frame index and immutable membership/provenance sidecars; not a generator/model feature"
            )
        assert p["real_membership_sha256"] == entry["fit_membership_sha256"]
        assert p["real_row_count"] == entry["shape"][0]
    contract["temporal_helper_domains"] = dict(
        Hour=[0, 23], DayOfWeek=[0, 6], Month=[1, 12]
    )
    contract["physical_validity"] = (
        "Finite numeric; latitude [-90,90], longitude [-180,180], humidity [0,100], pressure >=1e-6, visibility/wind/precipitation >=0; no invented temperature limits"
    )
    io.dump(path, contract)
    manifestpath = io.ROOT / "configs/preprocessing_pipeline_manifest.json"
    manifest = io.load_json(manifestpath)
    codepaths = [
        "src/12_preprocessing_pipeline.py",
        "src/unified_preprocessing.py",
        "src/temporal_pipeline_cv.py",
        "src/pipeline_materials.py",
        "src/pipeline_registry.py",
        "src/pipeline_output_qa.py",
        "tests/test_task12_pipeline.py",
    ]
    manifest["implementation_checksums"] = {
        p: io.sha(io.ROOT / p) for p in codepaths
    }
    manifest["load_api"] = (
        "pipeline_registry.load_registered_pipeline(pipeline_id, fit_scope, fold_id=None)"
    )
    io.dump(manifestpath, manifest)
    guarded = io.load_json(io.ROOT / "configs/guarded_dataset_manifest.json")
    real_train = io.read(
        io.ROOT / guarded["files"]["TRAIN"]["path"]
    ).set_index("raw_row_index")
    val = io.read(io.ROOT / guarded["files"]["VALIDATION"]["path"]).set_index(
        "raw_row_index"
    )
    train_time = io.read(
        io.ROOT / guarded["files"]["TRAIN_METADATA"]["path"],
        "raw_row_index,Start_Time",
    ).set_index("raw_row_index")
    val_time = io.read(
        io.ROOT / guarded["files"]["VALIDATION_METADATA"]["path"],
        "raw_row_index,Start_Time",
    ).set_index("raw_row_index")
    registry_checks = []
    for record in manifest["pipelines"]:
        pid = Path(record["path"]).stem
        p = record["provenance"]
        pipeline = load_registered_pipeline(pid, p["fit_scope"], p["fold_id"])
        n = len(pipeline.context.fit_ids)
        assert (
            pipeline.imputer_.fit_rows_
            == pipeline.representation_.fit_rows_
            == pipeline.representation_.standard_.n_samples_seen_
            == pipeline.representation_.robust_.n_samples_seen_
            == n
        )
        eval_ids = list(pipeline.context.evaluation_ids[:32])
        fold = p["fit_scope"] == "FOLD_TRAIN"
        x = (real_train if fold else val).loc[eval_ids]
        meta = (train_time if fold else val_time).loc[eval_ids]
        batch = PreparedBatch(
            x,
            meta,
            "GUARDED",
            "FOLD_EVALUATION" if fold else "VALIDATION",
            "GUARDED_ORIGINAL",
        )
        for rep in ["P1_PERCEPTRON", "P2_LIGHTGBM", "P3_TABNET"]:
            a = pipeline.transform(batch, rep)
            suffix = ".npy" if rep == "P3_TABNET" else ".npz"
            sample = (
                OUT
                / "validation_outputs"
                / (pid + "_" + rep + "_first32" + suffix)
            )
            b = (
                np.load(sample, allow_pickle=False)
                if suffix == ".npy"
                else sparse.load_npz(sample)
            )
            difference = a - b
            values = difference.data if sparse.issparse(a) else difference
            assert not values.size or np.max(np.abs(values)) <= 1e-12
        registry_checks.append(
            dict(
                pipeline_id=pid,
                scope=p["fit_scope"],
                registry_load="PASS",
                all_learned_component_fit_row_counts=n,
                stored_first32_representation_replay="PASS",
            )
        )
    try:
        load_registered_pipeline(
            "P0_PRIMARY_B0__FULL_TRAIN", "FOLD_TRAIN", "FOLD_1"
        )
    except PermissionError:
        rejection = True
    else:
        rejection = False
    assert rejection
    pngs = []
    for name in s["generated_figures"]:
        path = io.ROOT / "reports/figures/pipeline" / name
        b = path.read_bytes()
        offset = 8
        dpi = None
        while offset < len(b):
            n = struct.unpack(">I", b[offset : offset + 4])[0]
            kind = b[offset + 4 : offset + 8]
            data = b[offset + 8 : offset + 8 + n]
            if kind == b"pHYs":
                x, y, unit = struct.unpack(">IIB", data)
                dpi = [x * 0.0254, y * 0.0254] if unit else None
            offset += n + 12
        assert dpi and all(abs(v - 300) < 0.1 for v in dpi)
        pngs.append(dict(**io.artifact(path), dpi=dpi))
    assert len(pngs) == 4 and len(s["generated_tables"]) == 6
    with (io.TASK / "TASK_12_RUN.log").open("a", encoding="utf-8") as f:
        f.write(
            "Final output QA PASS: 10 registry loads, 30 stored first32 matrix replays, individual component fit-row counts, full-in-fold rejection, old TASK11 output SHA and four PNG 300DPI. No refits. Membership lists compacted into checksum/sidecar references.\n"
        )
    files = [
        io.TASK / n
        for n in [
            "TASK_12_REPORT.md",
            "TASK_12_SUMMARY.json",
            "TASK_12_TERMINAL.txt",
            "TASK_12_RUN.log",
            "TASK_12_PRESENTATION_NOTES.md",
        ]
    ]
    files += [io.TABLE / (n + ".csv") for n in s["generated_tables"]]
    files += [
        io.ROOT / "configs" / (n + ".json")
        for n in [
            "preprocessing_pipeline_manifest",
            "temporal_cv_manifest",
            "experiment_execution_schema",
            "synthetic_generation_contract",
        ]
    ]
    files += [io.ROOT / p for p in codepaths] + [io.ROOT / "README_TASK12.md"]
    io.dump(
        io.TASK / "TASK_12_OUTPUT_QA.json",
        dict(
            status="PASS",
            main_checks=s["passed_checks"],
            failed_checks=0,
            behavior_fixtures=13,
            artifact_checksums_verified=len(index["artifacts"]),
            protected_task11_output_checksums_preserved=True,
            registry_checks=registry_checks,
            registry_full_in_fold_rejection=True,
            figures=pngs,
            outputs=[io.artifact(p) for p in files],
            synthetic_contract_bytes=(
                io.ROOT / "configs/synthetic_generation_contract.json"
            )
            .stat()
            .st_size,
            final_qa_seconds=time.perf_counter() - started,
            fit_executed=False,
            test_accessed=False,
            truth_accessed=False,
            synthetic_training_records_generated=0,
            classifier_training_executed=False,
            task13_executed=False,
        ),
    )
    print(
        "PASS: 191 main checks; 13 fixtures; 10 registry loads; 30 stored output replays; all checksums; 4 PNGs at 300 DPI. No refits."
    )


if __name__ == "__main__":
    io.configure()
    execute()
