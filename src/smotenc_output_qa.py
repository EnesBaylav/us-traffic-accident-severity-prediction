"""Final output and on-demand augmentation QA; no generation or model fitting."""

import struct
import sys
import time

import numpy as np

import feature_engineering_io as io
from smotenc_adapter import OUT, hook, read
from smotenc_dataset import augmented_representation, synthetic_partition


def execute():
    start = time.perf_counter()
    summary = io.load_json(io.TASK / "TASK_13_SUMMARY.json")
    assert (
        summary["passed_checks"] == 59
        and summary["failed_checks"] == 0
        and summary["ready_for_task14"]
    )
    index = io.load_json(OUT / "artifact_index.json")
    assert all(
        io.sha(io.ROOT / a["path"]) == a["sha256"] for a in index["artifacts"]
    )
    assert all(
        io.sha(p) == h
        for p, h in index["protected_previous_file_checksums"].items()
    )
    previous = io.load_json(io.TASK / "TASK_12_OUTPUT_QA.json")
    assert all(
        io.sha(io.ROOT / a["path"]) == a["sha256"] for a in previous["outputs"]
    )
    manifestpath = io.ROOT / "configs/smotenc_generation_manifest.json"
    manifest = io.load_json(manifestpath)
    codepaths = [
        "src/13_smotenc_generation.py",
        "src/smotenc_adapter.py",
        "src/smotenc_worker.py",
        "src/smotenc_materials.py",
        "src/smotenc_dataset.py",
        "src/smotenc_output_qa.py",
        "tests/test_task13_smotenc.py",
    ]
    manifest["implementation_checksums"] = {
        p: io.sha(io.ROOT / p) for p in codepaths
    }
    io.dump(manifestpath, manifest)
    scope_checks = []
    for scope, r in manifest["scopes"].items():
        pipeline, mixed, y = synthetic_partition(scope)
        a = pipeline.transform_completed_mixed_type(mixed, "P3_TABNET")
        assert (
            a.shape == (sum(r["budgets"].values()), 35)
            and np.isfinite(a).all()
        )
        scope_checks.append(
            dict(
                scope=scope,
                rows=len(y),
                synthetic_only_load="PASS",
                completed_transform="PASS",
            )
        )
    matrix, y, keys = augmented_representation("FULL_TRAIN", "P2_LIGHTGBM")
    assert matrix.shape == (161756, 182) and np.isfinite(matrix.data).all()
    counts = {
        int(c): int(n) for c, n in zip(*np.unique(y, return_counts=True))
    }
    assert counts == {1: 3155, 2: 101674, 3: 43079, 4: 13848}
    assert keys.record_kind.eq("REAL_TRAIN").sum() == 150000
    assert keys.record_kind.eq("SYNTHETIC_SMOTENC").sum() == 11756
    assert (
        (keys.record_kind == "REAL_TRAIN") & (keys.record_id == "2638812")
    ).sum() == 1
    pngs = []
    for name in summary["generated_figures"]:
        path = io.ROOT / "reports/figures/smotenc" / name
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
        assert dpi and all(abs(v - 300) < 0.1 for v in dpi)
        pngs.append(dict(**io.artifact(path), dpi=dpi))
    assert len(pngs) == 5 and len(summary["generated_tables"]) == 8
    prov = read(io.ROOT / manifest["combined_provenance"]["path"])
    assert len(prov) == 29438 and prov.synthetic_id.is_unique
    assert prov.exact_donor_neighbor_ancestry.eq("NOT_AVAILABLE").all()
    log = io.TASK / "TASK_13_RUN.log"
    with log.open("a", encoding="utf-8") as f:
        f.write(
            "Final output QA PASS: prior TASK12 outputs SHA preserved, all four synthetic partition reloads and P3 transforms, on-demand FULL TRAIN+SMOTENC P2 (161756,182) with real suspicious record retained, all artifacts, five PNG 300DPI. No generation or fitting.\n"
        )
    files = [
        io.TASK / n
        for n in [
            "TASK_13_REPORT.md",
            "TASK_13_SUMMARY.json",
            "TASK_13_TERMINAL.txt",
            "TASK_13_RUN.log",
            "TASK_13_PRESENTATION_NOTES.md",
        ]
    ]
    files += [io.TABLE / (n + ".csv") for n in summary["generated_tables"]]
    files += [
        manifestpath,
        io.ROOT / "configs/synthetic_augmentation_budget.json",
    ] + [io.ROOT / p for p in codepaths]
    files += [
        io.ROOT / "README_TASK13.md",
        io.ROOT / "requirements-task13.txt",
    ]
    io.dump(
        io.TASK / "TASK_13_OUTPUT_QA.json",
        dict(
            status="PASS",
            main_checks=59,
            failed_checks=0,
            behavior_fixtures=6,
            prior_task12_outputs_unchanged=True,
            artifact_checksums_verified=len(index["artifacts"]),
            scope_checks=scope_checks,
            on_demand_full_augmentation=dict(
                shape=list(matrix.shape),
                class_counts=counts,
                all_real_records_retained=True,
                suspicious_real_record_retained=True,
            ),
            provenance_rows=29438,
            figures=pngs,
            outputs=[io.artifact(p) for p in files],
            final_qa_seconds=time.perf_counter() - start,
            generation_executed=False,
            preprocessing_fit_executed=False,
            classifier_training_executed=False,
            validation_test_truth_accessed=False,
            task14_executed=False,
        ),
    )
    print(
        "PASS: 59 main checks, 6 fixtures, four partition reloads, on-demand augmentation (161756,182), all checksums and five 300 DPI figures; no regeneration/refit."
    )


if __name__ == "__main__":
    sys.addaudithook(hook)
    execute()
