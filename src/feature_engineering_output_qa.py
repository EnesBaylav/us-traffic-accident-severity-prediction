"""Verify delivered outputs and refresh presentation only, without fitting."""

import struct
import time

import numpy as np
import pandas as pd
from scipy import sparse

import feature_engineering_io as io
from feature_engineering_materials import figures, report
from feature_transformers import WEATHER, temporal_features


def execute():
    start = time.perf_counter()
    s = io.load_json(io.TASK / "TASK_11_SUMMARY.json")
    index = io.load_json(io.OUT / "artifact_index.json")
    assert s["failed_checks"] == 0 and s["ready_for_task12"]
    assert all(
        io.sha(io.ROOT / a["path"]) == a["sha256"] for a in index["artifacts"]
    )
    assert all(
        io.sha(io.ROOT / a["path"]) == a["sha256"]
        for a in index["source_input_checksums"]
    )
    # Prior TASK10 delivered outputs must still match their own frozen QA record.
    previous = io.load_json(io.TASK / "TASK_10_OUTPUT_QA.json")
    assert all(
        io.sha(io.ROOT / a["path"]) == a["sha256"] for a in previous["outputs"]
    )
    guarded = io.load_json(io.ROOT / "configs/guarded_dataset_manifest.json")
    t, components = {}, {}
    for partition in ["TRAIN", "VALIDATION"]:
        timestamps = (
            io.read(
                io.ROOT / guarded["files"][partition + "_METADATA"]["path"],
                "raw_row_index, Start_Time",
            )
            .set_index("raw_row_index")
            .Start_Time
        )
        t[partition], components[partition] = temporal_features(timestamps)

    def read(name):
        return pd.read_csv(io.TABLE / (name + ".csv"), keep_default_na=False)

    matrix = read("model_representation_summary")
    fallback = read("zero_iqr_scaling_policy")
    wind = read("wind_scaling_sensitivity")
    unknown = read("unknown_category_summary")
    # Explicitly identify unmeasured whole-working cells, and non-applicable example fields.
    compliance = (
        read("engineered_missingness_compliance")
        .replace("NOT_ESTIMABLE", "NOT_MEASURED")
        .fillna("NOT_MEASURED")
    )
    io.table("engineered_missingness_compliance", compliance)
    s["academic_compliance"] = compliance.to_dict("records")
    examples = (
        read("presentation_preprocessing_examples")
        .replace("NOT_ESTIMABLE", "NOT_APPLICABLE")
        .fillna("NOT_APPLICABLE")
    )
    academic = io.load_json(
        io.ROOT / "configs/injection_experiment_manifest.json"
    )
    original = io.read(
        io.ROOT / academic["files"]["TRAIN_FEATURES"]["path"]
    ).set_index("raw_row_index")
    for idx, row in examples.iterrows():
        if row["kind"] != "TEMPORAL":
            examples.loc[idx, "before"] = str(
                original.loc[row["raw_row_index"], row["feature"]]
            )
    io.table("presentation_preprocessing_examples", examples)
    figures(
        io,
        t,
        components,
        read("encoding_feature_mapping"),
        unknown,
        fallback,
        wind,
        io.load_json(io.OUT / "plot_samples.json")["samples"],
        io.load_json(io.OUT / "train_category_frequencies.json"),
    )
    s["output_refresh_scope"] = (
        "Presentation/NA labels only; original fitted transformers, imputation results, 180 checks and process measurements retained. No refit or classifier training."
    )
    report(io, s, matrix, fallback, wind, unknown)
    io.dump(io.TASK / "TASK_11_SUMMARY.json", s)
    val = (
        io.read(io.ROOT / guarded["files"]["VALIDATION"]["path"])
        .set_index("raw_row_index")
        .iloc[:64]
    )
    time_values = (
        io.read(
            io.ROOT / guarded["files"]["VALIDATION_METADATA"]["path"],
            "raw_row_index, Start_Time",
        )
        .set_index("raw_row_index")
        .Start_Time.reindex(val.index)
    )
    mutated = val.copy()
    mutated[WEATHER] = np.nan
    for method in ["MVI-B0", "MVI-A1"]:
        pipeline = io.load_pipeline(method, "NO_WEATHER")
        for kind in ["P1_PERCEPTRON", "P2_LIGHTGBM", "P3_TABNET"]:
            a = pipeline.transform(val, time_values, kind)
            b = pipeline.transform(mutated, time_values, kind)
            assert (
                (a != b).nnz == 0
                if sparse.issparse(a)
                else np.array_equal(a, b)
            )
    assert (
        len(s["generated_figures"]) == 8 and len(s["generated_tables"]) == 12
    )
    pngs = []
    for name in s["generated_figures"]:
        path = io.ROOT / "reports/figures/encoding_scaling" / name
        b = path.read_bytes()
        offset = 8
        dpi = None
        while offset < len(b):
            n = struct.unpack(">I", b[offset : offset + 4])[0]
            kind = b[offset + 4 : offset + 8]
            content = b[offset + 8 : offset + 8 + n]
            if kind == b"pHYs":
                x, y, unit = struct.unpack(">IIB", content)
                dpi = [x * 0.0254, y * 0.0254] if unit else None
            offset += n + 12
        assert dpi and all(abs(v - 300) < 0.1 for v in dpi)
        pngs.append(dict(**io.artifact(path), dpi=dpi))
    specs = io.load_json(
        io.ROOT / "configs/model_representation_manifest.json"
    )
    for feature_set, branches in specs["branches"].items():
        for method, branch in branches.items():
            assert len(branch["input_feature_order"]) == (
                35 if feature_set == "PRIMARY" else 26
            )
            for record in [
                branch["imputer"],
                branch["transformer"],
                branch["scalers"]["standard"],
                branch["scalers"]["robust_fallback"],
            ]:
                assert io.sha(io.ROOT / record["path"]) == record["sha256"]
    log = io.TASK / "TASK_11_RUN.log"
    with log.open("a", encoding="utf-8") as f:
        f.write(
            "Final output QA PASS: 8 PNG 300 DPI; 12 tables; prior TASK10 output SHA records preserved; 6 actual No-Weather full-pipeline invariance transforms; no fitting.\n"
        )
    files = [
        io.TASK / name
        for name in [
            "TASK_11_REPORT.md",
            "TASK_11_SUMMARY.json",
            "TASK_11_TERMINAL.txt",
            "TASK_11_RUN.log",
            "TASK_11_PRESENTATION_NOTES.md",
        ]
    ]
    files += [io.TABLE / (name + ".csv") for name in s["generated_tables"]]
    files += [
        io.ROOT / "configs" / (name + ".json")
        for name in [
            "encoding_policy",
            "scaling_policy",
            "model_representation_manifest",
            "engineered_feature_manifest",
            "synthetic_input_schema",
        ]
    ]
    files += [
        io.ROOT / "src" / name
        for name in [
            "11_encoding_scaling.py",
            "feature_transformers.py",
            "feature_engineering_io.py",
            "feature_engineering_materials.py",
            "feature_engineering_output_qa.py",
        ]
    ]
    files += [
        io.ROOT / "README_TASK11.md",
        io.ROOT / "tests/test_task11_features.py",
    ]
    io.dump(
        io.TASK / "TASK_11_OUTPUT_QA.json",
        dict(
            status="PASS",
            main_checks=s["passed_checks"],
            failed_checks=0,
            behavior_fixtures=6,
            prior_task10_output_checksums_preserved=True,
            new_artifact_checksums_verified=len(index["artifacts"]),
            no_weather_full_pipeline_invariance_checks=6,
            figures=pngs,
            outputs=[io.artifact(p) for p in files],
            output_only_refresh_qa_seconds=time.perf_counter() - start,
            imputer_refitted=False,
            encoder_scaler_refitted=False,
            test_accessed=False,
            truth_accessed=False,
            classifier_training_executed=False,
            task12_executed=False,
        ),
    )
    print(
        "PASS: 180 main checks, 6 fixtures, 6 No-Weather full-pipeline invariance checks, all output/fitted checksums and 8 PNGs at 300 DPI"
    )


if __name__ == "__main__":
    io.configure()
    execute()
