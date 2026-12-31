"""TASK-15 — Synthetic Data Fidelity & Structural Analysis (SMOTENC vs CTGAN Extended)."""

import os

for _key in [
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
]:
    os.environ[_key] = "4"

import logging
import struct
import subprocess
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import feature_engineering_io as io
from ctgan_adapter import (
    HELPERS,
    SUSPICIOUS,
    duplicate_summary,
    hook,
    load_training_pipeline,
    read,
)
from deterministic_preparation import NUMERICAL
from feature_transformers import BOOLEAN, CATEGORICAL
from fidelity_metrics import (
    compute_categorical_fidelity,
    compute_correlation_comparison,
    compute_nominal_pair_association,
    compute_numerical_fidelity,
    compute_relational_diagnostics,
    matched_size_subsample,
)
from imputation_run_utils import monitor_class
from smotenc_worker import validity
from unified_preprocessing import PreparedBatch, components_to_cyclical

SCOPES = ["FULL_TRAIN", "FOLD_1", "FOLD_2", "FOLD_3"]
TABLES = [
    "synthetic_reference_summary",
    "synthetic_numerical_fidelity",
    "synthetic_categorical_fidelity",
    "synthetic_correlation_summary",
    "synthetic_correlation_differences",
    "synthetic_relational_consistency",
    "synthetic_diversity_summary",
    "synthetic_matched_size_sensitivity",
    "ctgan_recovery_fidelity",
    "synthetic_fidelity_comparison",
]


def _write_table(name, rows):
    df = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    df.to_csv(
        io.TABLE / (name + ".csv"),
        index=False,
        encoding="utf-8-sig",
        na_rep="NOT_ESTIMABLE",
    )
    return df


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


def _load_real_scope(scope):
    """Load frozen P0 pipeline & completed original-unit eligible real TRAIN rows."""
    pipeline, pipe_rec, _ = load_training_pipeline(scope)
    frozen_hash = joblib.hash(pipeline)
    academic = io.load_json(io.ROOT / "configs/injection_experiment_manifest.json")
    guarded = io.load_json(io.ROOT / "configs/guarded_dataset_manifest.json")
    frame = (
        read(io.ROOT / academic["files"]["TRAIN_FEATURES"]["path"])
        .set_index("raw_row_index")
        .loc[list(pipeline.context.fit_ids), pipeline.base_columns]
    )
    metadata = (
        read(
            io.ROOT / guarded["files"]["TRAIN_METADATA"]["path"],
            "raw_row_index, Start_Time, Severity",
        )
        .set_index("raw_row_index")
        .loc[frame.index]
    )
    y = metadata.Severity.astype("int64")
    batch = PreparedBatch(
        frame,
        metadata[["Start_Time"]],
        "ACADEMIC_INJECTED",
        "TRAIN" if scope == "FULL_TRAIN" else "FOLD_TRAIN",
        "ACADEMIC_INJECTED",
    )
    completed = pipeline.transform_mixed_type(batch)
    real_full = pd.concat([completed.features, completed.components], axis=1)
    for b in BOOLEAN:
        real_full[b] = real_full[b].astype("int64")
    for h in HELPERS:
        real_full[h] = real_full[h].astype("int64")
    elig_mask = real_full.index != SUSPICIOUS
    real_elig = real_full.loc[elig_mask].copy()
    y_elig = y.loc[elig_mask].copy()
    assert joblib.hash(pipeline) == frozen_hash
    return pipeline, pipe_rec, real_elig, y_elig, frame.loc[elig_mask]


def execute(resource):
    # Snapshot ALL prior TASK01-14A protected artifacts before running
    protected = [
        p
        for p in (io.ROOT / "reports").rglob("*")
        if p.is_file()
        and not p.name.startswith("TASK_15")
        and p.stem not in TABLES
        and "synthetic_fidelity" not in p.parts
    ]
    protected += [
        p
        for p in (io.ROOT / "configs").glob("*.json")
        if p.stem != "synthetic_fidelity_manifest"
    ]
    protected += [
        p
        for p in (io.ROOT / "src").glob("*.py")
        if p.name
        not in [
            "15_synthetic_fidelity_analysis.py",
            "fidelity_metrics.py",
            "fidelity_materials.py",
        ]
    ]
    protected += [
        io.ROOT / "requirements.txt",
        io.ROOT / "requirements-task13.txt",
        io.ROOT / "requirements-task14.txt",
    ]
    frozen_files = {str(p): io.sha(p) for p in protected}
    frozen_interim = {
        str(p): (p.stat().st_size, p.stat().st_mtime_ns)
        for p in (io.ROOT / "data/interim").rglob("*")
        if p.is_file()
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
                raise RuntimeError("Critical TASK-15 check failed: " + name)

    # 1. Verify prior locked contracts & readiness
    working = io.load_json(io.ROOT / "configs/working_dataset_manifest.json")
    t14a = io.load_json(io.TASK / "TASK_14A_SUMMARY.json")
    sm_manifest = io.load_json(io.ROOT / "configs/smotenc_generation_manifest.json")
    ct_manifest = io.load_json(io.ROOT / "configs/ctgan_generation_manifest.json")
    rec_manifest = io.load_json(io.ROOT / "configs/ctgan_sampling_recovery_manifest.json")
    aug_budget = io.load_json(io.ROOT / "configs/synthetic_augmentation_budget.json")
    io.load_json(io.ROOT / "configs/synthetic_utility_budget.json")
    io.load_json(io.ROOT / "configs/preprocessing_pipeline_manifest.json")

    check(
        "WORKING_DATASET_V1 locked and TASK-14A READY_FOR_TASK15",
        working["lock_status"] == "LOCKED" and t14a["ready_for_task15"],
    )

    # 2. Run TASK-15 metric unit fixtures
    fix = subprocess.run(
        [
            sys.executable,
            "-m",
            "unittest",
            "discover",
            "-s",
            "tests",
            "-p",
            "test_task15_fidelity.py",
        ],
        cwd=io.ROOT,
        capture_output=True,
        text=True,
    )
    check(
        "TASK-15 fidelity metric unit fixtures pass (KS, WD, TVD, Corr, constants, guard)",
        fix.returncode == 0,
    )

    ref_rows = []
    num_rows = []
    cat_rows = []
    corr_sum_rows = []
    corr_diff_rows = []
    rel_rows = []
    div_rows = []
    sens_rows = []
    rec_fid_rows = []
    comp_rows = []
    nominal_assoc_rows = []

    full_data_by_class = {}
    corr_mats_full = {}
    real_holdout_cal = {}
    matched_size_full_summary = {1: {}, 4: {}}

    # 3. Sequential evaluation across FULL_TRAIN, FOLD_1, FOLD_2, FOLD_3
    for scope in SCOPES:
        logging.info("Evaluating synthetic fidelity for scope %s", scope)
        pipeline, pipe_rec, real_elig, y_elig, raw_academic_elig = _load_real_scope(scope)

        # Verify source checksums of SMOTENC, CTGAN Extended, CTGAN Original V1 & Recovery-Only
        sm_art = sm_manifest["scopes"][scope]["output"]
        ct_ext_art = rec_manifest["scopes"][scope]["extended_artifact"]
        ct_v1_art = ct_manifest["scopes"][scope]["output"]
        ct_rec_art = rec_manifest["scopes"][scope]["recovery_only_artifact"]
        ct_fit_art = ct_manifest["scopes"][scope]["ctgan_fit_membership"]

        for label, art in [
            ("SMOTENC", sm_art),
            ("CTGAN_EXTENDED", ct_ext_art),
            ("CTGAN_V1", ct_v1_art),
            ("CTGAN_RECOVERY_ONLY", ct_rec_art),
            ("CTGAN_FIT_MEMBERSHIP", ct_fit_art),
        ]:
            check(
                f"{scope} {label} source checksum verified",
                io.sha(io.ROOT / art["path"]) == art["sha256"],
            )

        sm_df = read(io.ROOT / sm_art["path"]).set_index("synthetic_id")
        ct_ext_df = read(io.ROOT / ct_ext_art["path"]).set_index("synthetic_id")
        ct_v1_df = read(io.ROOT / ct_v1_art["path"]).set_index("synthetic_id")
        ct_rec_df = read(io.ROOT / ct_rec_art["path"]).set_index("synthetic_id")
        ct_fit_ids = read(io.ROOT / ct_fit_art["path"]).raw_row_index

        # Verify matched budgets between SMOTENC and CTGAN Extended
        exp_b = aug_budget["budgets"][scope]
        sm_counts = {int(c): int((sm_df["Severity"] == c).sum()) for c in [1, 4]}
        ct_counts = {int(c): int((ct_ext_df["Severity"] == c).sum()) for c in [1, 4]}
        check(
            f"{scope} SMOTENC and CTGAN Extended class budgets match predeclared contract",
            sm_counts == ct_counts == {1: int(exp_b["1"]), 4: int(exp_b["4"])},
        )

        # Reference summary + natural vs imputed diagnostic rate on weather features
        weather_cols = ["Temperature(F)", "Wind_Chill(F)", "Humidity(%)", "Pressure(in)", "Visibility(mi)", "Wind_Speed(mph)", "Precipitation(in)"]
        for cls in [1, 4]:
            r_cls = real_elig.loc[y_elig.eq(cls)]
            raw_cls = raw_academic_elig.loc[y_elig.eq(cls)]
            imputed_weather_cell_pct = float(100.0 * raw_cls[weather_cols].isna().mean().mean())
            ct_fit_cls = real_elig.loc[real_elig.index.isin(ct_fit_ids) & y_elig.eq(cls)]
            ref_rows.append(
                dict(
                    scope=scope,
                    target_class=cls,
                    common_eligible_real_rows=len(r_cls),
                    ctgan_fit_reference_rows=len(ct_fit_cls),
                    smotenc_synthetic_rows=sm_counts[cls],
                    ctgan_extended_synthetic_rows=ct_counts[cls],
                    imputed_weather_cells_in_real_ref_pct=round(imputed_weather_cell_pct, 2),
                    real_weather_provenance="REAL_IMPUTED_NOT_ALL_OBSERVED",
                    low_support=bool(len(r_cls) < 50),
                )
            )

        # Internal 80/20 TRAIN real held-out support calibration (Full-TRAIN only, purely diagnostic)
        if scope == "FULL_TRAIN":
            rng_cal = np.random.default_rng(42)
            perm = rng_cal.permutation(len(real_elig))
            cut = int(0.8 * len(real_elig))
            ref_80 = real_elig.iloc[perm[:cut]]
            y_ref_80 = y_elig.iloc[perm[:cut]]
            hold_20 = real_elig.iloc[perm[cut:]]
            y_hold_20 = y_elig.iloc[perm[cut:]]
            for cls in [1, 4]:
                real_holdout_cal[cls] = compute_relational_diagnostics(
                    hold_20.loc[y_hold_20.eq(cls)],
                    ref_80,
                    ref_80.loc[y_ref_80.eq(cls)],
                    pipeline,
                )

        # Evaluate Severity 1 and Severity 4 separately
        scope_class_metrics = {1: {}, 4: {}}
        for cls in [1, 4]:
            r_cls = real_elig.loc[y_elig.eq(cls)]
            sm_cls = sm_df.loc[sm_df["Severity"] == cls]
            ct_cls = ct_ext_df.loc[ct_ext_df["Severity"] == cls]
            ct_fit_cls = real_elig.loc[real_elig.index.isin(ct_fit_ids) & y_elig.eq(cls)]

            if scope == "FULL_TRAIN":
                full_data_by_class[cls] = dict(real=r_cls, smotenc=sm_cls, ctgan=ct_cls)

            # 3A. Numerical fidelity (common eligible real reference)
            n_sm = compute_numerical_fidelity(r_cls, sm_cls, scope, cls, "SMOTENC", "COMMON_ELIGIBLE_REAL")
            n_ct = compute_numerical_fidelity(r_cls, ct_cls, scope, cls, "CTGAN_EXTENDED", "COMMON_ELIGIBLE_REAL")
            # Secondary CTGAN fit-reference diagnostic (note: Sev 1 & 4 kept 100% in fit cap, so identical rows, documented explicitly)
            n_ct_fit = compute_numerical_fidelity(ct_fit_cls, ct_cls, scope, cls, "CTGAN_EXTENDED", "CTGAN_FIT_SUBSET_30K")
            num_rows.extend(n_sm + n_ct + n_ct_fit)

            # Verify identical STD denominators across SMOTENC and CTGAN
            for a, b in zip(n_sm, n_ct):
                assert a["feature"] == b["feature"]
                if np.isfinite(a["real_std_denominator"]):
                    assert a["real_std_denominator"] == b["real_std_denominator"]

            # 3B. Categorical fidelity
            c_sm = compute_categorical_fidelity(r_cls, sm_cls, scope, cls, "SMOTENC", "COMMON_ELIGIBLE_REAL")
            c_ct = compute_categorical_fidelity(r_cls, ct_cls, scope, cls, "CTGAN_EXTENDED", "COMMON_ELIGIBLE_REAL")
            cat_rows.extend(c_sm + c_ct)

            # 3C. Correlation preservation (Pearson primary + Spearman secondary)
            cs_p, cd_p, mats_p = compute_correlation_comparison(r_cls, sm_cls, ct_cls, scope, cls, "pearson")
            cs_s, cd_s, _ = compute_correlation_comparison(r_cls, sm_cls, ct_cls, scope, cls, "spearman")
            corr_sum_rows.extend(cs_p + cs_s)
            corr_diff_rows.extend(cd_p + cd_s)
            if scope == "FULL_TRAIN":
                corr_mats_full[cls] = mats_p

            # Nominal pair associations (Full-TRAIN)
            if scope == "FULL_TRAIN":
                for col_a, col_b in [("State", "Timezone"), ("State", "Weather_Condition"), ("Hour", "Sunrise_Sunset")]:
                    for m_lbl, m_df in [("SMOTENC", sm_cls), ("CTGAN_EXTENDED", ct_cls)]:
                        assoc = compute_nominal_pair_association(r_cls, m_df, col_a, col_b)
                        assoc.update(scope=scope, target_class=cls, method=m_lbl)
                        nominal_assoc_rows.append(assoc)

            # 3D. Relational & structural consistency + hard validity check
            for m_lbl, m_df in [("SMOTENC", sm_cls), ("CTGAN_EXTENDED", ct_cls)]:
                feat_cols = NUMERICAL + CATEGORICAL + BOOLEAN + HELPERS
                stored_m = m_df[feat_cols]
                _, bad_m = validity(stored_m, m_df["Severity"].to_numpy(dtype="int64"), scope)
                for cc in CATEGORICAL:
                    bad_m |= ~stored_m[cc].isin(pipeline.representation_.maps_[cc])
                t_cyc = components_to_cyclical(stored_m[HELPERS])
                unit_viol = sum(
                    int((np.abs(t_cyc.iloc[:, j] ** 2 + t_cyc.iloc[:, j + 1] ** 2 - 1.0) > 1e-12).sum())
                    for j in [0, 2, 4]
                )
                rel = compute_relational_diagnostics(stored_m, real_elig, r_cls, pipeline)
                rel.update(
                    scope=scope,
                    target_class=cls,
                    method=m_lbl,
                    hard_invalid_records=int(bad_m.sum()),
                    missing_nonfinite_cells=int(stored_m.isna().sum().sum()),
                    cyclical_unit_circle_violations=int(unit_viol),
                    low_support=bool(len(r_cls) < 50),
                )
                rel_rows.append(rel)

            # 3E. Diversity & exact duplicates (reusing TASK-13 exact equality policy)
            for m_lbl, m_df in [("SMOTENC", sm_cls), ("CTGAN_EXTENDED", ct_cls)]:
                d_rows, _ = duplicate_summary(real_elig, m_df, y_elig, m_df["Severity"].to_numpy(dtype="int64"), scope)
                dr = next(x for x in d_rows if x["target_class"] == cls)
                n_gen = dr["generated_rows"]
                div_rows.append(
                    dict(
                        scope=scope,
                        target_class=cls,
                        method=m_lbl,
                        synthetic_records=n_gen,
                        unique_feature_vectors=dr["unique_feature_vectors"],
                        unique_vector_ratio_pct=round(100.0 * dr["unique_feature_vectors"] / max(1, n_gen), 4),
                        exact_real_match_rows=dr["synthetic_real_exact_match_rows"],
                        same_class_real_match_rows=dr["same_class_real_exact_match_rows"],
                        synth_synth_repeats_after_first=dr["synthetic_synthetic_repeated_after_first"],
                        duplicate_group_member_rows=dr["synthetic_duplicate_group_member_rows"],
                        duplicate_rate_pct=round(100.0 * dr["synthetic_synthetic_repeated_after_first"] / max(1, n_gen), 4),
                        low_support=bool(len(r_cls) < 50),
                    )
                )

            # 3F. Matched-size sensitivity (Full: 5 repeats; Folds: 1 repeat seed=42)
            n_match = min(len(r_cls), len(sm_cls), len(ct_cls))
            seeds = [42, 43, 44, 45, 46] if scope == "FULL_TRAIN" else [42]
            for m_lbl, m_df in [("SMOTENC", sm_cls), ("CTGAN_EXTENDED", ct_cls)]:
                rep_ks, rep_nwd, rep_tvd = [], [], []
                for sd in seeds:
                    sub_m, dig = matched_size_subsample(m_df, n_match, seed=sd)
                    ns = compute_numerical_fidelity(r_cls, sub_m, scope, cls, m_lbl, "MATCHED_SIZE")
                    cs = compute_categorical_fidelity(r_cls, sub_m, scope, cls, m_lbl, "MATCHED_SIZE")
                    mks = float(np.mean([x["ks_statistic"] for x in ns]))
                    nwds = [x["wasserstein_normalized"] for x in ns if np.isfinite(x["wasserstein_normalized"])]
                    mnwd = float(np.mean(nwds)) if nwds else np.nan
                    mtvd = float(np.mean([x["tvd"] for x in cs]))
                    rep_ks.append(mks)
                    rep_nwd.append(mnwd)
                    rep_tvd.append(mtvd)
                    sens_rows.append(
                        dict(
                            scope=scope,
                            target_class=cls,
                            method=m_lbl,
                            matched_n=n_match,
                            repeat_seed=sd,
                            membership_digest=dig,
                            macro_ks=round(mks, 6),
                            macro_norm_wasserstein=round(mnwd, 6) if np.isfinite(mnwd) else np.nan,
                            macro_cat_tvd=round(mtvd, 6),
                            low_support=bool(len(r_cls) < 50),
                        )
                    )
                if scope == "FULL_TRAIN":
                    matched_size_full_summary[cls][m_lbl] = dict(
                        matched_n=n_match,
                        repeats=len(seeds),
                        ks_mean=float(np.mean(rep_ks)),
                        ks_std=float(np.std(rep_ks, ddof=1)),
                        ks_min=float(np.min(rep_ks)),
                        ks_max=float(np.max(rep_ks)),
                        nwd_mean=float(np.mean(rep_nwd)),
                        nwd_std=float(np.std(rep_nwd, ddof=1)),
                        tvd_mean=float(np.mean(rep_tvd)),
                        tvd_std=float(np.std(rep_tvd, ddof=1)),
                    )

            # 3G. CTGAN Original V1 vs Recovery-Only vs Extended fidelity (Severity 1 only)
            if cls == 1:
                v1_c1 = ct_v1_df.loc[ct_v1_df["Severity"] == 1]
                rec_c1 = ct_rec_df.loc[ct_rec_df["Severity"] == 1]
                for part_lbl, part_df in [
                    ("ORIGINAL_V1", v1_c1),
                    ("RECOVERY_ONLY", rec_c1),
                    ("EXTENDED_COMBINED", ct_cls),
                ]:
                    if len(part_df) == 0:
                        continue
                    pn = compute_numerical_fidelity(r_cls, part_df, scope, 1, part_lbl)
                    pc = compute_categorical_fidelity(r_cls, part_df, scope, 1, part_lbl)
                    nwds_p = [x["wasserstein_normalized"] for x in pn if np.isfinite(x["wasserstein_normalized"])]
                    prel = compute_relational_diagnostics(
                        part_df[NUMERICAL + CATEGORICAL + BOOLEAN + HELPERS],
                        real_elig,
                        r_cls,
                        pipeline,
                    )
                    rec_fid_rows.append(
                        dict(
                            scope=scope,
                            target_class=1,
                            ctgan_partition=part_lbl,
                            real_n=len(r_cls),
                            synth_n=len(part_df),
                            macro_ks=round(float(np.mean([x["ks_statistic"] for x in pn])), 5),
                            macro_norm_wasserstein=round(float(np.mean(nwds_p)), 5) if nwds_p else np.nan,
                            macro_cat_tvd=round(float(np.mean([x["tvd"] for x in pc])), 5),
                            state_bbox_all_eligible_pct=prel["state_bbox_outside_all_eligible_pct"],
                            unseen_daylight_pct=prel["unseen_hour_sunrise_sunset_pct"],
                            low_support=bool(len(r_cls) < 50 or len(part_df) < 50),
                        )
                    )

            # Aggregate class-level summary per method
            for m_lbl, n_list, c_list in [
                ("SMOTENC", n_sm, c_sm),
                ("CTGAN_EXTENDED", n_ct, c_ct),
            ]:
                nwds_m = [x["wasserstein_normalized"] for x in n_list if np.isfinite(x["wasserstein_normalized"])]
                c_sum = next(x for x in cs_p if x["method"] == m_lbl)
                r_sum = next(x for x in rel_rows if x["scope"] == scope and x["target_class"] == cls and x["method"] == m_lbl)
                d_sum = next(x for x in div_rows if x["scope"] == scope and x["target_class"] == cls and x["method"] == m_lbl)
                m_dict = dict(
                    scope=scope,
                    summary_level=f"CLASS_{cls}",
                    method=m_lbl,
                    synthetic_rows=sm_counts[cls] if m_lbl == "SMOTENC" else ct_counts[cls],
                    macro_ks=round(float(np.mean([x["ks_statistic"] for x in n_list])), 5),
                    macro_norm_wasserstein=round(float(np.mean(nwds_m)), 5) if nwds_m else np.nan,
                    macro_cat_tvd=round(float(np.mean([x["tvd"] for x in c_list])), 5),
                    mean_abs_corr_diff=round(float(c_sum["mean_abs_corr_diff"]), 5) if np.isfinite(c_sum["mean_abs_corr_diff"]) else np.nan,
                    state_bbox_all_pct=r_sum["state_bbox_outside_all_eligible_pct"],
                    daylight_pct=r_sum["unseen_hour_sunrise_sunset_pct"],
                    duplicate_pct=d_sum["duplicate_rate_pct"],
                    hard_invalid_records=r_sum["hard_invalid_records"],
                    low_support=bool(len(r_cls) < 50),
                )
                comp_rows.append(m_dict)
                scope_class_metrics[cls][m_lbl] = m_dict

        # Compute Class-Macro (Primary, equal weights for Sev 1 & 4) + Record-Weighted (Secondary)
        for m_lbl in ["SMOTENC", "CTGAN_EXTENDED"]:
            m1 = scope_class_metrics[1][m_lbl]
            m4 = scope_class_metrics[4][m_lbl]
            w1 = m1["synthetic_rows"]
            w4 = m4["synthetic_rows"]
            wt = w1 + w4
            for lvl, a1, a4 in [("CLASS_MACRO_PRIMARY", 0.5, 0.5), ("RECORD_WEIGHTED_SECONDARY", w1 / wt, w4 / wt)]:
                comp_rows.append(
                    dict(
                        scope=scope,
                        summary_level=lvl,
                        method=m_lbl,
                        synthetic_rows=wt,
                        macro_ks=round(a1 * m1["macro_ks"] + a4 * m4["macro_ks"], 5),
                        macro_norm_wasserstein=round(a1 * m1["macro_norm_wasserstein"] + a4 * m4["macro_norm_wasserstein"], 5),
                        macro_cat_tvd=round(a1 * m1["macro_cat_tvd"] + a4 * m4["macro_cat_tvd"], 5),
                        mean_abs_corr_diff=round(a1 * m1["mean_abs_corr_diff"] + a4 * m4["mean_abs_corr_diff"], 5),
                        state_bbox_all_pct=round(a1 * m1["state_bbox_all_pct"] + a4 * m4["state_bbox_all_pct"], 3),
                        daylight_pct=round(a1 * m1["daylight_pct"] + a4 * m4["daylight_pct"], 3),
                        duplicate_pct=round(a1 * m1["duplicate_pct"] + a4 * m4["duplicate_pct"], 4),
                        hard_invalid_records=m1["hard_invalid_records"] + m4["hard_invalid_records"],
                        low_support=bool(scope != "FULL_TRAIN"),
                    )
                )

    # Write all 10 required CSV tables
    dfs = {}
    for name, rows in [
        (TABLES[0], ref_rows),
        (TABLES[1], num_rows),
        (TABLES[2], cat_rows),
        (TABLES[3], corr_sum_rows),
        (TABLES[4], corr_diff_rows),
        (TABLES[5], rel_rows),
        (TABLES[6], div_rows),
        (TABLES[7], sens_rows),
        (TABLES[8], rec_fid_rows),
        (TABLES[9], comp_rows),
    ]:
        dfs[name] = _write_table(name, rows)

    # Generate all 10 English 300-DPI PNG figures
    from fidelity_materials import figures, report

    fig_names = figures(
        full_data_by_class,
        corr_mats_full,
        dfs["synthetic_numerical_fidelity"],
        dfs["synthetic_categorical_fidelity"],
        dfs["synthetic_correlation_summary"],
        dfs["synthetic_relational_consistency"],
        dfs["synthetic_diversity_summary"],
        dfs["synthetic_fidelity_comparison"],
        real_holdout_cal,
    )
    fig_dir = io.ROOT / "reports/figures/synthetic_fidelity"

    # Verify all 10 tables, 10 figures (300 DPI), and zero modifications to prior artifacts
    check(
        "All 10 required fidelity CSV tables exist",
        all((io.TABLE / (n + ".csv")).exists() for n in TABLES),
    )
    check(
        "All 10 English 300 DPI figures exist including mandatory KDE/Histogram & Correlation Delta Matrix",
        len(fig_names) == 10
        and "01_real_vs_synthetic_numerical_kde_histogram.png" in fig_names
        and "02_absolute_correlation_difference_matrix.png" in fig_names
        and all(_check_png_300dpi(fig_dir / fn) for fn in fig_names),
    )
    check(
        "All hard-invalid counts remain 0 across all scopes and both methods",
        int(dfs["synthetic_relational_consistency"]["hard_invalid_records"].sum()) == 0
        and int(dfs["synthetic_relational_consistency"]["cyclical_unit_circle_violations"].sum()) == 0,
    )
    check(
        "All prior TASK01-14A reports, configs, scripts and requirements unchanged",
        all(io.sha(Path(p)) == h for p, h in frozen_files.items()),
    )
    check(
        "All prior data/interim datasets, pipelines and synthetic partitions unchanged",
        all((Path(p).stat().st_size, Path(p).stat().st_mtime_ns) == v for p, v in frozen_interim.items()),
    )

    # Extract Full-TRAIN primary class-macro comparison & preferred method per pillar
    comp_df = dfs["synthetic_fidelity_comparison"]
    full_macro = {}
    for m_lbl in ["SMOTENC", "CTGAN_EXTENDED"]:
        full_macro[m_lbl] = comp_df.loc[
            (comp_df["scope"] == "FULL_TRAIN")
            & (comp_df["summary_level"] == "CLASS_MACRO_PRIMARY")
            & (comp_df["method"] == m_lbl)
        ].iloc[0].to_dict()

    full_by_class = {1: {}, 4: {}}
    for cls in [1, 4]:
        for m_lbl in ["SMOTENC", "CTGAN_EXTENDED"]:
            full_by_class[cls][m_lbl] = comp_df.loc[
                (comp_df["scope"] == "FULL_TRAIN")
                & (comp_df["summary_level"] == f"CLASS_{cls}")
                & (comp_df["method"] == m_lbl)
            ].iloc[0].to_dict()

    prefs = dict(
        numerical="SMOTENC" if full_macro["SMOTENC"]["macro_ks"] < full_macro["CTGAN_EXTENDED"]["macro_ks"] else "CTGAN_EXTENDED",
        categorical="SMOTENC" if full_macro["SMOTENC"]["macro_cat_tvd"] < full_macro["CTGAN_EXTENDED"]["macro_cat_tvd"] else "CTGAN_EXTENDED",
        correlation="SMOTENC" if full_macro["SMOTENC"]["mean_abs_corr_diff"] < full_macro["CTGAN_EXTENDED"]["mean_abs_corr_diff"] else "CTGAN_EXTENDED",
        relational="SMOTENC" if full_macro["SMOTENC"]["state_bbox_all_pct"] < full_macro["CTGAN_EXTENDED"]["state_bbox_all_pct"] else "CTGAN_EXTENDED",
    )

    ready_for_task16 = failed_checks == 0
    status = "COMPLETE_WITH_WARNINGS" if ready_for_task16 else "FAILED"
    banner = f"{status} — READY_FOR_TASK16" if ready_for_task16 else "FAILED — NOT_READY_FOR_TASK16"

    new_artifacts = [io.artifact(io.TABLE / (n + ".csv")) for n in TABLES] + [
        io.artifact(fig_dir / fn) for fn in fig_names
    ]
    check(
        "All new TASK-15 table & figure checksums verified",
        all(io.sha(io.ROOT / a["path"]) == a["sha256"] for a in new_artifacts),
    )

    summary = dict(
        task="TASK-15",
        status=status,
        ready_for_task16=ready_for_task16,
        final_status_banner=banner,
        dataset_version="WORKING_DATASET_V1",
        compared_methods=["SYN-SMOTENC-V1", "SYN-CTGAN-V1-SAMPLING-EXTENSION"],
        matched_augmentation_budgets=True,
        full_train_class_macro=full_macro,
        full_train_by_class={str(k): v for k, v in full_by_class.items()},
        matched_size_full_summary={str(k): v for k, v in matched_size_full_summary.items()},
        real_holdout_calibration={str(k): v for k, v in real_holdout_cal.items()},
        nominal_pair_associations_full=nominal_assoc_rows,
        preferred_methods=prefs,
        generated_tables=TABLES,
        generated_figures=fig_names,
        validation=checks,
        passed_checks=sum(1 for c in checks if c["status"] == "PASS"),
        failed_checks=failed_checks,
        resources=resource.result(),
        generator_retrained=False,
        classifier_trained=False,
        new_synthetic_generated=False,
        test_accessed=False,
        task16_executed=False,
    )

    manifest = dict(
        version="TASK15_SYNTHETIC_FIDELITY_V1",
        status="READY_FOR_TASK16" if ready_for_task16 else "FAILED",
        compared_methods=dict(
            smotenc="configs/smotenc_generation_manifest.json",
            ctgan_extended="configs/ctgan_sampling_recovery_manifest.json",
            ctgan_v1_historical="configs/ctgan_generation_manifest.json",
        ),
        primary_reference="P0_PRIMARY_B0 original-unit completed eligible real TRAIN (excluding raw_row_index=2638812)",
        secondary_reference="CTGAN 30,000-row fit membership",
        normalization_policy="Normalized Wasserstein = Wasserstein / common real reference STD (NOT_ESTIMABLE if real STD == 0)",
        correlation_policy="Pearson (primary) & Spearman (secondary) on 9 numeric + 12 Boolean 0/1; common estimable pairs; diagonal excluded; constant NaN preserved",
        preferred_methods_by_pillar=prefs,
        both_frozen_candidates_retained_for_task16=True,
        artifacts=new_artifacts,
        implementation_checksums={
            p: io.sha(io.ROOT / p)
            for p in [
                "src/15_synthetic_fidelity_analysis.py",
                "src/fidelity_metrics.py",
                "src/fidelity_materials.py",
                "tests/test_task15_fidelity.py",
            ]
        },
    )
    io.dump(io.ROOT / "configs/synthetic_fidelity_manifest.json", manifest)

    report(
        summary,
        dfs["synthetic_reference_summary"],
        dfs["synthetic_fidelity_comparison"],
        dfs["synthetic_correlation_summary"],
        dfs["synthetic_correlation_differences"],
        dfs["synthetic_relational_consistency"],
        dfs["synthetic_diversity_summary"],
        dfs["synthetic_matched_size_sensitivity"],
        dfs["ctgan_recovery_fidelity"],
    )
    io.dump(io.TASK / "TASK_15_SUMMARY.json", summary)

    print((io.TASK / "TASK_15_TERMINAL.txt").read_text(encoding="utf-8"))
    logging.info("TASK-15 %s; TASK-16 not started", banner)


if __name__ == "__main__":
    sys.addaudithook(hook)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(io.TASK / "TASK_15_RUN.log", encoding="utf-8"),
        ],
    )
    try:
        with threadpool_limits(limits=4), monitor_class()() as resource:
            execute(resource)
    except Exception as exc:
        logging.exception("TASK-15 FAILED")
        io.dump(
            io.TASK / "TASK_15_FAILURE.json",
            dict(status="FAILED", ready_for_task16=False, error=str(exc)),
        )
        raise
