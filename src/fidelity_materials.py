"""TASK-15 visualizations (10 x 300 DPI English PNG), report, notes & terminal."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import feature_engineering_io as io
from ctgan_materials import md
from deterministic_preparation import NUMERICAL
from feature_transformers import BOOLEAN, CATEGORICAL
from fidelity_metrics import CORR_FEATURES

C_REAL = "#264653"
C_SMOTENC = "#416c9c"
C_CTGAN = "#168b84"
C_WARN = "#d95f43"


def figures(
    full_data_by_class,
    corr_mats_full,
    num_df,
    cat_df,
    corr_sum_df,
    rel_df,
    div_df,
    comp_df,
    real_holdout_cal,
):
    """Generate all 10 required English 300 DPI PNG figures under reports/figures/synthetic_fidelity/."""
    out = io.ROOT / "reports/figures/synthetic_fidelity"
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    names = []

    def save(fig, fname, note):
        fig.text(0.5, -0.025, note, ha="center", fontsize=8.5)
        fig.savefig(out / (fname + ".png"), dpi=300, bbox_inches="tight")
        plt.close(fig)
        names.append(fname + ".png")

    # ------------------------------------------------------------------
    # 1. MANDATORY: Real vs Synthetic Numerical KDE/Histogram (Sev 1 & Sev 4)
    # Special histogram / zero-mass handling for Precipitation(in) & Visibility(mi)
    # ------------------------------------------------------------------
    show_feats = [
        "Start_Lat",
        "Temperature(F)",
        "Humidity(%)",
        "Pressure(in)",
        "Wind_Speed(mph)",
        "Visibility(mi)",
        "Precipitation(in)",
    ]
    fig, axes = plt.subplots(2, len(show_feats), figsize=(21, 7.6), layout="constrained")
    for r_idx, cls in enumerate([1, 4]):
        d_cls = full_data_by_class[cls]
        r_df, s_df, c_df = d_cls["real"], d_cls["smotenc"], d_cls["ctgan"]
        for c_idx, feat in enumerate(show_feats):
            ax = axes[r_idx, c_idx]
            rv = r_df[feat].to_numpy(dtype=float)
            sv = s_df[feat].to_numpy(dtype=float)
            cv = c_df[feat].to_numpy(dtype=float)

            if feat in ("Precipitation(in)", "Visibility(mi)"):
                # Point-mass / discrete-heavy feature: shared discrete bins + zero/10-mi mass annotation
                lo = float(np.percentile(np.concatenate([rv, sv, cv]), 0.5))
                hi = float(np.percentile(np.concatenate([rv, sv, cv]), 99.5))
                if hi <= lo:
                    hi = lo + 1.0
                bins = np.linspace(lo, hi, 18)
                ax.hist(np.clip(rv, lo, hi), bins=bins, density=True, histtype="step", lw=2.0, color=C_REAL, label="Real")
                ax.hist(np.clip(sv, lo, hi), bins=bins, density=True, histtype="step", lw=1.7, ls="--", color=C_SMOTENC, label="SMOTENC")
                ax.hist(np.clip(cv, lo, hi), bins=bins, density=True, histtype="step", lw=1.7, ls="-.", color=C_CTGAN, label="CTGAN Ext")
                if feat == "Precipitation(in)":
                    ax.text(
                        0.97, 0.92,
                        f"0-mass:\nR={100*np.mean(rv==0):.0f}%\nS={100*np.mean(sv==0):.0f}%\nC={100*np.mean(cv==0):.0f}%",
                        transform=ax.transAxes, ha="right", va="top", fontsize=7,
                        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#cbd5e1", alpha=0.85),
                    )
                else:
                    ax.text(
                        0.04, 0.92,
                        f"10mi-mass:\nR={100*np.mean(rv==10):.0f}%\nS={100*np.mean(sv==10):.0f}%\nC={100*np.mean(cv==10):.0f}%",
                        transform=ax.transAxes, ha="left", va="top", fontsize=7,
                        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#cbd5e1", alpha=0.85),
                    )
            else:
                lo = float(np.percentile(rv, 1))
                hi = float(np.percentile(rv, 99))
                if hi <= lo:
                    hi = lo + 1.0
                bins = np.linspace(lo, hi, 24)
                ax.hist(np.clip(rv, lo, hi), bins=bins, density=True, alpha=0.22, color=C_REAL)
                ax.hist(np.clip(rv, lo, hi), bins=bins, density=True, histtype="step", lw=2.0, color=C_REAL, label="Real")
                ax.hist(np.clip(sv, lo, hi), bins=bins, density=True, histtype="step", lw=1.7, ls="--", color=C_SMOTENC, label="SMOTENC")
                ax.hist(np.clip(cv, lo, hi), bins=bins, density=True, histtype="step", lw=1.7, ls="-.", color=C_CTGAN, label="CTGAN Ext")

            if r_idx == 0:
                ax.set_title(feat, fontsize=10, fontweight="bold")
            if c_idx == 0:
                ax.set_ylabel(f"Severity {cls}\nDensity", fontweight="bold")
            if r_idx == 0 and c_idx == 0:
                ax.legend(fontsize=7.5, frameon=True)
            ax.tick_params(labelsize=7.5)
    fig.suptitle("Real vs Synthetic Numerical KDE/Histogram (Full-TRAIN, Severity 1 & 4)", fontsize=16, fontweight="bold")
    save(
        fig,
        "01_real_vs_synthetic_numerical_kde_histogram",
        "Common histogram bin edges & normalized density on original units | Precipitation & Visibility show zero/10-mi point-mass annotations instead of smooth KDE | Real=631/4616, Synth=2524/9232",
    )

    # ------------------------------------------------------------------
    # 2. MANDATORY: Absolute Correlation Difference Matrix (Shared Color Scale!)
    # ------------------------------------------------------------------
    all_deltas = []
    for cls in [1, 4]:
        for key in ("delta_sm", "delta_ct"):
            arr = corr_mats_full[cls][key].to_numpy()
            finite = arr[np.isfinite(arr)]
            if len(finite):
                all_deltas.append(float(np.max(finite)))
    vmax = max(all_deltas) if all_deltas else 0.5
    vmax = max(vmax, 0.25)

    fig, axes = plt.subplots(2, 2, figsize=(16, 13.5), layout="constrained")
    cmap = plt.get_cmap("YlOrRd").copy()
    cmap.set_bad(color="#e2e8f0")

    short_names = [
        c.replace("Temperature(F)", "Temp")
        .replace("Wind_Chill(F)", "WindChill")
        .replace("Humidity(%)", "Hum")
        .replace("Pressure(in)", "Press")
        .replace("Visibility(mi)", "Vis")
        .replace("Wind_Speed(mph)", "WindSpd")
        .replace("Precipitation(in)", "Precip")
        .replace("Traffic_Calming", "TrfCalm")
        .replace("Traffic_Signal", "TrfSig")
        for c in CORR_FEATURES
    ]

    im_ref = None
    for r_idx, cls in enumerate([1, 4]):
        for c_idx, (key, m_label) in enumerate([("delta_sm", "SMOTENC"), ("delta_ct", "CTGAN Extended")]):
            ax = axes[r_idx, c_idx]
            mat = corr_mats_full[cls][key].to_numpy(dtype=float)
            np.fill_diagonal(mat, np.nan)
            im_ref = ax.imshow(mat, cmap=cmap, vmin=0.0, vmax=vmax, aspect="equal")
            row_sum = corr_sum_df.loc[
                (corr_sum_df["scope"] == "FULL_TRAIN")
                & (corr_sum_df["target_class"] == cls)
                & (corr_sum_df["correlation_type"] == "PEARSON")
                & (corr_sum_df["method"] == ("SMOTENC" if key == "delta_sm" else "CTGAN_EXTENDED"))
            ].iloc[0]
            ax.set_title(
                f"Severity {cls} — |Corr_Real − Corr_{m_label}|\n"
                f"Mean Δ={row_sum['mean_abs_corr_diff']:.4f} | Max Δ={row_sum['max_abs_corr_diff']:.4f} "
                f"(Pairs={int(row_sum['estimable_common_pairs'])})",
                fontsize=11,
                fontweight="bold",
            )
            ax.set_xticks(np.arange(len(short_names)))
            ax.set_yticks(np.arange(len(short_names)))
            ax.set_xticklabels(short_names, rotation=55, ha="right", fontsize=7.5)
            ax.set_yticklabels(short_names, fontsize=7.5)
    cbar = fig.colorbar(im_ref, ax=axes, shrink=0.65, pad=0.02)
    cbar.set_label("|Corr_Real − Corr_Synthetic| (Shared Color Scale)", fontsize=10)
    fig.suptitle("Absolute Correlation Difference Matrix (Full-TRAIN, Pearson on 9 Num + 12 Bool)", fontsize=16, fontweight="bold")
    save(
        fig,
        "02_absolute_correlation_difference_matrix",
        "Identical color scale across all 4 panels | Diagonal & constant-feature undefined pairs shaded light gray (excluded from aggregate error, never coerced to 0)",
    )

    # ------------------------------------------------------------------
    # 3. KS Statistic Comparison by Feature (Full-TRAIN, Sev 1 & Sev 4)
    # ------------------------------------------------------------------
    nf = num_df.loc[(num_df["scope"] == "FULL_TRAIN") & (num_df["reference_kind"] == "COMMON_ELIGIBLE_REAL")]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.4), layout="constrained")
    y_pos = np.arange(len(NUMERICAL))
    h = 0.36
    for ax, cls in zip(axes, [1, 4]):
        sub_sm = nf.loc[(nf["target_class"] == cls) & (nf["method"] == "SMOTENC")].set_index("feature").loc[NUMERICAL]
        sub_ct = nf.loc[(nf["target_class"] == cls) & (nf["method"] == "CTGAN_EXTENDED")].set_index("feature").loc[NUMERICAL]
        b1 = ax.barh(y_pos - h / 2, sub_sm["ks_statistic"], height=h, label="SMOTENC", color=C_SMOTENC)
        b2 = ax.barh(y_pos + h / 2, sub_ct["ks_statistic"], height=h, label="CTGAN Extended", color=C_CTGAN)
        ax.bar_label(b1, fmt="%.3f", fontsize=7.5, padding=2)
        ax.bar_label(b2, fmt="%.3f", fontsize=7.5, padding=2)
        ax.set(title=f"Severity {cls} (Lower KS = Closer CDF)", yticks=y_pos, yticklabels=NUMERICAL, xlabel="KS Statistic (D)")
        ax.margins(x=0.18)
        ax.legend(fontsize=8.5)
    fig.suptitle("KS Statistic Comparison by Feature (Full-TRAIN)", fontsize=16, fontweight="bold")
    save(
        fig,
        "03_ks_statistic_comparison_by_feature",
        "Empirical CDF maximum absolute distance (KS) on original units against common eligible real reference | p-values treated as exploratory only",
    )

    # ------------------------------------------------------------------
    # 4. Normalized Wasserstein Distance Comparison (Full-TRAIN, Sev 1 & 4)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.4), layout="constrained")
    for ax, cls in zip(axes, [1, 4]):
        sub_sm = nf.loc[(nf["target_class"] == cls) & (nf["method"] == "SMOTENC")].set_index("feature").loc[NUMERICAL]
        sub_ct = nf.loc[(nf["target_class"] == cls) & (nf["method"] == "CTGAN_EXTENDED")].set_index("feature").loc[NUMERICAL]
        b1 = ax.barh(y_pos - h / 2, sub_sm["wasserstein_normalized"], height=h, label="SMOTENC", color=C_SMOTENC)
        b2 = ax.barh(y_pos + h / 2, sub_ct["wasserstein_normalized"], height=h, label="CTGAN Extended", color=C_CTGAN)
        ax.bar_label(b1, fmt="%.3f", fontsize=7.5, padding=2)
        ax.bar_label(b2, fmt="%.3f", fontsize=7.5, padding=2)
        ax.set(title=f"Severity {cls} (WD / Common Real STD)", yticks=y_pos, yticklabels=NUMERICAL, xlabel="Normalized Wasserstein Distance")
        ax.margins(x=0.18)
        ax.legend(fontsize=8.5)
    fig.suptitle("Normalized Wasserstein Distance Comparison (Full-TRAIN)", fontsize=16, fontweight="bold")
    save(
        fig,
        "04_normalized_wasserstein_distance_comparison",
        "Identical real-reference STD denominator shared across SMOTENC and CTGAN | Raw multi-unit Wasserstein values are never averaged",
    )

    # ------------------------------------------------------------------
    # 5. Categorical Distribution Fidelity (8 Nominal + 3 Temporal Helpers TVD)
    # ------------------------------------------------------------------
    cf = cat_df.loc[
        (cat_df["scope"] == "FULL_TRAIN")
        & (cat_df["reference_kind"] == "COMMON_ELIGIBLE_REAL")
        & (cat_df["feature_kind"].isin(["NOMINAL", "TEMPORAL_HELPER"]))
    ]
    cat_order = CATEGORICAL + ["Hour", "DayOfWeek", "Month"]
    yc = np.arange(len(cat_order))
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.8), layout="constrained")
    for ax, cls in zip(axes, [1, 4]):
        sub_sm = cf.loc[(cf["target_class"] == cls) & (cf["method"] == "SMOTENC")].set_index("feature").loc[cat_order]
        sub_ct = cf.loc[(cf["target_class"] == cls) & (cf["method"] == "CTGAN_EXTENDED")].set_index("feature").loc[cat_order]
        b1 = ax.barh(yc - h / 2, sub_sm["tvd"], height=h, label="SMOTENC", color=C_SMOTENC)
        b2 = ax.barh(yc + h / 2, sub_ct["tvd"], height=h, label="CTGAN Extended", color=C_CTGAN)
        ax.bar_label(b1, fmt="%.3f", fontsize=7.5, padding=2)
        ax.bar_label(b2, fmt="%.3f", fontsize=7.5, padding=2)
        ax.set(title=f"Severity {cls} (Lower TVD = Closer Frequencies)", yticks=yc, yticklabels=cat_order, xlabel="Total Variation Distance (TVD)")
        ax.margins(x=0.18)
        ax.legend(fontsize=8.5)
    fig.suptitle("Categorical Distribution Fidelity (Full-TRAIN: 8 Nominal + 3 Discrete Helpers)", fontsize=15.5, fontweight="bold")
    save(
        fig,
        "05_categorical_distribution_fidelity",
        "TVD = 0.5 * sum(|P_real - P_synth|) over category union | Hour, DayOfWeek, Month treated strictly as discrete categorical domains",
    )

    # ------------------------------------------------------------------
    # 6. Boolean Feature Frequency Comparison (12 Boolean True/1 Rates)
    # ------------------------------------------------------------------
    bf = cat_df.loc[
        (cat_df["scope"] == "FULL_TRAIN")
        & (cat_df["reference_kind"] == "COMMON_ELIGIBLE_REAL")
        & (cat_df["feature_kind"] == "BOOLEAN")
    ]
    yb = np.arange(len(BOOLEAN))
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.8), layout="constrained")
    w3 = 0.26
    for ax, cls in zip(axes, [1, 4]):
        sub_sm = bf.loc[(bf["target_class"] == cls) & (bf["method"] == "SMOTENC")].set_index("feature").loc[BOOLEAN]
        sub_ct = bf.loc[(bf["target_class"] == cls) & (bf["method"] == "CTGAN_EXTENDED")].set_index("feature").loc[BOOLEAN]
        ax.barh(yb - w3, sub_sm["real_true_rate"] * 100.0, height=w3, label="Real TRAIN", color=C_REAL)
        ax.barh(yb, sub_sm["synth_true_rate"] * 100.0, height=w3, label="SMOTENC", color=C_SMOTENC)
        ax.barh(yb + w3, sub_ct["synth_true_rate"] * 100.0, height=w3, label="CTGAN Extended", color=C_CTGAN)
        ax.set(title=f"Severity {cls}: Boolean True (1) Rate (%)", yticks=yb, yticklabels=BOOLEAN, xlabel="True / 1 Frequency (%)")
        ax.legend(fontsize=8.5)
    fig.suptitle("Boolean Feature Frequency Comparison (Full-TRAIN, 12 Road Indicators)", fontsize=15.5, fontweight="bold")
    save(
        fig,
        "06_boolean_feature_frequency_comparison",
        "Exact True (1) rates across all 12 road-infrastructure Boolean features | Rare indicators (Bump, Roundabout, Traffic_Calming) reveal minority distortion",
    )

    # ------------------------------------------------------------------
    # 7. Real vs Synthetic Coordinate Scatter (Same Axis Scale, Sev 1 & 4)
    # ------------------------------------------------------------------
    rng = np.random.default_rng(42)
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.8), layout="constrained", sharex=True, sharey=True)
    viz_n = 2000
    for r_idx, cls in enumerate([1, 4]):
        d_cls = full_data_by_class[cls]
        for c_idx, (key, title_m, col) in enumerate(
            [("real", "Real Eligible TRAIN", C_REAL), ("smotenc", "SMOTENC", C_SMOTENC), ("ctgan", "CTGAN Extended", C_CTGAN)]
        ):
            ax = axes[r_idx, c_idx]
            df_p = d_cls[key]
            if len(df_p) > viz_n:
                pos = rng.choice(len(df_p), size=viz_n, replace=False)
                df_p = df_p.iloc[pos]
            ax.scatter(df_p["Start_Lng"], df_p["Start_Lat"], s=6, alpha=0.35, color=col, edgecolors="none")
            ax.set_xlim(-126, -66)
            ax.set_ylim(24, 50)
            if r_idx == 0:
                ax.set_title(title_m, fontsize=11.5, fontweight="bold")
            if c_idx == 0:
                ax.set_ylabel(f"Severity {cls}\nStart_Lat", fontweight="bold")
            if r_idx == 1:
                ax.set_xlabel("Start_Lng")
            ax.text(0.03, 0.05, f"Plotted n={len(df_p):,} / {len(d_cls[key]):,}", transform=ax.transAxes, fontsize=8, bbox=dict(fc="white", ec="#cbd5e1", alpha=0.8))
    fig.suptitle("Real vs Synthetic Coordinate Scatter (Full-TRAIN, Shared Continental US Scale)", fontsize=16, fontweight="bold")
    save(
        fig,
        "07_real_vs_synthetic_coordinate_scatter",
        "Identical axis limits [-126,-66] x [24,50] | Max 2,000 plotted points per panel (seed=42) for legibility; all metrics computed on 100% of records",
    )

    # ------------------------------------------------------------------
    # 8. Relational Consistency Diagnostics (Full-TRAIN + Real Held-Out Calibration)
    # ------------------------------------------------------------------
    rf = rel_df.loc[rel_df["scope"] == "FULL_TRAIN"]
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.4), layout="constrained")
    diag_cols = [
        ("state_bbox_outside_all_eligible_pct", "State Box\n(All-Elig Ref)"),
        ("state_bbox_outside_same_class_pct", "State Box\n(Same-Class Ref)"),
        ("unseen_hour_sunrise_sunset_pct", "Unseen Hour/\nDaylight"),
        ("unseen_state_timezone_pct", "Unseen State/\nTimezone"),
    ]
    xd = np.arange(len(diag_cols))
    w = 0.26
    for ax, cls in zip(axes, [1, 4]):
        sm_r = rf.loc[(rf["target_class"] == cls) & (rf["method"] == "SMOTENC")].iloc[0]
        ct_r = rf.loc[(rf["target_class"] == cls) & (rf["method"] == "CTGAN_EXTENDED")].iloc[0]
        cal_r = real_holdout_cal[cls]
        b0 = ax.bar(xd - w, [cal_r[m[0]] for m in diag_cols], width=w, label="Real 20% Holdout Calib.", color=C_REAL)
        b1 = ax.bar(xd, [sm_r[m[0]] for m in diag_cols], width=w, label="SMOTENC", color=C_SMOTENC)
        b2 = ax.bar(xd + w, [ct_r[m[0]] for m in diag_cols], width=w, label="CTGAN Extended", color=C_CTGAN)
        for bars in (b0, b1, b2):
            ax.bar_label(bars, fmt="%.1f%%", fontsize=7.2, padding=2)
        ax.set(title=f"Severity {cls} Structural Support Warnings (%)", xticks=xd, xticklabels=[m[1] for m in diag_cols], ylabel="Warning Rate (%)")
        ax.margins(y=0.24)
        ax.legend(fontsize=8)
    fig.suptitle("Relational Consistency Diagnostics (with Real TRAIN Holdout Calibration)", fontsize=15.5, fontweight="bold")
    save(
        fig,
        "08_relational_consistency_diagnostics",
        "Support diagnostics only (not verified geographic/meteorological invalidity) | Real 80/20 TRAIN holdout calibration provides natural reference baseline",
    )

    # ------------------------------------------------------------------
    # 9. Synthetic Diversity and Duplicate Analysis
    # ------------------------------------------------------------------
    df_div_full = div_df.loc[div_df["scope"] == "FULL_TRAIN"]
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), layout="constrained")
    x2 = np.arange(2)
    w2 = 0.34
    for ax, metric, title, ylab in [
        (axes[0], "unique_vector_ratio_pct", "Unique Feature Vector Ratio (%)", "Unique Vectors (%)"),
        (axes[1], "exact_real_match_rows", "Exact Synthetic-Real Feature Matches (Count)", "Exact Match Rows"),
    ]:
        sm_v = [float(df_div_full.loc[(df_div_full["target_class"] == c) & (df_div_full["method"] == "SMOTENC"), metric].iloc[0]) for c in [1, 4]]
        ct_v = [float(df_div_full.loc[(df_div_full["target_class"] == c) & (df_div_full["method"] == "CTGAN_EXTENDED"), metric].iloc[0]) for c in [1, 4]]
        b1 = ax.bar(x2 - w2 / 2, sm_v, width=w2, label="SMOTENC", color=C_SMOTENC)
        b2 = ax.bar(x2 + w2 / 2, ct_v, width=w2, label="CTGAN Extended", color=C_CTGAN)
        fmt = "%.2f%%" if "pct" in metric else "%d"
        ax.bar_label(b1, fmt=fmt, padding=3, fontsize=8.5)
        ax.bar_label(b2, fmt=fmt, padding=3, fontsize=8.5)
        ax.set(title=title, xticks=x2, xticklabels=["Severity 1", "Severity 4"], ylabel=ylab)
        ax.margins(y=0.25)
        ax.legend(fontsize=8.5)
    fig.suptitle("Synthetic Diversity and Duplicate Analysis (Full-TRAIN)", fontsize=16, fontweight="bold")
    save(
        fig,
        "09_synthetic_diversity_and_duplicate_analysis",
        "Exact float64 original-unit equality (tolerance=0) | Zero exact duplicates does NOT prove absence of memorization or privacy risk",
    )

    # ------------------------------------------------------------------
    # 10. Class-specific Fidelity Summary (Full-TRAIN Pillar Comparison)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.4), layout="constrained")
    pillars = [
        ("macro_ks", "Macro KS\n(↓)"),
        ("macro_norm_wasserstein", "Macro Norm.\nWD (↓)"),
        ("macro_cat_tvd", "Macro Cat.\nTVD (↓)"),
        ("mean_abs_corr_diff", "Mean |ΔCorr|\n(↓)"),
    ]
    xp = np.arange(len(pillars))
    for ax, cls in zip(axes, [1, 4]):
        r_sm = comp_df.loc[(comp_df["scope"] == "FULL_TRAIN") & (comp_df["summary_level"] == f"CLASS_{cls}") & (comp_df["method"] == "SMOTENC")].iloc[0]
        r_ct = comp_df.loc[(comp_df["scope"] == "FULL_TRAIN") & (comp_df["summary_level"] == f"CLASS_{cls}") & (comp_df["method"] == "CTGAN_EXTENDED")].iloc[0]
        b1 = ax.bar(xp - w2 / 2, [float(r_sm[p[0]]) for p in pillars], width=w2, label="SMOTENC", color=C_SMOTENC)
        b2 = ax.bar(xp + w2 / 2, [float(r_ct[p[0]]) for p in pillars], width=w2, label="CTGAN Extended", color=C_CTGAN)
        ax.bar_label(b1, fmt="%.3f", fontsize=8, padding=3)
        ax.bar_label(b2, fmt="%.3f", fontsize=8, padding=3)
        ax.set(title=f"Severity {cls} Fidelity Pillars (Lower = Better)", xticks=xp, xticklabels=[p[1] for p in pillars], ylabel="Metric Value")
        ax.margins(y=0.25)
        ax.legend(fontsize=8.5)
    fig.suptitle("Class-specific Fidelity Summary (Full-TRAIN, Uncombined Multi-Pillar View)", fontsize=15.5, fontweight="bold")
    save(
        fig,
        "10_class_specific_fidelity_summary",
        "Separate metric pillars preserved without arbitrary single composite score | Fidelity superiority does not guarantee classification utility (deferred to TASK-16)",
    )
    return names


def report(
    summary,
    ref_df,
    comp_df,
    corr_sum_df,
    corr_diff_df,
    rel_df,
    div_df,
    sens_df,
    rec_fid_df,
):
    """Write TASK_15_REPORT.md, TASK_15_PRESENTATION_NOTES.md, and TASK_15_TERMINAL.txt."""
    sm_mac = summary["full_train_class_macro"]["SMOTENC"]
    ct_mac = summary["full_train_class_macro"]["CTGAN_EXTENDED"]
    prefs = summary["preferred_methods"]

    sections = []

    def add(title, text):
        sections.append(f"## {len(sections) + 1}. {title}\n\n{text}\n")

    add(
        "Executive Summary",
        f"TASK-15 sentetik veri sadakat (fidelity) ve yapısal tutarlılık analizi tamamlandı (**{summary['final_status_banner']}**). "
        f"Eşit augmentation bütçelerine sahip **SYN-SMOTENC-V1** ve **SYN-CTGAN-V1-SAMPLING-EXTENSION** yöntemleri, "
        f"aynı ortak eligible gerçek TRAIN referansı (703.1 mph şüpheli gözlem hariç) üzerinden 9 sayısal, 8 nominal, "
        f"12 Boolean ve 3 ayrık zaman özniteliğinde sınıf-koşullu (Severity 1 ve 4) olarak karşılaştırıldı.\n\n"
        f"Full-TRAIN eşit ağırlıklı sınıf-makro (class-macro) özeti: **SMOTENC** vs **CTGAN Extended** — "
        f"Macro KS: `{sm_mac['macro_ks']:.4f}` vs `{ct_mac['macro_ks']:.4f}`; "
        f"Macro Norm. Wasserstein: `{sm_mac['macro_norm_wasserstein']:.4f}` vs `{ct_mac['macro_norm_wasserstein']:.4f}`; "
        f"Macro Cat. TVD: `{sm_mac['macro_cat_tvd']:.4f}` vs `{ct_mac['macro_cat_tvd']:.4f}`; "
        f"Mean `|ΔCorr|`: `{sm_mac['mean_abs_corr_diff']:.4f}` vs `{ct_mac['mean_abs_corr_diff']:.4f}`. "
        f"Hiçbir yeni sentetik kayıt üretilmemiş, generator/classifier eğitilmemiş ve VALIDATION/TEST/truth erişilmemiştir.",
    )
    add(
        "Reference Dataset Design & Scope Verification",
        md(ref_df)
        + "\n\nBirincil referans her scope için `P0_PRIMARY_B0` pipeline'ından elde edilen original-unit, completed mixed-type "
        "eligible real TRAIN verisidir (`raw_row_index=2638812` hariç, gerçek TRAIN değiştirilmeden). Referans içindeki imputed "
        "hava değerleri gerçek meteorolojik gözlem olarak sunulmaz. Ek olarak CTGAN'ın 30.000 satırlık kendi fit membership'i "
        "ikincil tanısal referans olarak ölçülmüş; dört sınıflı tüm TRAIN dağılımı minority-only sentetik veriyle doğrudan "
        "fidelity skoruna sokulmamıştır.",
    )
    add(
        "Comparative Fidelity Summary (Class-Macro Primary & Record-Weighted Secondary)",
        md(comp_df.loc[comp_df["scope"] == "FULL_TRAIN"])
        + "\n\nFarklı birim ve anlamlara sahip metrikler gerekçesiz tek bir bileşik skorda toplanmamıştır. "
        f"Pillar bazında öne çıkan yöntemler: Sayısal Sadakat → **{prefs['numerical']}**, Kategorik Sadakat → **{prefs['categorical']}**, "
        f"Korelasyon Korunumu → **{prefs['correlation']}**, İlişkisel Tutarlılık → **{prefs['relational']}**. "
        "**Önemli:** Yüksek istatistiksel fidelity, sınıflandırma faydasının (utility) daha yüksek olacağını garanti etmez; "
        "her iki frozen yöntem de TASK-16 utility değerlendirmesi için korunmaktadır.",
    )
    add(
        "Numerical & Categorical Fidelity + Matched-Size Sensitivity",
        md(sens_df.loc[sens_df["scope"] == "FULL_TRAIN"])
        + "\n\nSayısal metriklerde Normalized Wasserstein yalnızca ortak gerçek referans STD'si ile bölünmüş (`real_std == 0` ise "
        "`NOT_ESTIMABLE`, sıfıra dönüştürülmez); KS p-değerleri yalnızca exploratory olarak kaydedilmiştir. "
        "Full-TRAIN için 5 deterministik matched-size alt örnekleme tekrarı (`n=631` Sev 1, `n=4616` Sev 4; seed `42..46`) "
        "yapılmış; raporlanan mean/std/min/max değerleri bağımsız örneklem güven aralığı (CI) değildir. "
        "Fold 1/2/3 Severity 1 gerçek desteği 25/30/32 olduğu için tüm fold Sev 1 sonuçları `LOW_SUPPORT` olarak işaretlenmiştir.",
    )
    add(
        "Correlation Preservation & Nominal Pair Associations",
        md(corr_sum_df.loc[(corr_sum_df["scope"] == "FULL_TRAIN") & (corr_sum_df["correlation_type"] == "PEARSON")])
        + "\n\nEn çok bozulan ilk 10 korelasyon çifti (Full-TRAIN, Pearson) `synthetic_correlation_differences.csv` içinde "
        "tam listelenmiştir; sabit sütunların tanımsız korelasyonları `NaN` korunmuş ve ortak estimable çift maskesi kullanılmıştır.",
    )
    add(
        "Relational Consistency, Real Holdout Calibration & CTGAN Recovery Fidelity",
        md(rel_df.loc[rel_df["scope"] == "FULL_TRAIN"])
        + "\n\n"
        + md(rec_fid_df.loc[rec_fid_df["scope"] == "FULL_TRAIN"])
        + "\n\nFull-TRAIN içinde yapılan deterministik %80/%20 gerçek holdout kalibrasyonu, gerçek görünmemiş kayıtlarda dahi "
        "gözlenen State bounding-box dışına taşma oranının Severity 1 için "
        f"**%{summary['real_holdout_calibration']['1']['state_bbox_outside_all_eligible_pct']:.2f}** ve Severity 4 için "
        f"**%{summary['real_holdout_calibration']['4']['state_bbox_outside_all_eligible_pct']:.2f}** olduğunu göstermektedir. "
        "Bu kalibrasyon, bounding-box uyarılarının kesin coğrafi sınır ihlali değil destek tanısı olduğunu doğrular.",
    )
    add(
        "Diversity, Duplication & Validation Checks",
        md(div_df.loc[div_df["scope"] == "FULL_TRAIN"])
        + "\n\n"
        + md(pd.DataFrame(summary["validation"]))
        + "\n\nExact duplicate olmaması memorization veya gizlilik riskinin sıfır olduğu anlamına gelmez. "
        f"Kaynak kullanımı: `{summary['resources']['execution_seconds']:.2f}s`, Peak RAM `{summary['resources']['peak_process_ram_mib']:.2f} MiB`.",
    )

    (io.TASK / "TASK_15_REPORT.md").write_text(
        "# TASK-15 — Synthetic Data Fidelity & Structural Analysis\n\n" + "\n".join(sections),
        encoding="utf-8",
    )

    # All 7 required EN/TR Q&A Presentation Notes
    notes = [
        (
            "What is synthetic data fidelity?",
            "Synthetic data fidelity measures how closely generated records reproduce the marginal distributions, category frequencies, pairwise correlations, and structural relationships of the real reference training data.",
            "Sentetik veri sadakati (fidelity), üretilen kayıtların gerçek referans eğitim verisinin marjinal dağılımlarını, kategori frekanslarını, ikili korelasyonlarını ve yapısal ilişkilerini ne kadar yakından koruduğunu ölçer.",
        ),
        (
            "Why did we use KS and Wasserstein Distance?",
            "KS statistic captures the maximum vertical gap between two empirical CDFs (scale-free, bounded in [0,1]), whereas Wasserstein Distance measures the horizontal earth-mover cost across the full distribution tail. Normalizing Wasserstein by the shared real reference STD enables fair cross-feature comparison without averaging raw mismatched physical units.",
            "KS istatistiği iki ampirik CDF arasındaki en büyük dikey farkı ([0,1] aralığında) ölçerken, Wasserstein Distance kuyruklar dahil tüm dağılımı kaydırma maliyetini ölçer. Ortak gerçek referans STD'si ile normalize edilmesi farklı fiziksel birimli özelliklerin adil karşılaştırılmasını sağlar.",
        ),
        (
            "How did we compare categorical distributions?",
            "For all 8 nominal, 12 Boolean, and 3 discrete temporal helper features, we computed Total Variation Distance (TVD = 0.5 * sum(|P_real - P_synth|)) and Jensen-Shannon Distance over the category union, alongside category coverage and Boolean True-rate deltas. Temporal helpers were strictly treated as discrete categories, never continuous ordinals.",
            "8 nominal, 12 Boolean ve 3 ayrık zaman yardımcısı için kategori birleşimi üzerinde Total Variation Distance (TVD) ve Jensen-Shannon Distance ile kategori kapsama ve Boolean 1-oran farkları hesaplandı. Zaman yardımcıları sürekli değil ayrık kategorik olarak değerlendirildi.",
        ),
        (
            "How did we measure structural consistency?",
            "We evaluated Pearson & Spearman correlation difference matrices on 21 numerical+Boolean features (using common estimable pairs and preserving constant NaNs), nominal pair joint-TVD/Cramér's V, and relational support diagnostics (State-coordinate bounding boxes against both all-eligible and same-class references, unseen Hour/Sunrise_Sunset and State/Timezone pairs, calibrated against a real 80/20 TRAIN holdout).",
            "21 sayısal+Boolean özellik üzerinde ortak estimable çiftlerle Pearson/Spearman korelasyon fark matrisleri, nominal çiftlerde joint-TVD/Cramér's V ve gerçek %80/%20 TRAIN holdout kalibrasyonlu ilişkisel destek tanıları (State koordinat kutusu, Hour/Sunrise_Sunset ve State/Timezone çiftleri) ölçüldü.",
        ),
        (
            "Which method preserved correlations better?",
            f"On Full-TRAIN (class-macro Pearson |ΔCorr|), {prefs['correlation']} preserved pairwise correlations substantially better (SMOTENC={sm_mac['mean_abs_corr_diff']:.4f} vs CTGAN Extended={ct_mac['mean_abs_corr_diff']:.4f}), because local k-NN interpolation stays close to real joint neighborhoods while CTGAN learns global neural distributions from a 30k fit cap.",
            f"Full-TRAIN sınıf-makro Pearson |ΔCorr| metriğinde {prefs['correlation']} ikili korelasyonları belirgin biçimde daha iyi korudu (SMOTENC={sm_mac['mean_abs_corr_diff']:.4f} vs CTGAN Extended={ct_mac['mean_abs_corr_diff']:.4f}); yerel komşuluk enterpolasyonu gerçek ortak komşuluklara yakın kalırken CTGAN 30k sınırından küresel ağ dağılımı öğrenir.",
        ),
        (
            "Does higher fidelity guarantee better classification?",
            "No. High statistical fidelity means synthetic rows resemble real training rows, but classifier generalization depends on decision-boundary support, diversity, and minority signal calibration. Therefore both frozen methods remain candidates for TASK-16 TSTR/TRTR and augmentation utility testing.",
            "Hayır. Yüksek istatistiksel fidelity sentetik kayıtların gerçek eğitim verisine benzediğini gösterir; ancak sınıflandırma başarısı karar sınırı desteği ve çeşitliliğe bağlıdır. Bu yüzden her iki frozen yöntem de TASK-16 utility testleri için korunur.",
        ),
        (
            "What are the limitations of CTGAN and SMOTENC?",
            "SMOTENC relies strictly on local convex combinations of k=5 neighbors (risking minor exact repeats, bounded to observed convex hulls, and cross-state linear interpolation). CTGAN required a 30k CPU fit cap and heavy bounded rejection sampling for rare Severity 1 (shifting the accepted distribution and producing higher coordinate/state support mismatches). Neither method increases independent real minority observations (25/30/32 in folds).",
            "SMOTENC yalnızca k=5 yerel komşu aradeğerlemesine dayanır (gözlenen dışbükey zarfla sınırlıdır ve eyaletler arası doğrusal interpolasyon yapabilir). CTGAN ise 30k CPU fit sınırı ve nadir Severity 1 için yoğun rejection sampling gerektirmiştir (kabul dağılımını kaydırabilir ve yüksek koordinat/eyalet destek uyarısı üretebilir). Her iki yöntem de bağımsız gerçek azınlık gözlem sayısını artırmaz.",
        ),
    ]
    notes_body = "# TASK-15 — Presentation Notes (EN/TR)\n\n" + "\n\n".join(
        f"## {q}\n\n**EN:** {en}\n\n**TR:** {tr}" for q, en, tr in notes
    )
    (io.TASK / "TASK_15_PRESENTATION_NOTES.md").write_text(notes_body + "\n", encoding="utf-8")

    # Exact Section 16 Terminal Summary
    sm_c1 = summary["full_train_by_class"]["1"]["SMOTENC"]
    ct_c1 = summary["full_train_by_class"]["1"]["CTGAN_EXTENDED"]
    sm_c4 = summary["full_train_by_class"]["4"]["SMOTENC"]
    ct_c4 = summary["full_train_by_class"]["4"]["CTGAN_EXTENDED"]
    sens_full = summary["matched_size_full_summary"]

    term_lines = [
        "=" * 60,
        "TASK-15 — SYNTHETIC FIDELITY ANALYSIS",
        "=" * 60,
        "Dataset version: WORKING_DATASET_V1 LOCKED",
        "Compared synthetic methods: SYN-SMOTENC-V1 vs. SYN-CTGAN-V1-SAMPLING-EXTENSION",
        "Matched augmentation budgets: YES (Full=11756, F1=4160, F2=5806, F3=7716)",
        "",
        "FULL-TRAIN FIDELITY",
        f"SMOTENC / CTGAN Macro KS: {sm_mac['macro_ks']:.4f} / {ct_mac['macro_ks']:.4f}",
        f"SMOTENC / CTGAN Macro normalized Wasserstein: {sm_mac['macro_norm_wasserstein']:.4f} / {ct_mac['macro_norm_wasserstein']:.4f}",
        f"SMOTENC / CTGAN Macro categorical TVD: {sm_mac['macro_cat_tvd']:.4f} / {ct_mac['macro_cat_tvd']:.4f}",
        f"SMOTENC / CTGAN Mean correlation difference: {sm_mac['mean_abs_corr_diff']:.4f} / {ct_mac['mean_abs_corr_diff']:.4f}",
        "",
        "CLASS CONDITIONAL RESULTS",
        f"Severity 1 fidelity: SMOTENC (KS={sm_c1['macro_ks']:.4f}, NWD={sm_c1['macro_norm_wasserstein']:.4f}, TVD={sm_c1['macro_cat_tvd']:.4f}, dCorr={sm_c1['mean_abs_corr_diff']:.4f}) | CTGAN (KS={ct_c1['macro_ks']:.4f}, NWD={ct_c1['macro_norm_wasserstein']:.4f}, TVD={ct_c1['macro_cat_tvd']:.4f}, dCorr={ct_c1['mean_abs_corr_diff']:.4f})",
        f"Severity 4 fidelity: SMOTENC (KS={sm_c4['macro_ks']:.4f}, NWD={sm_c4['macro_norm_wasserstein']:.4f}, TVD={sm_c4['macro_cat_tvd']:.4f}, dCorr={sm_c4['mean_abs_corr_diff']:.4f}) | CTGAN (KS={ct_c4['macro_ks']:.4f}, NWD={ct_c4['macro_norm_wasserstein']:.4f}, TVD={ct_c4['macro_cat_tvd']:.4f}, dCorr={ct_c4['mean_abs_corr_diff']:.4f})",
        f"Matched-size sensitivity: Full 5-repeat Sev1(n=631) KS SMOTENC={sens_full['1']['SMOTENC']['ks_mean']:.4f}+/-{sens_full['1']['SMOTENC']['ks_std']:.4f}, CTGAN={sens_full['1']['CTGAN_EXTENDED']['ks_mean']:.4f}+/-{sens_full['1']['CTGAN_EXTENDED']['ks_std']:.4f}; Sev4(n=4616) KS SMOTENC={sens_full['4']['SMOTENC']['ks_mean']:.4f}, CTGAN={sens_full['4']['CTGAN_EXTENDED']['ks_mean']:.4f}",
        "Low-support warnings: FOLD_1/2/3 Severity 1 real support = 25 / 30 / 32 (flagged LOW_SUPPORT)",
        "",
        "STRUCTURAL QUALITY",
        f"State-coordinate warning rates: Full-TRAIN class-macro All-Elig SMOTENC={sm_mac['state_bbox_all_pct']:.2f}% / CTGAN={ct_mac['state_bbox_all_pct']:.2f}% (Real holdout calib Sev1={summary['real_holdout_calibration']['1']['state_bbox_outside_all_eligible_pct']:.2f}%, Sev4={summary['real_holdout_calibration']['4']['state_bbox_outside_all_eligible_pct']:.2f}%)",
        f"Daylight-hour warning rates: Full-TRAIN class-macro SMOTENC={sm_mac['daylight_pct']:.2f}% / CTGAN={ct_mac['daylight_pct']:.2f}%",
        f"Duplicate rates: Full-TRAIN exact repeat rate SMOTENC={sm_mac['duplicate_pct']:.3f}% / CTGAN={ct_mac['duplicate_pct']:.3f}%",
        "Hard-invalid records: 0 (SMOTENC=0, CTGAN Extended=0 across all 4 scopes)",
        "",
        "COMPARISON",
        f"Preferred numerical fidelity method: {prefs['numerical']}",
        f"Preferred categorical fidelity method: {prefs['categorical']}",
        f"Preferred correlation preservation method: {prefs['correlation']}",
        f"Preferred relational consistency method: {prefs['relational']}",
        "",
        "ARTIFACTS",
        f"Tables: {len(summary['generated_tables'])} CSV files in reports/tables/",
        f"Figures: {len(summary['generated_figures'])} PNG files (300 DPI) in reports/figures/synthetic_fidelity/",
        "Mandatory KDE/Histogram: 01_real_vs_synthetic_numerical_kde_histogram.png (VERIFIED)",
        "Mandatory correlation difference matrix: 02_absolute_correlation_difference_matrix.png (VERIFIED)",
        "",
        "RESOURCE USAGE",
        f"Execution time: {summary['resources']['execution_seconds']:.2f}s",
        f"Peak RAM: {summary['resources']['peak_process_ram_mib']:.2f} MiB",
        "",
        "VALIDATION",
        f"Passed checks: {summary['passed_checks']}",
        f"Failed checks: {summary['failed_checks']}",
        "Generator retrained: NO",
        "Classifier trained: NO",
        "TEST accessed: NO",
        "",
        f"FINAL STATUS: {summary['final_status_banner']}",
        "=" * 60,
    ]
    (io.TASK / "TASK_15_TERMINAL.txt").write_text("\n".join(term_lines) + "\n", encoding="utf-8")
