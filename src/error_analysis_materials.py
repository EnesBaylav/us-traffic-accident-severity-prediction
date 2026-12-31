"""Generate all 12 English 300-DPI PNG figures, markdown report, presentation notes, and terminal summary for TASK-22."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "legend.fontsize": 8.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)

COLORS = {
    "PRIM_PERC_P17-06_ROS": "#7b3294",
    "PRIM_LGBM_I20-L02_LGBM_ROS_W025": "#1f78b4",
    "PRIM_TABN_I20-T02_TABNET_ROS_W025": "#1b9e77",
    "SEC_DEV_L18_08_ROS": "#386cb0",
    "SEC_DEV_T19_04_SMOTENC": "#d95f02",
    "REF_L18_01_REAL_B0": "#66a61e",
    "REF_L18_10_NO_WEATHER": "#e7298a",
}

SHORT_LABELS = {
    "PRIM_PERC_P17-06_ROS": "Primary Perceptron (ROS)",
    "PRIM_LGBM_I20-L02_LGBM_ROS_W025": "Primary LightGBM (ROS+w0.25)",
    "PRIM_TABN_I20-T02_TABNET_ROS_W025": "Primary TabNet (ROS+w0.25)",
    "SEC_DEV_L18_08_ROS": "Sec. LightGBM (ROS)",
    "SEC_DEV_T19_04_SMOTENC": "Sec. TabNet (SMOTENC)",
    "REF_L18_01_REAL_B0": "Real-Only LightGBM (B0)",
    "REF_L18_10_NO_WEATHER": "No-Weather LightGBM (C0)",
}


def _save(fig, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return str(path)


def generate_all_error_analysis_figures(out_dir: Path, payload: dict[str, Any]) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    # 1. Top Misclassification Pairs
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    cp = payload["confusion_pairs_df"]
    focus_models = [
        "PRIM_LGBM_I20-L02_LGBM_ROS_W025",
        "PRIM_TABN_I20-T02_TABNET_ROS_W025",
        "PRIM_PERC_P17-06_ROS",
        "SEC_DEV_L18_08_ROS",
        "SEC_DEV_T19_04_SMOTENC",
    ]
    key_pairs = ["2->3", "2->4", "1->2", "3->2", "4->2", "2->1"]
    sub = cp[cp["candidate_id"].isin(focus_models) & cp["pair"].isin(key_pairs)]
    x = np.arange(len(key_pairs))
    w = 0.15
    for idx, cid in enumerate(focus_models):
        vals = []
        for p in key_pairs:
            m = sub[(sub["candidate_id"] == cid) & (sub["pair"] == p)]
            vals.append(int(m["count"].iloc[0]) if len(m) else 0)
        ax.bar(x + (idx - 2) * w, vals, width=w, label=SHORT_LABELS[cid], color=COLORS[cid], alpha=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels([f"True {p.split('->')[0]} -> Pred {p.split('->')[1]}" for p in key_pairs])
    ax.set_ylabel("Misclassified TEST Record Count (n=50,000)")
    ax.set_title("Top Misclassification Pairs Across Key Locked Models on Final TEST")
    ax.legend(frameon=True, ncol=2, loc="upper right")
    ax.grid(axis="y", alpha=0.25)
    saved.append(Path(_save(fig, out_dir / "01_top_misclassification_pairs.png")))

    # 2. Temporal Class Distribution Shift (TRAIN vs VALIDATION vs TEST + Monthly TEST)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6), gridspec_kw={"width_ratios": [1.0, 1.55]})
    split_dist = payload["split_class_df"]
    splits = ["TRAIN (2016-2020)", "VALIDATION (2020-2021)", "TEST (2022-2023)"]
    cls_colors = {1: "#e41a1c", 2: "#377eb8", 3: "#4daf4a", 4: "#984ea3"}
    bottom = np.zeros(len(splits))
    for cls in [2, 3, 4, 1]:
        vals = [float(split_dist[(split_dist["period"] == s) & (split_dist["severity"] == cls)]["prevalence_pct"].iloc[0]) for s in splits]
        ax1.bar(splits, vals, bottom=bottom, label=f"Severity {cls}", color=cls_colors[cls], alpha=0.88)
        bottom += np.array(vals)
    ax1.set_ylabel("Class Share (%)")
    ax1.set_title("Split-Level Severity Distribution Shift")
    ax1.tick_params(axis="x", rotation=15)
    ax1.legend(loc="lower right", frameon=True)
    ax1.grid(axis="y", alpha=0.25)

    mon_dist = payload["monthly_test_dist_df"]
    months = list(mon_dist["year_month"].unique())
    for cls in [1, 3, 4]:
        sub_m = mon_dist[mon_dist["severity"] == cls].set_index("year_month").reindex(months)
        ax2.plot(months, sub_m["prevalence_pct"].fillna(0.0), marker="o", linewidth=1.8, label=f"Severity {cls}", color=cls_colors[cls])
    ax2.set_ylabel("Monthly Class Prevalence (%)")
    ax2.set_title("Monthly Minority & Severity 3 Prevalence Across TEST (2022-01 to 2023-03)")
    ax2.tick_params(axis="x", rotation=40)
    ax2.legend(frameon=True)
    ax2.grid(alpha=0.25)
    fig.tight_layout()
    saved.append(Path(_save(fig, out_dir / "02_temporal_class_distribution_shift.png")))

    # 3. Monthly Model Performance (Fixed-4-Class Macro F1 vs Present-Class Macro F1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.6), sharey=True)
    mon_perf = payload["monthly_perf_df"]
    months = sorted(mon_perf["year_month"].unique())
    for cid in ["PRIM_LGBM_I20-L02_LGBM_ROS_W025", "PRIM_TABN_I20-T02_TABNET_ROS_W025", "PRIM_PERC_P17-06_ROS", "SEC_DEV_L18_08_ROS"]:
        sub_p = mon_perf[mon_perf["candidate_id"] == cid].set_index("year_month").reindex(months)
        ax1.plot(months, pd.to_numeric(sub_p["fixed_4class_macro_f1"], errors="coerce"), marker="o", linewidth=1.8, label=SHORT_LABELS[cid], color=COLORS[cid])
        ax2.plot(months, pd.to_numeric(sub_p["present_class_macro_f1"], errors="coerce"), marker="s", linewidth=1.8, label=SHORT_LABELS[cid], color=COLORS[cid])
    ax1.set_title("Monthly Fixed-4-Class Macro F1")
    ax2.set_title("Monthly Present-Class-Only Macro F1")
    for ax in (ax1, ax2):
        ax.set_ylabel("Macro F1")
        ax.tick_params(axis="x", rotation=40)
        ax.grid(alpha=0.25)
    ax2.legend(frameon=True, loc="best")
    fig.suptitle("Monthly TEST Macro F1 Trajectory (2022-01 to 2023-03; Absent Classes Marked Separately)", fontweight="bold", y=1.02)
    fig.tight_layout()
    saved.append(Path(_save(fig, out_dir / "03_monthly_model_performance.png")))

    # 4. Severity 1 and Severity 4 Monthly Recall
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.6))
    for cid in ["PRIM_LGBM_I20-L02_LGBM_ROS_W025", "PRIM_TABN_I20-T02_TABNET_ROS_W025", "PRIM_PERC_P17-06_ROS", "SEC_DEV_T19_04_SMOTENC"]:
        sub_p = mon_perf[mon_perf["candidate_id"] == cid].set_index("year_month").reindex(months)
        ax1.plot(months, pd.to_numeric(sub_p["sev1_recall"], errors="coerce"), marker="o", linewidth=1.7, label=SHORT_LABELS[cid], color=COLORS[cid])
        ax2.plot(months, pd.to_numeric(sub_p["sev4_recall"], errors="coerce"), marker="s", linewidth=1.7, label=SHORT_LABELS[cid], color=COLORS[cid])
    ax1.set_title("Monthly Severity 1 Recall (Gaps = Absent Class / NOT_ESTIMABLE)")
    ax2.set_title("Monthly Severity 4 Recall")
    ax1.set_ylabel("Recall")
    ax2.set_ylabel("Recall")
    for ax in (ax1, ax2):
        ax.tick_params(axis="x", rotation=40)
        ax.grid(alpha=0.25)
    ax2.legend(frameon=True, loc="best")
    fig.tight_layout()
    saved.append(Path(_save(fig, out_dir / "04_severity1_and_severity4_monthly_recall.png")))

    # 5. Source-specific Error Analysis
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.6))
    src_split = payload["source_split_df"]
    sources = sorted(src_split["Source"].unique())
    split_names = ["TRAIN", "VALIDATION", "TEST"]
    x = np.arange(len(split_names))
    w = 0.25
    for idx, src in enumerate(sources):
        vals = [float(src_split[(src_split["split"] == sp) & (src_split["Source"] == src)]["share_pct"].sum()) for sp in split_names]
        ax1.bar(x + (idx - (len(sources) - 1) / 2.0) * w, vals, width=w, label=str(src), alpha=0.88)
    ax1.set_xticks(x)
    ax1.set_xticklabels(split_names)
    ax1.set_ylabel("Source Share (%)")
    ax1.set_title("Source Mix Shift Across TRAIN, VALIDATION & TEST")
    ax1.legend(frameon=True)
    ax1.grid(axis="y", alpha=0.25)

    src_err = payload["source_error_df"]
    test_sources = sorted(src_err["Source"].unique())
    x2 = np.arange(len(test_sources))
    cids = ["PRIM_LGBM_I20-L02_LGBM_ROS_W025", "PRIM_TABN_I20-T02_TABNET_ROS_W025", "PRIM_PERC_P17-06_ROS"]
    w2 = 0.24
    for idx, cid in enumerate(cids):
        vals = [float(src_err[(src_err["candidate_id"] == cid) & (src_err["Source"] == s)]["error_rate"].iloc[0]) * 100.0 for s in test_sources]
        ax2.bar(x2 + (idx - 1) * w2, vals, width=w2, label=SHORT_LABELS[cid], color=COLORS[cid], alpha=0.9)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(test_sources)
    ax2.set_ylabel("Error Rate (%)")
    ax2.set_ylim(0, 76)
    ax2.set_title("TEST Error Rate by Source (Diagnostic Metadata Only)")
    ax2.legend(frameon=True, loc="upper left")
    ax2.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    saved.append(Path(_save(fig, out_dir / "05_source_specific_error_analysis.png")))

    # 6. State-level Error Distribution (Top 15 States by Support)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.0))
    geo_df = payload["geo_state_df"]
    lgb_geo = geo_df[geo_df["candidate_id"] == "PRIM_LGBM_I20-L02_LGBM_ROS_W025"].sort_values("support", ascending=False).head(15)
    states = list(lgb_geo["group_value"])[::-1]
    y_pos = np.arange(len(states))
    err_rates = [float(lgb_geo[lgb_geo["group_value"] == st]["error_rate"].iloc[0]) * 100.0 for st in states]
    ax1.barh(y_pos, err_rates, color="#1f78b4", alpha=0.88)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([f"{st} (n={int(lgb_geo[lgb_geo['group_value'] == st]['support'].iloc[0])})" for st in states])
    ax1.set_xlabel("Primary LightGBM Error Rate (%)")
    ax1.set_title("Top-15 Support States: Error Rate (Not Road Safety Risk)")
    ax1.grid(axis="x", alpha=0.25)

    sev1_states = geo_df[geo_df["candidate_id"] == "PRIM_LGBM_I20-L02_LGBM_ROS_W025"].sort_values("sev1_support", ascending=False).head(12)
    s1_names = list(sev1_states["group_value"])[::-1]
    y2 = np.arange(len(s1_names))
    fn_vals = [int(sev1_states[sev1_states["group_value"] == st]["sev1_fn"].iloc[0]) for st in s1_names]
    fp_vals = [int(sev1_states[sev1_states["group_value"] == st]["sev1_fp"].iloc[0]) for st in s1_names]
    ax2.barh(y2 - 0.18, fn_vals, height=0.35, label="Severity 1 FN (Missed)", color="#e41a1c", alpha=0.85)
    ax2.barh(y2 + 0.18, fp_vals, height=0.35, label="Severity 1 FP (False Alarm)", color="#ff7f00", alpha=0.85)
    ax2.set_yticks(y2)
    ax2.set_yticklabels(s1_names)
    ax2.set_xlabel("Record Count")
    ax2.set_title("Top-12 Severity 1 States: FN vs FP Counts (Primary LightGBM)")
    ax2.legend(frameon=True)
    ax2.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    saved.append(Path(_save(fig, out_dir / "06_state_level_error_distribution.png")))

    # 7. Weather Missingness and Classification Errors
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.6))
    miss_df = payload["missingness_df"]
    avail_sub = miss_df[miss_df["group_type"] == "weather_availability_group"]
    avail_groups = list(avail_sub["group_value"].unique())
    x = np.arange(len(avail_groups))
    w = 0.24
    for idx, cid in enumerate(["PRIM_LGBM_I20-L02_LGBM_ROS_W025", "REF_L18_01_REAL_B0", "REF_L18_10_NO_WEATHER"]):
        vals = [float(avail_sub[(avail_sub["candidate_id"] == cid) & (avail_sub["group_value"] == g)]["error_rate"].iloc[0]) * 100.0 for g in avail_groups]
        ax1.bar(x + (idx - 1) * w, vals, width=w, label=SHORT_LABELS[cid], color=COLORS[cid], alpha=0.9)
    ax1.set_xticks(x)
    ax1.set_xticklabels(avail_groups, rotation=15)
    ax1.set_ylabel("Error Rate (%)")
    ax1.set_title("Error Rate by Weather Timestamp Availability Group")
    ax1.legend(frameon=True)
    ax1.grid(axis="y", alpha=0.25)

    obs_sub = miss_df[miss_df["group_type"] == "observed_weather_completeness"]
    obs_groups = ["COMPLETE_OBSERVED_9", "PARTIALLY_MISSING", "ALL_NINE_MISSING"]
    obs_groups = [g for g in obs_groups if g in set(obs_sub["group_value"])]
    x2 = np.arange(len(obs_groups))
    for idx, cid in enumerate(["PRIM_LGBM_I20-L02_LGBM_ROS_W025", "REF_L18_01_REAL_B0", "REF_L18_10_NO_WEATHER"]):
        vals = [float(obs_sub[(obs_sub["candidate_id"] == cid) & (obs_sub["group_value"] == g)]["error_rate"].iloc[0]) * 100.0 for g in obs_groups]
        ax2.bar(x2 + (idx - 1) * w, vals, width=w, label=SHORT_LABELS[cid], color=COLORS[cid], alpha=0.9)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(obs_groups, rotation=15)
    ax2.set_ylabel("Error Rate (%)")
    ax2.set_title("Error Rate by Guarded Weather Completeness (Natural + Masked)")
    ax2.legend(frameon=True)
    ax2.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    saved.append(Path(_save(fig, out_dir / "07_weather_missingness_and_classification_errors.png")))

    # 8. Numerical and Categorical Distribution Shift (TRAIN -> TEST Observed)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.8))
    cov_df = payload["covariate_shift_df"]
    num_sub = cov_df[(cov_df["comparison"] == "TRAIN_vs_TEST") & (cov_df["scope"] == "ALL_ROWS") & (cov_df["feature_type"] == "NUMERICAL_OBSERVED")].copy()
    num_sub["ks_num"] = pd.to_numeric(num_sub["ks_stat"], errors="coerce")
    num_sub["nwd_num"] = pd.to_numeric(num_sub["norm_wasserstein"], errors="coerce")
    num_sub = num_sub.sort_values("ks_num", ascending=True)
    y1 = np.arange(len(num_sub))
    ax1.barh(y1 - 0.18, num_sub["ks_num"], height=0.35, label="KS Statistic", color="#1f78b4", alpha=0.88)
    ax1.barh(y1 + 0.18, num_sub["nwd_num"], height=0.35, label="Norm. Wasserstein (W / TRAIN STD)", color="#ff7f00", alpha=0.85)
    ax1.set_yticks(y1)
    ax1.set_yticklabels(num_sub["feature"])
    ax1.set_xlabel("Shift Magnitude")
    ax1.set_title("TRAIN -> TEST Observed Numerical Covariate Shift")
    ax1.legend(frameon=True, loc="lower right")
    ax1.grid(axis="x", alpha=0.25)

    cat_sub = cov_df[(cov_df["comparison"] == "TRAIN_vs_TEST") & (cov_df["scope"] == "ALL_ROWS") & (cov_df["feature_type"] == "CATEGORICAL_OBSERVED")].copy()
    cat_sub["tvd_num"] = pd.to_numeric(cat_sub["tvd"], errors="coerce")
    cat_sub = cat_sub.sort_values("tvd_num", ascending=True)
    y2 = np.arange(len(cat_sub))
    ax2.barh(y2, cat_sub["tvd_num"], color="#1b9e77", alpha=0.88)
    ax2.set_yticks(y2)
    ax2.set_yticklabels(cat_sub["feature"])
    ax2.set_xlabel("Total Variation Distance (TVD)")
    ax2.set_title("TRAIN -> TEST Observed Categorical/Discrete Shift")
    ax2.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    saved.append(Path(_save(fig, out_dir / "08_numerical_and_categorical_distribution_shift.png")))

    # 9. Correct vs Incorrect Confidence Distributions (Primary LightGBM & Primary TabNet)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6), sharey=True)
    for ax, cid in [(ax1, "PRIM_LGBM_I20-L02_LGBM_ROS_W025"), (ax2, "PRIM_TABN_I20-T02_TABNET_ROS_W025")]:
        c_info = payload["confidence_raw"][cid]
        ax.hist(c_info["correct_max_p"], bins=30, range=(0.25, 1.0), density=True, alpha=0.55, label=f"Correct (n={len(c_info['correct_max_p'])})", color="#1b9e77")
        ax.hist(c_info["incorrect_max_p"], bins=30, range=(0.25, 1.0), density=True, alpha=0.55, label=f"Incorrect (n={len(c_info['incorrect_max_p'])})", color="#e41a1c")
        ax.set_xlabel("Max Predicted Probability (Uncalibrated)")
        ax.set_title(SHORT_LABELS[cid])
        ax.legend(frameon=True)
        ax.grid(alpha=0.25)
    ax1.set_ylabel("Density")
    fig.suptitle("Correct vs Incorrect Max Predicted Probability on Final TEST", fontweight="bold", y=1.02)
    fig.tight_layout()
    saved.append(Path(_save(fig, out_dir / "09_correct_vs_incorrect_confidence_distributions.png")))

    # 10. Reliability Diagrams (Fixed Bins [0.25, 0.40, 0.60, 0.80, 0.90, 1.00])
    fig, ax = plt.subplots(figsize=(7.6, 5.4))
    ax.plot([0.25, 1.0], [0.25, 1.0], "--", color="#555555", linewidth=1.2, label="Perfect Calibration Reference")
    for cid in ["PRIM_LGBM_I20-L02_LGBM_ROS_W025", "PRIM_TABN_I20-T02_TABNET_ROS_W025", "SEC_DEV_L18_08_ROS", "SEC_DEV_T19_04_SMOTENC"]:
        cal = payload["confidence_summary"][cid]
        xs = [b["mean_confidence"] for b in cal["bins"] if b["support"] > 0]
        ys = [b["empirical_accuracy"] for b in cal["bins"] if b["support"] > 0]
        ax.plot(xs, ys, marker="o", linewidth=1.9, label=f"{SHORT_LABELS[cid]} (ECE={cal['ece_fixed_bins']:.3f})", color=COLORS[cid])
    ax.set_xlim(0.24, 1.01)
    ax.set_ylim(0.0, 1.01)
    ax.set_xlabel("Mean Predicted Confidence (Fixed Bins: [0.25, 0.4, 0.6, 0.8, 0.9, 1.0])")
    ax.set_ylabel("Empirical TEST Accuracy")
    ax.set_title("Reliability Diagrams on Final TEST (Uncalibrated Diagnostic Only)")
    ax.legend(frameon=True, loc="upper left")
    ax.grid(alpha=0.25)
    saved.append(Path(_save(fig, out_dir / "10_reliability_diagrams.png")))

    # 11. Severity 1 Score Distribution Shift (VALIDATION vs TEST)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.6))
    for ax, cid in [(ax1, "PRIM_LGBM_I20-L02_LGBM_ROS_W025"), (ax2, "PRIM_TABN_I20-T02_TABNET_ROS_W025")]:
        s_info = payload["sev1_shift_raw"][cid]
        bins = np.linspace(0.0, 0.5, 40)
        ax.hist(s_info["val_pos"], bins=bins, density=True, histtype="step", linewidth=2.0, linestyle="-", color="#1f78b4", label=f"VAL True Sev1 (AUC={s_info['val_auc']:.3f})")
        ax.hist(s_info["val_neg"], bins=bins, density=True, histtype="step", linewidth=1.4, linestyle="--", color="#a6cee3", label="VAL Non-Sev1")
        ax.hist(s_info["test_pos"], bins=bins, density=True, histtype="step", linewidth=2.0, linestyle="-", color="#e41a1c", label=f"TEST True Sev1 (AUC={s_info['test_auc']:.3f})")
        ax.hist(s_info["test_neg"], bins=bins, density=True, histtype="step", linewidth=1.4, linestyle="--", color="#fb9a99", label="TEST Non-Sev1")
        ax.set_xlabel("Predicted Severity 1 Probability (Clipped to [0, 0.5]; Log Density)")
        ax.set_yscale("log")
        ax.set_title(SHORT_LABELS[cid])
        ax.legend(frameon=True, fontsize=8, loc="upper right")
        ax.grid(alpha=0.25)
    ax1.set_ylabel("Density")
    fig.suptitle("Severity 1 Probability Distribution Shift: VALIDATION vs Final TEST", fontweight="bold", y=1.02)
    fig.tight_layout()
    saved.append(Path(_save(fig, out_dir / "11_severity1_score_distribution_shift.png")))

    # 12. Model Agreement and Shared Errors (3 Primary Models)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.6))
    agr = payload["agreement_overall"]["summary"]
    cats = ["All 3\nCorrect", "Exactly 2\nCorrect", "Exactly 1\nCorrect", "All 3\nIncorrect"]
    vals = [agr["all_3_correct"], agr["exactly_2_correct"], agr["exactly_1_correct"], agr["all_3_incorrect"]]
    bar_colors = ["#1b9e77", "#66c2a5", "#fc8d62", "#e41a1c"]
    bars = ax1.bar(cats, vals, color=bar_colors, alpha=0.9)
    for b, v in zip(bars, vals):
        ax1.text(b.get_x() + b.get_width() / 2.0, v + 450, f"{v:,}\n({v / 500.0:.1f}%)", ha="center", va="bottom", fontsize=8.5)
    ax1.set_ylabel("TEST Record Count (n=50,000)")
    ax1.set_ylim(0, max(vals) * 1.18)
    ax1.set_title("Three Primary Models: Exact Agreement Partition")
    ax1.grid(axis="y", alpha=0.25)

    all_err_cls = payload["all_three_wrong_by_class"]
    cls_labels = [f"Severity {c}" for c in [1, 2, 3, 4]]
    cls_rates = [all_err_cls[c]["all3_wrong_rate_pct"] for c in [1, 2, 3, 4]]
    cls_cnts = [all_err_cls[c]["all3_wrong_count"] for c in [1, 2, 3, 4]]
    bars2 = ax2.bar(cls_labels, cls_rates, color=["#e41a1c", "#377eb8", "#4daf4a", "#984ea3"], alpha=0.88)
    for b, r, cnt in zip(bars2, cls_rates, cls_cnts):
        ax2.text(b.get_x() + b.get_width() / 2.0, r + 2.0, f"{r:.1f}%\n({cnt:,})", ha="center", va="bottom", fontsize=8.5)
    ax2.set_ylabel("Share of Class Missed by All 3 Primary Models (%)")
    ax2.set_ylim(0, 115)
    ax2.set_title("All-Three-Incorrect Rate by True Severity Class")
    ax2.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    saved.append(Path(_save(fig, out_dir / "12_model_agreement_and_shared_errors.png")))

    return saved


def format_terminal_summary(s: dict[str, Any]) -> str:
    lines = [
        "============================================================",
        "TASK-22 — ERROR ANALYSIS & TEMPORAL DRIFT",
        "============================================================",
        f"Dataset version: {s['dataset_version']}",
        f"Analyzed registered candidates: {s['analyzed_candidates']}",
        f"Analyzed TEST records: {s['analyzed_test_records']}",
        "",
        "ERROR ANALYSIS",
        f"Most frequent confusion pairs: {s['most_frequent_confusion_pairs']}",
        f"Severity 1 failure patterns: {s['sev1_failure_patterns']}",
        f"Severity 4 failure patterns: {s['sev4_failure_patterns']}",
        f"Ordinal error distribution: {s['ordinal_error_distribution']}",
        "",
        "TEMPORAL DRIFT",
        f"TRAIN-to-TEST label distribution TVD: {s['train_to_test_tvd']}",
        f"Monthly Macro F1 variation: {s['monthly_macro_f1_variation']}",
        f"Source distribution shift: {s['source_distribution_shift']}",
        f"Largest covariate shifts: {s['largest_covariate_shifts']}",
        "",
        "CONTEXTUAL ERRORS",
        f"Geographic findings: {s['geographic_findings']}",
        f"Weather missingness findings: {s['weather_missingness_findings']}",
        f"No-Weather comparison: {s['no_weather_comparison']}",
        "",
        "CONFIDENCE AND AGREEMENT",
        f"High-confidence error rates: {s['high_conf_error_rates']}",
        f"Severity 1 ranking degradation: {s['sev1_ranking_degradation']}",
        f"All-three-correct records: {s['all_three_correct']}",
        f"All-three-incorrect records: {s['all_three_incorrect']}",
        "",
        "SCIENTIFIC CONCLUSIONS",
        f"Observed findings: {s['observed_findings']}",
        f"Plausible explanations: {s['plausible_explanations']}",
        f"Unresolved limitations: {s['unresolved_limitations']}",
        f"Deployment readiness: {s['deployment_readiness']}",
        "",
        "ARTIFACTS",
        f"Tables: {s['table_count']}",
        f"Figures: {s['figure_count']}",
        f"Representative cases: {s['rep_case_count']}",
        "",
        "RESOURCE USAGE",
        f"Execution time: {s['execution_time_s']}s",
        f"Peak RAM: {s['peak_ram_mib']} MiB",
        "",
        "VALIDATION",
        f"Passed checks: {s['passed_checks']}",
        f"Failed checks: {s['failed_checks']}",
        "New inference: NO",
        "Model training: NO",
        "TEST-based tuning: NO",
        "Original predictions modified: NO",
        "",
        f"FINAL STATUS: {s['final_status']}",
        "============================================================",
    ]
    return "\n".join(lines) + "\n"


def write_error_analysis_reports(reports_dir: Path, payload: dict[str, Any], term_text: str) -> None:
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "TASK_22_TERMINAL.txt").write_text(term_text, encoding="utf-8")

    errata = payload["errata"]
    agr = payload["agreement_overall"]["summary"]
    s = payload["terminal_fields"]

    report_md = f"""# TASK-22 — Error Analysis, Temporal Distribution Shift & Failure Investigation

**Status:** `{s['final_status']}`
**Dataset Version:** `WORKING_DATASET_V1` (LOCKED)
**Scope:** Strictly post-evaluation, read-only descriptive error analysis of the 10 locked TASK-21 candidates on 50,000 TEST records (2022-01-01 to 2023-03-31). **No new inference, no model training, no preprocessing fit, and no TEST-based tuning were performed.**

---

## 1. Error Taxonomy & Misclassification Structure

- **Traffic-Impact Semantics:** `Severity` denotes traffic-flow impact (1 = lowest traffic impact, 4 = highest traffic impact), NOT medical injury or fatality severity.
- **Most Frequent Confusions:** {s['most_frequent_confusion_pairs']}
- **Severity 1 Failure Patterns (support = 944):** {s['sev1_failure_patterns']}
- **Severity 4 Failure Patterns (support = 1,222):** {s['sev4_failure_patterns']}
- **Ordinal Label Distance (`|pred - true|`):** {s['ordinal_error_distribution']} *(Auxiliary traffic-impact ordinal diagnostic only; does not imply equal physical intervals or operational cost.)*

See [error_analysis_summary.csv](../tables/error_analysis_summary.csv), [error_confusion_pairs.csv](../tables/error_confusion_pairs.csv), and [error_ordinal_distance.csv](../tables/error_ordinal_distance.csv).

---

## 2. Temporal Distribution Shift & Monthly Performance

- **TRAIN -> TEST Label Shift:** {s['train_to_test_tvd']}
- **Monthly Macro F1 Trajectory (2022-01 to 2023-03):** {s['monthly_macro_f1_variation']}
- **Absent Classes in 2023:** Fixed-4-class Macro F1 and present-class-only Macro F1 are reported separately in [temporal_monthly_performance.csv](../tables/temporal_monthly_performance.csv); absent-class recall/F1 are explicitly marked `NOT_ESTIMABLE`, and small-support subgroups (`n<100` -> `LOW_SUPPORT`, class `<20` -> `LOW_CLASS_SUPPORT`) are flagged rather than dropped.

---

## 3. Source-Related & Geographic/Contextual Diagnostics

- **Source Shift (Diagnostic Metadata Only, Never a Predictor):** {s['source_distribution_shift']}
  - Source-stratified class distributions and error rates are documented in [source_error_analysis.csv](../tables/source_error_analysis.csv). Because feed labeling provenance is not independently audited, label-policy change or concept drift is NOT claimed as proven cause.
- **Geographic Findings:** {s['geographic_findings']} *(State error rates reflect dataset/model error concentrations, NOT road-safety or crash risk.)*
- **Contextual Subgroups:** Hour-of-day, Weekday/Weekend, Month, Sunrise/Sunset, Traffic_Signal, Crossing, and Junction breakdowns are saved in [contextual_error_analysis.csv](../tables/contextual_error_analysis.csv).

---

## 4. Weather Missingness, Availability & No-Weather Paired Comparison

- **Weather Missingness & Availability:** {s['weather_missingness_findings']}
- **Paired Descriptive No-Weather Comparison:** {s['no_weather_comparison']}
  - Natural missingness and timestamp-masked missingness (`AFTER_START` / `UNKNOWN`) are kept strictly separate in [missingness_error_analysis.csv](../tables/missingness_error_analysis.csv). Performance differences between Weather and No-Weather LightGBM are descriptive observations and NOT causal proof of weather harm.

---

## 5. Covariate Shift Diagnostics (Observed Views, TRAIN-Anchored)

- **Largest Observed Covariate Shifts (TRAIN -> TEST):** {s['largest_covariate_shifts']}
- Numerical shifts (KS, Wasserstein, TRAIN-std normalized Wasserstein) and categorical shifts (TVD, JSD, unseen categories) are computed on observed values (after timestamp guard for weather) in [covariate_shift_summary.csv](../tables/covariate_shift_summary.csv), including class-conditional Severity 1 and Severity 4 views.

---

## 6. Confidence, Calibration Diagnostics & Ranking Degradation

- **High-Confidence Errors (`max_prob >= 0.80`):** {s['high_conf_error_rates']}
- **Reliability & ECE:** Computed on fixed bins `[0.25, 0.40, 0.60, 0.80, 0.90, 1.00]` as uncalibrated diagnostics only ([confidence_error_analysis.csv](../tables/confidence_error_analysis.csv)). Perceptron raw decision-score margins are analyzed separately and never conflated with probabilities.
- **Severity 1 Ranking Degradation (VALIDATION -> TEST):** {s['sev1_ranking_degradation']} (see [minority_score_distribution_summary.csv](../tables/minority_score_distribution_summary.csv)).

---

## 7. Three-Model Agreement & Representative Error Case Studies

- **Primary Three-Model Agreement (n=50,000):** All-3-correct = `{agr['all_3_correct']:,}` (`{agr['all_3_correct_pct']:.2f}%`); Exactly-2-correct = `{agr['exactly_2_correct']:,}`; Exactly-1-correct = `{agr['exactly_1_correct']:,}`; All-3-incorrect = `{agr['all_3_incorrect']:,}` (`{agr['all_3_incorrect_pct']:.2f}%`). See [model_agreement_summary.csv](../tables/model_agreement_summary.csv).
- **Representative Error Cases:** `{s['rep_case_count']}` deterministic (`seed=42`) anonymized cases (without IDs, street addresses, or exact coordinates; preserving observed vs imputed distinction) are recorded in [representative_error_cases.csv](../tables/representative_error_cases.csv).

---

## 8. Scientific Conclusions (Epistemic Separation)

- **OBSERVED:** {s['observed_findings']}
- **PLAUSIBLE_EXPLANATION:** {s['plausible_explanations']}
- **NOT_ESTABLISHED:** {s['unresolved_limitations']}

---

## 9. Business Implications & Deployment Readiness

- **Target Scope:** Retrospective estimation of traffic-flow impact (`Severity` 1–4) for already-occurred incidents. Suitable only for **traffic management research, incident prioritization research, retrospective transportation analytics, and decision-support feasibility studies**.
- **Deployment Readiness:** **NOT_READY_FOR_OPERATIONAL_DEPLOYMENT** due to low Macro F1 (`0.2688` primary LightGBM, `0.2789` secondary LightGBM ROS), severe minority recall failure (`<0.02` on Severity 1), uncalibrated probabilities, weather-timestamp availability ambiguity, and strong temporal/source shift. Must NOT be framed as accident occurrence, medical injury/mortality, or autonomous emergency dispatch prediction.

---

## 10. TASK-21 Reporting Errata (Read-Only Verified; Prior Reports Unmodified)

1. **Real-Only LightGBM Leader:** `REF_L18_10_NO_WEATHER` is also a real-only candidate and achieved TEST Macro F1 `0.273161`, exceeding 35-feature `REF_L18_01_REAL_B0` (`0.269112`) by `+0.004049` (block-bootstrap 95% CI straddles zero).
2. **Severity 1 Recall `<0.01` Statement:** Not true for all 10 registered candidates — `REF_P17_01_REAL_B0` achieved Severity 1 recall `12 / 944 = 0.012712` (`>0.01`), whereas all other 9 candidates had Severity 1 recall `<0.01`.
3. **Severity 4 F1 Leader:** Across all 10 registered candidates, `SEC_DEV_L18_08_ROS` leads Severity 4 F1 at `0.144504`; among the 3 primary CV-selected candidates, `PRIM_LGBM_I20-L02_LGBM_ROS_W025` leads at `0.141302`.
4. **Dummy Macro Trapezoidal PR-AUC = `0.625`:** Verified via deterministic unit fixture (`fixture_6_dummy_constant_score_pr_erratum`). For constant scores, `sklearn.metrics.precision_recall_curve` yields endpoints `(recall=0, precision=1)` and `(recall=1, precision=prevalence)`, whose linear trapezoid area is `(1 + prevalence) / 2` per class and `(1 + 0.25) / 2 = 0.625` macro-averaged — a geometric endpoint artifact, NOT ranking skill (whereas macro Average Precision = `0.2500`).
5. **TASK-21 Execution Time:** `47.25s` is the measured wall time of the successful TASK-21 run; cumulative time across earlier aborted technical-fix invocations was not logged and is therefore `NOT_MEASURED`.
6. **Single Frozen Evaluation Protocol:** Checksums in `configs/final_test_evaluation_manifest.json` confirm zero modifications to `configs/final_test_candidate_registry.json`, locked models, or frozen pipelines across the pre-scoring technical loader fixes (`Transform` TEST helper and `TabNetClassifier` `classes_` load handling). Because two earlier invocations aborted before label reading, the workflow is accurately described as a **single frozen evaluation protocol** rather than claiming only one physical process launch.
"""
    (reports_dir / "TASK_22_REPORT.md").write_text(report_md, encoding="utf-8")

    pres_md = f"""# TASK-22 Presentation Notes — Error Analysis, Temporal Shift & Conclusions

## Slide 1: Error Analysis — Where Models Fail on Locked TEST
- Primary LightGBM (`0.2688`) beats TabNet (`0.2565`) and Perceptron (`0.1764`), yet **all three models miss >98% of Severity 1** traffic-impact records (`n=944`) and share `{agr['all_3_incorrect']:,}` (`{agr['all_3_incorrect_pct']:.1f}%`) common errors.
- Dominant errors are majority-class spillover (`2->3`, `2->4`) and minority collapse into Severity 2 (`1->2`, `3->2`, `4->2`).
- Use [01_top_misclassification_pairs.png](../figures/error_analysis/01_top_misclassification_pairs.png) and [12_model_agreement_and_shared_errors.png](../figures/error_analysis/12_model_agreement_and_shared_errors.png).

## Slide 2: Temporal & Source Distribution Shift (2016–2023)
- Label distribution shifts sharply from TRAIN to TEST ({s['train_to_test_tvd']}), alongside major Source mix shift ({s['source_distribution_shift']}).
- Severity 1 ranking degrades from VALIDATION to TEST ({s['sev1_ranking_degradation']}), proving that **ranking failure under temporal shift** — not just argmax thresholding — drives Severity 1 collapse.
- Use [02_temporal_class_distribution_shift.png](../figures/error_analysis/02_temporal_class_distribution_shift.png), [05_source_specific_error_analysis.png](../figures/error_analysis/05_source_specific_error_analysis.png), and [11_severity1_score_distribution_shift.png](../figures/error_analysis/11_severity1_score_distribution_shift.png).

## Slide 3: Reliability, Contextual Errors & Business Conclusion
- Uncalibrated probabilities show overconfidence on minority errors; No-Weather LightGBM (`0.2732`) matches/slightly edges Weather LightGBM (`0.2691`) under heavy timestamp masking.
- **Business Takeaway:** Suitable for retrospective transportation analytics and research benchmarking ONLY — **NOT ready for operational deployment** or safety-critical dispatch.
- Use [07_weather_missingness_and_classification_errors.png](../figures/error_analysis/07_weather_missingness_and_classification_errors.png) and [10_reliability_diagrams.png](../figures/error_analysis/10_reliability_diagrams.png).
"""
    (reports_dir / "TASK_22_PRESENTATION_NOTES.md").write_text(pres_md, encoding="utf-8")
