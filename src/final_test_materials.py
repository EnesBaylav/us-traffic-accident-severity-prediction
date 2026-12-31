"""TASK-21 presentation figures (12 PNGs @ 300 DPI), reports, and EN/TR notes."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import pandas as pd

import feature_engineering_io as io

FIG_DIR = io.ROOT / "reports/figures/final_test"
TASK_DIR = io.ROOT / "reports/tasks"

FAM_COLORS = {
    "Perceptron": "#8e44ad",
    "LightGBM": "#1f77b4",
    "TabNet": "#16a085",
    "Dummy": "#7f8c8d",
}


def _save(fig, name: str) -> Path:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    p = FIG_DIR / name
    fig.savefig(p, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return p


def _fig01_pipeline() -> Path:
    fig, ax = plt.subplots(figsize=(13.6, 5.6))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 6.2)
    ax.axis("off")

    ax.text(7.0, 5.8, "TASK-21: Final Locked TEST Single-Shot Evaluation Pipeline",
            ha="center", va="center", fontsize=13.5, fontweight="bold", color="#1a252f")
    ax.text(7.0, 5.4, "Zero Model/Preprocessing Refit | Zero TEST Tuning | Prediction Lock Before Scoring | 10 Registered Candidates",
            ha="center", va="center", fontsize=9.5, color="#555555")

    def _box(x, y, w, h, title, body, fc, ec):
        ax.add_patch(patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.12", facecolor=fc, edgecolor=ec, lw=1.4))
        ax.text(x + w / 2, y + h - 0.24, title, ha="center", va="top", fontsize=9.2, fontweight="bold", color="#1a252f")
        ax.text(x + w / 2, y + h / 2 - 0.14, body, ha="center", va="center", fontsize=8.0, color="#222222")

    _box(0.3, 2.8, 2.8, 2.0, "Preflight Audit\n(Before TEST Open)",
         "Verify WORKING_DATASET_V1\nVerify 10 Registry SHAs\nVerify Frozen Pipelines\nRun 4 Unit Fixtures", "#ebf5fb", "#1f77b4")
    _box(0.3, 0.5, 2.8, 1.85, "Locked TEST Partition",
         "test_raw.parquet (50,000)\n2022-01-01 to 2023-03-31\n0 Overlap w/ TRAIN & VAL\nSeverity projected out", "#fdedec", "#c0392b")

    _box(3.8, 1.6, 3.1, 2.6, "Deterministic Prep &\nFrozen Transforms",
         "Stateless TASK-07 prepare()\nTimestamp Weather Guard\nP0_PRIMARY_B0 & C0_NO_WEATHER\nPerceptron: 182 CSR (Robust)\nLightGBM: 182 / 81 CSR\nTabNet: 35 Dense (float32)", "#e8f8f5", "#16a085")

    _box(7.6, 1.6, 2.9, 2.6, "Single-Shot Inference\n& Prediction Lock",
         "3 Primary CV-Selected\n5 Controlled References\n2 Secondary Dev Refs\nP_IDENTITY Policy Locked\n10 Parquet Files SHA-256\nLocked BEFORE Metrics", "#f5eef8", "#8e44ad")

    _box(11.1, 1.2, 2.6, 3.4, "Final Scoring &\nUncertainty",
         "Macro F1 (Primary)\nROC-AUC, AP, Trap PR-AUC\nLogLoss (Prob Models Only)\nRow & Calendar-Week\nPaired Bootstrap (1000x)\n\nNO FURTHER TUNING\nON TEST", "#fef5e7", "#d35400")

    akw = dict(arrowstyle="->", lw=1.4, color="#34495e", mutation_scale=13)
    ax.annotate("", xy=(3.78, 3.3), xytext=(3.12, 3.8), arrowprops=akw)
    ax.annotate("", xy=(3.78, 2.4), xytext=(3.12, 1.4), arrowprops=akw)
    ax.annotate("", xy=(7.58, 2.9), xytext=(6.92, 2.9), arrowprops=akw)
    ax.annotate("", xy=(11.08, 2.9), xytext=(10.52, 2.9), arrowprops=akw)
    return _save(fig, "01_final_evaluation_pipeline.png")


def _fig02_test_class_dist(ds_df: pd.DataFrame) -> Path:
    fig, ax = plt.subplots(figsize=(9.6, 5.0))
    classes = [1, 2, 3, 4]
    x = np.arange(len(classes))
    w = 0.25
    parts = [("TRAIN", "#2c3e50"), ("VALIDATION", "#1f77b4"), ("TEST", "#c0392b")]
    for i, (part, clr) in enumerate(parts):
        sub = ds_df[ds_df["partition"] == part].set_index("severity_class").loc[classes]
        bars = ax.bar(x + (i - 1) * w, sub["share_pct"], w, label=f"{part} (n={int(sub['count'].sum()):,})", color=clr, alpha=0.9)
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.6)
    ax.set_xticks(x)
    ax.set_xticklabels([f"Severity {c}" for c in classes], fontsize=10)
    ax.set_ylabel("Class Share (%)", fontsize=10)
    ax.set_ylim(0, 105)
    ax.set_title("Temporal Distribution Shift: TRAIN (2016–20) vs. VALIDATION (2020–21) vs. TEST (2022–23)", fontsize=11.5, fontweight="bold")
    ax.legend(frameon=True, fontsize=9.0)
    ax.grid(axis="y", alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    return _save(fig, "02_test_class_distribution.png")


def _fig03_primary_comparison(metrics_df: pd.DataFrame) -> Path:
    prim = metrics_df[metrics_df["selection_basis"] == "PRIMARY_CV_SELECTED"].copy()
    order = ["PRIM_PERC_P17-06_ROS", "PRIM_LGBM_I20-L02_LGBM_ROS_W025", "PRIM_TABN_I20-T02_TABNET_ROS_W025"]
    sub = prim.set_index("candidate_id").loc[order].reset_index()
    labels = ["Perceptron\n(P17-06_ROS)", "LightGBM\n(I20-L02 ROS+w0.25)", "TabNet\n(I20-T02 ROS+w0.25)"]
    x = np.arange(len(labels))
    w = 0.2

    fig, ax = plt.subplots(figsize=(10.2, 5.2))
    cols = [
        ("macro_f1", "Macro F1 (Primary)", "#1f77b4"),
        ("balanced_accuracy", "Balanced Accuracy", "#16a085"),
        ("macro_ovr_roc_auc", "Macro OvR ROC-AUC", "#8e44ad"),
        ("macro_average_precision", "Macro Avg Precision", "#e67e22"),
    ]
    for i, (col, lbl, clr) in enumerate(cols):
        bars = ax.bar(x + (i - 1.5) * w, sub[col], w, label=lbl, color=clr)
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.01, f"{h:.3f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.8)
    ax.set_ylabel("Final Locked TEST Score (n=50,000)", fontsize=10)
    ax.set_ylim(0, min(1.0, float(sub[[c[0] for c in cols]].max().max()) + 0.14))
    ax.set_title("Primary CV-Selected Model Family Comparison on Final Locked TEST", fontsize=12, fontweight="bold")
    ax.legend(frameon=True, fontsize=8.8, ncol=2)
    ax.grid(axis="y", alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    return _save(fig, "03_primary_model_performance_comparison.png")


def _fig04_all_candidates(metrics_df: pd.DataFrame) -> Path:
    df = metrics_df.sort_values("macro_f1", ascending=True).copy()
    y = np.arange(len(df))
    b_colors = {
        "PRIMARY_CV_SELECTED": "#1f77b4",
        "CONTROLLED_REFERENCE": "#7f8c8d",
        "SECONDARY_DEVELOPMENT_REFERENCE": "#16a085",
    }
    colors = [b_colors.get(b, "#2c3e50") for b in df["selection_basis"]]
    fig, ax = plt.subplots(figsize=(11.6, 5.8))
    ax.barh(y, df["macro_f1"], color=colors, alpha=0.92)
    for i, (v, b) in enumerate(zip(df["macro_f1"], df["selection_basis"])):
        ax.text(v + 0.004, i, f"{v:.4f} [{b.replace('_', ' ')}]", va="center", fontsize=8.0)
    ax.set_yticks(y)
    ax.set_yticklabels(df["candidate_id"], fontsize=8.6)
    ax.set_xlabel("Final Locked TEST Macro F1 (n=50,000)", fontsize=10)
    ax.set_xlim(0, float(df["macro_f1"].max()) + 0.16)
    ax.set_title("All 10 Registered Candidates — Final Locked TEST Macro F1", fontsize=12, fontweight="bold")
    ax.grid(axis="x", alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    return _save(fig, "04_all_registered_candidates_macro_f1.png")


def _fig05_generalization(gen_df: pd.DataFrame) -> Path:
    df = gen_df.copy()
    x = np.arange(len(df))
    w = 0.26
    fig, ax = plt.subplots(figsize=(13.6, 5.4))
    cv_vals = pd.to_numeric(df["mean_cv_macro_f1"], errors="coerce").fillna(0.0)
    ax.bar(x - w, cv_vals, w, label="Temporal CV Mean Macro F1 (0 = Full-Only)", color="#95a5a6", alpha=0.85)
    ax.bar(x, df["validation_macro_f1"], w, label="Outer VALIDATION Macro F1 (2020–21)", color="#1f77b4")
    b3 = ax.bar(x + w, df["test_macro_f1"], w, label="Final Locked TEST Macro F1 (2022–23)", color="#c0392b")
    for bar in b3:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.006, f"{h:.3f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([c.replace("_", "\n", 2) for c in df["candidate_id"]], fontsize=7.4)
    ax.set_ylabel("Macro F1", fontsize=10)
    ax.set_ylim(0, max(float(cv_vals.max()), float(df[["validation_macro_f1", "test_macro_f1"]].max().max())) + 0.08)
    ax.set_title("Temporal Generalization: CV (2016–20) vs. VALIDATION (2020–21) vs. Final TEST (2022–23)", fontsize=12, fontweight="bold")
    ax.legend(frameon=True, fontsize=8.8)
    ax.grid(axis="y", alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    return _save(fig, "05_cv_vs_validation_vs_test_performance.png")


def _fig06_combined_roc(eval_results: dict) -> Path:
    models = [
        ("PRIM_PERC_P17-06_ROS", "Primary Perceptron (Raw Score)", "#8e44ad", "-."),
        ("PRIM_LGBM_I20-L02_LGBM_ROS_W025", "Primary LightGBM (Prob)", "#1f77b4", "-"),
        ("PRIM_TABN_I20-T02_TABNET_ROS_W025", "Primary TabNet (Prob)", "#16a085", "--"),
        ("SEC_DEV_T19_04_SMOTENC", "Sec. TabNet SMOTENC (Prob)", "#d35400", ":"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11.8, 9.2))
    for ax, c in zip(axes.flat, [1, 2, 3, 4]):
        ax.plot([0, 1], [0, 1], color="#bdc3c7", linestyle="--", lw=1.0)
        for cid, lbl, clr, ls in models:
            rc = eval_results[cid]["metrics"]["roc_curves"][c]
            ax.plot(rc["fpr"], rc["tpr"], color=clr, linestyle=ls, lw=1.9, label=f"{lbl} (AUC={rc['auc']:.3f})")
        ax.set_title(f"Final TEST OvR ROC Curve — Severity {c}", fontsize=11, fontweight="bold")
        ax.set_xlabel("False Positive Rate", fontsize=9.5)
        ax.set_ylabel("True Positive Rate", fontsize=9.5)
        ax.legend(loc="lower right", fontsize=8.2, frameon=True)
        ax.grid(alpha=0.25)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.suptitle("Combined Multiclass OvR ROC Curves on Final Locked TEST (n=50,000)", fontsize=12.8, fontweight="bold", y=0.99)
    fig.tight_layout()
    return _save(fig, "06_combined_multiclass_ovr_roc_curves.png")


def _fig07_combined_pr(eval_results: dict) -> Path:
    models = [
        ("PRIM_PERC_P17-06_ROS", "Primary Perceptron", "#8e44ad", "-."),
        ("PRIM_LGBM_I20-L02_LGBM_ROS_W025", "Primary LightGBM", "#1f77b4", "-"),
        ("PRIM_TABN_I20-T02_TABNET_ROS_W025", "Primary TabNet", "#16a085", "--"),
        ("SEC_DEV_T19_04_SMOTENC", "Sec. TabNet SMOTENC", "#d35400", ":"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11.8, 9.2))
    for ax, c in zip(axes.flat, [1, 2, 3, 4]):
        for cid, lbl, clr, ls in models:
            pc = eval_results[cid]["metrics"]["pr_curves"][c]
            ax.plot(pc["recall"], pc["precision"], color=clr, linestyle=ls, lw=1.9,
                    label=f"{lbl} (AP={pc['ap']:.3f}, trap={pc['trap_pr_auc']:.3f})")
        ax.set_title(f"Final TEST Precision-Recall Curve — Severity {c}", fontsize=11, fontweight="bold")
        ax.set_xlabel("Recall", fontsize=9.5)
        ax.set_ylabel("Precision", fontsize=9.5)
        ax.set_xlim(0, 1.0)
        ax.set_ylim(0, 1.05)
        ax.legend(loc="upper right", fontsize=7.8, frameon=True)
        ax.grid(alpha=0.25)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.suptitle("Combined Precision-Recall Curves on Final Locked TEST (AP & Trapezoidal PR-AUC Separate)", fontsize=12.5, fontweight="bold", y=0.99)
    fig.tight_layout()
    return _save(fig, "07_combined_precision_recall_curves.png")


def _fig08_three_model_cm(eval_results: dict) -> Path:
    prim = [
        ("PRIM_PERC_P17-06_ROS", "Primary Perceptron\n(P17-06_ROS)"),
        ("PRIM_LGBM_I20-L02_LGBM_ROS_W025", "Primary LightGBM\n(I20-L02 ROS+w0.25)"),
        ("PRIM_TABN_I20-T02_TABNET_ROS_W025", "Primary TabNet\n(I20-T02 ROS+w0.25)"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.4))
    im = None
    for ax, (cid, title) in zip(axes, prim):
        cm_n = np.array(eval_results[cid]["metrics"]["confusion_matrix_normalized"], dtype=float)
        im = ax.imshow(cm_n, vmin=0.0, vmax=1.0, cmap="Blues")
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.set_xticks([0, 1, 2, 3])
        ax.set_yticks([0, 1, 2, 3])
        ax.set_xticklabels(["1", "2", "3", "4"], fontsize=9)
        ax.set_yticklabels(["1", "2", "3", "4"], fontsize=9)
        ax.set_xlabel("Predicted Severity", fontsize=9.2)
        ax.set_ylabel("True Severity", fontsize=9.2)
        for r in range(4):
            for c in range(4):
                v = cm_n[r, c]
                ax.text(c, r, f"{v:.2f}", ha="center", va="center", fontsize=9.0,
                        color="white" if v > 0.55 else "#1a252f")
    fig.suptitle("Three-Model Row-Normalized Confusion Matrix Grid (Final Locked TEST, Shared Color Scale)", fontsize=12.5, fontweight="bold", y=1.02)
    fig.subplots_adjust(right=0.90, wspace=0.30)
    cbar_ax = fig.add_axes([0.92, 0.14, 0.018, 0.72])
    fig.colorbar(im, cax=cbar_ax, label="Row-Normalized Recall / Rate")
    return _save(fig, "08_three_model_normalized_confusion_matrix_grid.png")


def _fig09_per_class_f1(per_class_df: pd.DataFrame) -> Path:
    cids = ["PRIM_PERC_P17-06_ROS", "PRIM_LGBM_I20-L02_LGBM_ROS_W025", "PRIM_TABN_I20-T02_TABNET_ROS_W025",
            "REF_L18_01_REAL_B0", "SEC_DEV_L18_08_ROS", "SEC_DEV_T19_04_SMOTENC"]
    short = ["Prim\nPerc", "Prim\nLGBM", "Prim\nTabNet", "Ref\nLGBM B0", "Sec\nLGBM ROS", "Sec\nTabNet SM"]
    x = np.arange(len(cids))
    w = 0.2
    fig, ax = plt.subplots(figsize=(11.6, 5.2))
    clrs = ["#c0392b", "#2c3e50", "#1f77b4", "#16a085"]
    for i, (sev, clr) in enumerate(zip([1, 2, 3, 4], clrs)):
        sub = per_class_df[per_class_df["severity_class"] == sev].set_index("candidate_id").loc[cids]
        ax.bar(x + (i - 1.5) * w, sub["f1"], w, label=f"Severity {sev}", color=clr)
    ax.set_xticks(x)
    ax.set_xticklabels(short, fontsize=9.2)
    ax.set_ylabel("Final TEST Class F1-Score", fontsize=10)
    ax.set_ylim(0, 1.05)
    ax.set_title("Per-Class F1 Comparison Across Primary & Key Reference Models (Final TEST)", fontsize=12, fontweight="bold")
    ax.legend(frameon=True, fontsize=9.0, ncol=4)
    ax.grid(axis="y", alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    return _save(fig, "09_per_class_f1_comparison.png")


def _fig10_minority_pr(min_df: pd.DataFrame) -> Path:
    cids = list(dict.fromkeys(min_df["candidate_id"].tolist()))
    short = [c.replace("PRIM_", "P:").replace("REF_", "R:").replace("SEC_DEV_", "S:").split("_")[0] + "\n" + c.split("_")[-1] for c in cids]
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.2))
    for ax, sev in zip(axes, [1, 4]):
        sub = min_df[min_df["severity_class"] == sev].set_index("candidate_id").loc[cids].reset_index()
        x = np.arange(len(cids))
        w = 0.26
        ax.bar(x - w, sub["precision"], w, label="Precision", color="#8e44ad")
        b2 = ax.bar(x, sub["recall"], w, label="Recall", color="#1f77b4")
        ax.bar(x + w, sub["f1"], w, label="F1-Score", color="#16a085")
        for bar in b2:
            h = bar.get_height()
            if h > 0.005:
                ax.text(bar.get_x() + bar.get_width() / 2, h + 0.008, f"{h:.2f}", ha="center", va="bottom", fontsize=7.0)
        ax.set_xticks(x)
        ax.set_xticklabels(short, fontsize=7.6)
        ax.set_ylim(0, min(1.05, max(float(sub[["precision", "recall", "f1"]].max().max()) + 0.14, 0.25)))
        ax.set_title(f"Final TEST Severity {sev} Precision, Recall & F1 (Support={int(sub['support'].iloc[0]):,})", fontsize=10.8, fontweight="bold")
        ax.legend(frameon=True, fontsize=8.5)
        ax.grid(axis="y", alpha=0.25)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[0].set_ylabel("Final TEST Score", fontsize=10)
    fig.tight_layout()
    return _save(fig, "10_minority_precision_and_recall_comparison.png")


def _fig11_aug_and_noweather(comp_df: pd.DataFrame) -> Path:
    sub = comp_df[comp_df["comparison_group"] == "C_AUGMENTATION_AND_NOWEATHER"].copy()
    y = np.arange(len(sub))
    colors = ["#16a085" if d >= 0 else "#c0392b" for d in sub["delta_macro_f1"]]
    fig, ax = plt.subplots(figsize=(10.8, 5.0))
    ax.axvline(0.0, color="#2c3e50", linestyle="--", lw=1.2)
    ax.barh(y, sub["delta_macro_f1"], color=colors, alpha=0.9)
    for i, (d, pct) in enumerate(zip(sub["delta_macro_f1"], sub["relative_change_pct"])):
        offset = 0.002 if d >= 0 else -0.002
        ha = "left" if d >= 0 else "right"
        ax.text(d + offset, i, f"{d:+.4f} ({pct:+.1f}%)", va="center", ha=ha, fontsize=8.5, fontweight="bold")
    ax.set_yticks(y)
    ax.set_yticklabels(sub["comparison_label"], fontsize=8.8)
    ax.set_xlabel("Final TEST Macro F1 Delta (Candidate - Reference)", fontsize=10)
    pad = max(0.02, float(sub["delta_macro_f1"].abs().max()) * 0.35)
    ax.set_xlim(float(sub["delta_macro_f1"].min()) - pad, float(sub["delta_macro_f1"].max()) + pad)
    ax.set_title("Augmentation & No-Weather Effects on Final Locked TEST Macro F1", fontsize=12, fontweight="bold")
    ax.grid(axis="x", alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    return _save(fig, "11_augmentation_and_no_weather_effects.png")


def _fig12_paired_intervals(paired_df: pd.DataFrame) -> Path:
    y = np.arange(len(paired_df))
    fig, ax = plt.subplots(figsize=(11.6, 5.8))
    ax.axvline(0.0, color="#2c3e50", linestyle="--", lw=1.2)

    d = paired_df["observed_delta_macro_f1"].to_numpy(dtype=float)
    r_lo = d - paired_df["row_ci95_low"].to_numpy(dtype=float)
    r_hi = paired_df["row_ci95_high"].to_numpy(dtype=float) - d
    w_lo = d - paired_df["block_ci95_low"].to_numpy(dtype=float)
    w_hi = paired_df["block_ci95_high"].to_numpy(dtype=float) - d

    ax.errorbar(d, y + 0.14, xerr=[r_lo, r_hi], fmt="o", color="#1f77b4", capsize=4, lw=1.5, ms=5.5, label="Row-Level Stratified Bootstrap 95% (Exploratory)")
    ax.errorbar(d, y - 0.14, xerr=[w_lo, w_hi], fmt="s", color="#d35400", capsize=4, lw=1.5, ms=5.5, label="Calendar-Week Block Bootstrap 95% (Temporal)")

    ax.set_yticks(y)
    ax.set_yticklabels(paired_df["comparison_label"], fontsize=8.6)
    ax.set_xlabel("Paired TEST Macro F1 Difference (Candidate - Reference, 1,000 Replicates, seed=42)", fontsize=9.8)
    ax.set_title("Paired Macro F1 Difference Uncertainty Intervals on Final Locked TEST", fontsize=12, fontweight="bold")
    ax.legend(frameon=True, fontsize=8.6)
    ax.grid(axis="x", alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    return _save(fig, "12_paired_macro_f1_difference_intervals.png")


def generate_all_final_test_figures(
    ds_df: pd.DataFrame,
    metrics_df: pd.DataFrame,
    gen_df: pd.DataFrame,
    per_class_df: pd.DataFrame,
    min_df: pd.DataFrame,
    comp_df: pd.DataFrame,
    paired_df: pd.DataFrame,
    eval_results: dict,
) -> list[Path]:
    return [
        _fig01_pipeline(),
        _fig02_test_class_dist(ds_df),
        _fig03_primary_comparison(metrics_df),
        _fig04_all_candidates(metrics_df),
        _fig05_generalization(gen_df),
        _fig06_combined_roc(eval_results),
        _fig07_combined_pr(eval_results),
        _fig08_three_model_cm(eval_results),
        _fig09_per_class_f1(per_class_df),
        _fig10_minority_pr(min_df),
        _fig11_aug_and_noweather(comp_df),
        _fig12_paired_intervals(paired_df),
    ]


def build_terminal_summary(summary: dict) -> str:
    perf = summary["final_test_performance"]
    mino = summary["minority_performance"]
    gen = summary["generalization"]
    res = summary["resource_usage"]
    val = summary["validation"]
    lines = [
        "=" * 60,
        "TASK-21 — FINAL LOCKED TEST EVALUATION",
        "=" * 60,
        f"Dataset version: {summary['dataset_version']}",
        f"Registered / evaluated candidates: {summary['evaluated_candidates']} / {summary['registered_candidates']}",
        f"TEST rows and date range: {summary['test_rows']} ({summary['test_date_range']})",
        f"TEST class counts: {summary['test_class_counts']}",
        "",
        "FINAL TEST PERFORMANCE",
        f"All 10 candidate Macro F1: {perf['all_10_macro_f1']}",
        f"Primary model comparison: {perf['primary_comparison']}",
        f"Accuracy: {perf['primary_accuracy']}",
        f"Balanced Accuracy: {perf['primary_balanced_accuracy']}",
        f"Weighted F1: {perf['primary_weighted_f1']}",
        f"Macro ROC-AUC: {perf['primary_macro_roc_auc']}",
        f"Macro Average Precision: {perf['primary_macro_ap']}",
        f"Macro trapezoidal PR-AUC: {perf['primary_macro_trap_pr']}",
        "",
        "MINORITY PERFORMANCE",
        f"Severity 1 Precision / Recall / F1 / TP / FP: {mino['severity_1']}",
        f"Severity 4 Precision / Recall / F1 / TP / FP: {mino['severity_4']}",
        "",
        "GENERALIZATION",
        f"CV / Validation / TEST comparison: {gen['cv_val_test_summary']}",
        f"Best primary candidate on TEST: {gen['best_primary_on_test']}",
        f"Best observed registered candidate: {gen['best_observed_registered']}",
        f"Best real-only candidate: {gen['best_real_only']}",
        f"Augmentation effects: {gen['augmentation_effects']}",
        f"No-Weather control: {gen['no_weather_control']}",
        "",
        "RESOURCE USAGE",
        f"Preparation time: {res['preparation_seconds']:.2f}s",
        f"Prediction time: {res['prediction_seconds']:.2f}s",
        f"Execution time: {res['execution_seconds']:.2f}s",
        f"Peak RAM: {res['peak_ram_mib']:.2f} MiB",
        "",
        "VALIDATION",
        f"Passed checks: {val['passed_checks']}",
        f"Failed checks: {val['failed_checks']}",
        "TEST accessed: YES — EVALUATION ONLY",
        "Model training: NO",
        "TEST-based tuning: NO",
        "Registry modified: NO",
        "",
        f"FINAL STATUS: {summary['final_status']}",
        "=" * 60,
    ]
    return "\n".join(lines) + "\n"


def write_final_test_reports(
    summary: dict,
    prep_audit_df: pd.DataFrame,
    metrics_df: pd.DataFrame,
    min_df: pd.DataFrame,
    comp_df: pd.DataFrame,
    gen_df: pd.DataFrame,
    paired_df: pd.DataFrame,
) -> dict:
    TASK_DIR.mkdir(parents=True, exist_ok=True)
    term_txt = build_terminal_summary(summary)
    term_path = TASK_DIR / "TASK_21_TERMINAL.txt"
    term_path.write_text(term_txt, encoding="utf-8")

    def _md_table(df: pd.DataFrame, cols: list[str] | None = None) -> str:
        d = df[cols] if cols else df
        hdr = "| " + " | ".join(str(c) for c in d.columns) + " |"
        sep = "| " + " | ".join(["---"] * len(d.columns)) + " |"
        rows = []
        for _, r in d.iterrows():
            vals = [f"{v:.4f}" if isinstance(v, float) else str(v) for v in r]
            rows.append("| " + " | ".join(vals) + " |")
        return "\n".join([hdr, sep] + rows)

    gen = summary["generalization"]
    report_md = f"""# TASK-21 — Final Locked TEST Evaluation & Comparative Model Results

## 1. Executive Summary

- **Final Status:** `{summary['final_status']}` (`TEST_EVALUATION_COMPLETED`, `NO_FURTHER_TUNING_ON_TEST`)
- **TEST Access Governance:** First authorized single-shot evaluation on locked `test_raw.parquet` (`50,000` rows, `{summary['test_date_range']}`, zero overlap with TRAIN/VALIDATION, zero training/tuning/refit). All 10 prediction files were checksum-locked prior to label-based scoring.
- **Primary CV-Selected Winner on TEST:** `{gen['best_primary_on_test']}`
- **Best Observed Candidate Across All 10 Registered Models:** `{gen['best_observed_registered']}` *(post-hoc observed leader; does not override primary CV-selected status or prove deployment superiority without independent validation)*
- **Best Real-Only Controlled Reference:** `{gen['best_real_only']}`
- **Domain Scope Reminder:** Severity classes 1–4 represent **traffic-impact** levels in the US Accidents dataset, **not** crash occurrence, fatality risk, or personal injury severity.

## 2. Final Locked TEST Performance (All 10 Registered Candidates)

> **Metric Notes:** `multiclass_log_loss` is `NOT_APPLICABLE` for Perceptron (`RAW_DECISION_SCORES`). Average Precision and trapezoidal PR-AUC are reported separately; for constant-score `REF_DUMMY_MAJORITY`, trapezoidal PR-AUC reflects linear interpolation between `(0, prevalence)` and `(1, prevalence)` rather than ranking skill.

{_md_table(metrics_df, ['candidate_id', 'model_family', 'selection_basis', 'macro_f1', 'balanced_accuracy', 'accuracy', 'weighted_f1', 'macro_ovr_roc_auc', 'macro_average_precision', 'macro_trapezoidal_pr_auc', 'multiclass_log_loss'])}

## 3. TEST Preprocessing & Unknown-Category Audit

{_md_table(prep_audit_df)}

## 4. Minority Class Diagnostics (Severity 1 & Severity 4 Traffic-Impact Classes)

{_md_table(min_df[min_df['severity_class'].isin([1, 4])], ['candidate_id', 'severity_class', 'support', 'predicted_count', 'tp', 'fp', 'precision', 'recall', 'f1', 'fpr', 'ovr_roc_auc', 'average_precision'])}

## 5. Temporal Generalization (CV -> VALIDATION -> Final TEST)

{_md_table(gen_df)}

## 6. Comparative Analysis (Primary Families, Real-Only Controls, Augmentation & No-Weather)

{_md_table(comp_df)}

## 7. Paired Uncertainty Analysis (1,000 Replicates, Row-Level Stratified & Calendar-Week Block)

> Row-level stratified bootstrap is exploratory under temporal dependence; calendar-week block bootstrap (`{int(paired_df['n_weeks'].iloc[0])}` calendar weeks) explicitly accounts for within-week temporal correlation.

{_md_table(paired_df, ['comparison_label', 'observed_delta_macro_f1', 'row_ci95_low', 'row_ci95_high', 'block_ci95_low', 'block_ci95_high', 'block_prob_delta_gt_zero'])}
"""
    report_path = TASK_DIR / "TASK_21_REPORT.md"
    report_path.write_text(report_md, encoding="utf-8")

    pres_md = f"""# TASK-21 Presentation Notes — Final Locked TEST Results (EN / TR)

## 1. Single-Shot Locked TEST Governance / Kilitli TEST Yönetişimi
- **EN:** All 10 candidates were locked in `configs/final_test_candidate_registry.json` prior to opening `test_raw.parquet` (`50,000` accidents from `2022-01-01` to `2023-03-31`). Frozen preprocessing and models ran once with zero refit or threshold tuning, and all predictions were checksum-locked before computing metrics.
- **TR:** 10 aday `test_raw.parquet` (`2022–2023`, 50.000 kayıt) açılmadan önce SHA-256 ile kilitlendi; yeniden eğitim, ön işleme fit veya eşik ayarı yapılmadan tek seferde değerlendirildi.

## 2. Primary Model Family Comparison / Birincil Model Ailesi Karşılaştırması
- **EN:** Among the 3 CV-selected primary candidates, `{gen['best_primary_on_test']}` led on TEST Macro F1 (`{summary['final_test_performance']['primary_comparison']}`). Across all 10 registered models, `{gen['best_observed_registered']}` achieved the highest observed TEST Macro F1, while `{gen['best_real_only']}` led among real-only references.
- **TR:** 3 birincil CV-seçili aday arasında `{gen['best_primary_on_test']}` önde yer aldı. Tüm 10 aday içinde gözlenen en yüksek TEST Macro F1 `{gen['best_observed_registered']}` oldu; saf gerçek veri referanslarında `{gen['best_real_only']}` liderdir.

## 3. Temporal Shift & Minority Challenge / Zamansal Kayma ve Azınlık Zorluğu
- **EN:** In `2022–2023` TEST, Severity 2 dominates (`91.7%`), Severity 3 drops sharply (`4.0%` vs `28.7%` in TRAIN), and Severity 1 rises (`1.9%`). This real-world temporal drift explains the Validation-to-TEST shift and highlights why paired calendar-week block bootstrap uncertainty is essential.
- **TR:** `2022–2023` TEST döneminde Severity 2 oranı `%91.7`'ye çıkarken Severity 3 `%4.0`'a gerilemiştir. Bu gerçek zamansal dağılım kayması, geliştirme ile TEST arasındaki farkı açıklar.
"""
    pres_path = TASK_DIR / "TASK_21_PRESENTATION_NOTES.md"
    pres_path.write_text(pres_md, encoding="utf-8")

    return dict(terminal=term_path, report=report_path, presentation_notes=pres_path)
