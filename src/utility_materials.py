"""TASK-16 presentation figures (10 PNGs @ 300 DPI), reports, and EN/TR notes."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import pandas as pd

import feature_engineering_io as io

FIG_DIR = io.ROOT / "reports/figures/synthetic_utility"
TASK_DIR = io.ROOT / "reports/tasks"

PALETTE = {
    "dummy": "#7f8c8d",
    "real": "#2c3e50",
    "smotenc": "#1f77b4",
    "ctgan": "#16a085",
    "ros": "#d35400",
    "synth_prep": "#8e44ad",
}


def _save_fig(fig, filename: str) -> Path:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    path = FIG_DIR / filename
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def _fig01_architecture() -> Path:
    fig, ax = plt.subplots(figsize=(13.5, 6.2))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 7)
    ax.axis("off")

    ax.text(
        7.0, 6.6,
        "TASK-16: TRTR vs. TSTR & Augmentation Experimental Architecture",
        ha="center", va="center", fontsize=14, fontweight="bold", color="#1a252f",
    )
    ax.text(
        7.0, 6.18,
        "TRAIN-Only Generators & Frozen P0_PRIMARY_B0 Preprocessing -> Fixed LightGBM (182 OHE cols) -> Outer Guarded VALIDATION (50,000 rows)",
        ha="center", va="center", fontsize=9.5, color="#555555",
    )

    def _box(x, y, w, h, title, body, fc, ec="#2c3e50"):
        rect = patches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.12", facecolor=fc, edgecolor=ec, linewidth=1.4
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h - 0.28, title, ha="center", va="top", fontsize=9.2, fontweight="bold", color="#1a252f")
        ax.text(x + w / 2, y + h / 2 - 0.14, body, ha="center", va="center", fontsize=8.0, color="#222222")

    # Left: Sources
    _box(0.3, 4.3, 3.0, 1.35, "Real TRAIN (150,000)", "Academic-injected TRAIN\nP0_PRIMARY_B0 frozen fit\nExcl. 703.1 mph from gen fit", "#ebf5fb", "#1f77b4")
    _box(0.3, 2.5, 3.0, 1.35, "Utility Pools (4-Class)", "SMOTENC-V1 (2000/cls = 8000)\nCTGAN-V1 (frozen ckpt, 0 retrain)\nSeed 44, synthetic-only", "#e8f8f5", "#16a085")
    _box(0.3, 0.7, 3.0, 1.35, "Augmentation Partitions", "TASK-13 SMOTENC (+11,756)\nTASK-14A CTGAN Ext (+11,756)\nRandom Oversampling (+11,756)", "#fef5e7", "#d35400")

    # Middle: Experiments
    _box(4.2, 4.3, 3.4, 1.35, "TRTR & Controls", "U0: Dummy Majority\nU1: TRTR Full (150k real)\nU4: TRTR Balanced (631/cls)", "#f4f6f7", "#2c3e50")
    _box(4.2, 2.5, 3.4, 1.35, "TSTR (Frozen Real Prep)", "U2/U3: Full Utility (2000/cls)\nU5/U6: Balanced (631/cls)\nS1/S2: Synth-only Prep Sens.", "#f5eef8", "#8e44ad")
    _box(4.2, 0.7, 3.4, 1.35, "Real + Augmentation (161,756)", "U7: Real + SMOTENC\nU8: Real + CTGAN Extended\nU9: Real + Random Oversamp.", "#fef9e7", "#b7950b")

    # Classifier
    _box(8.5, 2.35, 2.2, 2.0, "Fixed LightGBM", "objective=multiclass\nn_estimators=100\nlr=0.1, leaves=31\nclass_weight=None\nNo HPO / No tuning", "#eaf2f8", "#2471a3")

    # Evaluation
    _box(11.4, 1.5, 2.3, 3.7, "Outer VALIDATION\n(50,000 Real)", "Transform ONLY\nNo fit / No oversamp.\nSev1: 294\nSev2: 43,071\nSev3: 5,550\nSev4: 1,085\n\nLOCKED TEST:\nNOT ACCESSED", "#fdedec", "#c0392b")

    arrow_kw = dict(arrowstyle="->", lw=1.4, color="#34495e", mutation_scale=13)
    for y_src in [4.95, 3.15, 1.35]:
        ax.annotate("", xy=(4.18, y_src), xytext=(3.32, y_src), arrowprops=arrow_kw)
        ax.annotate("", xy=(8.48, 3.35), xytext=(7.62, y_src), arrowprops=arrow_kw)
    ax.annotate("", xy=(11.38, 3.35), xytext=(10.72, 3.35), arrowprops=arrow_kw)

    return _save_fig(fig, "01_trtr_vs_tstr_experimental_architecture.png")


def _fig02_pool_distribution(pool_dist_df: pd.DataFrame) -> Path:
    fig, ax = plt.subplots(figsize=(8.6, 5.0))
    classes = [1, 2, 3, 4]
    x = np.arange(len(classes))
    width = 0.25

    sm_vals = [int(pool_dist_df.loc[(pool_dist_df["method"] == "SMOTENC") & (pool_dist_df["severity_class"] == c), "accepted_rows"].iloc[0]) for c in classes]
    ct_vals = [int(pool_dist_df.loc[(pool_dist_df["method"] == "CTGAN") & (pool_dist_df["severity_class"] == c), "accepted_rows"].iloc[0]) for c in classes]
    tgt_vals = [2000] * 4

    b1 = ax.bar(x - width, tgt_vals, width, label="Target Budget (2,000/class)", color="#bdc3c7", edgecolor="#7f8c8d")
    b2 = ax.bar(x, sm_vals, width, label="SMOTENC Utility Pool", color=PALETTE["smotenc"])
    b3 = ax.bar(x + width, ct_vals, width, label="CTGAN Utility Pool", color=PALETTE["ctgan"])

    for bars in [b2, b3]:
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 35, f"{int(h):,}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels([f"Severity {c}" for c in classes], fontsize=10)
    ax.set_ylabel("Synthetic-Only Records", fontsize=10)
    ax.set_ylim(0, 2350)
    ax.set_title("Synthetic Utility Pool Class Distribution (4-Class TSTR Pools)", fontsize=12, fontweight="bold")
    ax.legend(frameon=True, fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    return _save_fig(fig, "02_synthetic_utility_pool_class_distribution.png")


def _fig03_trtr_vs_tstr(metrics_df: pd.DataFrame) -> Path:
    order = ["U0_DUMMY", "U1_TRTR_FULL", "U2_TSTR_SMOTENC", "U3_TSTR_CTGAN", "S1_TSTR_SMOTENC_SYNTH_PREP", "S2_TSTR_CTGAN_SYNTH_PREP"]
    sub = metrics_df.set_index("experiment_id").loc[order].reset_index()
    labels = [
        "U0 Dummy\n(Majority)",
        "U1 TRTR Full\n(150k Real)",
        "U2 TSTR\nSMOTENC (8k)",
        "U3 TSTR\nCTGAN (8k)",
        "S1 TSTR SMOTENC\n(Synth Prep)",
        "S2 TSTR CTGAN\n(Synth Prep)",
    ]
    x = np.arange(len(labels))
    w = 0.25

    fig, ax = plt.subplots(figsize=(11.2, 5.4))
    b1 = ax.bar(x - w, sub["macro_f1"], w, label="Macro F1 (Primary)", color="#1f77b4")
    b2 = ax.bar(x, sub["balanced_accuracy"], w, label="Balanced Accuracy", color="#16a085")
    b3 = ax.bar(x + w, sub["macro_average_precision"], w, label="Macro Average Precision", color="#e67e22")

    for bars in [b1, b2, b3]:
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.008, f"{h:.3f}", ha="center", va="bottom", fontsize=7.6)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("Validation Score (Outer Guarded VALIDATION, n=50,000)", fontsize=10)
    ax.set_ylim(0, min(1.0, float(sub[["macro_f1", "balanced_accuracy", "macro_average_precision"]].max().max()) + 0.12))
    ax.set_title("TRTR vs. TSTR Classification Performance (Fixed LightGBM)", fontsize=12.5, fontweight="bold")
    ax.legend(frameon=True, fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    return _save_fig(fig, "03_trtr_vs_tstr_classification_performance.png")


def _fig04_matched_size(metrics_df: pd.DataFrame, matched_n: int) -> Path:
    order = ["U4_TRTR_BALANCED", "U5_TSTR_SMOTENC_BALANCED", "U6_TSTR_CTGAN_BALANCED"]
    sub = metrics_df.set_index("experiment_id").loc[order].reset_index()
    labels = [
        f"U4 TRTR Balanced\n({matched_n}/cls Real)",
        f"U5 TSTR SMOTENC\n({matched_n}/cls Synth)",
        f"U6 TSTR CTGAN\n({matched_n}/cls Synth)",
    ]
    x = np.arange(len(labels))
    w = 0.2

    fig, ax = plt.subplots(figsize=(9.2, 5.2))
    cols = [
        ("macro_f1", "Macro F1", "#1f77b4"),
        ("balanced_accuracy", "Balanced Accuracy", "#16a085"),
        ("macro_average_precision", "Macro Avg Precision", "#e67e22"),
        ("macro_ovr_roc_auc", "Macro OvR ROC-AUC", "#8e44ad"),
    ]
    for i, (col, lbl, clr) in enumerate(cols):
        bars = ax.bar(x + (i - 1.5) * w, sub[col], w, label=lbl, color=clr)
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.01, f"{h:.3f}", ha="center", va="bottom", fontsize=7.8)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.5)
    ax.set_ylabel("Validation Score (50,000 Guarded Real Records)", fontsize=10)
    ax.set_ylim(0, min(1.0, float(sub[[c[0] for c in cols]].max().max()) + 0.14))
    ax.set_title(f"Matched-Size Balanced Utility Comparison ({matched_n} Records/Class, {matched_n*4:,} Total)", fontsize=12, fontweight="bold")
    ax.legend(frameon=True, fontsize=8.8, ncol=2)
    ax.grid(axis="y", alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    return _save_fig(fig, "04_matched_size_balanced_utility_comparison.png")


def _fig05_augmentation(metrics_df: pd.DataFrame, aug_df: pd.DataFrame) -> Path:
    order = ["U1_TRTR_FULL", "U7_REAL_PLUS_SMOTENC", "U8_REAL_PLUS_CTGAN", "U9_REAL_PLUS_RANDOM_OVERSAMPLING"]
    sub = metrics_df.set_index("experiment_id").loc[order].reset_index()
    labels = [
        "U1 Real\nOnly\n(150k)",
        "U7 Real +\nSMOTENC\n(161.8k)",
        "U8 Real +\nCTGAN Ext\n(161.8k)",
        "U9 Real +\nRandom OS\n(161.8k)",
    ]

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.0))
    # Left: Macro F1, Balanced Accuracy, Macro AP
    x = np.arange(len(labels))
    w = 0.25
    b1 = axes[0].bar(x - w, sub["macro_f1"], w, label="Macro F1", color="#1f77b4")
    b2 = axes[0].bar(x, sub["balanced_accuracy"], w, label="Balanced Accuracy", color="#16a085")
    b3 = axes[0].bar(x + w, sub["macro_average_precision"], w, label="Macro Avg Precision", color="#e67e22")
    for bars in [b1, b2, b3]:
        for bar in bars:
            h = bar.get_height()
            axes[0].text(bar.get_x() + bar.get_width() / 2, h + 0.006, f"{h:.3f}", ha="center", va="bottom", fontsize=7.6)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=8.8)
    axes[0].set_ylabel("Validation Score", fontsize=10)
    axes[0].set_ylim(0, float(sub[["macro_f1", "balanced_accuracy", "macro_average_precision"]].max().max()) + 0.10)
    axes[0].set_title("Real-Only vs. Augmented Training Performance", fontsize=11.5, fontweight="bold")
    axes[0].legend(frameon=True, fontsize=8.5)
    axes[0].grid(axis="y", alpha=0.3)
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)

    # Right: Paired Bootstrap Delta Macro F1 vs U1
    aug_only = aug_df[aug_df["experiment_id"].isin(["U7_REAL_PLUS_SMOTENC", "U8_REAL_PLUS_CTGAN", "U9_REAL_PLUS_RANDOM_OVERSAMPLING"])].copy()
    y_pos = np.arange(len(aug_only))
    deltas = aug_only["delta_macro_f1"].to_numpy(dtype=float)
    lo = deltas - aug_only["ci95_low_exploratory"].to_numpy(dtype=float)
    hi = aug_only["ci95_high_exploratory"].to_numpy(dtype=float) - deltas
    colors = [PALETTE["smotenc"], PALETTE["ctgan"], PALETTE["ros"]]
    axes[1].axvline(0.0, color="#2c3e50", linestyle="--", linewidth=1.2)
    axes[1].errorbar(deltas, y_pos, xerr=[lo, hi], fmt="o", markersize=8, capsize=5, color="#2c3e50", ecolor="#555555", elinewidth=1.6)
    for idx, (d, c) in enumerate(zip(deltas, colors)):
        axes[1].scatter([d], [idx], color=c, s=90, zorder=5)
        axes[1].text(d, idx + 0.16, f"{d:+.4f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(["U7 Real+SMOTENC\nvs U1", "U8 Real+CTGAN\nvs U1", "U9 Real+ROS\nvs U1"], fontsize=9)
    axes[1].set_ylim(-0.45, 2.55)
    axes[1].set_xlabel("Delta Macro F1 (Exploratory Stratified Paired Bootstrap, 1000 rep)", fontsize=9.2)
    axes[1].set_title("Paired Macro F1 Change vs. Real-Only Baseline (U1)", fontsize=11.5, fontweight="bold")
    axes[1].grid(axis="x", alpha=0.3)
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)

    fig.tight_layout()
    return _save_fig(fig, "05_real_vs_synthetic_augmentation_performance.png")


def _fig06_minority_recall_f1(per_class_df: pd.DataFrame) -> Path:
    exps = [
        "U1_TRTR_FULL", "U2_TSTR_SMOTENC", "U3_TSTR_CTGAN",
        "U4_TRTR_BALANCED", "U5_TSTR_SMOTENC_BALANCED", "U6_TSTR_CTGAN_BALANCED",
        "U7_REAL_PLUS_SMOTENC", "U8_REAL_PLUS_CTGAN", "U9_REAL_PLUS_RANDOM_OVERSAMPLING",
    ]
    short = ["U1\nTRTR", "U2\nTSTR-S", "U3\nTSTR-C", "U4\nBal-R", "U5\nBal-S", "U6\nBal-C", "U7\nAug-S", "U8\nAug-C", "U9\nROS"]

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2), sharey=True)
    for ax, sev in zip(axes, [1, 4]):
        sub = per_class_df[(per_class_df["severity_class"] == sev) & (per_class_df["experiment_id"].isin(exps))]
        sub = sub.set_index("experiment_id").loc[exps].reset_index()
        x = np.arange(len(exps))
        w = 0.36
        b1 = ax.bar(x - w / 2, sub["recall"], w, label="Recall", color="#1f77b4")
        b2 = ax.bar(x + w / 2, sub["f1"], w, label="F1-Score", color="#16a085")
        for bars in [b1, b2]:
            for bar in bars:
                h = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2, h + 0.01, f"{h:.2f}", ha="center", va="bottom", fontsize=7.2)
        ax.set_xticks(x)
        ax.set_xticklabels(short, fontsize=8.5)
        ax.set_title(f"Severity {sev} Recall & F1 Across Experiments (Support={int(sub['support'].iloc[0]):,})", fontsize=11, fontweight="bold")
        ax.grid(axis="y", alpha=0.3)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(frameon=True, fontsize=8.8)

    axes[0].set_ylabel("Validation Score", fontsize=10)
    axes[0].set_ylim(0, 1.0)
    fig.tight_layout()
    return _save_fig(fig, "06_severity1_severity4_recall_f1_comparison.png")


def _fig07_confusion_grid(exp_results: dict) -> Path:
    grid_exps = [
        ("U1_TRTR_FULL", "U1: TRTR Full (150k)"),
        ("U2_TSTR_SMOTENC", "U2: TSTR SMOTENC (8k)"),
        ("U3_TSTR_CTGAN", "U3: TSTR CTGAN (8k)"),
        ("U4_TRTR_BALANCED", "U4: TRTR Balanced"),
        ("U5_TSTR_SMOTENC_BALANCED", "U5: TSTR SMOTENC Bal"),
        ("U6_TSTR_CTGAN_BALANCED", "U6: TSTR CTGAN Bal"),
        ("U7_REAL_PLUS_SMOTENC", "U7: Real + SMOTENC"),
        ("U8_REAL_PLUS_CTGAN", "U8: Real + CTGAN Ext"),
        ("U9_REAL_PLUS_RANDOM_OVERSAMPLING", "U9: Real + Random OS"),
    ]
    fig, axes = plt.subplots(3, 3, figsize=(12.6, 11.2))
    im = None
    for ax, (eid, title) in zip(axes.flat, grid_exps):
        cm_norm = np.array(exp_results[eid]["metrics"]["confusion_matrix_normalized"], dtype=float)
        im = ax.imshow(cm_norm, vmin=0.0, vmax=1.0, cmap="Blues")
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.set_xticks([0, 1, 2, 3])
        ax.set_yticks([0, 1, 2, 3])
        ax.set_xticklabels(["1", "2", "3", "4"], fontsize=8.5)
        ax.set_yticklabels(["1", "2", "3", "4"], fontsize=8.5)
        ax.set_xlabel("Predicted", fontsize=8.5)
        ax.set_ylabel("True", fontsize=8.5)
        for r in range(4):
            for c in range(4):
                val = cm_norm[r, c]
                ax.text(c, r, f"{val:.2f}", ha="center", va="center", fontsize=8,
                        color="white" if val > 0.55 else "#1a252f")

    fig.suptitle("Row-Normalized Confusion Matrix Grid (Outer Guarded VALIDATION, n=50,000)", fontsize=13, fontweight="bold", y=0.995)
    fig.subplots_adjust(right=0.90, hspace=0.42, wspace=0.28)
    cbar_ax = fig.add_axes([0.92, 0.15, 0.02, 0.72])
    fig.colorbar(im, cax=cbar_ax, label="Row-Normalized Recall / Rate")
    return _save_fig(fig, "07_normalized_confusion_matrix_grid.png")


def _fig08_roc_curves(exp_results: dict) -> Path:
    exps = [
        ("U1_TRTR_FULL", "U1 TRTR Full", PALETTE["real"], "-"),
        ("U2_TSTR_SMOTENC", "U2 TSTR SMOTENC", PALETTE["smotenc"], "--"),
        ("U3_TSTR_CTGAN", "U3 TSTR CTGAN", PALETTE["ctgan"], "-."),
        ("U7_REAL_PLUS_SMOTENC", "U7 Real+SMOTENC", "#2980b9", ":"),
        ("U8_REAL_PLUS_CTGAN", "U8 Real+CTGAN", "#1abc9c", ":"),
        ("U9_REAL_PLUS_RANDOM_OVERSAMPLING", "U9 Real+ROS", PALETTE["ros"], "--"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11.8, 9.4))
    for ax, c in zip(axes.flat, [1, 2, 3, 4]):
        ax.plot([0, 1], [0, 1], color="#bdc3c7", linestyle="--", lw=1.0)
        for eid, lbl, clr, ls in exps:
            rc = exp_results[eid]["metrics"]["roc_curves"][c]
            ax.plot(rc["fpr"], rc["tpr"], color=clr, linestyle=ls, lw=1.7, label=f"{lbl} (AUC={rc['auc']:.3f})")
        ax.set_title(f"One-vs-Rest ROC Curve — Severity {c}", fontsize=11, fontweight="bold")
        ax.set_xlabel("False Positive Rate", fontsize=9.5)
        ax.set_ylabel("True Positive Rate", fontsize=9.5)
        ax.legend(loc="lower right", fontsize=8.0, frameon=True)
        ax.grid(alpha=0.25)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.suptitle("Class-Wise One-vs-Rest ROC Curves (Outer Guarded VALIDATION)", fontsize=13, fontweight="bold", y=0.99)
    fig.tight_layout()
    return _save_fig(fig, "08_roc_curves.png")


def _fig09_pr_curves(exp_results: dict) -> Path:
    exps = [
        ("U1_TRTR_FULL", "U1 TRTR Full", PALETTE["real"], "-"),
        ("U2_TSTR_SMOTENC", "U2 TSTR SMOTENC", PALETTE["smotenc"], "--"),
        ("U3_TSTR_CTGAN", "U3 TSTR CTGAN", PALETTE["ctgan"], "-."),
        ("U7_REAL_PLUS_SMOTENC", "U7 Real+SMOTENC", "#2980b9", ":"),
        ("U8_REAL_PLUS_CTGAN", "U8 Real+CTGAN", "#1abc9c", ":"),
        ("U9_REAL_PLUS_RANDOM_OVERSAMPLING", "U9 Real+ROS", PALETTE["ros"], "--"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11.8, 9.4))
    for ax, c in zip(axes.flat, [1, 2, 3, 4]):
        for eid, lbl, clr, ls in exps:
            pc = exp_results[eid]["metrics"]["pr_curves"][c]
            ax.plot(
                pc["recall"], pc["precision"], color=clr, linestyle=ls, lw=1.7,
                label=f"{lbl} (AP={pc['ap']:.3f}, trap={pc['trap_pr_auc']:.3f})",
            )
        ax.set_title(f"Precision-Recall Curve — Severity {c}", fontsize=11, fontweight="bold")
        ax.set_xlabel("Recall", fontsize=9.5)
        ax.set_ylabel("Precision", fontsize=9.5)
        ax.set_xlim(0, 1.0)
        ax.set_ylim(0, 1.05)
        ax.legend(loc="upper right", fontsize=7.6, frameon=True)
        ax.grid(alpha=0.25)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.suptitle("Class-Wise Precision-Recall Curves (Average Precision & Trapezoidal PR-AUC Shown Separately)", fontsize=12.5, fontweight="bold", y=0.99)
    fig.tight_layout()
    return _save_fig(fig, "09_precision_recall_curves.png")


def _fig10_fidelity_vs_utility(fid_util_df: pd.DataFrame) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.2))

    # Left: TASK-15 Fidelity errors (lower is better)
    fid_metrics = ["Macro KS", "Macro Norm.\nWasserstein", "Macro Cat.\nTVD", "Mean |Delta Corr|"]
    sm_row = fid_util_df[fid_util_df["method"] == "SMOTENC"].iloc[0]
    ct_row = fid_util_df[fid_util_df["method"] == "CTGAN"].iloc[0]
    sm_fid = [sm_row["task15_macro_ks"], sm_row["task15_macro_nwd"], sm_row["task15_macro_tvd"], sm_row["task15_mean_corr_diff"]]
    ct_fid = [ct_row["task15_macro_ks"], ct_row["task15_macro_nwd"], ct_row["task15_macro_tvd"], ct_row["task15_mean_corr_diff"]]

    x = np.arange(len(fid_metrics))
    w = 0.34
    b1 = axes[0].bar(x - w / 2, sm_fid, w, label="SMOTENC", color=PALETTE["smotenc"])
    b2 = axes[0].bar(x + w / 2, ct_fid, w, label="CTGAN Extended", color=PALETTE["ctgan"])
    for bars in [b1, b2]:
        for bar in bars:
            h = bar.get_height()
            axes[0].text(bar.get_x() + bar.get_width() / 2, h + 0.012, f"{h:.3f}", ha="center", va="bottom", fontsize=8.0)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(fid_metrics, fontsize=9)
    axes[0].set_ylabel("Fidelity Error (Lower = Better)", fontsize=10)
    axes[0].set_ylim(0, max(ct_fid) + 0.12)
    axes[0].set_title("TASK-15 Statistical Fidelity Errors (Separate Pillars)", fontsize=11, fontweight="bold")
    axes[0].legend(frameon=True, fontsize=8.8)
    axes[0].grid(axis="y", alpha=0.3)
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)

    # Right: TASK-16 Classification Utility (higher is better)
    util_metrics = ["TSTR Full\nMacro F1", "TSTR Balanced\nMacro F1", "Real+Synth Aug\nMacro F1", "Real+Synth Aug\nBalanced Acc"]
    sm_util = [sm_row["tstr_full_macro_f1"], sm_row["tstr_balanced_macro_f1"], sm_row["aug_macro_f1"], sm_row["aug_balanced_accuracy"]]
    ct_util = [ct_row["tstr_full_macro_f1"], ct_row["tstr_balanced_macro_f1"], ct_row["aug_macro_f1"], ct_row["aug_balanced_accuracy"]]

    x2 = np.arange(len(util_metrics))
    b3 = axes[1].bar(x2 - w / 2, sm_util, w, label="SMOTENC", color=PALETTE["smotenc"])
    b4 = axes[1].bar(x2 + w / 2, ct_util, w, label="CTGAN", color=PALETTE["ctgan"])
    for bars in [b3, b4]:
        for bar in bars:
            h = bar.get_height()
            axes[1].text(bar.get_x() + bar.get_width() / 2, h + 0.01, f"{h:.3f}", ha="center", va="bottom", fontsize=8.0)
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels(util_metrics, fontsize=9)
    axes[1].set_ylabel("Classification Utility Score (Higher = Better)", fontsize=10)
    axes[1].set_ylim(0, max(sm_util + ct_util) + 0.12)
    axes[1].set_title("TASK-16 Downstream Classification Utility (No Composite Score)", fontsize=11, fontweight="bold")
    axes[1].legend(frameon=True, fontsize=8.8)
    axes[1].grid(axis="y", alpha=0.3)
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)

    fig.tight_layout()
    return _save_fig(fig, "10_fidelity_vs_classification_utility_comparison.png")


def generate_all_figures(
    pool_dist_df: pd.DataFrame,
    metrics_df: pd.DataFrame,
    per_class_df: pd.DataFrame,
    aug_df: pd.DataFrame,
    fid_util_df: pd.DataFrame,
    exp_results: dict,
    matched_n: int,
) -> list[Path]:
    return [
        _fig01_architecture(),
        _fig02_pool_distribution(pool_dist_df),
        _fig03_trtr_vs_tstr(metrics_df),
        _fig04_matched_size(metrics_df, matched_n),
        _fig05_augmentation(metrics_df, aug_df),
        _fig06_minority_recall_f1(per_class_df),
        _fig07_confusion_grid(exp_results),
        _fig08_roc_curves(exp_results),
        _fig09_pr_curves(exp_results),
        _fig10_fidelity_vs_utility(fid_util_df),
    ]


def build_terminal_summary(summary: dict) -> str:
    m = summary["macro_f1_by_experiment"]
    sev1 = summary["minority_summary"]["severity_1"]
    sev4 = summary["minority_summary"]["severity_4"]
    u = summary["utility_highlights"]
    res = summary["resource_usage"]
    val = summary["validation"]
    lines = [
        "=" * 60,
        "TASK-16 — SYNTHETIC DATA UTILITY",
        "=" * 60,
        f"Dataset version: {summary['dataset_version']}",
        f"SMOTENC utility class counts: {summary['smotenc_utility_class_counts']}",
        f"CTGAN utility class counts: {summary['ctgan_utility_class_counts']}",
        f"Utility generation shortfall: {summary['utility_generation_shortfall']}",
        f"Matched-size comparison rows: {summary['matched_size_comparison_rows']}",
        "",
        "CLASSIFICATION — MACRO F1",
        f"U0 Dummy: {m['U0_DUMMY']:.6f}",
        f"U1 TRTR Full: {m['U1_TRTR_FULL']:.6f}",
        f"U2 TSTR SMOTENC: {m['U2_TSTR_SMOTENC']:.6f}",
        f"U3 TSTR CTGAN: {m['U3_TSTR_CTGAN']:.6f}",
        f"U4 TRTR Balanced: {m['U4_TRTR_BALANCED']:.6f}",
        f"U5 TSTR SMOTENC Balanced: {m['U5_TSTR_SMOTENC_BALANCED']:.6f}",
        f"U6 TSTR CTGAN Balanced: {m['U6_TSTR_CTGAN_BALANCED']:.6f}",
        f"U7 Real + SMOTENC: {m['U7_REAL_PLUS_SMOTENC']:.6f}",
        f"U8 Real + CTGAN: {m['U8_REAL_PLUS_CTGAN']:.6f}",
        f"U9 Random Oversampling: {m['U9_REAL_PLUS_RANDOM_OVERSAMPLING']:.6f}",
        "",
        "MINORITY CLASS PERFORMANCE",
        f"Severity 1 Recall/F1 by experiment: {sev1}",
        f"Severity 4 Recall/F1 by experiment: {sev4}",
        "",
        "UTILITY",
        f"SMOTENC TSTR/TRTR ratio: {u['smotenc_tstr_trtr_ratio']}",
        f"CTGAN TSTR/TRTR ratio: {u['ctgan_tstr_trtr_ratio']}",
        f"Best augmentation method: {u['best_augmentation_method']}",
        f"Macro F1 change vs real-only: {u['macro_f1_change_vs_real_only']}",
        f"Fidelity and utility ranking agreement: {u['fidelity_utility_ranking_agreement']}",
        f"Synthetic-only preprocessing sensitivity: {u['synthetic_only_preprocessing_sensitivity']}",
        "",
        "RESOURCE USAGE",
        f"Generation time: {res['generation_seconds']:.2f}s",
        f"Classifier training time: {res['classifier_training_seconds']:.2f}s",
        f"Execution time: {res['execution_seconds']:.2f}s",
        f"Peak RAM: {res['peak_ram_mib']:.2f} MiB",
        "",
        "VALIDATION",
        f"Passed checks: {val['passed_checks']}",
        f"Failed checks: {val['failed_checks']}",
        "Generator retrained: NO",
        "TEST accessed: NO",
        "Hyperparameter tuning: NO",
        "",
        f"FINAL STATUS: {summary['final_status']}",
        "=" * 60,
    ]
    return "\n".join(lines) + "\n"


def write_reports(
    summary: dict,
    metrics_df: pd.DataFrame,
    per_class_df: pd.DataFrame,
    pool_summary_df: pd.DataFrame,
    matched_df: pd.DataFrame,
    aug_df: pd.DataFrame,
    fid_util_df: pd.DataFrame,
) -> dict:
    TASK_DIR.mkdir(parents=True, exist_ok=True)
    term_txt = build_terminal_summary(summary)
    term_path = TASK_DIR / "TASK_16_TERMINAL.txt"
    term_path.write_text(term_txt, encoding="utf-8")

    # Main report
    def _md_table(df: pd.DataFrame, cols: list[str] | None = None) -> str:
        d = df[cols] if cols else df
        hdr = "| " + " | ".join(str(c) for c in d.columns) + " |"
        sep = "| " + " | ".join(["---"] * len(d.columns)) + " |"
        rows = []
        for _, r in d.iterrows():
            vals = []
            for v in r:
                if isinstance(v, float):
                    vals.append(f"{v:.4f}")
                else:
                    vals.append(str(v))
            rows.append("| " + " | ".join(vals) + " |")
        return "\n".join([hdr, sep] + rows)

    u = summary["utility_highlights"]
    report_md = f"""# TASK-16 — Synthetic Data Utility Evaluation: TRTR, TSTR & Augmented Training

## 1. Executive Summary

- **Final Status:** `{summary['final_status']}`
- **Dataset Version:** `{summary['dataset_version']}` (TRAIN=150,000, Outer Guarded VALIDATION=50,000; TEST locked and unopened)
- **Utility Pools Generated (Pre-Evaluation):** SMOTENC `{summary['smotenc_utility_class_counts']}` ({summary['smotenc_budget_status']}), CTGAN `{summary['ctgan_utility_class_counts']}` ({summary['ctgan_budget_status']}), zero generator retraining.
- **Primary Metric (Macro F1 on Outer Guarded VALIDATION):**
  - `U1_TRTR_FULL`: **{summary['macro_f1_by_experiment']['U1_TRTR_FULL']:.4f}** (vs. `U0_DUMMY`: {summary['macro_f1_by_experiment']['U0_DUMMY']:.4f})
  - `U2_TSTR_SMOTENC` (Frozen Real Prep): **{summary['macro_f1_by_experiment']['U2_TSTR_SMOTENC']:.4f}** | `U3_TSTR_CTGAN`: **{summary['macro_f1_by_experiment']['U3_TSTR_CTGAN']:.4f}**
  - Controlled Balanced (`{summary['matched_size_comparison_rows']}`): `U4_TRTR_BALANCED` **{summary['macro_f1_by_experiment']['U4_TRTR_BALANCED']:.4f}** vs. `U5_TSTR_SMOTENC_BALANCED` **{summary['macro_f1_by_experiment']['U5_TSTR_SMOTENC_BALANCED']:.4f}** vs. `U6_TSTR_CTGAN_BALANCED` **{summary['macro_f1_by_experiment']['U6_TSTR_CTGAN_BALANCED']:.4f}**
  - Augmentation (`161,756` rows, matched class distribution): `U7_REAL_PLUS_SMOTENC` **{summary['macro_f1_by_experiment']['U7_REAL_PLUS_SMOTENC']:.4f}**, `U8_REAL_PLUS_CTGAN` **{summary['macro_f1_by_experiment']['U8_REAL_PLUS_CTGAN']:.4f}**, `U9_REAL_PLUS_RANDOM_OVERSAMPLING` **{summary['macro_f1_by_experiment']['U9_REAL_PLUS_RANDOM_OVERSAMPLING']:.4f}**
- **Best Augmentation Method:** `{u['best_augmentation_method']}` ({u['macro_f1_change_vs_real_only']})
- **Fidelity vs. Utility Agreement:** {u['fidelity_utility_ranking_agreement']}

## 2. Scope, Governance & Preprocessing Transparency

- All utility pools were generated exclusively from authorized `FULL_TRAIN` real data (`P0_PRIMARY_B0`, excluding `raw_row_index=2638812` from generator fit only) and checksum-locked **before** opening guarded `VALIDATION`.
- **TRTR / TSTR Terminology:** In TASK-16, "Test on Real" refers strictly to evaluation on the **50,000 outer guarded VALIDATION** records (`Sev 1: 294`, `Sev 2: 43,071`, `Sev 3: 5,550`, `Sev 4: 1,085`). The locked `TEST` partition was never accessed.
- **Frozen Real Preprocessing Disclosure:** Primary TSTR runs (`U2`, `U3`, `U5`, `U6`) are labeled `TSTR_WITH_FROZEN_REAL_PREPROCESSING` because the shared `P0_PRIMARY_B0` imputer and OHE encoder were fitted on real `TRAIN`. Strict synthetic-only learned preprocessing sensitivity runs (`S1_TSTR_SMOTENC_SYNTH_PREP`, `S2_TSTR_CTGAN_SYNTH_PREP`) are reported separately below.
- **Fixed Classifier:** All models used the identical TASK-10/16 `LGBMClassifier` (`objective=multiclass`, `n_estimators=100`, `learning_rate=0.1`, `num_leaves=31`, `random_state=42`, `class_weight=None`, `zero_as_missing=False`, `use_missing=True`), with zero hyperparameter optimization, no early stopping, and no threshold tuning. Note: TASK-10 (`29` features, temporary OHE) is a historical reference and not directly identical to TASK-16 (`35` features / `182` OHE columns).

## 3. Four-Class Utility Pool Generation Summary

{_md_table(pool_summary_df, ['method', 'target_class', 'requested_rows', 'candidate_rows', 'rejected_wrong_class', 'rejected_invalid_domain', 'accepted_rows', 'acceptance_rate', 'budget_shortfall', 'sampling_seconds'])}

## 4. Classification Performance Across All Experiments (Outer VALIDATION)

{_md_table(metrics_df, ['experiment_id', 'preprocessing_scope', 'train_rows', 'n_features', 'macro_f1', 'balanced_accuracy', 'accuracy', 'weighted_f1', 'macro_ovr_roc_auc', 'macro_average_precision', 'macro_trapezoidal_pr_auc'])}

> **Metric Distinction:** `macro_average_precision` (step-wise average precision) and `macro_trapezoidal_pr_auc` (trapezoidal area under the precision-recall curve) are computed and reported separately and are never conflated.

## 5. Controlled Matched-Size Comparison (U4 vs. U5 vs. U6)

{_md_table(matched_df)}

## 6. Augmentation Comparison & Exploratory Paired Bootstrap (U1 vs. U7 / U8 / U9)

{_md_table(aug_df)}

> **Uncertainty Caveat:** The 1,000-replicate stratified paired bootstrap preserves exact VALIDATION class supports (`294 / 43,071 / 5,550 / 1,085`), but temporal/event autocorrelation limits strict i.i.d. inference. These intervals are strictly exploratory and were never used for hyperparameter selection.

## 7. Fidelity (TASK-15) vs. Classification Utility (TASK-16)

{_md_table(fid_util_df)}

## 8. Limitations & Methodological Caveats

1. **Generator Training Dependence:** Both SMOTENC and CTGAN were originally learned from real `TRAIN`; even under `S1/S2` synthetic-only preprocessing, the synthetic records originate from real-fitted generators.
2. **Real-to-Synthetic Prior Shift:** Full-real `U1` reflects the natural imbalanced prior (`67.8%` Severity 2, `0.42%` Severity 1), whereas `U2/U3` train on uniform `25%` per-class synthetic pools (`8,000` rows). Therefore `U4/U5/U6` (`631/class`) is the fair source-quality control.
3. **CTGAN Fit Cap & Rejection Sampling:** CTGAN was fitted on `30,000` capped rows (retaining all Severity 1 & 4) and relies on heavy conditional rejection sampling for Severity 1 (`~1.4–1.5%` acceptance), which alters the effective sampled distribution.
4. **Outer VALIDATION Only:** No `TEST` data was opened; temporal fold augmentation partitions remain reserved for TASK-17–20.
"""
    report_path = TASK_DIR / "TASK_16_REPORT.md"
    report_path.write_text(report_md, encoding="utf-8")

    # Presentation notes (EN / TR)
    pres_md = f"""# TASK-16 Presentation Notes (EN / TR)

## 1. What is TRTR? / TRTR Nedir?
- **EN:** TRTR (*Train on Real, Test on Real*) trains the fixed LightGBM classifier on real `TRAIN` records (`U1` full 150,000 or `U4` balanced 631/class) and evaluates on the real outer guarded `VALIDATION` set (50,000 rows). It establishes the real-data performance ceiling (`U1` Macro F1 = **{summary['macro_f1_by_experiment']['U1_TRTR_FULL']:.4f}**, `U4` Balanced Macro F1 = **{summary['macro_f1_by_experiment']['U4_TRTR_BALANCED']:.4f}**).
- **TR:** TRTR (*Gerçekte Eğit, Gerçekte Test Et*), sabit LightGBM sınıflandırıcısını gerçek `TRAIN` kayıtlarıyla (`U1` tam 150.000 veya `U4` dengeli 631/sınıf) eğitip 50.000 gerçek guarded `VALIDATION` kaydı üzerinde değerlendirir. Gerçek veri tavanını belirler (`U1` Macro F1 = **{summary['macro_f1_by_experiment']['U1_TRTR_FULL']:.4f}**, `U4` Dengeli Macro F1 = **{summary['macro_f1_by_experiment']['U4_TRTR_BALANCED']:.4f}**).

## 2. What is TSTR? / TSTR Nedir?
- **EN:** TSTR (*Train on Synthetic, Test on Real*) trains the identical classifier exclusively on synthetic records (`U2/U3` 2,000/class or `U5/U6` 631/class) and evaluates on the exact same 50,000 real `VALIDATION` records. Primary runs use frozen real preprocessing (`TSTR_WITH_FROZEN_REAL_PREPROCESSING`), complemented by strict synthetic-only preprocessing sensitivity (`S1/S2`).
- **TR:** TSTR (*Sentetikte Eğit, Gerçekte Test Et*), aynı sabit sınıflandırıcıyı yalnızca sentetik kayıtlarla (`U2/U3` 2.000/sınıf veya `U5/U6` 631/sınıf) eğitip aynı 50.000 gerçek `VALIDATION` kaydı üzerinde ölçer. Ana deneyler ortak frozen preprocessing kullanır (`TSTR_WITH_FROZEN_REAL_PREPROCESSING`); ek olarak yalnızca sentetikten öğrenilen ön işleme duyarlılığı (`S1/S2`) ayrı raporlanır.

## 3. Does synthetic data improve classification? / Sentetik veri sınıflandırmayı iyileştiriyor mu?
- **EN:** Compared to real-only `U1` (Macro F1 = **{summary['macro_f1_by_experiment']['U1_TRTR_FULL']:.4f}**), adding +11,756 minority rows yields: `U7_REAL_PLUS_SMOTENC` = **{summary['macro_f1_by_experiment']['U7_REAL_PLUS_SMOTENC']:.4f}**, `U8_REAL_PLUS_CTGAN` = **{summary['macro_f1_by_experiment']['U8_REAL_PLUS_CTGAN']:.4f}**, and `U9_RANDOM_OVERSAMPLING` = **{summary['macro_f1_by_experiment']['U9_REAL_PLUS_RANDOM_OVERSAMPLING']:.4f}**. Best augmentation method: `{u['best_augmentation_method']}` ({u['macro_f1_change_vs_real_only']}).
- **TR:** Yalnız gerçek veriyle eğitilen `U1` (Macro F1 = **{summary['macro_f1_by_experiment']['U1_TRTR_FULL']:.4f}**) ile karşılaştırıldığında +11.756 azınlık kaydı eklendiğinde sonuçlar: `U7_REAL_PLUS_SMOTENC` = **{summary['macro_f1_by_experiment']['U7_REAL_PLUS_SMOTENC']:.4f}**, `U8_REAL_PLUS_CTGAN` = **{summary['macro_f1_by_experiment']['U8_REAL_PLUS_CTGAN']:.4f}**, `U9_RANDOM_OVERSAMPLING` = **{summary['macro_f1_by_experiment']['U9_REAL_PLUS_RANDOM_OVERSAMPLING']:.4f}**. En iyi artırma yöntemi: `{u['best_augmentation_method']}` ({u['macro_f1_change_vs_real_only']}).

## 4. Which synthetic method has higher utility? / Hangi sentetik yöntemin faydası daha yüksek?
- **EN:** Under TSTR, SMOTENC achieves **{summary['macro_f1_by_experiment']['U2_TSTR_SMOTENC']:.4f}** (full) / **{summary['macro_f1_by_experiment']['U5_TSTR_SMOTENC_BALANCED']:.4f}** (balanced) vs. CTGAN **{summary['macro_f1_by_experiment']['U3_TSTR_CTGAN']:.4f}** (full) / **{summary['macro_f1_by_experiment']['U6_TSTR_CTGAN_BALANCED']:.4f}** (balanced). TSTR/TRTR ratios: SMOTENC `{u['smotenc_tstr_trtr_ratio']}`, CTGAN `{u['ctgan_tstr_trtr_ratio']}`.
- **TR:** TSTR altında SMOTENC **{summary['macro_f1_by_experiment']['U2_TSTR_SMOTENC']:.4f}** (tam) / **{summary['macro_f1_by_experiment']['U5_TSTR_SMOTENC_BALANCED']:.4f}** (dengeli), CTGAN ise **{summary['macro_f1_by_experiment']['U3_TSTR_CTGAN']:.4f}** (tam) / **{summary['macro_f1_by_experiment']['U6_TSTR_CTGAN_BALANCED']:.4f}** (dengeli) Macro F1 elde etmiştir. TSTR/TRTR oranları: SMOTENC `{u['smotenc_tstr_trtr_ratio']}`, CTGAN `{u['ctgan_tstr_trtr_ratio']}`.

## 5. Does better fidelity mean better utility? / Daha yüksek sadakat daha yüksek fayda anlamına gelir mi?
- **EN:** {u['fidelity_utility_ranking_agreement']}. While statistical fidelity (TASK-15) and downstream utility (TASK-16) are evaluated on separate pillars without combining them into an arbitrary composite score, comparing both reveals whether distributional closeness translates into better decision boundaries on real validation data.
- **TR:** {u['fidelity_utility_ranking_agreement']}. İstatistiksel sadakat (TASK-15) ile sınıflandırma faydası (TASK-16) yapay bir tek puanda birleştirilmeden ayrı ölçülür; bu karşılaştırma dağılım yakınlığının gerçek karar sınırlarına ne ölçüde yansıdığını gösterir.

## 6. Why did we compare Random Oversampling? / Neden Random Oversampling ile karşılaştırdık?
- **EN:** `U9_REAL_PLUS_RANDOM_OVERSAMPLING` uses the exact same 161,756-row class distribution (`3,155 / 101,674 / 43,079 / 13,848`) by repeating real minority rows without generating new feature combinations. It isolates whether any Macro F1 gain comes from genuine synthetic diversity or simply from shifting class priors.
- **TR:** `U9_REAL_PLUS_RANDOM_OVERSAMPLING`, yeni öznitelik kombinasyonu üretmeden gerçek azınlık satırlarını tekrarlayarak birebir aynı 161.756 satırlık sınıf dağılımını (`3.155 / 101.674 / 43.079 / 13.848`) oluşturur. Böylece Macro F1 kazancının sentetik çeşitlilikten mi yoksa sadece sınıf ağırlığı değişiminden mi kaynaklandığını ayrıştırır.

## 7. What are the limitations of the experiment? / Deneyin sınırlamaları nelerdir?
- **EN:** (1) Fixed untuned LightGBM only (no HPO, no threshold tuning, no Perceptron/TabNet); (2) Evaluation on outer `VALIDATION` (final `TEST` remains locked); (3) Primary TSTR shares real-fitted preprocessing (mitigated by `S1/S2` sensitivity); (4) Severity 1 has only 294 validation records and 631 real TRAIN records; (5) Paired bootstrap assumes i.i.d. rows despite temporal structure.
- **TR:** (1) Yalnızca sabit ve optimize edilmemiş LightGBM kullanılmıştır (HPO, eşik ayarı veya Perceptron/TabNet yok); (2) Değerlendirme outer `VALIDATION` üzerindedir (nihai `TEST` kilitlidir); (3) Ana TSTR ortak gerçek ön işlemeyi paylaşır (`S1/S2` duyarlılığı ile kontrol edilmiştir); (4) Severity 1 yalnızca 294 doğrulama ve 631 gerçek eğitim kaydına sahiptir; (5) Eşleştirilmiş bootstrap zamansal bağımlılık nedeniyle keşifseldir.
"""
    pres_path = TASK_DIR / "TASK_16_PRESENTATION_NOTES.md"
    pres_path.write_text(pres_md, encoding="utf-8")

    return dict(
        terminal=term_path,
        report=report_path,
        presentation_notes=pres_path,
    )
