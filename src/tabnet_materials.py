"""TASK-19 presentation figures (11 PNGs @ 300 DPI), reports, and EN/TR notes."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import pandas as pd

import feature_engineering_io as io

FIG_DIR = io.ROOT / "reports/figures/tabnet"
TASK_DIR = io.ROOT / "reports/tasks"

COLORS = {
    "real": "#2c3e50",
    "w025": "#5dade2",
    "w050": "#8e44ad",
    "smotenc": "#1f77b4",
    "ctgan": "#16a085",
    "ros": "#d35400",
}


def _save(fig, name: str) -> Path:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    p = FIG_DIR / name
    fig.savefig(p, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return p


def _fig01_architecture(selected_arch: str, arch_cfg: dict, param_count: int) -> Path:
    fig, ax = plt.subplots(figsize=(13.6, 5.8))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 6.5)
    ax.axis("off")

    ax.text(7.0, 6.1, "TASK-19: TabNet Multiclass Architecture & Sequential Attention Pipeline",
            ha="center", va="center", fontsize=13.5, fontweight="bold", color="#1a252f")
    ax.text(7.0, 5.7,
            f"Selected Architecture: {selected_arch} (n_d={arch_cfg['n_d']}, n_a={arch_cfg['n_a']}, n_steps={arch_cfg['n_steps']}, params={param_count:,}, sparsemax, 15 epochs CPU)",
            ha="center", va="center", fontsize=9.5, color="#555555")

    def _box(x, y, w, h, title, body, fc, ec):
        ax.add_patch(patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.12", facecolor=fc, edgecolor=ec, lw=1.4))
        ax.text(x + w / 2, y + h - 0.24, title, ha="center", va="top", fontsize=9.2, fontweight="bold", color="#1a252f")
        ax.text(x + w / 2, y + h / 2 - 0.14, body, ha="center", va="center", fontsize=8.0, color="#222222")

    _box(0.3, 3.2, 2.9, 1.95, "P3_TABNET Dense Input",
         "35 Primary / 26 No-Weather\n- 8 Nominal IDs (0=Unknown)\n- 12 Binary Boolean (0/1)\n- 9 Scaled Numerical\n- 6 Unscaled Cyclical\nfloat32, exact cat IDs", "#ebf5fb", "#1f77b4")
    _box(0.3, 0.8, 2.9, 1.85, "Categorical Embeddings",
         "cat_emb_dim = 2 per nominal\nFold-isolated cat_dims\n(No Full-TRAIN vocab leak)\nConcatenated with num/bool", "#f5eef8", "#8e44ad")

    _box(4.0, 1.85, 3.3, 2.75, "TabNet Sequential Attention\n(3 Decision Steps, Sparsemax)",
         "Step 1 -> Sparsemax Mask M[1]\nStep 2 -> Prior gamma=1.3 -> M[2]\nStep 3 -> Prior gamma=1.3 -> M[3]\nFeature Transformer:\n2 Shared + 2 Indep. GLU blocks\nGhost BatchNorm (vbs=256)\nSparsity penalty: lambda=0.001", "#e8f8f5", "#16a085")

    _box(8.1, 3.2, 2.6, 1.95, "Explicit Loss Weighting",
         "weights=0 (no sampling)\nCrossEntropyLoss(weight=w)\nexponent in [0.0, 0.25, 0.50]\nNormalized mean weight = 1\n15 fixed epochs, drop_last=False", "#fef5e7", "#d35400")
    _box(8.1, 0.8, 2.6, 1.85, "Input-Level Masks",
         "explain(X) native reduction\n35 / 26 original feature dims\n1,000 Uniform + Minority\ndiagnostic masks for TASK-23", "#f4f6f7", "#2c3e50")

    _box(11.4, 1.3, 2.3, 3.5, "Outer VALIDATION\n(50,000 Real)",
         "Transform ONLY\nSev1: 294 | Sev2: 43,071\nSev3: 5,550 | Sev4: 1,085\n\n9 Full-TRAIN Models\nOOF saved for TASK-20\n\nTEST: LOCKED", "#fdedec", "#c0392b")

    akw = dict(arrowstyle="->", lw=1.4, color="#34495e", mutation_scale=13)
    ax.annotate("", xy=(3.98, 3.7), xytext=(3.22, 4.15), arrowprops=akw)
    ax.annotate("", xy=(3.98, 2.6), xytext=(3.22, 1.75), arrowprops=akw)
    ax.annotate("", xy=(8.08, 4.1), xytext=(7.32, 3.6), arrowprops=akw)
    ax.annotate("", xy=(8.08, 1.75), xytext=(7.32, 2.6), arrowprops=akw)
    ax.annotate("", xy=(11.38, 2.5), xytext=(10.72, 3.8), arrowprops=akw)
    return _save(fig, "01_tabnet_architecture.png")


def _fig02_arch_comparison(arch_df: pd.DataFrame) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.9))
    archs = arch_df["architecture"].tolist()
    x = np.arange(len(archs))
    w = 0.22

    # Left: Fold Macro F1 + Mean
    f_cols = [("fold1_macro_f1", "FOLD_1", "#1f77b4"), ("fold2_macro_f1", "FOLD_2", "#16a085"),
              ("fold3_macro_f1", "FOLD_3", "#d35400"), ("mean_eval_macro_f1", "3-Fold Mean", "#2c3e50")]
    for i, (col, lbl, clr) in enumerate(f_cols):
        bars = axes[0].bar(x + (i - 1.5) * w, arch_df[col], w, label=lbl, color=clr)
        for bar in bars:
            h = bar.get_height()
            axes[0].text(bar.get_x() + bar.get_width() / 2, h + 0.005, f"{h:.3f}", ha="center", va="bottom", fontsize=7.8)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([f"{a}\n(params={int(p):,})" for a, p in zip(archs, arch_df["parameter_count"])], fontsize=9.2)
    axes[0].set_ylabel("Temporal Fold Evaluation Macro F1", fontsize=10)
    axes[0].set_ylim(0, float(arch_df[["fold1_macro_f1", "fold2_macro_f1", "fold3_macro_f1", "mean_eval_macro_f1"]].max().max()) + 0.09)
    axes[0].set_title("Controlled Architecture Comparison (Real-Only 3-Fold CV)", fontsize=11, fontweight="bold")
    axes[0].legend(frameon=True, fontsize=8.5, ncol=2)

    # Right: Balanced Accuracy & Fit Time
    b1 = axes[1].bar(x - 0.18, arch_df["mean_eval_balanced_accuracy"], 0.32, label="Mean Balanced Accuracy", color="#16a085")
    b2 = axes[1].bar(x + 0.18, arch_df["pooled_oof_macro_f1"], 0.32, label="Pooled OOF Macro F1", color="#8e44ad")
    for bars in [b1, b2]:
        for bar in bars:
            h = bar.get_height()
            axes[1].text(bar.get_x() + bar.get_width() / 2, h + 0.006, f"{h:.3f}", ha="center", va="bottom", fontsize=8.2)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([f"{a}\n(fit={t:.1f}s)" for a, t in zip(archs, arch_df["total_3fold_fit_seconds"])], fontsize=9.2)
    axes[1].set_ylabel("Score", fontsize=10)
    axes[1].set_ylim(0, float(arch_df[["mean_eval_balanced_accuracy", "pooled_oof_macro_f1"]].max().max()) + 0.10)
    axes[1].set_title("Secondary CV Metrics & 3-Fold CPU Fit Time", fontsize=11, fontweight="bold")
    axes[1].legend(frameon=True, fontsize=8.5)

    for ax in axes:
        ax.grid(axis="y", alpha=0.25)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.tight_layout()
    return _save(fig, "02_architecture_comparison.png")


def _fig03_epoch_curves(epoch_df: pd.DataFrame, selected_arch: str) -> Path:
    sub = epoch_df[(epoch_df["experiment_id"] == "T19-01_REAL_B0") & (epoch_df["architecture"] == selected_arch)].copy()
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.9))
    f_colors = {"FOLD_1": "#1f77b4", "FOLD_2": "#16a085", "FOLD_3": "#d35400"}
    for fid, clr in f_colors.items():
        d = sub[sub["fold_id"] == fid].sort_values("epoch")
        axes[0].plot(d["epoch"], d["train_objective_loss"], linestyle="--", alpha=0.6, color=clr, label=f"{fid} Train Obj Loss")
        axes[0].plot(d["epoch"], d["eval_logloss"], linestyle="-", lw=2.0, color=clr, label=f"{fid} Eval LogLoss")
        axes[1].plot(d["epoch"], d["eval_macro_f1"], linestyle="-", marker="o", ms=4.0, lw=2.0, color=clr, label=f"{fid} Eval Macro F1")
        axes[1].plot(d["epoch"], d["eval_balanced_accuracy"], linestyle="--", alpha=0.65, color=clr, label=f"{fid} Eval BalAcc")

    axes[0].set_xlabel("Epoch (Fixed 15, No Early Stopping)", fontsize=10)
    axes[0].set_ylabel("Loss (Train incl. Sparsity Penalty vs Eval Unweighted LogLoss)", fontsize=9.2)
    axes[0].set_title(f"{selected_arch}: Training Objective Loss vs. Fold Eval LogLoss", fontsize=10.8, fontweight="bold")
    axes[0].legend(fontsize=7.8, ncol=2, frameon=True)

    axes[1].set_xlabel("Epoch (Fixed 15, No Early Stopping)", fontsize=10)
    axes[1].set_ylabel("Fold Evaluation Score", fontsize=10)
    axes[1].set_title(f"{selected_arch}: Fold Eval Macro F1 & Balanced Accuracy", fontsize=10.8, fontweight="bold")
    axes[1].legend(fontsize=7.8, ncol=2, frameon=True)

    for ax in axes:
        ax.set_xticks(range(1, 16, 2))
        ax.grid(alpha=0.25)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.tight_layout()
    return _save(fig, "03_epoch_learning_curves.png")


def _fig04_temporal_folds(fold_df: pd.DataFrame) -> Path:
    exps = ["T19-01_REAL_B0", "T19-02_WEIGHT_025", "T19-03_WEIGHT_050", "T19-04_SMOTENC", "T19-05_CTGAN", "T19-06_ROS"]
    short = ["T19-01\nReal B0", "T19-02\ng=0.25", "T19-03\ng=0.50", "T19-04\nSMOTENC", "T19-05\nCTGAN", "T19-06\nROS"]
    folds = ["FOLD_1", "FOLD_2", "FOLD_3"]
    f_colors = ["#1f77b4", "#16a085", "#d35400"]
    f_labels = ["FOLD_1 (Sev1=5)", "FOLD_2 (Sev1=2)", "FOLD_3 (Sev1=599)"]
    x = np.arange(len(exps))
    w = 0.24

    fig, ax = plt.subplots(figsize=(11.8, 5.2))
    for i, (fid, clr, lbl) in enumerate(zip(folds, f_colors, f_labels)):
        vals = [float(fold_df.loc[(fold_df["experiment_id"] == e) & (fold_df["fold_id"] == fid), "eval_macro_f1"].iloc[0]) for e in exps]
        ax.bar(x + (i - 1) * w, vals, w, label=lbl, color=clr, alpha=0.88)
    means = [float(fold_df.loc[fold_df["experiment_id"] == e, "eval_macro_f1"].mean()) for e in exps]
    ax.plot(x, means, color="#2c3e50", marker="D", lw=2.0, ms=6.5, label="3-Fold Equal-Weight Mean", zorder=5)
    for xi, m in zip(x, means):
        ax.text(xi, m + 0.008, f"{m:.3f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(short, fontsize=9.2)
    ax.set_ylabel("Temporal Fold Evaluation Macro F1", fontsize=10)
    ax.set_ylim(0, float(fold_df["eval_macro_f1"].max()) + 0.09)
    ax.set_title("TabNet Temporal Fold Performance Across Strategies (T19-01..06)", fontsize=12, fontweight="bold")
    ax.legend(frameon=True, fontsize=8.6, ncol=2)
    ax.grid(axis="y", alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    return _save(fig, "04_temporal_fold_performance.png")


def _fig05_strategy_comparison(val_df: pd.DataFrame) -> Path:
    exps = val_df["experiment_id"].tolist()
    short = [e.replace("T19-", "T").replace("_", "\n", 1) for e in exps]
    x = np.arange(len(exps))
    w = 0.28

    fig, ax = plt.subplots(figsize=(13.4, 5.4))
    b1 = ax.bar(x - w, val_df["macro_f1"], w, label="Macro F1 (Primary)", color="#1f77b4")
    ax.bar(x, val_df["balanced_accuracy"], w, label="Balanced Accuracy", color="#16a085")
    ax.bar(x + w, val_df["macro_average_precision"], w, label="Macro Avg Precision", color="#e67e22")
    for bar in b1:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.006, f"{h:.3f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")

    ax.axhline(0.313957, color="#2c3e50", linestyle="--", lw=1.3, label="TASK-18 Optimized LightGBM Real-Only (0.3140)")
    ax.axhline(0.263042, color="#c0392b", linestyle=":", lw=1.3, label="TASK-17 Best Perceptron (0.2630)")
    ax.set_xticks(x)
    ax.set_xticklabels(short, fontsize=8.2)
    ax.set_ylabel("Outer Guarded VALIDATION Score (n=50,000)", fontsize=10)
    ax.set_ylim(0, max(float(val_df[["macro_f1", "balanced_accuracy", "macro_average_precision"]].max().max()), 0.35) + 0.12)
    ax.set_title("TASK-19 All 9 Full-TRAIN TabNet Models on Outer VALIDATION", fontsize=12.5, fontweight="bold")
    ax.legend(frameon=True, fontsize=8.3, ncol=2)
    ax.grid(axis="y", alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    return _save(fig, "05_training_strategy_comparison.png")


def _fig06_minority_pr(per_class_df: pd.DataFrame) -> Path:
    exps = list(dict.fromkeys(per_class_df["experiment_id"].tolist()))
    short = [e.split("_")[0].replace("T19-", "T") for e in exps]
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2))
    for ax, sev in zip(axes, [1, 4]):
        sub = per_class_df[per_class_df["severity_class"] == sev].set_index("experiment_id").loc[exps].reset_index()
        x = np.arange(len(exps))
        w = 0.26
        ax.bar(x - w, sub["precision"], w, label="Precision", color="#8e44ad")
        b2 = ax.bar(x, sub["recall"], w, label="Recall", color="#1f77b4")
        ax.bar(x + w, sub["f1"], w, label="F1-Score", color="#16a085")
        for bar in b2:
            h = bar.get_height()
            if h > 0.005:
                ax.text(bar.get_x() + bar.get_width() / 2, h + 0.008, f"{h:.2f}", ha="center", va="bottom", fontsize=7.2)
        ax.set_xticks(x)
        ax.set_xticklabels(short, fontsize=8.5)
        ax.set_ylim(0, min(1.05, max(float(sub[["precision", "recall", "f1"]].max().max()) + 0.14, 0.25)))
        ax.set_title(f"Severity {sev} Precision, Recall & F1 (Support={int(sub['support'].iloc[0]):,})", fontsize=11, fontweight="bold")
        ax.legend(frameon=True, fontsize=8.5)
        ax.grid(axis="y", alpha=0.3)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[0].set_ylabel("Validation Score", fontsize=10)
    fig.tight_layout()
    return _save(fig, "06_minority_class_precision_and_recall.png")


def _fig07_confusion_grid(val_results: dict) -> Path:
    exps = list(val_results.keys())
    fig, axes = plt.subplots(3, 3, figsize=(12.6, 11.2))
    im = None
    for ax, eid in zip(axes.flat, exps):
        cm_norm = np.array(val_results[eid]["metrics"]["confusion_matrix_normalized"], dtype=float)
        im = ax.imshow(cm_norm, vmin=0.0, vmax=1.0, cmap="Blues")
        ax.set_title(eid, fontsize=9.8, fontweight="bold")
        ax.set_xticks([0, 1, 2, 3])
        ax.set_yticks([0, 1, 2, 3])
        ax.set_xticklabels(["1", "2", "3", "4"], fontsize=8.5)
        ax.set_yticklabels(["1", "2", "3", "4"], fontsize=8.5)
        ax.set_xlabel("Predicted", fontsize=8.5)
        ax.set_ylabel("True", fontsize=8.5)
        for r in range(4):
            for c in range(4):
                val = cm_norm[r, c]
                ax.text(c, r, f"{val:.2f}", ha="center", va="center", fontsize=8.0,
                        color="white" if val > 0.55 else "#1a252f")
    fig.suptitle("TabNet Row-Normalized Confusion Matrix Grid (Outer VALIDATION, n=50,000)", fontsize=13, fontweight="bold", y=0.995)
    fig.subplots_adjust(right=0.90, hspace=0.42, wspace=0.28)
    cbar_ax = fig.add_axes([0.92, 0.15, 0.02, 0.72])
    fig.colorbar(im, cax=cbar_ax, label="Row-Normalized Recall / Rate")
    return _save(fig, "07_normalized_confusion_matrix_grid.png")


def _fig08_roc_curves(val_results: dict) -> Path:
    exps = [
        ("T19-01_REAL_B0", "T19-01 Real B0", COLORS["real"], "-"),
        ("T19-02_WEIGHT_025", "T19-02 g=0.25", COLORS["w025"], "--"),
        ("T19-03_WEIGHT_050", "T19-03 g=0.50", COLORS["w050"], "-."),
        ("T19-04_SMOTENC", "T19-04 SMOTENC", COLORS["smotenc"], "-"),
        ("T19-05_CTGAN", "T19-05 CTGAN", COLORS["ctgan"], ":"),
        ("T19-06_ROS", "T19-06 ROS", COLORS["ros"], "--"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11.8, 9.2))
    for ax, c in zip(axes.flat, [1, 2, 3, 4]):
        ax.plot([0, 1], [0, 1], color="#bdc3c7", linestyle="--", lw=1.0)
        for eid, lbl, clr, ls in exps:
            rc = val_results[eid]["metrics"]["roc_curves"][c]
            ax.plot(rc["fpr"], rc["tpr"], color=clr, linestyle=ls, lw=1.7, label=f"{lbl} (AUC={rc['auc']:.3f})")
        ax.set_title(f"OvR ROC Curve — Severity {c}", fontsize=11, fontweight="bold")
        ax.set_xlabel("False Positive Rate", fontsize=9.5)
        ax.set_ylabel("True Positive Rate", fontsize=9.5)
        ax.legend(loc="lower right", fontsize=8.0, frameon=True)
        ax.grid(alpha=0.25)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.suptitle("TabNet Class-Wise OvR ROC Curves (Outer VALIDATION)", fontsize=12.5, fontweight="bold", y=0.99)
    fig.tight_layout()
    return _save(fig, "08_ovr_roc_curves.png")


def _fig09_pr_curves(val_results: dict) -> Path:
    exps = [
        ("T19-01_REAL_B0", "T19-01 Real B0", COLORS["real"], "-"),
        ("T19-02_WEIGHT_025", "T19-02 g=0.25", COLORS["w025"], "--"),
        ("T19-03_WEIGHT_050", "T19-03 g=0.50", COLORS["w050"], "-."),
        ("T19-04_SMOTENC", "T19-04 SMOTENC", COLORS["smotenc"], "-"),
        ("T19-05_CTGAN", "T19-05 CTGAN", COLORS["ctgan"], ":"),
        ("T19-06_ROS", "T19-06 ROS", COLORS["ros"], "--"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11.8, 9.2))
    for ax, c in zip(axes.flat, [1, 2, 3, 4]):
        for eid, lbl, clr, ls in exps:
            pc = val_results[eid]["metrics"]["pr_curves"][c]
            ax.plot(pc["recall"], pc["precision"], color=clr, linestyle=ls, lw=1.7,
                    label=f"{lbl} (AP={pc['ap']:.3f}, trap={pc['trap_pr_auc']:.3f})")
        ax.set_title(f"Precision-Recall Curve — Severity {c}", fontsize=11, fontweight="bold")
        ax.set_xlabel("Recall", fontsize=9.5)
        ax.set_ylabel("Precision", fontsize=9.5)
        ax.set_xlim(0, 1.0)
        ax.set_ylim(0, 1.05)
        ax.legend(loc="upper right", fontsize=7.6, frameon=True)
        ax.grid(alpha=0.25)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.suptitle("TabNet Precision-Recall Curves (AP & Trapezoidal PR-AUC Shown Separately)", fontsize=12.5, fontweight="bold", y=0.99)
    fig.tight_layout()
    return _save(fig, "09_precision_recall_curves.png")


def _fig10_global_fi(fi_df: pd.DataFrame, cv_selected_id: str) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.8))
    pairs = [("T19-01_REAL_B0", "T19-01 Real-Only Reference"), (cv_selected_id, f"CV-Selected ({cv_selected_id})")]
    for ax, (eid, title) in zip(axes, pairs):
        sub = fi_df[fi_df["experiment_id"] == eid].sort_values("importance_share_pct", ascending=False).head(15).iloc[::-1]
        ax.barh(sub["feature_name"], sub["importance_share_pct"], color="#16a085" if eid != "T19-01_REAL_B0" else "#1f77b4", alpha=0.9)
        for i, v in enumerate(sub["importance_share_pct"]):
            ax.text(v + 0.3, i, f"{v:.1f}%", va="center", fontsize=8.2)
        ax.set_xlabel("TabNet Global Feature Importance Share (%)", fontsize=10)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.grid(axis="x", alpha=0.25)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.suptitle("TabNet Global Feature Importance (Attention-Based, Non-Causal; Full Comparison in TASK-23)", fontsize=12, fontweight="bold", y=0.99)
    fig.tight_layout()
    return _save(fig, "10_global_feature_importance.png")


def _fig11_attention_heatmaps(mask_payload: dict, model_label: str) -> Path:
    """Plot mean attention intensity per feature across the 3 decision steps + sample heatmap."""
    feature_names = mask_payload["feature_names"]
    step_masks = mask_payload["step_masks"]
    n_steps = len(step_masks)
    mean_by_step = np.vstack([step_masks[s].mean(axis=0) for s in range(n_steps)])  # (3, 35)
    # Sort top 15 features by total mean attention across steps
    order = np.argsort(mean_by_step.sum(axis=0))[::-1][:15]
    top_names = [feature_names[i] for i in order]
    top_mat = mean_by_step[:, order]

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.6), gridspec_kw={"width_ratios": [1.1, 1.3]})
    im1 = axes[0].imshow(top_mat.T, aspect="auto", cmap="YlGnBu", vmin=0.0)
    axes[0].set_xticks(range(n_steps))
    axes[0].set_xticklabels([f"Step {s+1}" for s in range(n_steps)], fontsize=9.5)
    axes[0].set_yticks(range(len(top_names)))
    axes[0].set_yticklabels(top_names, fontsize=8.8)
    axes[0].set_title(f"Mean Decision-Step Attention (Top 15 Features)\n{model_label} (Uniform n=1,000)", fontsize=10.5, fontweight="bold")
    for r in range(len(top_names)):
        for c in range(n_steps):
            v = top_mat[c, r]
            axes[0].text(c, r, f"{v:.3f}", ha="center", va="center", fontsize=7.8,
                         color="white" if v > 0.55 * float(top_mat.max()) else "#1a252f")
    fig.colorbar(im1, ax=axes[0], label="Mean Mask Weight")

    # Right: First 30 uniform validation samples across Top 15 features (aggregated M_explain normalized)
    sample_mat = mask_payload["m_explain_normalized"][:30, :][:, order]
    im2 = axes[1].imshow(sample_mat, aspect="auto", cmap="viridis", vmin=0.0)
    axes[1].set_xticks(range(len(top_names)))
    axes[1].set_xticklabels(top_names, rotation=45, ha="right", fontsize=8.2)
    axes[1].set_ylabel("Validation Sample Index (First 30 of 1,000)", fontsize=9.5)
    axes[1].set_title(f"Instance-Level Normalized Attention Mask (Sparsemax)\n{model_label}", fontsize=10.5, fontweight="bold")
    fig.colorbar(im2, ax=axes[1], label="Normalized Mask Weight")

    fig.tight_layout()
    return _save(fig, "11_decision_step_attention_mask_heatmaps.png")


def generate_all_tabnet_figures(
    selected_arch: str,
    arch_cfg: dict,
    param_count: int,
    cv_selected_id: str,
    arch_df: pd.DataFrame,
    epoch_df: pd.DataFrame,
    fold_df: pd.DataFrame,
    val_df: pd.DataFrame,
    per_class_df: pd.DataFrame,
    fi_df: pd.DataFrame,
    val_results: dict,
    heatmap_mask_payload: dict,
) -> list[Path]:
    return [
        _fig01_architecture(selected_arch, arch_cfg, param_count),
        _fig02_arch_comparison(arch_df),
        _fig03_epoch_curves(epoch_df, selected_arch),
        _fig04_temporal_folds(fold_df),
        _fig05_strategy_comparison(val_df),
        _fig06_minority_pr(per_class_df),
        _fig07_confusion_grid(val_results),
        _fig08_roc_curves(val_results),
        _fig09_pr_curves(val_results),
        _fig10_global_fi(fi_df, cv_selected_id),
        _fig11_attention_heatmaps(heatmap_mask_payload, cv_selected_id),
    ]


def build_terminal_summary(summary: dict) -> str:
    cv = summary["temporal_cv"]
    val = summary["outer_validation"]
    ex = summary["explainability"]
    res = summary["resource_usage"]
    chk = summary["validation"]
    lines = [
        "=" * 60,
        "TASK-19 — TABNET TRAINING",
        "=" * 60,
        f"Dataset version: {summary['dataset_version']}",
        f"TabNet / PyTorch versions: {summary['versions']['pytorch_tabnet']} / {summary['versions']['torch']}",
        "Device: cpu (max 4 intra-op threads)",
        f"Selected architecture: {summary['selected_architecture']} ({summary['selected_arch_params']})",
        f"Actual epochs: {summary['actual_epochs']}",
        f"Parameter count: {summary['parameter_count']:,}",
        "",
        "TEMPORAL CV",
        f"Compact Macro F1: {cv['compact_macro_f1']:.6f}",
        f"Medium Macro F1: {cv['medium_macro_f1']:.6f}",
        f"Selected real-only configuration: {cv['selected_real_only']}",
        f"Best weighting strategy: {cv['best_weighting_strategy']}",
        f"Best augmentation strategy: {cv['best_augmentation_strategy']}",
        f"Overall CV-selected strategy: {cv['overall_cv_selected_strategy']}",
        "",
        "OUTER VALIDATION",
        f"Nine experiment Macro F1 scores: {val['nine_macro_f1_str']}",
        f"Best observed validation strategy: {val['best_observed_validation_strategy']}",
        f"CV-selected strategy performance: {val['cv_selected_performance']}",
        f"Severity 1 Precision / Recall / F1 / TP / FP: {val['severity_1']}",
        f"Severity 4 Precision / Recall / F1: {val['severity_4']}",
        "",
        "EXPLAINABILITY",
        f"Global feature importance: {ex['top_global_features']}",
        f"Attention mask dimensions: {ex['mask_dimensions']}",
        f"Decision steps: {ex['decision_steps']}",
        f"Mask artifacts saved: {ex['mask_artifacts_saved']}",
        "",
        "COMPARISON",
        "Perceptron historical results: CV=0.293140, Best Validation=0.263042 (Real B0)",
        "LightGBM historical results: Real-only CV=0.366768 / Val=0.313957; CV-sel g=0.50 CV=0.379166 / Val=0.305674; Best Val ROS=0.315822",
        f"TabNet results: Real-only CV={cv['selected_real_only_f1']:.6f} / Val={val['real_b0_val_f1']:.6f}; CV-sel Val={val['cv_selected_val_f1']:.6f}; Best Val={val['best_observed_val_f1']:.6f}",
        "Model family winner: NOT_FINALIZED",
        "",
        "RESOURCE USAGE",
        f"Pilot time: {res['pilot_seconds']:.2f}s",
        f"Total training time: {res['total_training_seconds']:.2f}s",
        f"Execution time: {res['execution_seconds']:.2f}s",
        f"Peak RAM: {res['peak_ram_mib']:.2f} MiB",
        "",
        "VALIDATION",
        f"Passed checks: {chk['passed_checks']}",
        f"Failed checks: {chk['failed_checks']}",
        "TEST accessed: NO",
        "",
        f"FINAL STATUS: {summary['final_status']}",
        "=" * 60,
    ]
    return "\n".join(lines) + "\n"


def write_tabnet_reports(
    summary: dict,
    arch_df: pd.DataFrame,
    fold_df: pd.DataFrame,
    val_df: pd.DataFrame,
    per_class_df: pd.DataFrame,
    strat_df: pd.DataFrame,
    fi_df: pd.DataFrame,
    mask_df: pd.DataFrame,
) -> dict:
    TASK_DIR.mkdir(parents=True, exist_ok=True)
    term_txt = build_terminal_summary(summary)
    term_path = TASK_DIR / "TASK_19_TERMINAL.txt"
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

    cv = summary["temporal_cv"]
    val = summary["outer_validation"]
    sev1_df = per_class_df[per_class_df["severity_class"] == 1][
        ["experiment_id", "support", "predicted_count", "tp", "fp", "fn", "fpr", "precision", "recall", "f1", "ovr_roc_auc", "average_precision"]
    ]
    top_fi = fi_df[fi_df["experiment_id"] == "T19-01_REAL_B0"].sort_values("importance_share_pct", ascending=False).head(15)

    report_md = f"""# TASK-19 — TabNet Training & Attention Mask Preparation

## 1. Executive Summary

- **Final Status:** `{summary['final_status']}`
- **Selected Architecture (Controlled 2-Config Real-Only Temporal CV):** `{summary['selected_architecture']}` (`{summary['selected_arch_params']}`, `{summary['parameter_count']:,}` parameters, `15` fixed epochs, `drop_last=False`, `weights=0`, explicit `CrossEntropyLoss`).
- **Pre-Validation CV Selections:**
  - Best weighting strategy: `{cv['best_weighting_strategy']}`
  - Best augmentation strategy: `{cv['best_augmentation_strategy']}`
  - Overall CV-selected strategy (`T19-01..06`): `{cv['overall_cv_selected_strategy']}`
- **Outer Guarded VALIDATION (`n=50,000`):** Best observed strategy = `{val['best_observed_validation_strategy']}`; `T19-01_REAL_B0` = **{val['real_b0_val_f1']:.4f}**.
- **Governance:** `TEST` never accessed; no outer VALIDATION tuning or early stopping; independent full retraining determinism: `NOT_MEASURED`; `Model family winner: NOT_FINALIZED`.

## 2. CPU Feasibility Pilot & Loss / Weighting Semantics

- **Pilot:** 2-epoch CPU feasibility runs on `FOLD_1` (`60,000` rows) for both `T19-A_COMPACT` and `T19-B_MEDIUM` completed in `{summary['resource_usage']['pilot_seconds']:.2f}s` (projected full-plan training time `{summary['pilot']['projected_full_plan_minutes']:.1f}` min, well inside the 60-minute budget). Pilot models were discarded.
- **Weighting Semantics Verified in Source:** `pytorch-tabnet 4.1.0` uses `weights` for `WeightedRandomSampler` subsampling. We set `weights=0` and applied explicit normalized `torch.nn.CrossEntropyLoss(weight=w)` aligned with `classes_=[1,2,3,4]` (`target_mapper={{1:0, 2:1, 3:2, 4:3}}`).
- **Training Objective Loss Semantics:** TabNet's reported training `loss` combines CrossEntropyLoss with `-lambda_sparse * M_loss` (`lambda_sparse=0.001`), whereas fold evaluation `eval_logloss` is unweighted multiclass log loss.

## 3. Controlled Architecture Comparison (Real-Only 3-Fold CV — Not Comprehensive HPO)

{_md_table(arch_df)}

## 4. Outer Guarded VALIDATION Results (All 9 Full-TRAIN Models)

> `T19-07_REAL_A1`, `T19-08_NO_WEATHER` (`26` features), and `T19-09_GUARDED_B0` are full-TRAIN control experiments (`temporal CV = NOT_RUN_CONTROL_FULL_TRAIN_ONLY`).

{_md_table(val_df, ['experiment_id', 'pipeline_id', 'temporal_cv_status', 'train_rows', 'n_features', 'macro_f1', 'balanced_accuracy', 'multiclass_log_loss', 'macro_ovr_roc_auc', 'macro_average_precision', 'macro_trapezoidal_pr_auc'])}

## 5. Severity 1 Minority Diagnostics

{_md_table(sev1_df)}

## 6. Strategy Comparison vs. `T19-01_REAL_B0`

{_md_table(strat_df)}

## 7. Global Feature Importance & Attention Mask Summary

> `pytorch-tabnet 4.1.0`'s `explain()` already performs input-level reduction via `reducing_matrix` (`35` Primary / `26` No-Weather); no second aggregation was applied. Attention masks are **not** causal importance or Shapley attributions. Minority-focused diagnostic masks are strictly separate from uniform population masks.

### Top 15 Global Features (`T19-01_REAL_B0`)
{_md_table(top_fi, ['feature_name', 'importance_raw', 'importance_share_pct'])}

### Attention Mask Sparsity & Row-Sum Diagnostics (Excerpt)
{_md_table(mask_df.head(12))}
"""
    report_path = TASK_DIR / "TASK_19_REPORT.md"
    report_path.write_text(report_md, encoding="utf-8")

    pres_md = f"""# TASK-19 Presentation Notes — TabNet (EN / TR)

## 1. How Does TabNet Work? / TabNet Nasıl Çalışır?
- **EN:** TabNet is a deep neural architecture purpose-built for tabular data. It processes raw/scaled numerical features and learned categorical embeddings through sequential decision steps (`n_steps=3`), using sparsemax attention masks to select a sparse subset of features at each step and aggregating step representations into final class logits.
- **TR:** TabNet, tablosal veriler için tasarlanmış derin öğrenme mimarisidir. Sayısal öznitelikleri ve kategorik gömülmeleri (*embeddings*) sıralı karar adımlarından (`n_steps=3`) geçirir; her adımda `sparsemax` dikkat maskesiyle seyrek bir öznitelik alt kümesi seçer.

## 2. What Is Sequential Attention? / Sıralı Dikkat (Sequential Attention) Nedir?
- **EN:** At each decision step, an attentive transformer generates a sparse feature mask conditioned on the previous step's representation and a prior-scale relaxation factor (`gamma=1.3`), encouraging subsequent steps to focus on complementary features rather than repeating the same columns.
- **TR:** Her karar adımında dikkat dönüştürücüsü, önceki adımın çıktısına ve öncelik gevşetme katsayısına (`gamma=1.3`) bağlı olarak yeni bir seyrek maske üretir; böylece farklı adımlar birbirini tamamlayan özniteliklere odaklanır.

## 3. Why Did We Use Categorical Embeddings? / Neden Kategorik Gömülme (Embeddings) Kullandık?
- **EN:** Instead of 182 sparse one-hot columns, TabNet maps each of the 8 nominal features (`State`, `Weather_Condition`, `Wind_Direction`, etc.) into a dense 2D learned vector (`cat_emb_dim=2`), keeping the input compact (`35` features; `26` for No-Weather) with fold-isolated vocabularies and `0` reserved for unseen categories.
- **TR:** 182 sütunlu seyrek One-Hot yerine 8 nominal öznitelik 2 boyutlu öğrenilebilir yoğun vektörlere (`cat_emb_dim=2`) eşlenir; giriş `35` (`No-Weather` için `26`) özellikte tutulur ve `0` indeksi bilinmeyen kategoriler için ayrılır.

## 4. What Are Decision-Step Feature Masks? / Karar Adımı Öznitelik Maskeleri Nedir?
- **EN:** `explain()` returns per-sample, per-step sparse attention weights reduced back to the original 35/26 input features, showing which features the network attended to at Steps 1, 2, and 3. Attention masks provide local/global interpretability diagnostics for TASK-23, but do **not** prove causality.
- **TR:** `explain()` fonksiyonu her örnek ve her karar adımı için özgün 35/26 özniteliğe indirgenmiş seyrek dikkat ağırlıkları üretir. Bu maskeler TASK-23 açıklanabilirlik karşılaştırması için saklanmıştır ancak nedensellik kanıtı değildir.

## 5. How Many Epochs & Which Architecture Won? / Kaç Epoch ve Hangi Mimari Seçildi?
- **EN:** Both `T19-A_COMPACT` (`n_d=8, n_a=8`) and `T19-B_MEDIUM` (`n_d=16, n_a=16`) were trained for a fixed **15 epochs** (no early stopping, `batch_size=2048`, `virtual_batch_size=256`). **`{summary['selected_architecture']}`** won real-only 3-fold temporal CV (`Compact={cv['compact_macro_f1']:.4f}` vs. `Medium={cv['medium_macro_f1']:.4f}`).
- **TR:** Hem Kompakt (`n_d=n_a=8`) hem Orta (`n_d=n_a=16`) mimari sabit **15 epoch** eğitilmiştir. Gerçek-only 3-fold zamansal CV'de **`{summary['selected_architecture']}`** (`Compact={cv['compact_macro_f1']:.4f}`, `Medium={cv['medium_macro_f1']:.4f}`) seçilmiştir.

## 6. Weighting & Augmentation Impact / Ağırlıklandırma ve Artırmanın Etkisi
- **EN:** Explicit class-weighted CrossEntropyLoss (`exponent=0.25, 0.50`, `weights=0`) and existing augmentation (`SMOTENC`, `CTGAN Extended`, `ROS`) were tested at locked architecture. Best CV strategy: `{cv['overall_cv_selected_strategy']}`; best outer validation strategy: `{val['best_observed_validation_strategy']}`.
- **TR:** Açık sınıf ağırlıklı CrossEntropyLoss (`0.25, 0.50`) ve mevcut sentetik artırma/ROS stratejileri sabit mimaride karşılaştırıldı. En iyi CV stratejisi: `{cv['overall_cv_selected_strategy']}`; en iyi doğrulama stratejisi: `{val['best_observed_validation_strategy']}`.

## 7. Comparison with Perceptron & LightGBM / Perceptron ve LightGBM ile Karşılaştırma
- **EN:** On outer `VALIDATION`: Perceptron best = `0.2630`, Optimized LightGBM real-only = `0.3140` (best observed ROS = `0.3158`), TabNet real-only = `{val['real_b0_val_f1']:.4f}` (best observed = `{val['best_observed_val_f1']:.4f}`). Final model-family winner remains `NOT_FINALIZED` pending TASK-20 threshold/imbalance optimization and final `TEST` evaluation.
- **TR:** Outer `VALIDATION` üzerinde: Perceptron en iyi `0.2630`, Optimize LightGBM gerçek-only `0.3140` (ROS `0.3158`), TabNet gerçek-only `{val['real_b0_val_f1']:.4f}` (en iyi `{val['best_observed_val_f1']:.4f}`). Nihai model ailesi kazananı TASK-20 ve nihai `TEST` öncesi `NOT_FINALIZED` tutulmaktadır.
"""
    pres_path = TASK_DIR / "TASK_19_PRESENTATION_NOTES.md"
    pres_path.write_text(pres_md, encoding="utf-8")

    return dict(terminal=term_path, report=report_path, presentation_notes=pres_path)
