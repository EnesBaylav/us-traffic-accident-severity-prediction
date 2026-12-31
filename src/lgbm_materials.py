"""TASK-18 presentation figures (12 PNGs @ 300 DPI), reports, and EN/TR notes."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import pandas as pd

import feature_engineering_io as io

FIG_DIR = io.ROOT / "reports/figures/lightgbm"
TASK_DIR = io.ROOT / "reports/tasks"

COLORS = {
    "real": "#2c3e50",
    "w025": "#5dade2",
    "w050": "#8e44ad",
    "w075": "#e67e22",
    "w100": "#c0392b",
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


def _fig01_architecture(best_params: dict) -> Path:
    fig, ax = plt.subplots(figsize=(13.6, 5.8))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 6.5)
    ax.axis("off")

    ax.text(7.0, 6.1, "TASK-18: LightGBM Multiclass + Optuna Temporal Optimization Architecture",
            ha="center", va="center", fontsize=13.5, fontweight="bold", color="#1a252f")
    ax.text(7.0, 5.7,
            f"Best Optuna Config (Real-Only 3-Fold CV): n_estimators={best_params['n_estimators']}, lr={best_params['learning_rate']:.4f}, leaves={best_params['num_leaves']}, depth={best_params['max_depth']}",
            ha="center", va="center", fontsize=9.5, color="#555555")

    def _box(x, y, w, h, title, body, fc, ec):
        ax.add_patch(patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.12", facecolor=fc, edgecolor=ec, lw=1.4))
        ax.text(x + w / 2, y + h - 0.25, title, ha="center", va="top", fontsize=9.2, fontweight="bold", color="#1a252f")
        ax.text(x + w / 2, y + h / 2 - 0.14, body, ha="center", va="center", fontsize=8.0, color="#222222")

    _box(0.3, 3.3, 2.9, 1.85, "P2_LIGHTGBM CSR Input",
         "35 Primary Features -> 182 CSR cols\nOriginal-unit numerical (no scaling)\nBinary Boolean + Cyclical temporal\nOHE Nominal (Fold-isolated)\nzero_as_missing=False", "#ebf5fb", "#1f77b4")
    _box(0.3, 0.8, 2.9, 1.9, "Optuna TPE Search",
         "LGBM-OPTUNA-V1 (30 trials)\nSQLite persistent study\nTrial 0: TASK-16 baseline enqueue\nReal-only unweighted 3-Fold CV\nNo early stopping / No pruning", "#f5eef8", "#8e44ad")

    _box(4.0, 2.0, 3.2, 2.5, "LightGBM GBDT Multiclass\n(4-Class Leaf-Wise Trees)",
         "objective=multiclass, num_class=4\ndeterministic=True, force_col_wise=True\nclass_weight=None\nExplicit normalized sample_weight\nfor gamma in [0, 0.25, 0.5, 0.75, 1.0]\nOOF probabilities saved for TASK-20", "#e8f8f5", "#16a085")

    _box(8.0, 3.3, 2.7, 1.85, "Temporal CV (L18-01..08)",
         "FOLD_1: 60k -> 30k (153 cols)\nFOLD_2: 90k -> 30k (154 cols)\nFOLD_3: 120k -> 30k (172 cols)\nGamma sensitivity + SMOTENC /\nCTGAN Ext / ROS", "#fef5e7", "#d35400")
    _box(8.0, 0.8, 2.7, 1.9, "Full-TRAIN Fit (11 Models)",
         "L18-01..08 + Controls:\nL18-09 A1, L18-10 No-Weather,\nL18-11 Guarded B0\nLocked params, 0 VAL tuning\nGain & Split lineage saved", "#f4f6f7", "#2c3e50")

    _box(11.4, 1.3, 2.3, 3.5, "Outer VALIDATION\n(50,000 Real)",
         "Transform ONLY\nSev1: 294 | Sev2: 43,071\nSev3: 5,550 | Sev4: 1,085\n\nMacro F1, LogLoss, ROC,\nAP & Trap PR-AUC\n\nTEST: LOCKED", "#fdedec", "#c0392b")

    akw = dict(arrowstyle="->", lw=1.4, color="#34495e", mutation_scale=13)
    ax.annotate("", xy=(3.98, 3.6), xytext=(3.22, 4.2), arrowprops=akw)
    ax.annotate("", xy=(3.98, 2.7), xytext=(3.22, 1.75), arrowprops=akw)
    ax.annotate("", xy=(7.98, 4.1), xytext=(7.22, 3.6), arrowprops=akw)
    ax.annotate("", xy=(7.98, 1.8), xytext=(7.22, 2.7), arrowprops=akw)
    ax.annotate("", xy=(11.38, 2.5), xytext=(10.72, 1.8), arrowprops=akw)
    return _save(fig, "01_lightgbm_architecture.png")


def _fig02_optuna_history(trials_df: pd.DataFrame, best_trial_num: int) -> Path:
    df = trials_df[trials_df["state"] == "COMPLETE"].sort_values("trial_number").copy()
    best_so_far = df["mean_eval_macro_f1"].cummax()
    fig, ax = plt.subplots(figsize=(10.4, 5.0))
    ax.scatter(df["trial_number"], df["mean_eval_macro_f1"], color="#1f77b4", s=55, alpha=0.85, label="Trial 3-Fold Mean Macro F1", zorder=4)
    ax.plot(df["trial_number"], best_so_far, color="#c0392b", lw=2.2, label="Best Objective So Far", zorder=5)
    b_row = df[df["trial_number"] == best_trial_num].iloc[0]
    ax.scatter([best_trial_num], [b_row["mean_eval_macro_f1"]], color="#f39c12", edgecolor="#1a252f", s=140, zorder=6,
               label=f"Best Trial #{best_trial_num} ({b_row['mean_eval_macro_f1']:.4f})")
    t0_val = float(df[df["trial_number"] == 0]["mean_eval_macro_f1"].iloc[0])
    ax.axhline(t0_val, color="#7f8c8d", linestyle="--", lw=1.2, label=f"Enqueued Baseline Trial #0 ({t0_val:.4f})")
    ax.set_xlabel("Optuna Trial Number (Sequential TPE, seed=42, n_startup=10)", fontsize=10)
    ax.set_ylabel("3-Fold Equal-Weight Mean Macro F1", fontsize=10)
    ax.set_title("Optuna Optimization History (LGBM-OPTUNA-V1, Real-Only Unweighted Temporal CV)", fontsize=12, fontweight="bold")
    ax.legend(frameon=True, fontsize=8.8)
    ax.grid(alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    return _save(fig, "02_optuna_optimization_history.png")


def _fig03_param_effects(trials_df: pd.DataFrame, param_imp: dict | None) -> Path:
    df = trials_df[trials_df["state"] == "COMPLETE"].copy()
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.0))

    if param_imp and len(param_imp) > 0:
        items = sorted(param_imp.items(), key=lambda kv: kv[1], reverse=True)[:10]
        names = [k for k, _ in items][::-1]
        vals = [v for _, v in items][::-1]
        axes[0].barh(names, vals, color="#1f77b4", alpha=0.9)
        for i, v in enumerate(vals):
            axes[0].text(v + 0.01, i, f"{v:.3f}", va="center", fontsize=8.5)
        axes[0].set_xlabel("fANOVA Hyperparameter Importance", fontsize=10)
        axes[0].set_title("Optuna Hyperparameter Importance (fANOVA)", fontsize=11, fontweight="bold")
    else:
        sc = axes[0].scatter(df["learning_rate"], df["mean_eval_macro_f1"], c=df["n_estimators"], cmap="viridis", s=65)
        fig.colorbar(sc, ax=axes[0], label="n_estimators")
        axes[0].set_xscale("log")
        axes[0].set_xlabel("learning_rate (log scale)", fontsize=10)
        axes[0].set_ylabel("3-Fold Mean Macro F1", fontsize=10)
        axes[0].set_title("Trial Parameter Effect: learning_rate vs. Macro F1", fontsize=11, fontweight="bold")

    sc2 = axes[1].scatter(df["learning_rate"], df["mean_eval_macro_f1"], c=df["num_leaves"], cmap="plasma", s=70, edgecolor="#222222", lw=0.4)
    fig.colorbar(sc2, ax=axes[1], label="num_leaves")
    axes[1].set_xscale("log")
    axes[1].set_xlabel("learning_rate (log scale)", fontsize=10)
    axes[1].set_ylabel("3-Fold Mean Macro F1", fontsize=10)
    axes[1].set_title("Trial Parameter Effects: learning_rate & num_leaves", fontsize=11, fontweight="bold")

    for ax in axes:
        ax.grid(alpha=0.25)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.tight_layout()
    return _save(fig, "03_hyperparameter_importance_and_effects.png")


def _fig04_learning_curves(lc_df: pd.DataFrame) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.9))
    f_colors = {"FOLD_1": "#1f77b4", "FOLD_2": "#16a085", "FOLD_3": "#d35400"}
    for fid, clr in f_colors.items():
        d = lc_df[lc_df["fold_id"] == fid].sort_values("iteration")
        axes[0].plot(d["iteration"], d["train_log_loss"], linestyle="--", alpha=0.55, color=clr, label=f"{fid} Train")
        axes[0].plot(d["iteration"], d["eval_log_loss"], linestyle="-", lw=2.0, color=clr, label=f"{fid} Eval")
        axes[1].plot(d["iteration"], d["train_macro_f1"], linestyle="--", alpha=0.55, color=clr, label=f"{fid} Train")
        axes[1].plot(d["iteration"], d["eval_macro_f1"], linestyle="-", lw=2.0, color=clr, label=f"{fid} Eval")

    axes[0].set_xlabel("Boosting Iteration (4 Trees per Iteration)", fontsize=10)
    axes[0].set_ylabel("Multiclass Log Loss", fontsize=10)
    axes[0].set_title("Selected LightGBM: Train vs. Fold Eval Log Loss", fontsize=11, fontweight="bold")
    axes[0].legend(fontsize=8.0, ncol=2, frameon=True)

    axes[1].set_xlabel("Boosting Iteration (4 Trees per Iteration)", fontsize=10)
    axes[1].set_ylabel("Macro F1", fontsize=10)
    axes[1].set_title("Selected LightGBM: Train vs. Fold Eval Macro F1 (Diagnostic)", fontsize=11, fontweight="bold")
    axes[1].legend(fontsize=8.0, ncol=2, frameon=True)

    for ax in axes:
        ax.grid(alpha=0.25)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.tight_layout()
    return _save(fig, "04_boosting_iteration_learning_curves.png")


def _fig05_temporal_folds(fold_df: pd.DataFrame) -> Path:
    exps = [
        "L18-01_REAL_B0", "L18-02_WEIGHT_025", "L18-03_WEIGHT_050", "L18-04_WEIGHT_075",
        "L18-05_WEIGHT_100", "L18-06_SMOTENC", "L18-07_CTGAN", "L18-08_ROS",
    ]
    short = ["L01\nReal", "L02\ng=0.25", "L03\ng=0.50", "L04\ng=0.75", "L05\ng=1.00", "L06\nSMOTENC", "L07\nCTGAN", "L08\nROS"]
    folds = ["FOLD_1", "FOLD_2", "FOLD_3"]
    f_colors = ["#1f77b4", "#16a085", "#d35400"]
    f_labels = ["FOLD_1 (Sev1=5)", "FOLD_2 (Sev1=2)", "FOLD_3 (Sev1=599)"]
    x = np.arange(len(exps))
    w = 0.24

    fig, ax = plt.subplots(figsize=(12.6, 5.2))
    for i, (fid, clr, lbl) in enumerate(zip(folds, f_colors, f_labels)):
        vals = [float(fold_df.loc[(fold_df["experiment_id"] == e) & (fold_df["fold_id"] == fid), "eval_macro_f1"].iloc[0]) for e in exps]
        ax.bar(x + (i - 1) * w, vals, w, label=lbl, color=clr, alpha=0.88)
    means = [float(fold_df.loc[fold_df["experiment_id"] == e, "eval_macro_f1"].mean()) for e in exps]
    ax.plot(x, means, color="#2c3e50", marker="D", lw=2.0, ms=6.5, label="3-Fold Equal-Weight Mean", zorder=5)
    for xi, m in zip(x, means):
        ax.text(xi, m + 0.008, f"{m:.3f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(short, fontsize=9.0)
    ax.set_ylabel("Temporal Fold Evaluation Macro F1", fontsize=10)
    ax.set_ylim(0, float(fold_df["eval_macro_f1"].max()) + 0.08)
    ax.set_title("LightGBM Temporal Fold Performance Across Strategies (L18-01..08)", fontsize=12, fontweight="bold")
    ax.legend(frameon=True, fontsize=8.5, ncol=2)
    ax.grid(axis="y", alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    return _save(fig, "05_temporal_fold_performance.png")


def _fig06_class_weighting(cw_df: pd.DataFrame) -> Path:
    df = cw_df.sort_values("gamma")
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.9))
    axes[0].plot(df["gamma"], df["cv_mean_macro_f1"], marker="o", lw=2.2, color="#1f77b4", label="Temporal CV Mean Macro F1")
    axes[0].plot(df["gamma"], df["val_macro_f1"], marker="s", lw=2.2, color="#16a085", label="Outer VALIDATION Macro F1")
    axes[0].plot(df["gamma"], df["val_balanced_accuracy"], marker="^", lw=1.8, linestyle="--", color="#e67e22", label="Outer VALIDATION Bal. Acc.")
    axes[0].set_xticks([0.0, 0.25, 0.50, 0.75, 1.0])
    axes[0].set_xlabel("Class Weighting Exponent (gamma)", fontsize=10)
    axes[0].set_ylabel("Score", fontsize=10)
    axes[0].set_title("Class Weighting Sensitivity: Macro F1 & Balanced Accuracy", fontsize=11, fontweight="bold")
    axes[0].legend(frameon=True, fontsize=8.5)

    axes[1].plot(df["gamma"], df["val_sev1_recall"], marker="o", lw=2.0, color="#c0392b", label="Severity 1 Recall")
    axes[1].plot(df["gamma"], df["val_sev1_f1"], marker="s", lw=2.0, color="#8e44ad", label="Severity 1 F1")
    axes[1].plot(df["gamma"], df["val_sev4_recall"], marker="^", lw=2.0, linestyle="--", color="#1f77b4", label="Severity 4 Recall")
    axes[1].plot(df["gamma"], df["val_sev4_f1"], marker="d", lw=2.0, linestyle="--", color="#16a085", label="Severity 4 F1")
    axes[1].set_xticks([0.0, 0.25, 0.50, 0.75, 1.0])
    axes[1].set_xlabel("Class Weighting Exponent (gamma)", fontsize=10)
    axes[1].set_ylabel("Validation Minority Class Score", fontsize=10)
    axes[1].set_title("Class Weighting Impact on Severity 1 & Severity 4", fontsize=11, fontweight="bold")
    axes[1].legend(frameon=True, fontsize=8.5)

    for ax in axes:
        ax.grid(alpha=0.25)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.tight_layout()
    return _save(fig, "06_class_weighting_sensitivity.png")


def _fig07_augmentation(val_df: pd.DataFrame) -> Path:
    exps = val_df["experiment_id"].tolist()
    short = [e.replace("L18-", "L").replace("_", "\n", 1) for e in exps]
    x = np.arange(len(exps))
    w = 0.28

    fig, ax = plt.subplots(figsize=(14.2, 5.4))
    b1 = ax.bar(x - w, val_df["macro_f1"], w, label="Macro F1 (Primary)", color="#1f77b4")
    b2 = ax.bar(x, val_df["balanced_accuracy"], w, label="Balanced Accuracy", color="#16a085")
    b3 = ax.bar(x + w, val_df["macro_average_precision"], w, label="Macro Avg Precision", color="#e67e22")
    for bar in b1:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.006, f"{h:.3f}", ha="center", va="bottom", fontsize=7.4, fontweight="bold")

    ax.axhline(0.304781, color="#7f8c8d", linestyle="--", lw=1.3, label="TASK-16 Untuned LightGBM Real-Only (0.3048)")
    ax.axhline(0.263042, color="#c0392b", linestyle=":", lw=1.3, label="TASK-17 Best Perceptron (0.2630)")
    ax.set_xticks(x)
    ax.set_xticklabels(short, fontsize=7.8)
    ax.set_ylabel("Outer Guarded VALIDATION Score (n=50,000)", fontsize=10)
    ax.set_ylim(0, float(val_df[["macro_f1", "balanced_accuracy", "macro_average_precision"]].max().max()) + 0.12)
    ax.set_title("TASK-18 All 11 Full-TRAIN LightGBM Experiments on Outer VALIDATION", fontsize=12.5, fontweight="bold")
    ax.legend(frameon=True, fontsize=8.3, ncol=2)
    ax.grid(axis="y", alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    return _save(fig, "07_augmentation_strategy_comparison.png")


def _fig08_minority_pr(per_class_df: pd.DataFrame) -> Path:
    exps = list(dict.fromkeys(per_class_df["experiment_id"].tolist()))
    short = [e.split("_")[0].replace("L18-", "L") for e in exps]
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.2))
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
                ax.text(bar.get_x() + bar.get_width() / 2, h + 0.008, f"{h:.2f}", ha="center", va="bottom", fontsize=7.0)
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
    return _save(fig, "08_minority_class_precision_and_recall.png")


def _fig09_confusion_grid(val_results: dict) -> Path:
    grid_exps = [
        "L18-01_REAL_B0", "L18-02_WEIGHT_025", "L18-03_WEIGHT_050",
        "L18-04_WEIGHT_075", "L18-05_WEIGHT_100", "L18-06_SMOTENC",
        "L18-07_CTGAN", "L18-08_ROS", "L18-10_NO_WEATHER",
    ]
    fig, axes = plt.subplots(3, 3, figsize=(12.6, 11.2))
    im = None
    for ax, eid in zip(axes.flat, grid_exps):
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
    fig.suptitle("LightGBM Row-Normalized Confusion Matrix Grid (Outer VALIDATION, n=50,000)", fontsize=13, fontweight="bold", y=0.995)
    fig.subplots_adjust(right=0.90, hspace=0.42, wspace=0.28)
    cbar_ax = fig.add_axes([0.92, 0.15, 0.02, 0.72])
    fig.colorbar(im, cax=cbar_ax, label="Row-Normalized Recall / Rate")
    return _save(fig, "09_normalized_confusion_matrix_grid.png")


def _fig10_roc_curves(val_results: dict) -> Path:
    exps = [
        ("L18-01_REAL_B0", "L18-01 Real B0", COLORS["real"], "-"),
        ("L18-03_WEIGHT_050", "L18-03 g=0.50", COLORS["w050"], "--"),
        ("L18-05_WEIGHT_100", "L18-05 g=1.00", COLORS["w100"], "-."),
        ("L18-06_SMOTENC", "L18-06 SMOTENC", COLORS["smotenc"], "-"),
        ("L18-07_CTGAN", "L18-07 CTGAN", COLORS["ctgan"], ":"),
        ("L18-08_ROS", "L18-08 ROS", COLORS["ros"], "--"),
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
    fig.suptitle("LightGBM Class-Wise OvR ROC Curves (Outer VALIDATION)", fontsize=12.5, fontweight="bold", y=0.99)
    fig.tight_layout()
    return _save(fig, "10_ovr_roc_curves.png")


def _fig11_pr_curves(val_results: dict) -> Path:
    exps = [
        ("L18-01_REAL_B0", "L18-01 Real B0", COLORS["real"], "-"),
        ("L18-03_WEIGHT_050", "L18-03 g=0.50", COLORS["w050"], "--"),
        ("L18-05_WEIGHT_100", "L18-05 g=1.00", COLORS["w100"], "-."),
        ("L18-06_SMOTENC", "L18-06 SMOTENC", COLORS["smotenc"], "-"),
        ("L18-07_CTGAN", "L18-07 CTGAN", COLORS["ctgan"], ":"),
        ("L18-08_ROS", "L18-08 ROS", COLORS["ros"], "--"),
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
    fig.suptitle("LightGBM Precision-Recall Curves (AP & Trapezoidal PR-AUC Shown Separately)", fontsize=12.5, fontweight="bold", y=0.99)
    fig.tight_layout()
    return _save(fig, "11_precision_recall_curves.png")


def _fig12_feature_importance(fi_agg_df: pd.DataFrame) -> Path:
    sub = fi_agg_df[fi_agg_df["experiment_id"] == "L18-01_REAL_B0"].copy()
    top_g = sub.sort_values("gain_share_pct", ascending=False).head(15).iloc[::-1]
    top_s = sub.sort_values("split_share_pct", ascending=False).head(15).iloc[::-1]

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.8))
    axes[0].barh(top_g["original_attribute"], top_g["gain_share_pct"], color="#1f77b4", alpha=0.9)
    for i, v in enumerate(top_g["gain_share_pct"]):
        axes[0].text(v + 0.3, i, f"{v:.1f}%", va="center", fontsize=8.2)
    axes[0].set_xlabel("Aggregated Gain Importance Share (%)", fontsize=10)
    axes[0].set_title("Top 15 Original Attributes by Gain Importance (L18-01)", fontsize=11, fontweight="bold")

    axes[1].barh(top_s["original_attribute"], top_s["split_share_pct"], color="#16a085", alpha=0.9)
    for i, v in enumerate(top_s["split_share_pct"]):
        axes[1].text(v + 0.3, i, f"{v:.1f}%", va="center", fontsize=8.2)
    axes[1].set_xlabel("Aggregated Split Importance Share (%)", fontsize=10)
    axes[1].set_title("Top 15 Original Attributes by Split Importance (L18-01)", fontsize=11, fontweight="bold")

    for ax in axes:
        ax.grid(axis="x", alpha=0.25)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.suptitle("Preliminary Aggregated Feature Importance (Non-Causal; Full SHAP/Permutation in TASK-23)", fontsize=12, fontweight="bold", y=0.99)
    fig.tight_layout()
    return _save(fig, "12_preliminary_feature_importance.png")


def generate_all_lgbm_figures(
    best_params: dict,
    best_trial_num: int,
    trials_df: pd.DataFrame,
    param_imp: dict | None,
    lc_df: pd.DataFrame,
    fold_df: pd.DataFrame,
    cw_df: pd.DataFrame,
    val_df: pd.DataFrame,
    per_class_df: pd.DataFrame,
    fi_agg_df: pd.DataFrame,
    val_results: dict,
) -> list[Path]:
    return [
        _fig01_architecture(best_params),
        _fig02_optuna_history(trials_df, best_trial_num),
        _fig03_param_effects(trials_df, param_imp),
        _fig04_learning_curves(lc_df),
        _fig05_temporal_folds(fold_df),
        _fig06_class_weighting(cw_df),
        _fig07_augmentation(val_df),
        _fig08_minority_pr(per_class_df),
        _fig09_confusion_grid(val_results),
        _fig10_roc_curves(val_results),
        _fig11_pr_curves(val_results),
        _fig12_feature_importance(fi_agg_df),
    ]


def build_terminal_summary(summary: dict) -> str:
    opt = summary["optuna"]
    val_sec = summary["outer_validation"]
    min_sec = summary["minority_performance"]
    res = summary["resource_usage"]
    chk = summary["validation"]
    lines = [
        "=" * 60,
        "TASK-18 — LIGHTGBM + OPTUNA",
        "=" * 60,
        f"Dataset version: {summary['dataset_version']}",
        f"LightGBM / Optuna versions: {summary['versions']['lightgbm']} / {summary['versions']['optuna']}",
        f"Completed / planned trials: {opt['completed_trials']} / {opt['planned_trials']}",
        f"Best trial: #{opt['best_trial_number']}",
        f"Best hyperparameters: {opt['best_params_compact']}",
        f"Selected boosting iterations: {opt['selected_n_estimators']} (trees={opt['selected_n_estimators'] * 4})",
        f"Mean temporal CV Macro F1: {opt['best_mean_cv_macro_f1']:.6f}",
        f"Baseline temporal CV Macro F1: {opt['baseline_mean_cv_macro_f1']:.6f}",
        f"Optimization improvement: {opt['improvement_delta']:+.6f} ({opt['improvement_pct']:+.2f}%)",
        "",
        "OUTER VALIDATION",
        f"Eleven experiment Macro F1 scores: {val_sec['eleven_macro_f1_str']}",
        f"Best observed validation strategy: {val_sec['best_observed_validation_strategy']}",
        f"CV-selected strategy: {val_sec['cv_selected_strategy']}",
        f"Best class weighting gamma: {val_sec['best_cv_gamma']}",
        f"Best augmentation method: {val_sec['best_cv_augmentation']}",
        "",
        "MINORITY PERFORMANCE",
        f"Severity 1 precision / recall / F1 / TP / FP: {min_sec['severity_1']}",
        f"Severity 4 precision / recall / F1: {min_sec['severity_4']}",
        f"Class-specific ROC-AUC / AP: {min_sec['class_roc_ap']}",
        "",
        "COMPARISON",
        "Historical TASK16 LightGBM: Real-only=0.304781, Real+SMOTENC=0.312788 (untuned)",
        "TASK17 Perceptron: Best Validation=0.263042 (Real B0), CV=0.293140",
        f"Optimized TASK18 LightGBM: Real-only={val_sec['real_b0_val_f1']:.6f}, CV-selected={val_sec['cv_selected_val_f1']:.6f}, Best observed={val_sec['best_observed_val_f1']:.6f}",
        "Model family winner: NOT_FINALIZED",
        "",
        "RESOURCE USAGE",
        f"Optuna search time: {res['optuna_search_seconds']:.2f}s",
        f"Total model fit time: {res['total_fit_seconds']:.2f}s",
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


def write_lgbm_reports(
    summary: dict,
    trials_df: pd.DataFrame,
    fold_df: pd.DataFrame,
    cw_df: pd.DataFrame,
    val_df: pd.DataFrame,
    per_class_df: pd.DataFrame,
    aug_df: pd.DataFrame,
    fi_agg_df: pd.DataFrame,
) -> dict:
    TASK_DIR.mkdir(parents=True, exist_ok=True)
    term_txt = build_terminal_summary(summary)
    term_path = TASK_DIR / "TASK_18_TERMINAL.txt"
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

    opt = summary["optuna"]
    val_sec = summary["outer_validation"]
    top_trials = trials_df[trials_df["state"] == "COMPLETE"].sort_values("mean_eval_macro_f1", ascending=False).head(10)
    sev1_df = per_class_df[per_class_df["severity_class"] == 1][
        ["experiment_id", "support", "predicted_count", "tp", "fp", "fn", "fpr", "precision", "recall", "f1", "ovr_roc_auc", "average_precision"]
    ]
    top_fi = fi_agg_df[fi_agg_df["experiment_id"] == "L18-01_REAL_B0"].head(15)

    report_md = f"""# TASK-18 — LightGBM Training & Optuna Hyperparameter Optimization

## 1. Executive Summary

- **Final Status:** `{summary['final_status']}`
- **Optuna Study (`LGBM-OPTUNA-V1`):** `{opt['completed_trials']} / {opt['planned_trials']}` sequential TPE trials completed on real-only, unweighted 3-fold temporal CV (`SQLite` persisted; independent full-search replay: `NOT_MEASURED`).
- **Best Trial:** `#{opt['best_trial_number']}` -> Mean 3-Fold CV Macro F1 = **{opt['best_mean_cv_macro_f1']:.4f}** vs. Enqueued Baseline Trial `#0` (**{opt['baseline_mean_cv_macro_f1']:.4f}**, improvement `{opt['improvement_delta']:+.4f}` / `{opt['improvement_pct']:+.2f}%`).
- **Pre-Validation CV Selections (Locked Before Opening VALIDATION):**
  - Best class weighting `gamma`: `{val_sec['best_cv_gamma']}`
  - Best augmentation method: `{val_sec['best_cv_augmentation']}`
  - Overall CV-selected strategy (`L18-01..08`): `{val_sec['cv_selected_strategy']}`
- **Outer Guarded VALIDATION (`n=50,000`):** Best observed strategy = `{val_sec['best_observed_validation_strategy']}` (Macro F1 = **{val_sec['best_observed_val_f1']:.4f}**); `L18-01_REAL_B0` = **{val_sec['real_b0_val_f1']:.4f}**.
- **Governance:** `TEST` was never accessed; no outer VALIDATION tuning or threshold optimization was performed; `Model family winner: NOT_FINALIZED`.

## 2. Top 10 Optuna Trials (Real-Only Unweighted Temporal CV)

{_md_table(top_trials, ['trial_number', 'n_estimators', 'learning_rate', 'max_depth', 'num_leaves', 'min_child_samples', 'subsample', 'colsample_bytree', 'mean_eval_macro_f1', 'mean_eval_balanced_accuracy'])}

## 3. Class Weighting Sensitivity (`gamma in [0.0, 0.25, 0.50, 0.75, 1.0]`)

> **Calibration Caveat:** Predicted probabilities from class-weighted (`gamma > 0`) or oversampled models are **not** calibrated probabilities and must not be interpreted as true posterior event probabilities.

{_md_table(cw_df)}

## 4. Outer Guarded VALIDATION Results (All 11 Full-TRAIN Models)

> `L18-09_REAL_A1`, `L18-10_NO_WEATHER`, and `L18-11_GUARDED_B0` are full-TRAIN control experiments (`temporal CV = NOT_RUN_CONTROL_FULL_TRAIN_ONLY`) and are never reported as temporal CV winners.

{_md_table(val_df, ['experiment_id', 'pipeline_id', 'temporal_cv_status', 'train_rows', 'n_features', 'macro_f1', 'balanced_accuracy', 'multiclass_log_loss', 'macro_ovr_roc_auc', 'macro_average_precision', 'macro_trapezoidal_pr_auc'])}

## 5. Severity 1 Minority Diagnostics (Ranking vs. Argmax Failure & FP Cost)

{_md_table(sev1_df)}

## 6. Strategy & Augmentation Comparison vs. `L18-01_REAL_B0`

{_md_table(aug_df)}

## 7. Preliminary Aggregated Feature Importance (`L18-01_REAL_B0`, Top 15 Original Attributes)

> Gain and split importances are descriptive tree-split diagnostics, **not** causal effects. Full permutation importance, SHAP, and TabNet mask comparisons are reserved for TASK-23.

{_md_table(top_fi, ['original_attribute', 'gain_importance', 'gain_share_pct', 'split_importance', 'split_share_pct'])}

## 8. OOF Predictions & Methodological Caveats

1. **OOF Reusability & Optimism Risk:** Out-of-fold predictions and probabilities for `L18-01..08` are saved for TASK-20 imbalance/decision-policy research. Because temporal CV was already used for hyperparameter and strategy selection, reusing the same OOF predictions introduces optimism risk; unbiased nested-CV was not run.
2. **Low Fold Support:** Severity 1 evaluation support is `5 / 2 / 599` across `FOLD_1 / FOLD_2 / FOLD_3` (`LOW_SUPPORT` warning retained).
3. **Model Family Winner:** Not finalized in TASK-18; TabNet (TASK-19) and decision-policy/threshold tuning (TASK-20) remain to be evaluated.
"""
    report_path = TASK_DIR / "TASK_18_REPORT.md"
    report_path.write_text(report_md, encoding="utf-8")

    pres_md = f"""# TASK-18 Presentation Notes — LightGBM + Optuna (EN / TR)

## 1. How Does LightGBM Work? / LightGBM Nasıl Çalışır?
- **EN:** LightGBM (*Light Gradient Boosting Machine*) builds an ensemble of histogram-based decision trees sequentially using leaf-wise growth (`num_leaves`), where each iteration adds 4 trees (one per Severity class) to minimize multiclass log loss. It natively handles sparse CSR matrices and original-unit numerical features without scaling.
- **TR:** LightGBM, histogram tabanlı karar ağaçlarını yaprak-öncelikli (*leaf-wise*) büyüme ile sıralı olarak oluşturur; her boosting iterasyonunda 4 sınıf için 4 ağaç ekleyerek çok sınıflı log-kaybını minimize eder. Ölçekleme gerektirmeden seyrek CSR matrisleriyle doğrudan çalışır.

## 2. Why Did We Use Optuna? / Neden Optuna Kullandık?
- **EN:** Optuna uses Tree-structured Parzen Estimator (TPE) Bayesian optimization to explore conditional hyperparameter spaces (`num_leaves <= 2^max_depth`, zero-inclusive `reg_alpha/reg_lambda`) far more efficiently than grid search, while persisting all trials to SQLite for full auditability and resumability.
- **TR:** Optuna, TPE Bayesçi optimizasyonu ile koşullu hiperparametre uzaylarını (`num_leaves <= 2^max_depth`, sıfır-dahil `reg_alpha/reg_lambda`) grid aramasına göre çok daha verimli tarar ve tüm denemeleri SQLite veritabanına kaydederek tam izlenebilirlik sağlar.

## 3. Which Hyperparameters Were Optimized? / Hangi Hiperparametreler Optimize Edildi?
- **EN:** `n_estimators` (100–600), `learning_rate` (0.01–0.20 log), `max_depth` (-1, 4–12), conditional `num_leaves` (15–127), `min_child_samples` (10–200), `subsample` (0.7–1.0), `colsample_bytree` (0.6–1.0), conditional `reg_alpha`/`reg_lambda` (0 or 1e-5–10), and `min_split_gain` (0–0.2). Best trial `#{opt['best_trial_number']}`: `{opt['best_params_compact']}`.
- **TR:** Ağaç sayısı (`n_estimators`), öğrenme oranı (`learning_rate`), derinlik (`max_depth`), yaprak sayısı (`num_leaves`), yaprak başına minimum örnek (`min_child_samples`), satır/sütun örnekleme (`subsample`, `colsample_bytree`), L1/L2 düzenlileştirme ve minimum bölme kazancı optimize edilmiştir. En iyi deneme `#{opt['best_trial_number']}` olmuştur.

## 4. How Many Trials and Boosting Iterations Were Used? / Kaç Deneme ve İterasyon Kullanıldı?
- **EN:** `{opt['completed_trials']}` sequential TPE trials (with Trial `#0` enqueued as the TASK-16 baseline) over 3 temporal folds; selected `n_estimators = {opt['selected_n_estimators']}` boosting iterations (`{opt['selected_n_estimators'] * 4}` total trees across 4 classes).
- **TR:** 3 zamansal fold üzerinde `{opt['completed_trials']}` sıralı TPE denemesi (Trial `#0` TASK-16 başlangıç ayarı) yürütüldü; seçilen iterasyon sayısı `{opt['selected_n_estimators']}` (`{opt['selected_n_estimators'] * 4}` toplam ağaç).

## 5. Why Did We Use Temporal CV? / Neden Zamansal Çapraz Doğrulama (Temporal CV) Kullandık?
- **EN:** Accidents occur sequentially in time (`2016–2020`). Random K-Fold would leak future weather/reporting patterns into past predictions. Expanding temporal folds (`60k->30k`, `90k->30k`, `120k->30k`) enforce strict chronology and keep outer `VALIDATION` completely untouched during hyperparameter selection.
- **TR:** Kazalar zamansal bir akış içinde gerçekleşir. Rastgele K-Fold gelecekteki hava/raporlama örüntülerini geçmişe sızdırır. Genişleyen zamansal fold'lar kronolojiyi korur ve hiperparametre seçiminde outer `VALIDATION` setini tamamen kapalı tutar.

## 6. How Did Class Weighting Affect Minority Classes? / Sınıf Ağırlıklandırma Azınlık Sınıflarını Nasıl Etkiledi?
- **EN:** Increasing `gamma` from `0.0` to `1.0` (`w_c = (N / (4*N_c))^gamma`, normalized to mean 1) lifts minority recall (Severity 1 & 4) but trades off precision/false positives. Best temporal CV weighting exponent: `{val_sec['best_cv_gamma']}`.
- **TR:** `gamma` katsayısının `0.0`'dan `1.0`'a artması azınlık sınıflarının (Severity 1 ve 4) duyarlılığını (recall) artırırken yanlış pozitif (FP) maliyetini yükseltir. Zamansal CV'de seçilen en iyi `gamma`: `{val_sec['best_cv_gamma']}`.

## 7. Did Synthetic Augmentation Improve Performance? / Sentetik Artırma Performansı İyileştirdi mi?
- **EN:** Under the locked Optuna hyperparameters, we compared `L18-06_SMOTENC`, `L18-07_CTGAN`, and `L18-08_ROS` at identical `161,756`-row class budgets. Best CV augmentation: `{val_sec['best_cv_augmentation']}`; best observed outer validation strategy overall: `{val_sec['best_observed_validation_strategy']}` (**{val_sec['best_observed_val_f1']:.4f}**).
- **TR:** Sabitlenmiş Optuna parametreleriyle eşit `161.756` satırlık bütçede SMOTENC, CTGAN Extended ve ROS karşılaştırıldı. En iyi CV artırma yöntemi: `{val_sec['best_cv_augmentation']}`; outer doğrulamada gözlenen en yüksek strateji: `{val_sec['best_observed_validation_strategy']}` (**{val_sec['best_observed_val_f1']:.4f}**).

## 8. Gain vs. Split Importance? / Gain ve Split Önemi Arasındaki Fark Nedir?
- **EN:** **Split importance** counts how many times a feature is used to split a node across all trees (favoring high-cardinality continuous features). **Gain importance** sums the total reduction in training log loss achieved by splits on that feature (measuring predictive contribution). Neither implies causality.
- **TR:** **Split önemi**, bir özelliğin ağaçlarda kaç kez bölme düğümü olarak kullanıldığını sayar (sürekli değişkenleri kayırabilir). **Gain önemi** ise o özelliğin sağladığı toplam kayıp (log-loss) azalmasını ölçer. İkisi de nedensellik (causality) kanıtı değildir.
"""
    pres_path = TASK_DIR / "TASK_18_PRESENTATION_NOTES.md"
    pres_path.write_text(pres_md, encoding="utf-8")

    return dict(terminal=term_path, report=report_path, presentation_notes=pres_path)
