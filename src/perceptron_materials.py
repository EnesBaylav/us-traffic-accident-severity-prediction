"""TASK-17 presentation figures (9 PNGs @ 300 DPI), reports, and EN/TR notes."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import pandas as pd

import feature_engineering_io as io

FIG_DIR = io.ROOT / "reports/figures/perceptron"
TASK_DIR = io.ROOT / "reports/tasks"

COLORS = {
    "real": "#2c3e50",
    "sqrt": "#8e44ad",
    "bal": "#c0392b",
    "smotenc": "#1f77b4",
    "ctgan": "#16a085",
    "ros": "#d35400",
    "a1": "#2980b9",
    "nw": "#7f8c8d",
    "guard": "#27ae60",
    "lgbm": "#f39c12",
}


def _save(fig, name: str) -> Path:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    p = FIG_DIR / name
    fig.savefig(p, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return p


def _fig01_architecture(selected: dict) -> Path:
    fig, ax = plt.subplots(figsize=(13.5, 5.8))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 6.5)
    ax.axis("off")

    ax.text(7.0, 6.1, "TASK-17: Multiclass OvR Perceptron Training & Temporal Evaluation Architecture",
            ha="center", va="center", fontsize=13.5, fontweight="bold", color="#1a252f")
    ax.text(7.0, 5.7,
            f"Selected via Real-Only Temporal CV: scaler={selected['scaler']}, eta0={selected['eta0']}, penalty={selected['penalty']}, epochs={selected['epochs']}",
            ha="center", va="center", fontsize=9.5, color="#555555")

    def _box(x, y, w, h, title, body, fc, ec):
        ax.add_patch(patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.12", facecolor=fc, edgecolor=ec, lw=1.4))
        ax.text(x + w / 2, y + h - 0.25, title, ha="center", va="top", fontsize=9.2, fontweight="bold", color="#1a252f")
        ax.text(x + w / 2, y + h / 2 - 0.14, body, ha="center", va="center", fontsize=8.0, color="#222222")

    _box(0.3, 3.3, 2.9, 1.85, "Input Representation\n(P1_PERCEPTRON CSR)",
         "35 Primary Features -> 182 CSR cols\n- 9 Scaled Numerical\n- 12 Binary Boolean\n- 6 Unscaled Cyclical\n- OHE Nominal (Fold-isolated)", "#ebf5fb", "#1f77b4")
    _box(0.3, 0.8, 2.9, 1.9, "Imbalance & Controls",
         "P17-01 Real B0 | P17-02 Sqrt Wt\nP17-03 Bal Wt | P17-04 SMOTENC\nP17-05 CTGAN | P17-06 ROS\nControls: A1, No-Weather, Guarded", "#fef5e7", "#d35400")

    _box(4.0, 2.0, 3.2, 2.5, "Incremental OvR Perceptron\n(4 Linear Hyperplanes)",
         "partial_fit(X[perm], y[perm])\nDeterministic epoch shuffle\nshuffle=False (no double shuffle)\nWeights persist across epochs\n4 OvR decision scores: s_k = w_k^T x + b_k\nPred = argmax_k s_k", "#e8f8f5", "#16a085")

    _box(8.0, 3.3, 2.7, 1.85, "Temporal CV (3 Folds)",
         "FOLD_1: 60k -> 30k (Sev1=5)\nFOLD_2: 90k -> 30k (Sev1=2)\nFOLD_3: 120k -> 30k (Sev1=599)\n12-Config Grid (Real-Only)", "#f5eef8", "#8e44ad")
    _box(8.0, 0.8, 2.7, 1.9, "Full-TRAIN Fit (9 Models)",
         "Locked hyperparams & epochs\nNo VALIDATION epoch peeking\nFrozen P0/P1/C0/C1 pipelines\nSerialized with SHA-256", "#f4f6f7", "#2c3e50")

    _box(11.4, 1.3, 2.3, 3.5, "Outer VALIDATION\n(50,000 Real)",
         "Transform ONLY\nSev1: 294 | Sev2: 43,071\nSev3: 5,550 | Sev4: 1,085\n\nRaw Decision Scores:\nOvR ROC-AUC, AP, PR-AUC\n(NOT Probabilities)\n\nTEST: LOCKED", "#fdedec", "#c0392b")

    akw = dict(arrowstyle="->", lw=1.4, color="#34495e", mutation_scale=13)
    ax.annotate("", xy=(3.98, 3.6), xytext=(3.22, 4.2), arrowprops=akw)
    ax.annotate("", xy=(3.98, 2.7), xytext=(3.22, 1.75), arrowprops=akw)
    ax.annotate("", xy=(7.98, 4.1), xytext=(7.22, 3.6), arrowprops=akw)
    ax.annotate("", xy=(7.98, 1.8), xytext=(7.22, 2.7), arrowprops=akw)
    ax.annotate("", xy=(11.38, 2.5), xytext=(10.72, 1.8), arrowprops=akw)

    return _save(fig, "01_perceptron_architecture.png")


def _fig02_epoch_curves(epoch_df: pd.DataFrame, selected: dict) -> Path:
    sub = epoch_df[
        (epoch_df["experiment_id"] == "P17-01_REAL_B0")
        & (epoch_df["config_id"] == selected["config_id"])
    ].copy()
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.9))
    fold_colors = {"FOLD_1": "#1f77b4", "FOLD_2": "#16a085", "FOLD_3": "#d35400"}

    for fid, clr in fold_colors.items():
        d = sub[sub["fold_id"] == fid].sort_values("epoch")
        axes[0].plot(d["epoch"], d["train_macro_f1"], linestyle="--", marker="o", ms=4.5, alpha=0.6, color=clr, label=f"{fid} Train")
        axes[0].plot(d["epoch"], d["eval_macro_f1"], linestyle="-", marker="s", ms=5.5, lw=2.0, color=clr, label=f"{fid} Eval")
        axes[1].plot(d["epoch"], d["train_ovr_loss_diagnostic"], linestyle="--", marker="o", ms=4.5, alpha=0.6, color=clr, label=f"{fid} Train Loss")
        axes[1].plot(d["epoch"], d["eval_ovr_loss_diagnostic"], linestyle="-", marker="s", ms=5.5, lw=2.0, color=clr, label=f"{fid} Eval Loss")

    for ax in axes:
        ax.axvline(selected["epochs"], color="#c0392b", linestyle=":", lw=1.5, label=f"Selected Epoch ({selected['epochs']})")
        ax.set_xlabel("Epoch Checkpoint", fontsize=10)
        ax.set_xticks([1, 5, 10, 20, 30])
        ax.grid(alpha=0.25)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].set_ylabel("Macro F1", fontsize=10)
    axes[0].set_title(f"Selected Config ({selected['config_id']}): Train vs. Fold Eval Macro F1", fontsize=11, fontweight="bold")
    axes[0].legend(fontsize=7.8, ncol=2, frameon=True)

    axes[1].set_ylabel("Mean OvR Perceptron Loss Diagnostic", fontsize=10)
    axes[1].set_title("Mean Multiclass OvR Perceptron Loss Diagnostic (Non-Monotonic)", fontsize=11, fontweight="bold")
    axes[1].legend(fontsize=7.8, ncol=2, frameon=True)

    fig.tight_layout()
    return _save(fig, "02_epoch_learning_curves.png")


def _fig03_grid_search(grid_df: pd.DataFrame, selected: dict) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.2), sharey=True)
    epochs = [1, 5, 10, 20, 30]
    for ax, sc in zip(axes, ["ROBUST_FALLBACK", "STANDARD"]):
        sub = grid_df[grid_df["scaler"] == sc].copy()
        sub["row_lbl"] = sub.apply(lambda r: f"eta0={r['eta0']}, pen={r['penalty']}", axis=1)
        piv = sub.pivot(index="row_lbl", columns="epoch", values="mean_eval_macro_f1")[epochs]
        im = ax.imshow(piv.to_numpy(dtype=float), cmap="YlGnBu", vmin=float(grid_df["mean_eval_macro_f1"].min()), vmax=float(grid_df["mean_eval_macro_f1"].max()))
        ax.set_xticks(range(len(epochs)))
        ax.set_xticklabels([str(e) for e in epochs], fontsize=9.5)
        ax.set_yticks(range(len(piv.index)))
        ax.set_yticklabels(piv.index, fontsize=9)
        ax.set_xlabel("Epoch Checkpoint", fontsize=10)
        ax.set_title(f"Scaler: {sc} (Mean 3-Fold Eval Macro F1)", fontsize=11, fontweight="bold")
        for r in range(piv.shape[0]):
            for c in range(piv.shape[1]):
                val = piv.iloc[r, c]
                is_sel = (sc == selected["scaler"] and piv.index[r] == f"eta0={selected['eta0']}, pen={selected['penalty']}" and epochs[c] == selected["epochs"])
                txt = f"{val:.4f}" + (" *" if is_sel else "")
                ax.text(c, r, txt, ha="center", va="center", fontsize=8.3,
                        fontweight="bold" if is_sel else "normal",
                        color="white" if val > 0.5 * (grid_df["mean_eval_macro_f1"].min() + grid_df["mean_eval_macro_f1"].max()) else "#1a252f")
    fig.suptitle("Real-Only Temporal CV Hyperparameter Search (12 Configs x 5 Checkpoints; * = Selected)", fontsize=12.5, fontweight="bold", y=0.99)
    fig.tight_layout()
    return _save(fig, "03_hyperparameter_search_results.png")


def _fig04_temporal_folds(fold_df: pd.DataFrame) -> Path:
    exps = ["P17-01_REAL_B0", "P17-02_SQRT_WEIGHT", "P17-03_BALANCED_WEIGHT", "P17-04_SMOTENC", "P17-05_CTGAN", "P17-06_ROS"]
    short = ["P17-01\nReal B0", "P17-02\nSqrt Wt", "P17-03\nBal Wt", "P17-04\nSMOTENC", "P17-05\nCTGAN", "P17-06\nROS"]
    folds = ["FOLD_1", "FOLD_2", "FOLD_3"]
    x = np.arange(len(exps))
    w = 0.24

    fig, ax = plt.subplots(figsize=(11.5, 5.2))
    f_colors = ["#1f77b4", "#16a085", "#d35400"]
    f_labels = ["FOLD_1 (Sev1=5)", "FOLD_2 (Sev1=2)", "FOLD_3 (Sev1=599)"]
    for i, (fid, clr, lbl) in enumerate(zip(folds, f_colors, f_labels)):
        vals = [float(fold_df.loc[(fold_df["experiment_id"] == e) & (fold_df["fold_id"] == fid), "eval_macro_f1"].iloc[0]) for e in exps]
        bars = ax.bar(x + (i - 1) * w, vals, w, label=lbl, color=clr, alpha=0.9)
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.006, f"{h:.3f}", ha="center", va="bottom", fontsize=7.5)

    means = [float(fold_df.loc[fold_df["experiment_id"] == e, "eval_macro_f1"].mean()) for e in exps]
    ax.plot(x, means, color="#2c3e50", marker="D", lw=2.0, ms=6.5, label="3-Fold Equal-Weight Mean", zorder=5)

    ax.set_xticks(x)
    ax.set_xticklabels(short, fontsize=9.2)
    ax.set_ylabel("Temporal Fold Evaluation Macro F1", fontsize=10)
    ax.set_ylim(0, max(float(fold_df["eval_macro_f1"].max()) + 0.08, 0.45))
    ax.set_title("Temporal Fold Performance Across Strategies (Note Severe Minority Support Shift Across Folds)", fontsize=11.5, fontweight="bold")
    ax.legend(frameon=True, fontsize=8.8, ncol=2)
    ax.grid(axis="y", alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    return _save(fig, "04_temporal_fold_performance.png")


def _fig05_strategy_comparison(val_df: pd.DataFrame) -> Path:
    exps = val_df["experiment_id"].tolist()
    short = [e.replace("P17-", "P").replace("_", "\n", 1) for e in exps]
    x = np.arange(len(exps))
    w = 0.28

    fig, ax = plt.subplots(figsize=(13.2, 5.4))
    b1 = ax.bar(x - w, val_df["macro_f1"], w, label="Macro F1 (Primary)", color="#1f77b4")
    b2 = ax.bar(x, val_df["balanced_accuracy"], w, label="Balanced Accuracy", color="#16a085")
    b3 = ax.bar(x + w, val_df["macro_average_precision"], w, label="Macro Average Precision", color="#e67e22")

    for bar in b1:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.006, f"{h:.3f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")

    ax.axhline(0.304781, color="#c0392b", linestyle="--", lw=1.4, label="TASK-16 Untuned LightGBM Real-Only (0.3048)")
    ax.axhline(0.231388, color="#7f8c8d", linestyle=":", lw=1.3, label="TASK-16 Dummy Majority (0.2314)")

    ax.set_xticks(x)
    ax.set_xticklabels(short, fontsize=8.2)
    ax.set_ylabel("Outer Guarded VALIDATION Score (n=50,000)", fontsize=10)
    ax.set_ylim(0, max(float(val_df[["macro_f1", "balanced_accuracy", "macro_average_precision"]].max().max()), 0.35) + 0.12)
    ax.set_title("Full-TRAIN Perceptron Strategy & Control Comparison on Outer VALIDATION", fontsize=12.5, fontweight="bold")
    ax.legend(frameon=True, fontsize=8.3, ncol=2)
    ax.grid(axis="y", alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    return _save(fig, "05_model_strategy_comparison.png")


def _fig06_minority_pr(per_class_df: pd.DataFrame) -> Path:
    exps = list(dict.fromkeys(per_class_df["experiment_id"].tolist()))
    short = [e.split("_")[0] for e in exps]

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2))
    for ax, sev in zip(axes, [1, 4]):
        sub = per_class_df[per_class_df["severity_class"] == sev].set_index("experiment_id").loc[exps].reset_index()
        x = np.arange(len(exps))
        w = 0.26
        b1 = ax.bar(x - w, sub["precision"], w, label="Precision", color="#8e44ad")
        b2 = ax.bar(x, sub["recall"], w, label="Recall", color="#1f77b4")
        b3 = ax.bar(x + w, sub["f1"], w, label="F1-Score", color="#16a085")
        for bars in [b1, b2, b3]:
            for bar in bars:
                h = bar.get_height()
                if h > 0.005:
                    ax.text(bar.get_x() + bar.get_width() / 2, h + 0.01, f"{h:.2f}", ha="center", va="bottom", fontsize=7.0)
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
    fig.suptitle("Perceptron Row-Normalized Confusion Matrix Grid (Outer VALIDATION, n=50,000)", fontsize=13, fontweight="bold", y=0.995)
    fig.subplots_adjust(right=0.90, hspace=0.42, wspace=0.28)
    cbar_ax = fig.add_axes([0.92, 0.15, 0.02, 0.72])
    fig.colorbar(im, cax=cbar_ax, label="Row-Normalized Recall / Rate")
    return _save(fig, "07_normalized_confusion_matrix_grid.png")


def _fig08_roc_curves(val_results: dict) -> Path:
    exps = [
        ("P17-01_REAL_B0", "P17-01 Real B0", COLORS["real"], "-"),
        ("P17-02_SQRT_WEIGHT", "P17-02 Sqrt Wt", COLORS["sqrt"], "--"),
        ("P17-03_BALANCED_WEIGHT", "P17-03 Bal Wt", COLORS["bal"], "-."),
        ("P17-04_SMOTENC", "P17-04 SMOTENC", COLORS["smotenc"], "-"),
        ("P17-05_CTGAN", "P17-05 CTGAN", COLORS["ctgan"], ":"),
        ("P17-06_ROS", "P17-06 ROS", COLORS["ros"], "--"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11.8, 9.2))
    for ax, c in zip(axes.flat, [1, 2, 3, 4]):
        ax.plot([0, 1], [0, 1], color="#bdc3c7", linestyle="--", lw=1.0)
        for eid, lbl, clr, ls in exps:
            rc = val_results[eid]["metrics"]["roc_curves"][c]
            ax.plot(rc["fpr"], rc["tpr"], color=clr, linestyle=ls, lw=1.7, label=f"{lbl} (AUC={rc['auc']:.3f})")
        ax.set_title(f"Binary OvR ROC Curve — Severity {c} (Raw Decision Score)", fontsize=10.8, fontweight="bold")
        ax.set_xlabel("False Positive Rate", fontsize=9.5)
        ax.set_ylabel("True Positive Rate", fontsize=9.5)
        ax.legend(loc="lower right", fontsize=8.0, frameon=True)
        ax.grid(alpha=0.25)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.suptitle("Perceptron Class-Wise OvR ROC Curves (Decision Function Scores, Not Probabilities)", fontsize=12.5, fontweight="bold", y=0.99)
    fig.tight_layout()
    return _save(fig, "08_ovr_roc_curves.png")


def _fig09_pr_curves(val_results: dict) -> Path:
    exps = [
        ("P17-01_REAL_B0", "P17-01 Real B0", COLORS["real"], "-"),
        ("P17-02_SQRT_WEIGHT", "P17-02 Sqrt Wt", COLORS["sqrt"], "--"),
        ("P17-03_BALANCED_WEIGHT", "P17-03 Bal Wt", COLORS["bal"], "-."),
        ("P17-04_SMOTENC", "P17-04 SMOTENC", COLORS["smotenc"], "-"),
        ("P17-05_CTGAN", "P17-05 CTGAN", COLORS["ctgan"], ":"),
        ("P17-06_ROS", "P17-06 ROS", COLORS["ros"], "--"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11.8, 9.2))
    for ax, c in zip(axes.flat, [1, 2, 3, 4]):
        for eid, lbl, clr, ls in exps:
            pc = val_results[eid]["metrics"]["pr_curves"][c]
            ax.plot(pc["recall"], pc["precision"], color=clr, linestyle=ls, lw=1.7,
                    label=f"{lbl} (AP={pc['ap']:.3f}, trap={pc['trap_pr_auc']:.3f})")
        ax.set_title(f"Precision-Recall Curve — Severity {c} (Raw Decision Score)", fontsize=10.8, fontweight="bold")
        ax.set_xlabel("Recall", fontsize=9.5)
        ax.set_ylabel("Precision", fontsize=9.5)
        ax.set_xlim(0, 1.0)
        ax.set_ylim(0, 1.05)
        ax.legend(loc="upper right", fontsize=7.6, frameon=True)
        ax.grid(alpha=0.25)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.suptitle("Perceptron Precision-Recall Curves (AP & Trapezoidal PR-AUC Shown Separately)", fontsize=12.5, fontweight="bold", y=0.99)
    fig.tight_layout()
    return _save(fig, "09_precision_recall_curves.png")


def generate_all_perceptron_figures(
    selected: dict,
    grid_df: pd.DataFrame,
    epoch_df: pd.DataFrame,
    fold_df: pd.DataFrame,
    val_df: pd.DataFrame,
    per_class_df: pd.DataFrame,
    val_results: dict,
) -> list[Path]:
    return [
        _fig01_architecture(selected),
        _fig02_epoch_curves(epoch_df, selected),
        _fig03_grid_search(grid_df, selected),
        _fig04_temporal_folds(fold_df),
        _fig05_strategy_comparison(val_df),
        _fig06_minority_pr(per_class_df),
        _fig07_confusion_grid(val_results),
        _fig08_roc_curves(val_results),
        _fig09_pr_curves(val_results),
    ]


def build_terminal_summary(summary: dict) -> str:
    sel = summary["selected_config"]
    vf1 = summary["validation_macro_f1"]
    res = summary["resource_usage"]
    val = summary["validation"]
    lines = [
        "=" * 60,
        "TASK-17 — PERCEPTRON TRAINING & TEMPORAL EVALUATION",
        "=" * 60,
        f"Dataset version: {summary['dataset_version']}",
        f"Grid configuration count: {summary['grid_configuration_count']} configs x 5 checkpoints (60 candidates)",
        f"Selected scaler / eta0 / penalty / alpha / epochs: {sel['scaler']} / {sel['eta0']} / {sel['penalty']} / {sel['alpha']} / {sel['epochs']}",
        f"Mean temporal CV Macro F1 (selected real-only): {sel['mean_eval_macro_f1']:.6f}",
        "",
        "OUTER VALIDATION — MACRO F1 (9 FULL-TRAIN MODELS)",
    ]
    for eid, score in vf1.items():
        lines.append(f"{eid}: {score:.6f}")
    lines += [
        "",
        "MINORITY CLASS PERFORMANCE (OUTER VALIDATION)",
        f"Severity 1 Recall/F1 (TP/FP): {summary['minority_summary']['severity_1']}",
        f"Severity 4 Recall/F1: {summary['minority_summary']['severity_4']}",
        "",
        "STRATEGY SUMMARY",
        f"Best weighting/augmentation strategy (Validation Macro F1): {summary['best_strategy']['experiment_id']} ({summary['best_strategy']['macro_f1']:.6f}, delta vs P17-01={summary['best_strategy']['delta_vs_real']:+.6f})",
        f"Historical TASK-16 untuned LightGBM Real-Only Macro F1: 0.304781 (not directly tuned; model family winner NOT finalized)",
        "",
        "RESOURCE USAGE",
        f"Total model fit time: {res['total_fit_seconds']:.2f}s",
        f"Execution time: {res['execution_seconds']:.2f}s",
        f"Peak RAM: {res['peak_ram_mib']:.2f} MiB",
        "",
        "VALIDATION",
        f"Passed checks: {val['passed_checks']}",
        f"Failed checks: {val['failed_checks']}",
        "TEST accessed: NO",
        "",
        f"FINAL STATUS: {summary['final_status']}",
        "=" * 60,
    ]
    return "\n".join(lines) + "\n"


def write_perceptron_reports(
    summary: dict,
    grid_df: pd.DataFrame,
    fold_df: pd.DataFrame,
    val_df: pd.DataFrame,
    per_class_df: pd.DataFrame,
    aug_df: pd.DataFrame,
) -> dict:
    TASK_DIR.mkdir(parents=True, exist_ok=True)
    term_txt = build_terminal_summary(summary)
    term_path = TASK_DIR / "TASK_17_TERMINAL.txt"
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

    sel = summary["selected_config"]
    sev1_df = per_class_df[per_class_df["severity_class"] == 1][
        ["experiment_id", "support", "predicted_count", "true_positives", "false_positives", "precision", "recall", "f1"]
    ]
    top_grid = grid_df.head(10)

    report_md = f"""# TASK-17 — Perceptron Model Training & Temporal Evaluation

## 1. Executive Summary

- **Final Status:** `{summary['final_status']}`
- **Selected Real-Only Temporal CV Configuration:** `scaler={sel['scaler']}`, `eta0={sel['eta0']}`, `penalty={sel['penalty']}`, `alpha={sel['alpha']}`, `epochs={sel['epochs']}` (3-Fold Mean Macro F1 = **{sel['mean_eval_macro_f1']:.4f}**, Mean Balanced Accuracy = **{sel['mean_eval_balanced_accuracy']:.4f}**).
- **Best Full-TRAIN Strategy on Outer Guarded VALIDATION (`n=50,000`):** `{summary['best_strategy']['experiment_id']}` with Macro F1 = **{summary['best_strategy']['macro_f1']:.4f}** (delta vs. `P17-01_REAL_B0` = `{summary['best_strategy']['delta_vs_real']:+.4f}`).
- **Decision-Score Semantics:** All ROC-AUC, Average Precision, and trapezoidal PR-AUC metrics were computed per-class in binary OvR mode directly from raw `decision_function` scores. Scores were **never** labeled as probabilities and no artificial softmax calibration was applied.
- **Model Family Winner:** Not finalized in TASK-17; TASK-16 untuned LightGBM (`0.3048` real-only, `0.3128` Real+SMOTENC) is cited strictly as a historical untuned reference.

## 2. Hyperparameter Search (Real-Only Temporal CV — Top 10 of 60 Candidates)

{_md_table(top_grid, ['config_id', 'scaler', 'eta0', 'penalty', 'epoch', 'mean_eval_macro_f1', 'std_eval_macro_f1', 'mean_eval_balanced_accuracy', 'pooled_oof_macro_f1'])}

## 3. Temporal Fold Evaluation (`P17-01` to `P17-06`)

> **Low-Support & Temporal Shift Warning:** Evaluation Severity 1 support shifts sharply across folds: `FOLD_1 = 5`, `FOLD_2 = 2`, `FOLD_3 = 599` (out of 30,000 rows per fold). `P17-07_REAL_A1`, `P17-08_NO_WEATHER`, and `P17-09_GUARDED_B0` are full-TRAIN control experiments (`temporal CV = NOT_RUN_CONTROL_FULL_TRAIN_ONLY`).

{_md_table(fold_df, ['experiment_id', 'fold_id', 'train_rows', 'eval_sev1_support', 'eval_macro_f1', 'eval_balanced_accuracy', 'eval_macro_ovr_roc_auc', 'eval_macro_average_precision'])}

## 4. Outer Guarded VALIDATION Results (All 9 Full-TRAIN Models, `n=50,000`)

{_md_table(val_df, ['experiment_id', 'pipeline_id', 'temporal_cv_status', 'train_rows', 'n_features', 'macro_f1', 'balanced_accuracy', 'accuracy', 'weighted_f1', 'macro_ovr_roc_auc', 'macro_average_precision', 'macro_trapezoidal_pr_auc'])}

## 5. Severity 1 Deep-Dive (Recall vs. False Positive Explosion)

{_md_table(sev1_df)}

## 6. Strategy & Augmentation Comparison vs. `P17-01_REAL_B0`

{_md_table(aug_df)}

## 7. Historical Reference & Verified TASK-16 Reporting Errata Note

- **Historical Reference (TASK-16 Untuned LightGBM):** Dummy `0.2314`, Real-only `0.3048`, Real+SMOTENC `0.3128`, Real+CTGAN `0.3012`, Real+ROS `0.3103` (all had `0.000` Severity 1 recall). Because LightGBM was fixed/untuned in TASK-16, no final model-family winner is declared here.
- **Confirmed TASK-16 Errata Note (Read-Only Audit; TASK-16 Artifacts Preserved Unchanged):**
  1. In `reports/tables/utility_augmentation_comparison.csv`, the `U1_TRTR_FULL` self-reference row recorded `prob_delta_gt_zero = 0.5` as a placeholder; mathematically, a self-comparison has identically zero delta (`P(delta > 0) = 0.0` / `NOT_APPLICABLE`).
  2. In `reports/tables/utility_pool_generation_summary.csv`, SMOTENC's single joint 4-class `fit_resample()` duration (`558.58s`) was divided equally (`139.645s`) across the four class rows; in practice, compute was dominated by the 101,674-row Severity 2 k-NN pass rather than uniform per-class time.
  - Neither reporting detail affected any TASK-16 classification metrics, checksums, or conclusions; TASK-16 files were intentionally left untouched.
"""
    report_path = TASK_DIR / "TASK_17_REPORT.md"
    report_path.write_text(report_md, encoding="utf-8")

    pres_md = f"""# TASK-17 Presentation Notes — Perceptron (EN / TR)

## 1. How Does the Multiclass Perceptron Work? / Çok Sınıflı Perceptron Nasıl Çalışır?
- **EN:** The One-vs-Rest (OvR) Perceptron learns 4 linear hyperplanes (`w_k^T x + b_k` for Severity 1–4) via mistake-driven incremental updates (`partial_fit`). At prediction time it selects `argmax_k (w_k^T x + b_k)`. It outputs raw margin-like decision scores, **not** calibrated probabilities.
- **TR:** One-vs-Rest (OvR) Perceptron, hata güdümlü artımlı güncellemeler (`partial_fit`) ile 4 doğrusal hiperdüzlem (`w_k^T x + b_k`) öğrenir ve en yüksek skoru veren sınıfı seçer. Çıktıları olasılık değil, ham karar skorlarıdır (`decision_function`).

## 2. Why Is Scaling Critical? / Ölçekleme (Scaling) Neden Kritiktir?
- **EN:** Because Perceptron updates `w <- w + eta0 * y * x` directly in feature space, unscaled features with large magnitudes (e.g., longitude or temperature) dominate gradient steps over 0/1 one-hot indicators. We compared `ROBUST_FALLBACK` vs. `STANDARD` strictly on real-only temporal CV; **`{sel['scaler']}`** won.
- **TR:** Perceptron ağırlık güncellemesi (`w <- w + eta0 * y * x`) doğrudan öznitelik ölçeğine duyarlıdır. Ölçeklenmemiş büyük sayısal değişkenler 0/1 one-hot sütunlarını bastırır. Gerçek-only zamansal CV üzerinde `ROBUST_FALLBACK` ve `STANDARD` karşılaştırılmış ve **`{sel['scaler']}`** seçilmiştir.

## 3. Epochs, Learning Rate (`eta0`) & Regularization (`penalty`) / Epoch, Öğrenme Oranı ve Düzenlileştirme
- **EN:** Across 12 configurations × 5 checkpoints (`1, 5, 10, 20, 30` epochs) trained incrementally with deterministic epoch-specific shuffling (`shuffle=False` internally), the best real-only temporal CV setting was **`eta0={sel['eta0']}`**, **`penalty={sel['penalty']}`** (`alpha={sel['alpha']}`), **`epochs={sel['epochs']}`** (Mean CV Macro F1 = **{sel['mean_eval_macro_f1']:.4f}**). Perceptron loss is non-monotonic because mistake-driven updates oscillate on non-separable noisy tabular data.
- **TR:** 12 yapılandırma × 5 kontrol noktası (`1, 5, 10, 20, 30` epoch) artımlı ve deterministik karıştırmayla eğitilmiştir. En iyi zamansal CV ayarı **`eta0={sel['eta0']}`**, **`penalty={sel['penalty']}`**, **`epochs={sel['epochs']}`** (Ortalama CV Macro F1 = **{sel['mean_eval_macro_f1']:.4f}**) olarak sabitlenmiştir. Doğrusal ayrıştırılamayan gerçek veride Perceptron kaybının monoton düşmemesi beklenen bir davranıştır.

## 4. Class Imbalance: Weighting vs. Augmentation / Sınıf Dengesizliği: Ağırlıklandırma ve Artırma
- **EN:** We compared `P17-01` (real-only), `P17-02` (sqrt weights), `P17-03` (balanced weights), `P17-04` (SMOTENC), `P17-05` (CTGAN Extended), and `P17-06` (Random Oversampling). Best validation Macro F1: **`{summary['best_strategy']['experiment_id']}`** (**{summary['best_strategy']['macro_f1']:.4f}**, `{summary['best_strategy']['delta_vs_real']:+.4f}` vs. real-only). Aggressive weighting/augmentation can lift minority recall at the cost of precision/false positives — explicitly audited in the Severity 1 TP/FP table.
- **TR:** Gerçek-only, karekök ağırlık, dengeli ağırlık, SMOTENC, CTGAN Extended ve Random Oversampling aynı seçilmiş hiperparametrelerle karşılaştırılmıştır. En iyi doğrulama Macro F1: **`{summary['best_strategy']['experiment_id']}`** (**{summary['best_strategy']['macro_f1']:.4f}**). Azınlık recall artışı ile yanlış pozitif (FP) artışı arasındaki denge Severity 1 TP/FP tablosunda şeffafça gösterilmiştir.
"""
    pres_path = TASK_DIR / "TASK_17_PRESENTATION_NOTES.md"
    pres_path.write_text(pres_md, encoding="utf-8")

    return dict(terminal=term_path, report=report_path, presentation_notes=pres_path)
