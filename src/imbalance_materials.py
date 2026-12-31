"""TASK-20 presentation figures (8 PNGs @ 300 DPI), reports, and EN/TR notes."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import pandas as pd

import feature_engineering_io as io

FIG_DIR = io.ROOT / "reports/figures/imbalance_policy"
TASK_DIR = io.ROOT / "reports/tasks"


def _save(fig, name: str) -> Path:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    p = FIG_DIR / name
    fig.savefig(p, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return p


def _fig01_architecture(sel_lgbm: str, sel_tabnet: str, sel_perc: str) -> Path:
    fig, ax = plt.subplots(figsize=(13.6, 5.8))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 6.5)
    ax.axis("off")

    ax.text(7.0, 6.1, "TASK-20: Class Imbalance Combination & Decision Policy Optimization Architecture",
            ha="center", va="center", fontsize=13.5, fontweight="bold", color="#1a252f")
    ax.text(7.0, 5.7,
            f"OOF-Only Policy Search (18 Models x 30 Policies = 540) -> 7 Minority Protection Rules -> Locked Final TEST Candidate Registry",
            ha="center", va="center", fontsize=9.5, color="#555555")

    def _box(x, y, w, h, title, body, fc, ec):
        ax.add_patch(patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.12", facecolor=fc, edgecolor=ec, lw=1.4))
        ax.text(x + w / 2, y + h - 0.24, title, ha="center", va="top", fontsize=9.2, fontweight="bold", color="#1a252f")
        ax.text(x + w / 2, y + h / 2 - 0.14, body, ha="center", va="center", fontsize=8.0, color="#222222")

    _box(0.3, 3.2, 3.0, 1.95, "4 New Weighted-Aug Models\n(16 Fits: 3 Folds + Full)",
         "I20-L01: LGBM SMOTENC + w0.25\nI20-L02: LGBM ROS + w0.25\nI20-T01: TabNet SMOTENC + w0.25\nI20-T02: TabNet ROS + w0.25\nPost-aug normalized weights", "#ebf5fb", "#1f77b4")
    _box(0.3, 0.8, 3.0, 1.9, "Existing OOF Candidates",
         "8 LightGBM (L18-01..08)\n6 TabNet (T19-01..06)\n+ 4 New = 18 OOF Models\n90,000 OOF rows each\nPerceptron: argmax reference", "#f5eef8", "#8e44ad")

    _box(4.0, 1.9, 3.3, 2.7, "OOF Decision Policy Search\n(30 Multipliers x 18 = 540)",
         "adjusted_c = prob_c * m_c\nm1 in [1,2,4,8,16,32]\nm4 in [0.5,1,1.5,2,3]\n7 Protection Rules:\n- Mean & Pooled F1 >= Identity\n- Sev1 F1 > Identity & TP > 0\n- Fold FPR <= 0.01\n- Prec >= 2x Prevalence", "#e8f8f5", "#16a085")

    _box(8.0, 3.2, 2.7, 1.95, "Locked Pre-Val Selections",
         f"LightGBM: {sel_lgbm}\nTabNet: {sel_tabnet}\nPerceptron: {sel_perc}\nChronological transfer\n(F1+2 -> F3) diagnostic", "#fef5e7", "#d35400")
    _box(8.0, 0.8, 2.7, 1.9, "Outer VALIDATION\n(Locked Evaluation Only)",
         "50,000 Guarded Real Rows\nNO threshold search on VAL\nBefore/After policy audit\nTransition counts logged", "#f4f6f7", "#2c3e50")

    _box(11.3, 1.3, 2.4, 3.5, "Final TEST Registry\n(Locked for TASK-21)",
         "Primary CV-Selected (3)\nControlled References (5)\nDev Secondary Refs (2)\n+ Identity Comparators\nDeduplicated & SHA-256\n\nTEST SET:\nNOT ACCESSED", "#fdedec", "#c0392b")

    akw = dict(arrowstyle="->", lw=1.4, color="#34495e", mutation_scale=13)
    ax.annotate("", xy=(3.98, 3.6), xytext=(3.32, 4.15), arrowprops=akw)
    ax.annotate("", xy=(3.98, 2.6), xytext=(3.32, 1.75), arrowprops=akw)
    ax.annotate("", xy=(7.98, 4.1), xytext=(7.32, 3.55), arrowprops=akw)
    ax.annotate("", xy=(7.98, 1.75), xytext=(7.32, 2.65), arrowprops=akw)
    ax.annotate("", xy=(11.28, 3.0), xytext=(10.72, 4.0), arrowprops=akw)
    ax.annotate("", xy=(11.28, 2.5), xytext=(10.72, 1.8), arrowprops=akw)
    return _save(fig, "01_class_imbalance_optimization_architecture.png")


def _fig02_combo_results(combo_df: pd.DataFrame) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2), sharey=True)
    for ax, fam, title in zip(axes, ["LightGBM", "TabNet"], ["LightGBM: Weighting + Augmentation Controls", "TabNet: Weighting + Augmentation Controls"]):
        sub = combo_df[combo_df["model_family"] == fam].copy()
        x = np.arange(len(sub))
        w = 0.34
        b1 = ax.bar(x - w / 2, sub["cv_mean_macro_f1"], w, label="3-Fold CV Mean Macro F1", color="#1f77b4")
        b2 = ax.bar(x + w / 2, sub["val_macro_f1"], w, label="Outer VALIDATION Macro F1", color="#16a085")
        for bars in [b1, b2]:
            for bar in bars:
                h = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2, h + 0.006, f"{h:.3f}", ha="center", va="bottom", fontsize=7.6)
        ax.set_xticks(x)
        ax.set_xticklabels([lbl.replace("_", "\n") for lbl in sub["short_label"]], fontsize=8.0)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.legend(frameon=True, fontsize=8.5)
        ax.grid(axis="y", alpha=0.25)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[0].set_ylabel("Macro F1 (Identity Argmax)", fontsize=10)
    axes[0].set_ylim(0, float(combo_df[["cv_mean_macro_f1", "val_macro_f1"]].max().max()) + 0.08)
    fig.suptitle("Weighting (w0.25) & Augmentation Combination vs. Isolated Controls (Non-Causal)", fontsize=12, fontweight="bold", y=0.99)
    fig.tight_layout()
    return _save(fig, "02_weighting_and_augmentation_combination_results.png")


def _fig03_sev1_tradeoff(search_df: pd.DataFrame) -> Path:
    fig, ax = plt.subplots(figsize=(10.2, 5.2))
    rej = search_df[(~search_df["is_identity"]) & (~search_df["admissible_non_identity"])]
    adm = search_df[search_df["admissible_non_identity"]]
    ident = search_df[search_df["is_identity"]]

    ax.scatter(rej["pooled_sev1_recall"], rej["pooled_sev1_precision"], c="#bdc3c7", alpha=0.45, s=26, label=f"Rejected Policies (n={len(rej)})")
    ax.scatter(ident["pooled_sev1_recall"], ident["pooled_sev1_precision"], c="#2c3e50", marker="s", s=55, label=f"Identity Baselines (n={len(ident)})", zorder=4)
    if len(adm) > 0:
        ax.scatter(adm["pooled_sev1_recall"], adm["pooled_sev1_precision"], c="#16a085", edgecolor="#1a252f", s=75, label=f"Admissible Non-Identity (n={len(adm)})", zorder=5)

    prev2x = 2.0 * (606.0 / 90000.0)
    ax.axhline(prev2x, color="#c0392b", linestyle="--", lw=1.3, label=f"Min Precision Floor = 2x Prevalence ({prev2x:.4f})")
    ax.set_xlabel("Pooled OOF Severity 1 Recall (Support=606)", fontsize=10)
    ax.set_ylabel("Pooled OOF Severity 1 Precision", fontsize=10)
    ax.set_title("Severity 1 Precision–Recall Trade-off Across All 540 OOF Policy Evaluations", fontsize=12, fontweight="bold")
    ax.legend(frameon=True, fontsize=8.8)
    ax.grid(alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    return _save(fig, "03_severity1_precision_recall_tradeoff.png")


def _fig04_multiplier_heatmap(search_df: pd.DataFrame, lgbm_id: str, tabnet_id: str) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.0))
    m1_vals = [1.0, 2.0, 4.0, 8.0, 16.0, 32.0]
    m4_vals = [0.5, 1.0, 1.5, 2.0, 3.0]
    for ax, eid, title in zip(axes, [lgbm_id, tabnet_id], [f"LightGBM ({lgbm_id})", f"TabNet ({tabnet_id})"]):
        sub = search_df[search_df["experiment_id"] == eid]
        piv = sub.pivot(index="m1", columns="m4", values="mean_fold_macro_f1").loc[m1_vals, m4_vals]
        adm_piv = sub.pivot(index="m1", columns="m4", values="admissible_non_identity").loc[m1_vals, m4_vals]
        im = ax.imshow(piv.to_numpy(dtype=float), cmap="YlGnBu", aspect="auto")
        ax.set_xticks(range(len(m4_vals)))
        ax.set_xticklabels([f"{v:g}" for v in m4_vals], fontsize=9.2)
        ax.set_yticks(range(len(m1_vals)))
        ax.set_yticklabels([f"{int(v)}" for v in m1_vals], fontsize=9.2)
        ax.set_xlabel("Severity 4 Multiplier (m4)", fontsize=10)
        ax.set_ylabel("Severity 1 Multiplier (m1)", fontsize=10)
        ax.set_title(f"{title}\nMean 3-Fold OOF Macro F1 (* = Admissible)", fontsize=10.5, fontweight="bold")
        vmin, vmax = float(piv.min().min()), float(piv.max().max())
        mid = 0.5 * (vmin + vmax)
        for r in range(len(m1_vals)):
            for c in range(len(m4_vals)):
                val = piv.iloc[r, c]
                mark = "*" if bool(adm_piv.iloc[r, c]) else ""
                ax.text(c, r, f"{val:.3f}{mark}", ha="center", va="center", fontsize=8.2,
                        fontweight="bold" if mark else "normal",
                        color="white" if val > mid else "#1a252f")
        fig.colorbar(im, ax=ax, label="Mean Fold Macro F1")
    fig.suptitle("Decision Multiplier Search Heatmap on OOF Probabilities (30 Policies per Model)", fontsize=12, fontweight="bold", y=0.99)
    fig.tight_layout()
    return _save(fig, "04_decision_multiplier_search_heatmap.png")


def _fig05_before_after_f1(val_comp_df: pd.DataFrame) -> Path:
    df = val_comp_df.sort_values("val_after_macro_f1", ascending=True).copy()
    y = np.arange(len(df))
    h = 0.36
    fig, ax = plt.subplots(figsize=(11.2, 6.8))
    ax.barh(y - h / 2, df["val_before_macro_f1"], h, label="Identity Argmax (Before Policy)", color="#7f8c8d", alpha=0.85)
    ax.barh(y + h / 2, df["val_after_macro_f1"], h, label="OOF-Selected Policy (After Policy)", color="#1f77b4", alpha=0.92)
    for i, (b, a, st) in enumerate(zip(df["val_before_macro_f1"], df["val_after_macro_f1"], df["policy_id"])):
        delta = a - b
        tag = f" {delta:+.4f} ({st})" if st != "P_IDENTITY" else " (Identity)"
        ax.text(max(b, a) + 0.004, i, f"{a:.4f}{tag}", va="center", fontsize=7.6)
    ax.set_yticks(y)
    ax.set_yticklabels(df["experiment_id"], fontsize=8.4)
    ax.set_xlabel("Outer Guarded VALIDATION Macro F1 (n=50,000, Locked Evaluation)", fontsize=10)
    ax.set_xlim(0, float(df[["val_before_macro_f1", "val_after_macro_f1"]].max().max()) + 0.14)
    ax.set_title("Outer VALIDATION Macro F1 Before vs. After OOF-Selected Decision Policy", fontsize=12, fontweight="bold")
    ax.legend(frameon=True, fontsize=8.8, loc="lower right")
    ax.grid(axis="x", alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    return _save(fig, "05_macro_f1_before_and_after_decision_policy.png")


def _fig06_tp_vs_fp(val_comp_df: pd.DataFrame) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.0))
    for ax, stage, tp_col, fp_col, clr in zip(
        axes,
        ["Before Policy (Identity Argmax)", "After OOF-Selected Decision Policy"],
        ["val_before_sev1_tp", "val_after_sev1_tp"],
        ["val_before_sev1_fp", "val_after_sev1_fp"],
        ["#2c3e50", "#16a085"],
    ):
        ax.scatter(val_comp_df[fp_col], val_comp_df[tp_col], color=clr, s=75, edgecolor="#1a252f", alpha=0.9)
        for _, r in val_comp_df.iterrows():
            if r[tp_col] > 0 or r[fp_col] > 100:
                ax.annotate(r["experiment_id"].split("_")[0], (r[fp_col], r[tp_col]),
                            xytext=(4, 4), textcoords="offset points", fontsize=7.6)
        ax.set_xlabel("Severity 1 False Positives (Outer VALIDATION, n=50,000)", fontsize=9.5)
        ax.set_ylabel("Severity 1 True Positives (out of 294)", fontsize=9.5)
        ax.set_title(stage, fontsize=11, fontweight="bold")
        ax.grid(alpha=0.25)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.suptitle("Severity 1 True Positives vs. False Positives Across All 18 Candidates", fontsize=12, fontweight="bold", y=0.99)
    fig.tight_layout()
    return _save(fig, "06_minority_true_positives_vs_false_positives.png")


def _fig07_temporal_stability(stab_df: pd.DataFrame) -> Path:
    top_sub = stab_df.sort_values("f3_transferred_macro_f1", ascending=False).head(10).copy()
    x = np.arange(len(top_sub))
    w = 0.34
    fig, ax = plt.subplots(figsize=(12.2, 5.0))
    b1 = ax.bar(x - w / 2, top_sub["f3_identity_macro_f1"], w, label="FOLD_3 Identity Argmax", color="#7f8c8d")
    b2 = ax.bar(x + w / 2, top_sub["f3_transferred_macro_f1"], w, label="FOLD_3 Transferred Policy (Selected on FOLD_1+2, Sev1=7)", color="#d35400")
    for bars in [b1, b2]:
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.005, f"{h:.3f}", ha="center", va="bottom", fontsize=7.4)
    ax.set_xticks(x)
    ax.set_xticklabels([e.split("_")[0] + "\n" + p for e, p in zip(top_sub["experiment_id"], top_sub["f12_selected_policy"])], fontsize=7.6)
    ax.set_ylabel("FOLD_3 OOF Macro F1 (Sev1 Support=599)", fontsize=10)
    ax.set_ylim(0, float(top_sub[["f3_identity_macro_f1", "f3_transferred_macro_f1"]].max().max()) + 0.09)
    ax.set_title("Exploratory Chronological Policy Transfer Sensitivity (FOLD_1+2 [LOW_SUPPORT: Sev1=7] -> FOLD_3)", fontsize=11.5, fontweight="bold")
    ax.legend(frameon=True, fontsize=8.6)
    ax.grid(axis="y", alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    return _save(fig, "07_temporal_policy_stability.png")


def _fig08_final_registry(reg_df: pd.DataFrame) -> Path:
    df = reg_df.sort_values("val_macro_f1", ascending=True).copy()
    y = np.arange(len(df))
    clr_map = {
        "PRIMARY_CV_SELECTED": "#1f77b4",
        "CONTROLLED_REFERENCE": "#7f8c8d",
        "SECONDARY_DEVELOPMENT_REFERENCE": "#16a085",
        "IDENTITY_COMPARATOR": "#e67e22",
    }
    colors = [clr_map.get(s, "#2c3e50") for s in df["selection_basis"]]

    fig, ax = plt.subplots(figsize=(11.6, 5.8))
    bars = ax.barh(y, df["val_macro_f1"], color=colors, alpha=0.92)
    for i, (v, b) in enumerate(zip(df["val_macro_f1"], df["selection_basis"])):
        ax.text(v + 0.004, i, f"{v:.4f} [{b.replace('_', ' ')}]", va="center", fontsize=7.8)
    ax.set_yticks(y)
    ax.set_yticklabels(df["candidate_id"], fontsize=8.4)
    ax.set_xlabel("Outer Guarded VALIDATION Macro F1 (Development Reference Only — TEST Remains Locked)", fontsize=9.8)
    ax.set_xlim(0, float(df["val_macro_f1"].max()) + 0.16)
    ax.set_title("Locked Final TEST Candidate Registry (Prepared for TASK-21 Without TEST Access)", fontsize=12, fontweight="bold")
    ax.grid(axis="x", alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    return _save(fig, "08_final_model_candidate_comparison.png")


def generate_all_task20_figures(
    sel_lgbm_id: str,
    sel_tabnet_id: str,
    sel_perc_id: str,
    combo_df: pd.DataFrame,
    search_df: pd.DataFrame,
    val_comp_df: pd.DataFrame,
    stab_df: pd.DataFrame,
    reg_df: pd.DataFrame,
) -> list[Path]:
    return [
        _fig01_architecture(sel_lgbm_id, sel_tabnet_id, sel_perc_id),
        _fig02_combo_results(combo_df),
        _fig03_sev1_tradeoff(search_df),
        _fig04_multiplier_heatmap(search_df, sel_lgbm_id, sel_tabnet_id),
        _fig05_before_after_f1(val_comp_df),
        _fig06_tp_vs_fp(val_comp_df),
        _fig07_temporal_stability(stab_df),
        _fig08_final_registry(reg_df),
    ]


def build_terminal_summary(summary: dict) -> str:
    wa = summary["weighted_augmentation"]
    dp = summary["decision_policy"]
    mq = summary["minority_quality"]
    ft = summary["final_test_preparation"]
    res = summary["resource_usage"]
    chk = summary["validation"]
    lines = [
        "=" * 60,
        "TASK-20 — IMBALANCE & DECISION POLICY",
        "=" * 60,
        f"Dataset version: {summary['dataset_version']}",
        f"New model fits completed: {summary['new_model_fits_completed']} / 16",
        f"OOF candidates: {summary['oof_candidates_count']} (8 LightGBM + 6 TabNet + 4 New)",
        f"Evaluated decision policies: {summary['evaluated_decision_policies']}",
        f"Admissible non-identity policies: {summary['admissible_non_identity_policies']}",
        "",
        "WEIGHTED AUGMENTATION",
        f"Four experiment CV Macro F1: {wa['four_cv_macro_f1']}",
        f"Four experiment Validation Macro F1: {wa['four_val_macro_f1']}",
        "",
        "DECISION POLICY",
        f"Selected LightGBM model/policy: {dp['selected_lgbm']}",
        f"Selected TabNet model/policy: {dp['selected_tabnet']}",
        f"Selected Perceptron reference: {dp['selected_perceptron']}",
        f"OOF Macro F1 before/after: {dp['oof_before_after']}",
        f"Validation Macro F1 before/after: {dp['val_before_after']}",
        "",
        "MINORITY QUALITY",
        f"Severity 1 TP/FP before/after: {mq['sev1_tp_fp_before_after']}",
        f"Severity 1 Precision/Recall/F1: {mq['sev1_prf']}",
        f"Severity 4 Precision/Recall/F1: {mq['sev4_prf']}",
        f"Protection criteria: {mq['protection_criteria_summary']}",
        "",
        "FINAL TEST PREPARATION",
        f"Primary candidates: {ft['primary_candidates']}",
        f"Secondary candidates: {ft['secondary_candidates']}",
        f"Registry locked: {ft['registry_locked']}",
        "TEST accessed: NO",
        "",
        "RESOURCE USAGE",
        f"Training time: {res['training_seconds']:.2f}s",
        f"Policy search time: {res['policy_search_seconds']:.2f}s",
        f"Execution time: {res['execution_seconds']:.2f}s",
        f"Peak RAM: {res['peak_ram_mib']:.2f} MiB",
        "",
        "VALIDATION",
        f"Passed checks: {chk['passed_checks']}",
        f"Failed checks: {chk['failed_checks']}",
        "",
        f"FINAL STATUS: {summary['final_status']}",
        "=" * 60,
    ]
    return "\n".join(lines) + "\n"


def write_task20_reports(
    summary: dict,
    combo_df: pd.DataFrame,
    selected_df: pd.DataFrame,
    val_comp_df: pd.DataFrame,
    stab_df: pd.DataFrame,
    reg_df: pd.DataFrame,
) -> dict:
    TASK_DIR.mkdir(parents=True, exist_ok=True)
    term_txt = build_terminal_summary(summary)
    term_path = TASK_DIR / "TASK_20_TERMINAL.txt"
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

    dp = summary["decision_policy"]
    report_md = f"""# TASK-20 — Class Imbalance & Decision Policy Optimization

## 1. Executive Summary

- **Final Status:** `{summary['final_status']}`
- **New Weighted Augmentation Fits:** `{summary['new_model_fits_completed']} / 16` (`I20-L01`, `I20-L02`, `I20-T01`, `I20-T02` across 3 folds + Full-TRAIN, post-augmentation `gamma=0.25`, normalized mean weight `= 1.0`, zero double weighting).
- **OOF Policy Search:** `{summary['oof_candidates_count']}` models × `30` fixed multiplier policies = `{summary['evaluated_decision_policies']}` evaluations; `{summary['admissible_non_identity_policies']}` passed all 7 minority protection rules.
- **Locked Primary CV-Selected Candidates:**
  - **LightGBM:** `{dp['selected_lgbm']}`
  - **TabNet:** `{dp['selected_tabnet']}`
  - **Perceptron (argmax reference):** `{dp['selected_perceptron']}`
- **Final TEST Candidate Registry:** Locked in `configs/final_test_candidate_registry.json` (`{len(reg_df)}` deduplicated candidates). `TEST` was **never** accessed.

## 2. Weighted Augmentation Combination vs. Isolated Controls

> Comparison is observational under matched budgets (161,756 Full-TRAIN rows) and is **not** presented as causal interaction proof.

{_md_table(combo_df, ['experiment_id', 'model_family', 'strategy', 'cv_mean_macro_f1', 'val_macro_f1', 'val_balanced_accuracy', 'val_sev1_f1', 'val_sev4_f1'])}

## 3. OOF-Selected Decision Policies (All 18 Probability Candidates)

> **Optimism Caveat:** Because the 90,000-row OOF set was also used for prior architecture/hyperparameter/strategy selection, these policy results are **not** unbiased nested-CV estimates. Protection rules (`FPR <= 0.01`, `Precision >= 2x prevalence`, `fold drop <= 0.02`) are predeclared research guardrails, not operational safety standards.

{_md_table(selected_df, ['experiment_id', 'model_family', 'selection_status', 'policy_id', 'm1', 'm4', 'id_mean_fold_f1', 'sel_mean_fold_f1', 'sel_pooled_f1', 'sel_sev1_f1', 'sel_sev1_tp', 'sel_sev1_fp', 'sel_max_fold_fpr'])}

## 4. Locked Outer VALIDATION Before vs. After Policy Comparison (`n=50,000`)

{_md_table(val_comp_df, ['experiment_id', 'policy_id', 'val_before_macro_f1', 'val_after_macro_f1', 'val_delta_macro_f1', 'val_before_sev1_tp', 'val_after_sev1_tp', 'val_before_sev1_fp', 'val_after_sev1_fp', 'total_label_transitions'])}

## 5. Exploratory Chronological Transfer Sensitivity (`FOLD_1+2` -> `FOLD_3`)

> `FOLD_1+2` has only **7** Severity 1 records (`LOW_SUPPORT`). This sensitivity is purely exploratory and was never used to alter the policy grid.

{_md_table(stab_df.head(10), ['experiment_id', 'f12_selection_status', 'f12_selected_policy', 'f3_identity_macro_f1', 'f3_transferred_macro_f1', 'f3_delta_macro_f1', 'f3_transferred_sev1_tp', 'f3_transferred_sev1_fp'])}

## 6. Locked Final TEST Candidate Registry (`configs/final_test_candidate_registry.json`)

{_md_table(reg_df, ['candidate_id', 'model_family', 'selection_basis', 'source_experiment_id', 'decision_policy', 'score_type', 'val_macro_f1'])}

## 7. Verified TASK-19 Reporting Errata Note (Read-Only Audit)

TASK-19 files were **not** modified. Two reporting details were verified from frozen TASK-19 metadata:
1. **Training Projection vs. 60-Minute Budget:** `TASK_19_REPORT.md` Section 2 stated `"projected full-plan training time 71.2 min, well inside the 60-minute budget"`, which is mathematically inconsistent (`71.2 min > 60 min`). Actual measured training time was **`3470.14s` (`57.84 min`)** — inside the 60-minute training budget — whereas total end-to-end execution time (including pilot, validation, mask extraction, and plotting) was **`3655.99s` (`60.93 min`)**.
2. **`25,664` vs. `25,684` Medium Architecture Parameters:** Verified directly from `tabnet_architecture_comparison.csv` and `configs/tabnet_experiment_manifest.json`. The architecture table recorded `FOLD_3`'s parameter count (`25,664`, where `FOLD_3` `cat_dims = [50, 5, 25, 61, 3, 3, 3, 3]`, total `153` categories), whereas `FULL_TRAIN` `T19-01_REAL_B0` has `cat_dims = [50, 5, 25, 71, 3, 3, 3, 3]` (total `163` categories). The `+10` additional `Weather_Condition` categories × `cat_emb_dim = 2` equals exactly **`+20` embedding parameters** (`25,664 + 20 = 25,684`).
"""
    report_path = TASK_DIR / "TASK_20_REPORT.md"
    report_path.write_text(report_md, encoding="utf-8")

    pres_md = f"""# TASK-20 Presentation Notes — Imbalance & Decision Policy (EN / TR)

## 1. Weighted Augmentation Combination / Ağırlıklı Artırma Kombinasyonu
- **EN:** We trained 4 combined strategies (`I20-L01/L02` LightGBM + `I20-T01/T02` TabNet) combining existing SMOTENC/ROS augmentation with gentle post-augmentation weighting (`gamma=0.25`, normalized mean weight = 1) to address residual class imbalance without double weighting.
- **TR:** Mevcut SMOTENC ve ROS artırmalarını artırma sonrası hafif ağırlıklandırma (`gamma=0.25`, normalize ortalama=1) ile birleştiren 4 yeni strateji (16 eğitim) çalıştırılarak kalan sınıf dengesizliği test edildi.

## 2. Why Decision Policy Optimization? / Neden Karar Politikası Optimizasyonu?
- **EN:** Standard `argmax` fails on ultra-rare Severity 1 (`0.42%` TRAIN, `0.59%` VALIDATION) even when ranking ROC-AUC is `0.65–0.73`. Applying class multipliers `adjusted_c = prob_c * m_c` strictly on OOF probabilities lets us recover minority predictions while keeping original probabilities untouched for ROC-AUC/AP/LogLoss.
- **TR:** Sıralama gücü (`ROC-AUC`) yüksek olsa bile standart `argmax` çok nadir Severity 1 sınıfında sıfır tahmin üretebilmektedir. Yalnız OOF olasılıkları üzerinde sınıf çarpanları (`m1, m4`) arayarak orijinal olasılıkları bozmadan karar sınırını optimize ettik.

## 3. Minority Protection Guardrails / Azınlık Koruma Kuralları
- **EN:** To prevent false-positive explosion (like Balanced Perceptron's 10,373 FPs), any non-identity policy had to pass 7 predeclared OOF guardrails (mean & pooled F1 gain, Severity 1 F1 gain & TP > 0, per-fold FPR <= 0.01, precision >= 2x prevalence, no fold F1 drop > 0.02). Models with no passing policy fall back cleanly to Identity (`NO_ACCEPTABLE_POLICY_GAIN`).
- **TR:** Yanlış pozitif patlamasını önlemek için 7 ön-tanımlı koruma kuralı uygulandı (`FPR <= 0.01`, `Precision >= 2x prevalans`, fold F1 düşüşü `<= 0.02`). Koşulları sağlayan politika yoksa model zorlanmadan Identity (`NO_ACCEPTABLE_POLICY_GAIN`) kararına döner.

## 4. Locked Final TEST Registry / Kilitli Nihai TEST Aday Kaydı
- **EN:** Primary CV-selected candidates (`{dp['selected_lgbm']}`, `{dp['selected_tabnet']}`, `{dp['selected_perceptron']}`), controlled references (`Dummy`, `Real B0`, `No-Weather`), and secondary development references (`L18-08_ROS`, `T19-04_SMOTENC`) are locked with SHA-256 in `configs/final_test_candidate_registry.json` for single-shot TASK-21 TEST evaluation.
- **TR:** Birincil CV-seçili adaylar, kontrollü referanslar ve ikincil geliştirme referansları SHA-256 ile `configs/final_test_candidate_registry.json` içinde kilitlendi; `TEST` seti hiç açılmadan TASK-21'e hazırlandı.
"""
    pres_path = TASK_DIR / "TASK_20_PRESENTATION_NOTES.md"
    pres_path.write_text(pres_md, encoding="utf-8")

    return dict(terminal=term_path, report=report_path, presentation_notes=pres_path)
