"""Generate all 12 English 300-DPI PNG figures, markdown report, EN/TR presentation notes, and terminal summary for TASK-23."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd

plt.rcParams.update(
    {
        "font.size": 9.5,
        "axes.titlesize": 11.0,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "legend.fontsize": 8.2,
        "xtick.labelsize": 8.2,
        "ytick.labelsize": 8.2,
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
    "REF_P17_01_REAL_B0": "#af8dc3",
    "REF_L18_01_REAL_B0": "#66a61e",
    "REF_T19_01_REAL_B0": "#66c2a5",
    "SEC_DEV_L18_08_ROS": "#386cb0",
    "SEC_DEV_T19_04_SMOTENC": "#d95f02",
    "REF_L18_10_NO_WEATHER": "#e7298a",
}

SHORT_NAMES = {
    "PRIM_PERC_P17-06_ROS": "Primary Perceptron (ROS)",
    "PRIM_LGBM_I20-L02_LGBM_ROS_W025": "Primary LightGBM (ROS+w0.25)",
    "PRIM_TABN_I20-T02_TABNET_ROS_W025": "Primary TabNet (ROS+w0.25)",
    "REF_P17_01_REAL_B0": "Real-Only Perceptron (B0)",
    "REF_L18_01_REAL_B0": "Real-Only LightGBM (B0)",
    "REF_T19_01_REAL_B0": "Real-Only TabNet (B0)",
    "SEC_DEV_L18_08_ROS": "Sec. LightGBM (ROS)",
    "SEC_DEV_T19_04_SMOTENC": "Sec. TabNet (SMOTENC)",
    "REF_L18_10_NO_WEATHER": "No-Weather LightGBM (C0)",
}


def _save(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def generate_all_explainability_figures(out_dir: Path, p: dict[str, Any]) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    # 1. Explainability Analysis Architecture
    fig, ax = plt.subplots(figsize=(11.5, 4.4))
    ax.axis("off")
    boxes = [
        (0.02, 0.56, 0.21, 0.34, "#e6f2ff", "#1f78b4", "Frozen Artifacts (No Fit)\n• 9 Locked Models (SHA-256)\n• P0_PRIMARY_B0 (182/35)\n• C0_NO_WEATHER (81/26)\n• Guarded VALIDATION Only"),
        (0.27, 0.56, 0.22, 0.34, "#eafaf1", "#1b9e77", "Native Model Explanations\n• Perceptron: OvR Coefs\n• LightGBM: Gain & Split\n• LightGBM: TreeSHAP (n=512)\n• TabNet: Global + 3-Step Masks"),
        (0.53, 0.56, 0.22, 0.34, "#fff4e6", "#d95f02", "Common VALIDATION Audit\n• Grouped Permutation (n=10,000)\n• 32 Semantic Groups + 5 Bundles\n• Shared Row Permutations (3x)\n• Macro F1 & BalAcc Drops"),
        (0.79, 0.56, 0.19, 0.34, "#f4ecf7", "#7b3294", "Cross-Model Synthesis\n• Frozen Feature Lineage\n• Top-10 & Spearman Rank\n• GBDT vs TabNet Masks\n• Minority TP/FN/FP Profiles"),
        (0.18, 0.08, 0.64, 0.28, "#fdedec", "#c0392b", "Strict Governance & Non-Causal Guardrails\n• ZERO New TEST Inference / Perturbation / Feature Selection / Retraining\n• Native Importance != Permutation Drop != Causal Effect; Signed vs Absolute SHAP Separated"),
    ]
    for x0, y0, w, h, fc, ec, txt in boxes:
        rect = mpatches.FancyBboxPatch((x0, y0), w, h, boxstyle="round,pad=0.02", facecolor=fc, edgecolor=ec, linewidth=1.6)
        ax.add_patch(rect)
        ax.text(x0 + w / 2.0, y0 + h / 2.0, txt, ha="center", va="center", fontsize=8.4)
    for x1, x2 in [(0.23, 0.27), (0.49, 0.53), (0.75, 0.79)]:
        ax.annotate("", xy=(x2, 0.73), xytext=(x1, 0.73), arrowprops=dict(arrowstyle="->", lw=1.8, color="#333333"))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_title("TASK-23 Frozen-Model Explainability & Governance Architecture (VALIDATION Only)", pad=8)
    saved.append(_save(fig, out_dir / "01_explainability_analysis_architecture.png"))

    # 2. Perceptron Class-specific Coefficients (Primary Perceptron Top 15 Semantic Features)
    fig, ax = plt.subplots(figsize=(10.5, 5.4))
    perc_df = p["perceptron_df"]
    psub = perc_df[(perc_df["candidate_id"] == "PRIM_PERC_P17-06_ROS") & (perc_df["granularity"] == "SEMANTIC_GROUP")].sort_values("mean_abs_coef_across_classes", ascending=False).head(15)
    feats = list(psub["feature"])[::-1]
    y = np.arange(len(feats))
    h = 0.19
    cls_cols = {1: "#e41a1c", 2: "#377eb8", 3: "#4daf4a", 4: "#984ea3"}
    for idx, cls in enumerate([1, 2, 3, 4]):
        vals = [float(psub[psub["feature"] == f][f"sev{cls}_abs_coef_sum"].iloc[0]) for f in feats]
        ax.barh(y + (idx - 1.5) * h, vals, height=h, label=f"Severity {cls} |coef| sum", color=cls_cols[cls], alpha=0.88)
    ax.set_yticks(y)
    ax.set_yticklabels(feats)
    ax.set_xlabel("Sum of Absolute OvR Coefficients Across OHE/Group Columns (Note: Multi-Category Cardinality Effect)")
    ax.set_title("Primary Perceptron (ROS): Top-15 Semantic Feature |Coefficient| Magnitude by Class")
    ax.legend(frameon=True, loc="lower right")
    ax.grid(axis="x", alpha=0.25)
    saved.append(_save(fig, out_dir / "02_perceptron_class_specific_coefficients.png"))

    # 3. LightGBM Gain vs Split Importance (Primary LightGBM Top 15 Semantic)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.2))
    lgb_df = p["lgbm_imp_df"]
    lsub = lgb_df[(lgb_df["candidate_id"] == "PRIM_LGBM_I20-L02_LGBM_ROS_W025") & (lgb_df["granularity"] == "SEMANTIC_GROUP")]
    top_g = lsub.sort_values("gain_share_pct", ascending=False).head(15).iloc[::-1]
    ax1.barh(top_g["feature"], top_g["gain_share_pct"], color="#1f78b4", alpha=0.9)
    ax1.set_xlabel("Normalized Gain Share (%)")
    ax1.set_title("Primary LightGBM: Top-15 by Gain Share")
    ax1.grid(axis="x", alpha=0.25)

    top_s = lsub.sort_values("split_share_pct", ascending=False).head(15).iloc[::-1]
    ax2.barh(top_s["feature"], top_s["split_share_pct"], color="#ff7f00", alpha=0.9)
    ax2.set_xlabel("Normalized Split Share (%)")
    ax2.set_title("Primary LightGBM: Top-15 by Split Share")
    ax2.grid(axis="x", alpha=0.25)
    fig.suptitle("LightGBM Native Importance: Gain vs. Split Share (32 Semantic Groups; Separate Semantics)", fontweight="bold", y=1.02)
    fig.tight_layout()
    saved.append(_save(fig, out_dir / "03_lightgbm_gain_vs_split_importance.png"))

    # 4. TabNet Global Feature Importance Comparison (Primary, Real-Only, Sec SMOTENC)
    fig, ax = plt.subplots(figsize=(10.8, 5.4))
    tab_df = p["tabnet_global_df"]
    tsub = tab_df[tab_df["granularity"] == "SEMANTIC_GROUP"]
    top_t = tsub[tsub["candidate_id"] == "PRIM_TABN_I20-T02_TABNET_ROS_W025"].sort_values("importance", ascending=False).head(15)
    feats = list(top_t["feature"])[::-1]
    y = np.arange(len(feats))
    h = 0.25
    for idx, cid in enumerate(["PRIM_TABN_I20-T02_TABNET_ROS_W025", "REF_T19_01_REAL_B0", "SEC_DEV_T19_04_SMOTENC"]):
        sub_c = tsub[tsub["candidate_id"] == cid].set_index("feature")
        vals = [float(sub_c.loc[f, "importance"]) * 100.0 if f in sub_c.index else 0.0 for f in feats]
        ax.barh(y + (idx - 1) * h, vals, height=h, label=SHORT_NAMES[cid], color=COLORS[cid], alpha=0.9)
    ax.set_yticks(y)
    ax.set_yticklabels(feats)
    ax.set_xlabel("TabNet Global Feature Importance (%)")
    ax.set_title("TabNet Global Feature Importance Across Primary, Real-Only & SMOTENC Models")
    ax.legend(frameon=True, loc="lower right")
    ax.grid(axis="x", alpha=0.25)
    saved.append(_save(fig, out_dir / "04_tabnet_global_feature_importance_comparison.png"))

    # 5. TabNet Decision-Step Attention Mask Heatmaps (Primary TabNet vs Sec SMOTENC, Uniform 1000)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 5.8), sharey=True)
    orig_feats = p["primary_orig_features"]
    m_prim = p["tabnet_step_matrices"]["PRIM_TABN_I20-T02_TABNET_ROS_W025"]["UNIFORM_1000"]  # (35, 3)
    m_sm = p["tabnet_step_matrices"]["SEC_DEV_T19_04_SMOTENC"]["UNIFORM_1000"]
    top_idx = np.argsort(-(m_prim.mean(axis=1) + m_sm.mean(axis=1)))[:18]
    sel_feats = [orig_feats[i] for i in top_idx]
    vmax = float(max(m_prim[top_idx].max(), m_sm[top_idx].max(), 0.01))

    im1 = ax1.imshow(m_prim[top_idx], aspect="auto", cmap="YlGnBu", vmin=0.0, vmax=vmax)
    ax1.set_xticks([0, 1, 2])
    ax1.set_xticklabels(["Step 0", "Step 1", "Step 2"])
    ax1.set_yticks(np.arange(len(sel_feats)))
    ax1.set_yticklabels(sel_feats)
    ax1.set_title("Primary TabNet (ROS+w0.25)")
    for i in range(len(sel_feats)):
        for j in range(3):
            val = m_prim[top_idx[i], j]
            if val >= 0.02:
                ax1.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=7.5, color="white" if val > vmax * 0.55 else "black")

    im2 = ax2.imshow(m_sm[top_idx], aspect="auto", cmap="YlGnBu", vmin=0.0, vmax=vmax)
    ax2.set_xticks([0, 1, 2])
    ax2.set_xticklabels(["Step 0", "Step 1", "Step 2"])
    ax2.set_title("Secondary TabNet (SMOTENC)")
    for i in range(len(sel_feats)):
        for j in range(3):
            val = m_sm[top_idx[i], j]
            if val >= 0.02:
                ax2.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=7.5, color="white" if val > vmax * 0.55 else "black")

    cbar = fig.colorbar(im2, ax=[ax1, ax2], fraction=0.025, pad=0.02)
    cbar.set_label("Mean Sparsemax Mask Weight (VALIDATION Uniform n=1,000)")
    fig.suptitle("TabNet Sequential Decision-Step Attention Masks (Top-18 Active Input Features)", fontweight="bold", y=1.01)
    saved.append(_save(fig, out_dir / "05_tabnet_decision_step_attention_mask_heatmaps.png"))

    # 6. MANDATORY FIGURE: GBDT Feature Importance vs. TabNet Sequential Attention Masks
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.5, 6.2), gridspec_kw={"width_ratios": [1.15, 1.05, 1.15]}, sharey=True)
    lgb_orig = lgb_df[(lgb_df["candidate_id"] == "PRIM_LGBM_I20-L02_LGBM_ROS_W025") & (lgb_df["granularity"] == "ORIGINAL_35")].set_index("feature")
    tab_orig = tab_df[(tab_df["candidate_id"] == "PRIM_TABN_I20-T02_TABNET_ROS_W025") & (tab_df["granularity"] == "ORIGINAL_35")].set_index("feature")
    # Common ordering by combined rank of LightGBM gain and TabNet global importance (Top 18)
    comb = []
    for f in orig_feats:
        g_pct = float(lgb_orig.loc[f, "gain_share_pct"]) if f in lgb_orig.index else 0.0
        t_pct = float(tab_orig.loc[f, "importance"]) * 100.0 if f in tab_orig.index else 0.0
        comb.append((f, g_pct, t_pct, g_pct + t_pct))
    comb.sort(key=lambda z: -z[3])
    top18 = comb[:18]
    f_names = [z[0] for z in top18]
    g_vals = [z[1] for z in top18]
    t_vals = [z[2] for z in top18]
    y = np.arange(len(f_names))

    ax1.barh(y, g_vals, color="#1f78b4", alpha=0.9)
    ax1.set_yticks(y)
    ax1.set_yticklabels(f_names)
    ax1.invert_yaxis()
    ax1.set_xlabel("LightGBM Normalized Gain Share (%)")
    ax1.set_title("A. Primary LightGBM\n(Tree Gain Share)")
    ax1.grid(axis="x", alpha=0.25)

    ax2.barh(y, t_vals, color="#1b9e77", alpha=0.9)
    ax2.set_xlabel("TabNet Global Importance (%)")
    ax2.set_title("B. Primary TabNet\n(Global Aggregated Importance)")
    ax2.grid(axis="x", alpha=0.25)

    step_mat = np.array([m_prim[orig_feats.index(f)] for f in f_names])
    im = ax3.imshow(step_mat, aspect="auto", cmap="YlGnBu", vmin=0.0, vmax=float(max(step_mat.max(), 0.01)))
    ax3.set_xticks([0, 1, 2])
    ax3.set_xticklabels(["Step 0", "Step 1", "Step 2"])
    ax3.set_title("C. TabNet Decision-Step Masks\n(Sparsemax Weights, Uniform n=1,000)")
    for i in range(len(f_names)):
        for j in range(3):
            v = step_mat[i, j]
            if v >= 0.02:
                ax3.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7.5, color="white" if v > step_mat.max() * 0.55 else "black")
    cbar = fig.colorbar(im, ax=ax3, fraction=0.046, pad=0.04)
    cbar.set_label("Mean Mask Weight")
    fig.suptitle("GBDT Feature Importance vs. TabNet Sequential Attention Masks (Common Original Feature Ordering;\nDistinct Mathematical Semantics — Not Identical Physical Units)", fontweight="bold", y=1.03)
    fig.tight_layout()
    saved.append(_save(fig, out_dir / "06_gbdt_feature_importance_vs_tabnet_masking.png"))

    # 7. Common Grouped Permutation Importance (3 Primary Models, Top 15 Semantic Groups)
    fig, ax = plt.subplots(figsize=(11.2, 5.6))
    perm_df = p["perm_df"]
    prim_perm = perm_df[perm_df["candidate_id"].isin(["PRIM_LGBM_I20-L02_LGBM_ROS_W025", "PRIM_TABN_I20-T02_TABNET_ROS_W025", "PRIM_PERC_P17-06_ROS"])]
    top_p = prim_perm[prim_perm["candidate_id"] == "PRIM_LGBM_I20-L02_LGBM_ROS_W025"].sort_values("macro_f1_drop_mean", ascending=False).head(15)
    feats = list(top_p["group"])[::-1]
    y = np.arange(len(feats))
    h = 0.25
    for idx, cid in enumerate(["PRIM_LGBM_I20-L02_LGBM_ROS_W025", "PRIM_TABN_I20-T02_TABNET_ROS_W025", "PRIM_PERC_P17-06_ROS"]):
        sub_c = prim_perm[prim_perm["candidate_id"] == cid].set_index("group")
        means = [float(sub_c.loc[f, "macro_f1_drop_mean"]) for f in feats]
        stds = [float(sub_c.loc[f, "macro_f1_drop_std"]) for f in feats]
        ax.barh(y + (idx - 1) * h, means, xerr=stds, height=h, label=SHORT_NAMES[cid], color=COLORS[cid], alpha=0.88, capsize=2)
    ax.axvline(0.0, color="#333333", linestyle="--", linewidth=1.0)
    ax.set_yticks(y)
    ax.set_yticklabels(feats)
    ax.set_xlabel("Macro F1 Drop (Baseline - Permuted; VALIDATION Uniform n=10,000, 3 Shared Repeats)")
    ax.set_title("Common Grouped Permutation Importance Across Three Primary Models (Negative Drops Preserved)")
    ax.legend(frameon=True, loc="lower right")
    ax.grid(axis="x", alpha=0.25)
    saved.append(_save(fig, out_dir / "07_common_grouped_permutation_importance.png"))

    # 8. Feature Bundle Permutation Importance (5 Semantic Bundles)
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    b_df = p["bundle_perm_df"]
    bundles = ["Geography", "Road_Attributes", "Temporal", "Weather", "Daylight"]
    x = np.arange(len(bundles))
    w = 0.14
    cids = ["PRIM_LGBM_I20-L02_LGBM_ROS_W025", "REF_L18_01_REAL_B0", "PRIM_TABN_I20-T02_TABNET_ROS_W025", "REF_T19_01_REAL_B0", "PRIM_PERC_P17-06_ROS", "REF_P17_01_REAL_B0"]
    for idx, cid in enumerate(cids):
        sub_c = b_df[b_df["candidate_id"] == cid].set_index("bundle")
        means = [float(sub_c.loc[b, "macro_f1_drop_mean"]) if b in sub_c.index else 0.0 for b in bundles]
        stds = [float(sub_c.loc[b, "macro_f1_drop_std"]) if b in sub_c.index else 0.0 for b in bundles]
        ax.bar(x + (idx - 2.5) * w, means, yerr=stds, width=w, label=SHORT_NAMES[cid], color=COLORS[cid], alpha=0.9, capsize=2)
    ax.axhline(0.0, color="#333333", linestyle="--", linewidth=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(bundles)
    ax.set_ylabel("Macro F1 Drop (Baseline - Permuted)")
    ax.set_title("Feature Bundle Permutation Importance (VALIDATION n=10,000; Separate from Single-Feature Ranks)")
    ax.legend(frameon=True, ncol=2, loc="upper right")
    ax.grid(axis="y", alpha=0.25)
    saved.append(_save(fig, out_dir / "08_feature_bundle_importance.png"))

    # 9. Class-specific SHAP Summary (Primary LightGBM, VALIDATION Uniform n=512, Signed-First Grouped)
    fig, ax = plt.subplots(figsize=(10.8, 5.4))
    shap_df = p["shap_df"]
    sh_sub = shap_df[(shap_df["candidate_id"] == "PRIM_LGBM_I20-L02_LGBM_ROS_W025") & (shap_df["sample_scope"] == "UNIFORM_512") & (shap_df["granularity"] == "SEMANTIC_GROUP")].sort_values("macro_mean_abs_shap", ascending=False).head(15)
    feats = list(sh_sub["feature"])[::-1]
    y = np.arange(len(feats))
    h = 0.19
    for idx, cls in enumerate([1, 2, 3, 4]):
        vals = [float(sh_sub[sh_sub["feature"] == f][f"sev{cls}_mean_abs_shap"].iloc[0]) for f in feats]
        ax.barh(y + (idx - 1.5) * h, vals, height=h, label=f"Severity {cls} Mean |SHAP| (Raw Margin)", color=cls_cols[cls], alpha=0.9)
    ax.set_yticks(y)
    ax.set_yticklabels(feats)
    ax.set_xlabel("Mean |Grouped Signed TreeSHAP| (Log-Odds Margin Units, Not Probabilities)")
    ax.set_title("Primary LightGBM: Class-Specific TreeSHAP Importance (VALIDATION Uniform n=512)")
    ax.legend(frameon=True, loc="lower right")
    ax.grid(axis="x", alpha=0.25)
    saved.append(_save(fig, out_dir / "09_class_specific_shap_summary.png"))

    # 10. Cross-Model Feature Rank Agreement (Spearman rho Heatmap + Top-10 Overlap)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8))
    rm = p["rank_matrix_labels"]
    rho_mat = p["rank_spearman_matrix"]
    ov_mat = p["rank_top10_matrix"]

    im1 = ax1.imshow(rho_mat, cmap="coolwarm", vmin=-1.0, vmax=1.0)
    ax1.set_xticks(np.arange(len(rm)))
    ax1.set_xticklabels(rm, rotation=30, ha="right")
    ax1.set_yticks(np.arange(len(rm)))
    ax1.set_yticklabels(rm)
    ax1.set_title("Spearman Rank Correlation (32 Semantic Features)")
    for i in range(len(rm)):
        for j in range(len(rm)):
            ax1.text(j, i, f"{rho_mat[i, j]:.2f}", ha="center", va="center", fontsize=8.5, color="black")
    fig.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04)

    im2 = ax2.imshow(ov_mat, cmap="Blues", vmin=0, vmax=10)
    ax2.set_xticks(np.arange(len(rm)))
    ax2.set_xticklabels(rm, rotation=30, ha="right")
    ax2.set_yticks(np.arange(len(rm)))
    ax2.set_yticklabels(rm)
    ax2.set_title("Top-10 Feature Overlap Count (out of 10)")
    for i in range(len(rm)):
        for j in range(len(rm)):
            ax2.text(j, i, f"{int(ov_mat[i, j])}", ha="center", va="center", fontsize=9, color="white" if ov_mat[i, j] >= 6 else "black")
    fig.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04)
    fig.tight_layout()
    saved.append(_save(fig, out_dir / "10_cross_model_feature_rank_agreement.png"))

    # 11. Minority-Class Explanation Profiles (VALIDATION Minority Diagnostics: Sev1 & Sev4 FN vs TP/FP)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.8))
    min_df = p["minority_exp_df"]
    for ax, cls, title in [(ax1, 1, "Severity 1 (VALIDATION Minority Sample)"), (ax2, 4, "Severity 4 (VALIDATION Minority Sample)")]:
        sub_m = min_df[(min_df["candidate_id"] == "PRIM_LGBM_I20-L02_LGBM_ROS_W025") & (min_df["severity_class"] == cls) & (min_df["method"] == "LGBM_TREESHAP")]
        if len(sub_m):
            piv = sub_m.pivot(index="feature", columns="outcome_group", values="mean_abs_importance").fillna(0.0)
            piv["tot"] = piv.sum(axis=1)
            piv = piv.sort_values("tot", ascending=False).head(8).drop(columns=["tot"]).iloc[::-1]
            y = np.arange(len(piv))
            cols_g = [c for c in ["TP", "FN", "FP"] if c in piv.columns]
            h = 0.25
            g_col = {"TP": "#1b9e77", "FN": "#e41a1c", "FP": "#ff7f00"}
            for idx, g in enumerate(cols_g):
                ax.barh(y + (idx - (len(cols_g) - 1) / 2.0) * h, piv[g].values, height=h, label=g, color=g_col[g], alpha=0.9)
            ax.set_yticks(y)
            ax.set_yticklabels(piv.index)
            ax.legend(frameon=True, loc="lower right")
        ax.set_xlabel("Mean |Class TreeSHAP| (Raw Margin)")
        ax.set_title(title)
        ax.grid(axis="x", alpha=0.25)
    fig.suptitle("Minority-Class TreeSHAP Profiles on VALIDATION (TP vs. FN vs. FP; Descriptive Only)", fontweight="bold", y=1.02)
    fig.tight_layout()
    saved.append(_save(fig, out_dir / "11_minority_class_explanation_profiles.png"))

    # 12. TabNet Mask Sparsity Comparison Across Models & Decision Steps
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6))
    ms_df = p["tabnet_mask_summary_df"]
    u_ms = ms_df[ms_df["sample_scope"] == "UNIFORM_1000"]
    steps = [0, 1, 2]
    x = np.arange(len(steps))
    w = 0.24
    for idx, cid in enumerate(["PRIM_TABN_I20-T02_TABNET_ROS_W025", "REF_T19_01_REAL_B0", "SEC_DEV_T19_04_SMOTENC"]):
        sub_c = u_ms[u_ms["candidate_id"] == cid].set_index("step")
        sp_vals = [float(sub_c.loc[s, "sparsity_fraction"]) * 100.0 for s in steps]
        act_vals = [float(sub_c.loc[s, "mean_active_features"]) for s in steps]
        ax1.bar(x + (idx - 1) * w, sp_vals, width=w, label=SHORT_NAMES[cid], color=COLORS[cid], alpha=0.9)
        ax2.bar(x + (idx - 1) * w, act_vals, width=w, label=SHORT_NAMES[cid], color=COLORS[cid], alpha=0.9)
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"Step {s}" for s in steps])
    ax1.set_ylabel("Zero-Weight Mask Fraction (%)")
    ax1.set_ylim(0, 108)
    ax1.set_title("Mask Sparsity Fraction by Decision Step")
    ax1.legend(frameon=True, loc="lower right")
    ax1.grid(axis="y", alpha=0.25)

    ax2.set_xticks(x)
    ax2.set_xticklabels([f"Step {s}" for s in steps])
    ax2.set_ylabel("Mean Active Features per Sample (out of 35)")
    ax2.set_title("Mean Active Features Selected per Step")
    ax2.legend(frameon=True, loc="upper right")
    ax2.grid(axis="y", alpha=0.25)
    fig.suptitle("TabNet Sparsemax Mask Sparsity Across Models (VALIDATION Uniform n=1,000)", fontweight="bold", y=1.02)
    fig.tight_layout()
    saved.append(_save(fig, out_dir / "12_tabnet_mask_sparsity_comparison.png"))

    return saved


def format_terminal_summary(s: dict[str, Any]) -> str:
    lines = [
        "============================================================",
        "TASK-23 — FEATURE IMPORTANCE & EXPLAINABILITY",
        "============================================================",
        f"Dataset version: {s['dataset_version']}",
        f"Analyzed frozen models: {s['analyzed_frozen_models']}",
        f"Explanation evaluation source: {s['explanation_eval_source']}",
        "",
        "FEATURE IMPORTANCE",
        f"Perceptron top features: {s['perceptron_top_features']}",
        f"LightGBM top gain features: {s['lgbm_top_gain_features']}",
        f"LightGBM top split features: {s['lgbm_top_split_features']}",
        f"TabNet top global features: {s['tabnet_top_global_features']}",
        "",
        "PERMUTATION IMPORTANCE",
        f"Common sample size: {s['perm_sample_size']}",
        f"Actual repeats: {s['perm_repeats']}",
        f"Top features by model: {s['perm_top_by_model']}",
        f"Geography bundle effect: {s['geo_bundle_effect']}",
        f"Weather bundle effect: {s['weather_bundle_effect']}",
        "",
        "SHAP",
        f"Analyzed models: {s['shap_models']}",
        f"Sample size: {s['shap_sample_size']}",
        f"Additivity checks: {s['shap_additivity']}",
        f"Top class-specific features: {s['shap_top_class_features']}",
        "",
        "TABNET MASKS",
        f"Decision steps: {s['tabnet_steps']}",
        f"Mask dimensions: {s['tabnet_mask_dims']}",
        f"Sparsity by step: {s['tabnet_sparsity_by_step']}",
        f"Most selected features by step: {s['tabnet_top_by_step']}",
        "",
        "CROSS-MODEL COMPARISON",
        f"Top-10 feature overlap: {s['top10_overlap']}",
        f"Rank agreement: {s['rank_agreement']}",
        f"Minority explanation findings: {s['minority_findings']}",
        f"Interpretation limitations: {s['interpretation_limitations']}",
        "",
        "ARTIFACTS",
        f"Tables: {s['table_count']}",
        f"Figures: {s['figure_count']}",
        f"Mandatory GBDT vs TabNet figure: {s['mandatory_fig_path']}",
        "",
        "RESOURCE USAGE",
        f"Execution time: {s['execution_time_s']}s",
        f"Peak RAM: {s['peak_ram_mib']} MiB",
        "",
        "VALIDATION",
        f"Passed checks: {s['passed_checks']}",
        f"Failed checks: {s['failed_checks']}",
        "New model training: NO",
        "New TEST inference: NO",
        "TEST-based tuning: NO",
        "",
        f"FINAL STATUS: {s['final_status']}",
        "============================================================",
    ]
    return "\n".join(lines) + "\n"


def write_explainability_reports(reports_dir: Path, payload: dict[str, Any], term_text: str) -> None:
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "TASK_23_TERMINAL.txt").write_text(term_text, encoding="utf-8")
    s = payload["terminal_fields"]
    err22 = payload["task22_errata"]

    report_md = f"""# TASK-23 — Feature Importance, SHAP & TabNet Attention Mask Analysis

**Status:** `{s['final_status']}`
**Dataset Version:** `WORKING_DATASET_V1` (LOCKED)
**Evaluation Source:** Existing guarded VALIDATION (`n=50,000` pool; uniform `n=10,000` for grouped permutation, uniform `n=512` + minority diagnostic subsets for TreeSHAP, uniform `n=1,000` & minority `n=1,000` for TabNet attention masks). **ZERO new TEST inference, ZERO model training, ZERO preprocessing fit, and ZERO feature removal.**

---

## 1. Frozen Feature Lineage & Model Scope

- **9 Analyzed Frozen Models:** 3 primary CV-selected (`PRIM_PERC`, `PRIM_LGBM`, `PRIM_TABN`), 3 real-only references (`REF_P17_01`, `REF_L18_01`, `REF_T19_01`), and 3 secondary diagnostic references (`SEC_DEV_L18_08_ROS`, `SEC_DEV_T19_04_SMOTENC`, `REF_L18_10_NO_WEATHER`). Dummy is excluded from model-specific importance.
- **Exact Frozen Lineage:** 182 encoded sparse columns map deterministically to 35 original features (`29 base + 6 cyclical`) and 32 semantic groups (`Hour`, `DayOfWeek`, `Month` merged); `C0_NO_WEATHER` maps 81 encoded columns to 26 original / 23 semantic groups.

---

## 2. Native Feature Importance (Perceptron, LightGBM & TabNet)

- **Perceptron OvR Coefficients:** {s['perceptron_top_features']}. *(Note: summing `|coef|` across OHE blocks is affected by category cardinality; linear coefficients are not probabilities or causal effects.)*
- **LightGBM Native Gain & Split:**
  - Top Gain: {s['lgbm_top_gain_features']} (Geography total gain share = `{payload['lgbm_geo_gain_share_pct']:.2f}%`).
  - Top Split: {s['lgbm_top_split_features']}.
  - Gain and split share distinct semantics and suffer from high-cardinality and correlated-feature biases.
- **TabNet Global Importance & 3-Step Sparsemax Masks:**
  - Top Global: {s['tabnet_top_global_features']}.
  - Sparsity by Step (Primary TabNet, Uniform `n=1,000`): {s['tabnet_sparsity_by_step']}.
  - Most Selected Features by Step: {s['tabnet_top_by_step']}.
  - Sparsemax masks zero out ~85–95% of features per step, selecting only a few features per incident; masks are non-negative attention weights, NOT signed or causal contributions.

---

## 3. Common Grouped Permutation Importance (VALIDATION n=10,000, 3 Shared Repeats)

- **Top Features by Model:** {s['perm_top_by_model']}
- **Bundle Diagnostics (Separate from Single-Feature Ranks):**
  - Geography Bundle (`Start_Lat`, `Start_Lng`, `State`, `Timezone`): {s['geo_bundle_effect']}
  - Weather Bundle (9 weather features): {s['weather_bundle_effect']}
- Negative Macro F1 drops are preserved without zero-clipping. Permutation breaks feature correlations and cannot establish causality.

---

## 4. Native LightGBM TreeSHAP Analysis (VALIDATION Uniform n=512)

- **Analyzed Models:** {s['shap_models']}
- **Additivity Verification:** {s['shap_additivity']} (exact raw-margin additivity `base_value + sum(SHAP) ≈ raw_score`, NOT probabilities).
- **Signed-First Grouping:** Encoded OHE contributions are summed *signed* per record & class before taking `mean(|.|)`, preventing cancellation across classes or inflation across OHE blocks.
- **Top Class-Specific Features:** {s['shap_top_class_features']}

---

## 5. Cross-Model Comparison & Minority-Class Diagnostics

- **Top-10 Overlap:** {s['top10_overlap']}
- **Rank Agreement (Spearman rho):** {s['rank_agreement']}
- **Mandatory Comparison Visual:** [06_gbdt_feature_importance_vs_tabnet_masking.png](../figures/explainability/06_gbdt_feature_importance_vs_tabnet_masking.png)
- **Minority-Class Explanation Profiles (VALIDATION Only):** {s['minority_findings']} *(Descriptive profiles on VALIDATION; not direct explanations of TEST errors and not causal proof of minority failure.)*

---

## 6. Scientific Interpretation

1. **Most important features:** Geographic coordinates/state (`Start_Lat`, `Start_Lng`, `State`), road infrastructure (`Traffic_Signal`, `Crossing`, `Junction`), and temporal/weather context dominate across LightGBM gain, TreeSHAP, and permutation importance, while TabNet relies on a sparse subset concentrated in a few features per step.
2. **Geographic reliance & TASK-22 drift link:** High geographic importance co-occurs with TASK-22's strong state-level error variation and Source mix shift (`Source1` 27.5% -> 88.1%), which is an observational link — NOT proof that models directly memorized data feeds.
3. **Weather importance:** Permuting the entire 9-feature Weather bundle produces a modest Macro F1 drop compared to Geography, consistent with TASK-21/22's observation that `No-Weather LightGBM` (`0.2732`) matches or edges `Real B0 LightGBM` (`0.2691`) under heavy timestamp masking.
4. **Native vs. Permutation vs. Causality:** Native tree gain, linear coefficients, TabNet sparsemax masks, TreeSHAP raw margins, and Macro F1 permutation drops measure fundamentally different mathematical quantities; none imply causal accident mechanics.

---

## 7. TASK-22 Reporting Errata (Read-Only Verified; TASK-22 Unmodified)

1. **TASK-22 Peak RAM (`0.0 MiB` -> `NOT_MEASURED`):** Read-only audit of `reports/tasks/TASK_22_SUMMARY.json` and `src/22_error_analysis.py` confirms that `Peak RAM: 0.0 MiB` resulted from a dictionary key mismatch (`peak_rss_mib` vs `ResourceMonitor`'s actual key `peak_process_ram_mib`). Therefore TASK-22 Peak RAM is `NOT_MEASURED` (valid OS peak RAM is properly recorded in TASK-23).
2. **TASK-22 Table Count Reconciliation:** `configs/error_analysis_manifest.json` lists `{err22['manifest_table_count']}` tables (`14` CSV tables matching Section 16's 14 required table filenames). Note that any separate reference to 15 tables in prose is reconciled against the manifest's exact `{err22['manifest_table_count']}` locked CSV tables.
3. **TASK-22 Runtime Distinction:** `15.25s` is the measured wall time of the final successful TASK-22 run; cumulative execution time across both TASK-22 runs (initial run `16.09s` + polished re-run `15.25s`) is distinct from single-run wall time.
"""
    (reports_dir / "TASK_23_REPORT.md").write_text(report_md, encoding="utf-8")

    pres_md = f"""# TASK-23 Presentation Notes & Oral Defense Q&A (EN / TR)

## English Slide Notes — "What the Models Look At"
- **Core Message:** Both LightGBM and TabNet rely heavily on **geography (`Start_Lat`, `Start_Lng`, `State`)** and **roadway context (`Traffic_Signal`, `Crossing`)**, but **LightGBM spreads gain across many features while TabNet's sparsemax masks select very few active features per decision step** (~{s['tabnet_sparsity_by_step']}).
- **Key Visual:** [06_gbdt_feature_importance_vs_tabnet_masking.png](../figures/explainability/06_gbdt_feature_importance_vs_tabnet_masking.png) ("GBDT Feature Importance vs. TabNet Sequential Attention Masks").
- **Bundle Takeaway:** Permuting **Geography** causes the largest Macro F1 drop across models, whereas permuting all 9 **Weather** features has a much smaller effect — matching our No-Weather LightGBM control result.

## Türkçe Sunum Notları — "Modeller Neye Bakıyor?"
- **Ana Mesaj:** LightGBM ve TabNet birlikte **coğrafi konum (`Start_Lat`, `Start_Lng`, `State`)** ve **yol niteliklerine (`Traffic_Signal`, `Crossing`)** dayanır; ancak **LightGBM önemini birçok özelliğe yayarken TabNet her karar adımında çok az sayıda özelliği seçer** (yüksek sparsemax seyrekliği).
- **Görsel:** [06_gbdt_feature_importance_vs_tabnet_masking.png](../figures/explainability/06_gbdt_feature_importance_vs_tabnet_masking.png) ve [08_feature_bundle_importance.png](../figures/explainability/08_feature_bundle_importance.png).
- **Yorum Sınırı:** Özellik önemi ve SHAP değerleri nedensellik (causality) değildir; tüm açıklamalar TEST sızıntısını önlemek için yalnızca kilitli VALIDATION üzerinde hesaplanmıştır.

## Sözlü Savunma Soruları ve Kısa Cevaplar (Oral Defense Q&A)
1. **Soru: Neden SHAP ve permutation analizini TEST yerine VALIDATION üzerinde yaptınız?**
   *Cevap:* TASK-21'de kilitlenen TEST seti yalnızca tek seferlik nihai değerlendirme içindir. TEST üzerinde yeni inference veya özellik permütasyonu yapılmayarak veri sızıntısı ve post-hoc yanlılık önlenmiştir.
2. **Soru: LightGBM Gain ile TabNet Attention Mask doğrudan aynı birimde karşılaştırılabilir mi?**
   *Cevap:* Hayır. Gain ağaç bölünmelerindeki kayıp azalmasını, TabNet maskeleri ise adım bazlı sparsemax seçim ağırlıklarını ölçer. Bu yüzden ortak performans-temelli kıyaslama için **grouped Macro F1 permutation importance** ekledik.
3. **Soru: Hava durumu özellikleri neden beklenenden daha az etkili çıktı?**
   *Cevap:* Kaza sonrası kaydedilen (`AFTER_START`) veya zaman damgası bilinmeyen hava verileri sızıntıyı önlemek için maskelendiğinden gözlemlenen hava verisi eksiktir; ayrıca coğrafi/yol özellikleri trafik etkisi üzerinde daha baskın sinyal taşımaktadır. Bu nedensel bir kanıt değil, kontrollü gözlemdir.
"""
    (reports_dir / "TASK_23_PRESENTATION_NOTES.md").write_text(pres_md, encoding="utf-8")
