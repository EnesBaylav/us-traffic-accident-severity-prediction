"""Eight English 300 DPI figures from frozen measured TASK10 outputs."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import imputation_run_utils as io
from deterministic_preparation import UNITS

OUT = Path(__file__).resolve().parents[1] / "reports/figures/imputation"
COLORS = {"MVI-B0": "#5470a0", "MVI-A1": "#16898a"}
SCENARIOS = ["R1_MCAR_CELL", "R2_MAR_CELL", "R3_WEATHER_BLOCK"]


def create(
    numerical,
    scenario,
    improvements,
    categorical,
    distribution,
    computational,
    downstream,
):
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    names = []

    def save(fig, name, note):
        fig.text(0.5, -0.035, note, ha="center", fontsize=9)
        fig.savefig(OUT / (name + ".png"), dpi=300, bbox_inches="tight")
        plt.close(fig)
        names.append(name + ".png")

    features = numerical.feature.unique().tolist()
    fig, axes = plt.subplots(7, 2, figsize=(14, 21), layout="constrained")
    for i, f in enumerate(features):
        for ax, metric in zip(axes[i], ["MAE", "RMSE"]):
            for j, m in enumerate(COLORS):
                d = (
                    numerical.loc[
                        numerical.method_id.eq(m) & numerical.feature.eq(f)
                    ]
                    .set_index("experiment_id")
                    .loc[SCENARIOS]
                )
                ax.bar(
                    np.arange(3) + (-0.18 if j == 0 else 0.18),
                    d[metric],
                    width=0.36,
                    color=COLORS[m],
                    label=m,
                )
            ax.set(
                title=f + " — " + metric,
                ylabel=UNITS[f],
                xticks=np.arange(3),
                xticklabels=["R1 MCAR", "R2 MAR", "R3 Block"],
            )
            if i == 0:
                ax.legend(fontsize=8)
    fig.suptitle("Feature-wise MAE / RMSE Comparison", fontsize=18)
    save(
        fig,
        "mae_rmse_comparison_by_feature",
        "Internal FIT n=120,000; EVALUATION n=30,000 | Frozen masks | Individual feature units; no mixed-unit pooled MAE/RMSE",
    )
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), layout="constrained")
    for ax, metric in zip(axes, ["macro_NMAE", "macro_NRMSE"]):
        for j, m in enumerate(COLORS):
            d = (
                scenario.loc[scenario.method_id.eq(m)]
                .set_index("experiment_id")
                .loc[SCENARIOS + ["OVERALL_EQUAL_SCENARIO_WEIGHT"]]
            )
            bars = ax.bar(
                np.arange(4) + (-0.18 if j == 0 else 0.18),
                d[metric],
                width=0.36,
                color=COLORS[m],
                label=m,
            )
            ax.bar_label(
                bars,
                labels=[f"{v:.3f}" for v in d[metric]],
                padding=4,
                fontsize=8,
            )
        ax.set(
            title=metric.replace("_", " "),
            xticks=np.arange(4),
            xticklabels=["R1", "R2", "R3", "Overall"],
            ylabel="Error / observed FIT sample STD",
        )
        ax.margins(y=0.25)
        ax.legend(fontsize=8)
    save(
        fig,
        "normalized_reconstruction_error_by_scenario",
        "Internal FIT 120,000; EVALUATION 30,000 | Seven equal-weight numerical features per scenario, then three equal-weight scenarios",
    )
    data = improvements.pivot(
        index="experiment_id",
        columns="feature",
        values="relative_RMSE_improvement_percentage",
    ).loc[SCENARIOS, features]
    fig, ax = plt.subplots(figsize=(13, 5), layout="constrained")
    vmax = max(1, float(np.nanmax(np.abs(data.values))))
    cmap = plt.get_cmap("RdYlGn").copy()
    cmap.set_bad("#dddddd")
    im = ax.imshow(
        np.ma.masked_invalid(data.values),
        cmap=cmap,
        vmin=-vmax,
        vmax=vmax,
        aspect="auto",
    )
    for i in range(3):
        for j in range(7):
            ax.text(
                j,
                i,
                f"{data.iloc[i, j]:.1f}%"
                if np.isfinite(data.iloc[i, j])
                else "N/A",
                ha="center",
                va="center",
                fontsize=9,
            )
    ax.set(
        title="A1 Relative RMSE Improvement over B0",
        xticks=np.arange(7),
        xticklabels=features,
        yticks=np.arange(3),
        yticklabels=["R1 MCAR", "R2 MAR", "R3 Block"],
    )
    ax.tick_params(axis="x", labelrotation=30)
    fig.colorbar(
        im, ax=ax, label="Positive = improvement; negative = worse (%)"
    )
    save(
        fig,
        "imputation_error_improvement_heatmap",
        "Frozen evaluation masks | 100 × (B0 error − A1 error) / B0 error | B0 zero => NOT_ESTIMABLE",
    )
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), layout="constrained")
    for ax, f in zip(axes, ["Precipitation(in)", "Visibility(mi)"]):
        for j, m in enumerate(COLORS):
            hist = io.load_json(
                io.OUT / "worker_results" / f"{m}_reconstruction.json"
            )["distribution_histograms"][f]
            centers = (
                np.array(hist["bins"][:-1]) + np.array(hist["bins"][1:])
            ) / 2
            if j == 0:
                ax.step(
                    centers,
                    hist["observed_density"],
                    where="mid",
                    color="#333333",
                    label="Observed FIT",
                )
            ax.step(
                centers,
                hist["imputed_density"],
                where="mid",
                color=COLORS[m],
                label=m + " imputed only",
            )
        ax.set(
            title=f,
            xlabel=UNITS[f],
            ylabel="Density (log scale)",
            yscale="log",
        )
        ax.legend(fontsize=8)
    save(
        fig,
        "observed_vs_imputed_distributions",
        "Internal FIT n=120,000 | Observed FIT range displayed; full statistics in table | Distribution similarity is not reconstruction truth",
    )
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), layout="constrained")
    for j, m in enumerate(COLORS):
        d = (
            numerical.loc[
                numerical.method_id.eq(m)
                & numerical.experiment_id.eq("R3_WEATHER_BLOCK")
            ]
            .set_index("feature")
            .loc[features]
        )
        axes[0].barh(
            np.arange(7) + (-0.18 if j == 0 else 0.18),
            d.NRMSE,
            height=0.36,
            color=COLORS[m],
            label=m,
        )
        c = categorical.loc[categorical.method_id.eq(m)].sort_values("feature")
        axes[1].bar(
            np.arange(2) + (-0.18 if j == 0 else 0.18),
            c.accuracy,
            width=0.36,
            color=COLORS[m],
            label=m,
        )
    axes[0].set(
        title="R3 Numerical Reconstruction",
        yticks=np.arange(7),
        yticklabels=features,
        xlabel="RMSE / observed FIT STD",
    )
    axes[0].legend(fontsize=8)
    axes[1].set(
        title="R3 Categorical Reconstruction",
        xticks=[0, 1],
        xticklabels=c.feature.tolist(),
        ylabel="Accuracy",
        ylim=(0, 1),
    )
    axes[1].legend(fontsize=8)
    save(
        fig,
        "weather_block_reconstruction_comparison",
        "R3 n=1,389 masked complete-weather rows | Initial observed numerical auxiliaries: latitude and longitude | Not proof about genuinely unavailable weather",
    )
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    for ax, metric in zip(axes, ["accuracy", "macro_f1"]):
        for j, m in enumerate(COLORS):
            d = categorical.loc[categorical.method_id.eq(m)].sort_values(
                "feature"
            )
            bars = ax.bar(
                np.arange(2) + (-0.18 if j == 0 else 0.18),
                d[metric],
                width=0.36,
                color=COLORS[m],
                label=m,
            )
            ax.bar_label(
                bars, labels=[f"{v:.3f}" for v in d[metric]], padding=4
            )
        ax.set(
            title=metric.replace("_", " ").title(),
            xticks=[0, 1],
            xticklabels=d.feature.tolist(),
            ylim=(0, 1),
        )
        ax.legend(fontsize=8)
    save(
        fig,
        "categorical_reconstruction_accuracy",
        "R3 n=1,389 truth cells per category | Identical TRAIN-mode categorical strategies; numerical and categorical scores remain separate",
    )
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), layout="constrained")
    for j, m in enumerate(COLORS):
        d = computational.loc[computational.method_id.eq(m)]
        fit = [
            d.loc[d.phase.eq("RECONSTRUCTION"), "fit_seconds"].iloc[0],
            d.loc[d.phase.eq("DOWNSTREAM"), "fit_seconds"].iloc[0],
        ]
        axes[0].bar(
            np.arange(2) + (-0.18 if j == 0 else 0.18),
            fit,
            width=0.36,
            color=COLORS[m],
            label=m,
        )
        tr = (
            d.loc[d.phase.eq("RECONSTRUCTION")]
            .set_index("scenario")
            .loc[SCENARIOS]
        )
        axes[1].bar(
            np.arange(3) + (-0.18 if j == 0 else 0.18),
            tr.transform_seconds,
            width=0.36,
            color=COLORS[m],
            label=m,
        )
        axes[2].bar(
            np.arange(2) + (-0.18 if j == 0 else 0.18),
            [
                tr.method_process_peak_ram_mib.iloc[0],
                d.loc[
                    d.phase.eq("DOWNSTREAM"), "method_process_peak_ram_mib"
                ].iloc[0],
            ],
            width=0.36,
            color=COLORS[m],
            label=m,
        )
    axes[0].set(
        title="Imputer Fit Time",
        xticks=[0, 1],
        xticklabels=["Internal 120k", "Academic 150k"],
        ylabel="Seconds",
    )
    axes[1].set(
        title="Evaluation Transform Time",
        xticks=[0, 1, 2],
        xticklabels=["R1", "R2", "R3"],
        ylabel="Seconds per 30,000 rows",
    )
    axes[2].set(
        title="Method-process Peak RAM",
        xticks=[0, 1],
        xticklabels=["Reconstruction", "Downstream"],
        ylabel="MiB",
    )
    for ax in axes:
        ax.legend(fontsize=8)
    save(
        fig,
        "imputation_runtime_comparison",
        "Separate method child processes, two BLAS threads | Downstream process peak includes encoding/classifier; phase-specific values in table",
    )
    fig, ax = plt.subplots(figsize=(13, 5), layout="constrained")
    metrics = [
        "macro_f1",
        "weighted_f1",
        "balanced_accuracy",
        "accuracy",
        "macro_ovr_roc_auc",
        "macro_average_precision",
    ]
    for i, row in enumerate(downstream.itertuples()):
        ax.bar(
            np.arange(len(metrics)) + (i - 1) * 0.24,
            [getattr(row, c) for c in metrics],
            width=0.24,
            label=row.method_id,
            color=["#999999", "#5470a0", "#16898a"][i],
        )
    ax.set(
        title="Downstream Validation Performance — Fixed Control",
        xticks=np.arange(len(metrics)),
        xticklabels=[
            "Macro F1",
            "Weighted F1",
            "Balanced acc.",
            "Accuracy",
            "Macro OvR AUC",
            "Macro AP",
        ],
        ylabel="Validation score",
        ylim=(0, 1.08),
    )
    ax.legend(fontsize=8)
    save(
        fig,
        "downstream_validation_performance",
        "Academic TRAIN n=150,000; VALIDATION n=50,000 | Fixed LightGBM, 100 trees, no class weights/tuning | TEST untouched; not final model selection",
    )
    return names
