"""Seven scoped 300 DPI figures; development data only, no hidden row removal."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from deterministic_preparation import NUMERICAL, UNITS
from outlier_methods import finite

OUT = Path(__file__).resolve().parents[1] / "reports/figures/outliers"


def create(train, validation, iqr, weather, stages):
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

    def save(fig, name, scope):
        fig.text(0.5, -0.025, scope, ha="center", fontsize=9)
        fig.savefig(OUT / (name + ".png"), dpi=300, bbox_inches="tight")
        plt.close(fig)
        names.append(name + ".png")

    fig, axes = plt.subplots(3, 3, figsize=(15, 11), layout="constrained")
    for ax, feature in zip(axes.flat, NUMERICAL):
        s = finite(train.raw_numeric[feature]).dropna()
        ax.hist(s, bins=60, color="#5470a0", edgecolor="white", linewidth=0.25)
        ax.set(
            title=f"{feature} | observed n={len(s):,}",
            xlabel=UNITS[feature],
            ylabel="Count (log scale)",
            yscale="log",
        )
    fig.suptitle(
        "Numerical Feature Distributions — Raw Training View", fontsize=17
    )
    save(
        fig,
        "numerical_feature_distribution_grid",
        "RAW_TRAIN_VIEW | 150,000 TRAIN rows | Full finite range, log count axis | No observations removed from analysis",
    )

    for frame, scope, title, name, color in [
        (
            train.raw_numeric,
            "RAW_TRAIN_VIEW",
            "Raw Numerical Feature Boxplots",
            "numerical_feature_boxplot_grid",
            "#5470a0",
        ),
        (
            train.features,
            "GUARDED_TRAIN_VIEW",
            "Guarded Numerical Feature Boxplots",
            "guarded_feature_boxplot_grid",
            "#16898a",
        ),
    ]:
        fig, axes = plt.subplots(3, 3, figsize=(15, 11), layout="constrained")
        for ax, feature in zip(axes.flat, NUMERICAL):
            s = finite(frame[feature]).dropna()
            ax.boxplot(
                s.to_numpy(),
                orientation="horizontal",
                whis=1.5,
                showfliers=True,
                patch_artist=True,
                boxprops={"facecolor": color, "alpha": 0.65},
                flierprops={
                    "marker": ".",
                    "markersize": 1.8,
                    "alpha": 0.35,
                    "markeredgecolor": color,
                },
            )
            ax.set(
                title=f"{feature} | observed n={len(s):,}",
                xlabel=UNITS[feature],
                yticks=[],
            )
        fig.suptitle(title, fontsize=17)
        save(
            fig,
            name,
            scope
            + " | 150,000 TRAIN rows | Full observed range; fliers displayed and retained | No clipping or row removal",
        )

    fig, ax = plt.subplots(figsize=(12, 6), layout="constrained")
    labels = [
        r.feature + (" [IQR=0]" if r.iqr_zero else "")
        for r in iqr.itertuples()
    ]
    bars = ax.barh(
        labels,
        iqr.outlier_percentage_among_observed,
        color=["#c68a42" if z else "#16898a" for z in iqr.iqr_zero],
    )
    ax.bar_label(
        bars,
        labels=[f"{v:.2f}%" for v in iqr.outlier_percentage_among_observed],
        padding=5,
    )
    ax.set(
        title="Feature-wise IQR Outlier Percentages",
        xlabel="Outlier cells / observed cells (%)",
        xlim=(0, max(iqr.outlier_percentage_among_observed) * 1.25),
    )
    save(
        fig,
        "feature_wise_iqr_outlier_percentages",
        "GUARDED_TRAIN_VIEW | 150,000 TRAIN rows | Feature-specific TRAIN fences, linear quantiles | All statistical outliers retained",
    )

    fig, axes = plt.subplots(2, 2, figsize=(13, 9), layout="constrained")
    rain = finite(train.features["Precipitation(in)"]).dropna()
    visibility = finite(train.features["Visibility(mi)"]).dropna()
    mode = visibility.mode().iloc[0]
    counts = [int(rain.eq(0).sum()), int(rain.gt(0).sum())]
    bars = axes[0, 0].bar(
        ["Zero precipitation", "Positive precipitation"],
        counts,
        color=["#5470a0", "#16898a"],
    )
    axes[0, 0].bar_label(bars, padding=3)
    axes[0, 0].set(
        title=f"Precipitation Concentration | observed n={len(rain):,}",
        ylabel="Observed cells",
        ylim=(0, max(counts) * 1.18),
    )
    axes[0, 1].hist(rain[rain.gt(0)], bins=50, color="#16898a")
    axes[0, 1].set(
        title=f"Positive Precipitation Only | n={int(rain.gt(0).sum()):,}",
        xlabel="Precipitation (inches)",
        ylabel="Count (log scale)",
        yscale="log",
    )
    counts = [int(visibility.eq(mode).sum()), int(visibility.ne(mode).sum())]
    bars = axes[1, 0].bar(
        [f"Dominant value ({mode:g} mi)", "Other observed values"],
        counts,
        color=["#5470a0", "#c68a42"],
    )
    axes[1, 0].bar_label(bars, padding=3)
    axes[1, 0].set(
        title=f"Visibility Concentration | observed n={len(visibility):,}",
        ylabel="Observed cells",
        ylim=(0, max(counts) * 1.18),
    )
    non = visibility[visibility.ne(mode)]
    axes[1, 1].hist(non, bins=50, color="#c68a42")
    axes[1, 1].set(
        title=f"Non-dominant Visibility Only | n={len(non):,}",
        xlabel="Visibility (miles)",
        ylabel="Count (log scale)",
        yscale="log",
    )
    fig.suptitle("Zero-inflated and Dominant-value Distributions", fontsize=17)
    save(
        fig,
        "zero_inflated_feature_distributions",
        "GUARDED_TRAIN_VIEW | 150,000 TRAIN rows | Conditional panels are separate diagnostics; classical IQR remains unchanged",
    )

    fig, ax = plt.subplots(figsize=(12, 5), layout="constrained")
    x = np.arange(2)
    bottom = np.zeros(2)
    for col, label, color in [
        ("before_start_records", "Before start", "#5470a0"),
        ("at_start_records", "At start", "#16898a"),
        ("after_start_records", "After start", "#c68a42"),
        ("unknown_records", "Unknown", "#aa4f50"),
    ]:
        values = weather[col].to_numpy() / weather.rows.to_numpy() * 100
        ax.bar(x, values, bottom=bottom, label=label, color=color)
        for i, v in enumerate(values):
            if v >= 3:
                ax.text(
                    i,
                    bottom[i] + v / 2,
                    f"{v:.1f}%",
                    ha="center",
                    va="center",
                    color="white",
                )
        bottom += values
    ax.set(
        title="Weather Availability by Development Partition",
        xticks=x,
        xticklabels=["TRAIN (150,000 rows)", "VALIDATION (50,000 rows)"],
        ylabel="Records (%)",
        ylim=(0, 108),
    )
    ax.legend(
        loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=4, fontsize=9
    )
    save(
        fig,
        "weather_availability_by_development_partition",
        "Recorded weather time vs event start | TRAIN n=150,000; VALIDATION n=50,000 | Publication/access availability unverified",
    )

    fig, ax = plt.subplots(figsize=(12, 5), layout="constrained")
    x = np.arange(3)
    stage_order = ["RAW_29_NATURAL", "AFTER_VALIDITY", "AFTER_TIMESTAMP_GUARD"]
    for label, offset, color in [
        ("TRAIN", -0.19, "#5470a0"),
        ("VALIDATION", 0.19, "#16898a"),
    ]:
        d = (
            stages.loc[stages.partition.eq(label)]
            .set_index("stage")
            .loc[stage_order]
        )
        bars = ax.bar(
            x + offset,
            d.missing_percentage,
            width=0.38,
            color=color,
            label=label,
        )
        ax.bar_label(
            bars, labels=[f"{v:.2f}%" for v in d.missing_percentage], padding=4
        )
    ax.axhline(5, color="#aa4f50", ls="--", label="5% diagnostic reference")
    ax.set(
        title="Missingness Before and After Timestamp Guard",
        xticks=x,
        xticklabels=[
            "Raw natural missingness",
            "After validity",
            "After timestamp guard",
        ],
        ylabel="Missing cells / all 29-feature cells (%)",
    )
    ax.margins(y=0.25)
    ax.legend(fontsize=9)
    save(
        fig,
        "missingness_before_after_timestamp_guard",
        "29 base features | TRAIN n=150,000; VALIDATION n=50,000 | Guarded missingness does not automatically establish academic compliance",
    )
    return names
